// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA kernel tests for Inkling-2 target ops (softcap, AttnRes, loop control, ShortConv,
// relative-position-bias attention, sparse MoE) and DSpark drafter kernels against float64 refs.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/regions/paged_gather.h"

#include "backends/cuda/loader/exact_bf16.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/variants/prefill_shapes.h"
#include "tests/backends/cuda/op_test.cuh"

#include "flyx/gemm_tables.inc"

namespace flyx::optest {

namespace {

bool bits_equal(const Vec& a, const Vec& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    float fa = float(a[i]), fb = float(b[i]);
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &fa, 4);
    std::memcpy(&ub, &fb, 4);
    if (ua != ub) return false;
  }
  return true;
}

void expect_bits(const std::string& what, const Vec& a, const Vec& b) {
  const bool ok = bits_equal(a, b);
  std::printf("  %-4s %-48s %s\n", ok ? "ok" : "FAIL", what.c_str(), ok ? "bit-identical" : "BIT MISMATCH");
  if (!ok) ++g_fail;
}

double round_fp8_e4m3_vec(Vec& v) {
  double amax = 0.0;
  for (double x : v) amax = std::max(amax, std::fabs(x));
  const float sc = float(amax) / 448.f;
  for (double& x : v) {
    if (sc > 0.f) {
      const uint8_t code = __nv_cvt_float_to_fp8(float(x) / sc, __NV_SATFINITE, __NV_E4M3);
      x = double(ops::e4m3_to_double(code)) * double(sc);
    } else {
      x = 0.0;
    }
  }
  return double(sc);
}

void round_q8_inplace(double* row, int K) {
  std::vector<int8_t> p(static_cast<size_t>(K));
  std::vector<float> d(static_cast<size_t>(K / 32));
  ops::round_q8(row, K, p.data(), d.data());
  for (int i = 0; i < K; ++i) row[i] = double(p[size_t(i)]) * double(d[size_t(i / 32)]);
}

}  // namespace

void test_inkling2_softcap() {
  std::printf("inkling2 softcap_rows\n");
  seed("inkling2_softcap", 7, 1029);
  const int R = 7, V = 1029;
  const float cap = 30.f;
  Vec x = randv(size_t(R) * V, 25.0);
  x[0] = -std::numeric_limits<double>::infinity();
  x[size_t(R - 1) * V + V - 1] = -std::numeric_limits<double>::infinity();

  float* d = up(x);
  softcap_rows(d, V, V, R, cap, 0);
  Vec got = down(d, size_t(R) * V);
  cudaFree(d);

  bool neg_inf_ok = std::isinf(got[0]) && got[0] < 0 && std::isinf(got.back()) && got.back() < 0;
  std::printf("  %-4s %-48s\n", neg_inf_ok ? "ok" : "FAIL", "softcap preserves -inf");
  if (!neg_inf_ok) ++g_fail;

  Vec got_fin, want_fin;
  for (size_t i = 0; i < x.size(); ++i) {
    if (!std::isfinite(x[i])) continue;
    got_fin.push_back(got[i]);
    want_fin.push_back(ops::softcap(x[i], double(cap)));
  }
  expect("softcap_rows finite", got_fin, want_fin, 2e-6);

  // A head's logit scale first (flyx_head_block::logit_scale, Muse Glimmer's 0.196 under a cap of 20), and a scale
  // with no cap; the kernel scales in float32 as the reference's input is rounded here first.
  for (const auto& [scale, scap] : {std::pair{0.196f, 20.f}, std::pair{0.5f, 0.f}}) {
    float* ds = up(x);
    softcap_rows(ds, V, V, R, scap, 0, scale);
    Vec gs = down(ds, size_t(R) * V);
    cudaFree(ds);
    const bool inf_kept = std::isinf(gs[0]) && gs[0] < 0 && std::isinf(gs.back()) && gs.back() < 0;
    std::printf("  %-4s scale %.3f cap %.0f preserves -inf\n", inf_kept ? "ok" : "FAIL", double(scale), double(scap));
    if (!inf_kept) ++g_fail;
    Vec g, w;
    for (size_t i = 0; i < x.size(); ++i) {
      if (!std::isfinite(x[i])) continue;
      g.push_back(gs[i]);
      w.push_back(ops::softcap(double(float(x[i]) * scale), double(scap)));
    }
    expect(scap > 0.f ? "softcap_rows scaled, capped" : "softcap_rows scaled", g, w, 2e-6);
  }
}

namespace {

void expect_device_bits(const std::string& what, const float* got, const float* want, size_t count);

// One warp per (row, query). Scalar loads enumerate the original lane's channels, so this checks
// the order of both FMA chains even if the fused and standalone implementations change together.
__global__ void attn_res_order_reference(const float* states, const float* queries, int M, int R, int H,
                                         int channels_per_lane, float* out) {
  const int lane = threadIdx.x, r = blockIdx.x, q = blockIdx.y;
  __shared__ float inv[64], scores[64];
  for (int m = 0; m < M; ++m) {
    const float* row = states + (size_t(m) * R + r) * H;
    float ss = 0.f, dot = 0.f;
    for (int i = lane * channels_per_lane; i < H; i += 32 * channels_per_lane) {
      for (int j = 0; j < channels_per_lane; ++j) {
        const float v = row[i + j];
        ss = __fmaf_rn(v, v, ss);
        dot = __fmaf_rn(v, queries[size_t(q) * H + i + j], dot);
      }
    }
    // Lane zero gets the same high-to-low butterfly as the production warp sum.
    for (int d = 16; d > 0; d >>= 1) {
      ss += __shfl_down_sync(0xffffffffu, ss, d);
      dot += __shfl_down_sync(0xffffffffu, dot, d);
    }
    if (lane == 0) {
      inv[m] = rsqrtf(ss / float(H) + 1e-6f);
      scores[m] = dot * (inv[m] * rsqrtf(float(H)));
    }
  }
  if (lane == 0) {
    float mx = -INFINITY, z = 0.f;
    for (int m = 0; m < M; ++m) mx = fmaxf(mx, scores[m]);
    for (int m = 0; m < M; ++m) {
      scores[m] = expf(scores[m] - mx);
      z += scores[m];
    }
    const float inv_z = 1.f / z;
    for (int m = 0; m < M; ++m) scores[m] = (scores[m] * inv_z) * inv[m];
  }
  __syncwarp();
  for (int i = lane; i < H; i += 32) {
    float mix = 0.f;
    for (int m = 0; m < M; ++m) mix = __fmaf_rn(scores[m], states[(size_t(m) * R + r) * H + i], mix);
    out[(size_t(q) * R + r) * H + i] = mix;
  }
}

void check_attn_res_mix(int H, int M, int nq, int R, int input_offset = 0, int output_offset = 0,
                        bool special_values = false, bool lean = false) {
  const int nb = M - 1;
  seed("inkling2_attn_res", nb, nq, R, H);
  const size_t row_bytes = size_t(H) * sizeof(float), count = size_t(nq) * R * H;
  Vec storage = randv(input_offset + size_t(M) * R * H);
  const Vec queries = randv(size_t(nq) * H, 0.5);
  double* states = storage.data() + input_offset;
  if (special_values) {
    // Keep finite rows alongside the poisoned rows so signed zero and underflow in an individual
    // channel reach the raw-word comparison. Only the current state contributes to channels 1 and 2.
    const double sub = std::numeric_limits<float>::denorm_min();
    const double nonfinite[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()};
    for (int m = 0; m < M; ++m) {
      for (int r = 0; r < R; ++r) {
        double* row = states + (size_t(m) * R + r) * H;
        row[0] = -0.0;
        row[1] = m == nb ? sub : 0.0;
        row[2] = m == nb ? -sub : -0.0;
        row[3] = 512 * sub;
        if (m == nb && r < 3) row[4] = nonfinite[r];
      }
    }
  }
  float* ds_base = up(storage);
  float* ds = ds_base + input_offset;
  float* dq = up(queries);
  float* dout_base = dev<float>(output_offset + count);
  float* dout = dout_base + output_offset;
  float* dref = dev<float>(count);
  attn_res_mix(nb ? ds : nullptr, nb, ds + size_t(nb) * R * H, dq, nq, R, H, dout, 0, lean);
  const int channels_per_lane = H % 4 == 0 && input_offset == 0 ? 4 : 1;
  attn_res_order_reference<<<dim3(R, nq), 32>>>(ds, dq, M, R, H, channels_per_lane, dref);
  CK(cudaGetLastError());
  const std::string label = "attn_res_mix H=" + std::to_string(H) + " M=" + std::to_string(M) +
                            " nq=" + std::to_string(nq) + " R=" + std::to_string(R) +
                            (input_offset ? " shifted input" : "") + (output_offset ? " shifted output" : "") +
                            (special_values ? " special values" : "") + (lean ? " attn_res_lean" : "");
  expect_device_bits(label + " FMA order", dout, dref, count);

  // Verify paged zero-copy pointer-bank variant (attn_res_mix_ptrs) is bit-identical to contiguous attn_res_mix.
  {
    PagedBankPtrs ptrs{};
    for (int b = 0; b < nb; ++b) ptrs.ptr[b] = ds + size_t(b) * R * H;
    float* dout_ptrs_base = dev<float>(output_offset + count);
    float* dout_ptrs = dout_ptrs_base + output_offset;
    attn_res_mix_ptrs(ptrs, nb, ds + size_t(nb) * R * H, dq, nq, R, H, dout_ptrs, 0, lean);
    CK(cudaGetLastError());
    expect_device_bits(label + " ptrs vs contiguous", dout_ptrs, dout, count);
    cudaFree(dout_ptrs_base);
  }

  if (!special_values) {
    Vec want(count), tmp(size_t(nq) * H);
    std::vector<const double*> blocks(static_cast<size_t>(nb));
    for (int r = 0; r < R; ++r) {
      for (int b = 0; b < nb; ++b) blocks[b] = states + (size_t(b) * R + r) * H;
      ops::attn_res_mix(blocks.data(), nb, states + (size_t(nb) * R + r) * H, queries.data(), nq, H, tmp.data());
      for (int q = 0; q < nq; ++q)
        std::copy_n(tmp.data() + size_t(q) * H, H, want.data() + (size_t(q) * R + r) * H);
    }
    expect(label + " f64", down(dout, count), want, 1e-5);
  }

  if (R > 1) {
    const int r = R / 2;
    float* ds1_base = dev<float>(input_offset + size_t(M) * H);
    float* ds1 = ds1_base + input_offset;
    float* dout1_base = dev<float>(output_offset + size_t(nq) * H);
    float* dout1 = dout1_base + output_offset;
    CK(cudaMemcpy2D(ds1, row_bytes, ds + size_t(r) * H, R * row_bytes, row_bytes, M, cudaMemcpyDeviceToDevice));
    attn_res_mix(nb ? ds1 : nullptr, nb, ds1 + size_t(nb) * H, dq, nq, 1, H, dout1, 0);
    CK(cudaMemcpy2D(dref, row_bytes, dout + size_t(r) * H, R * row_bytes, row_bytes, nq, cudaMemcpyDeviceToDevice));
    expect_device_bits(label + " vs R=1", dout1, dref, size_t(nq) * H);
    cudaFree(ds1_base);
    cudaFree(dout1_base);
  }
  cudaFree(ds_base);
  cudaFree(dq);
  cudaFree(dout_base);
  cudaFree(dref);
}

}  // namespace

void test_inkling2_attn_res() {
  std::printf("inkling2 attn_res_mix\n");
  for (int nb : {0, 1, 5})
    for (int nq : {1, 3, 4}) check_attn_res_mix(512, nb + 1, nq, 9);
  // Every supported state depth and every round size, with a final float4 in just one lane.
  for (int M = 1; M <= 64; ++M) check_attn_res_mix(260, M, 1 + (M - 1) % 4, 1 + (M - 1) % 16);
  for (int H : {2304, 2560, 3072, 5120})
    for (int R : {1, 4, 8, 16})
      for (int nq : {1, 3, 4}) check_attn_res_mix(H, 10, nq, R);
  // The larger launch groups four queries in a CTA. Its middle row must equal the split-query R=1 launch.
  for (int nq : {1, 2, 3, 4, 7}) check_attn_res_mix(2304, 10, nq, 17);
  for (int R : {8, 17}) check_attn_res_mix(260, 5, 4, R, 0, 0, true);
  check_attn_res_mix(259, 17, 2, 4);          // scalar lane order and a partial warp
  check_attn_res_mix(2308, 64, 4, 4);         // maximum depth and one float4 after 18 complete lane strides
  check_attn_res_mix(2304, 10, 5, 8, 1);      // scalar lane order and a second query group
  check_attn_res_mix(2304, 10, 5, 8, 0, 1);   // float4 dots with a scalar output mix
  // Option attn_res_lean (passes of more than 16 rows): the same FMA order from the four-query kernel with smaller load
  // batches (fewer queries, and a group's last ones, keep the default kernels).
  for (int nq : {1, 2, 3, 4, 7}) check_attn_res_mix(2304, 10, nq, 17, 0, 0, false, true);
  check_attn_res_mix(260, 5, 4, 17, 0, 0, true, true);
  check_attn_res_mix(259, 17, 2, 20, 0, 0, false, true);
  check_attn_res_mix(2308, 64, 4, 17, 0, 0, false, true);
  check_attn_res_mix(2304, 10, 5, 20, 1, 0, false, true);
  check_attn_res_mix(2304, 10, 5, 20, 0, 1, false, true);
}

namespace {

// Option loop_ctrl_stack: n controllers of a prompt pass together (shared: they read one input, as a sliding-window
// block's q, k and v; else each its own).  The inputs' planes are loop_ctrl_prep_bf16's halves; the stacked down
// projection's gates gemm_presplit's on those rows.  Against float64: the gates
// from the planes' bf16 values, loop_ctrl_up_apply's outputs from the gates rounded to bf16 (what the kernels
// multiply).
void check_loop_ctrl_stack(int H, int rank, int R, int n, bool shared) {
  seed("inkling2_loop_ctrl_stack", H, rank, R, n, int(shared));
  const size_t RH = size_t(R) * H, RK = size_t(R) * rank;
  const std::string label = "loop_ctrl_stack H=" + std::to_string(H) + " rank=" + std::to_string(rank) + " R=" +
                            std::to_string(R) + " n=" + std::to_string(n) + (shared ? " shared input" : "");
  std::vector<Vec> cur(n), msg(n), wd(n), wgf(n), cat(n);
  std::vector<float*> dcur(n), dmsg(n), gate_ref(n), out_ref(n), gate(n), out(n);
  std::vector<bf16*> dwd(n), dwgf(n);
  LoopPlanes planes;
  LoopDown dn;
  int np = 0;
  bf16* dplanes = dev<bf16>(size_t(2 * n) * RH);
  auto plane_of = [&](const float* src) -> const bf16* {
    for (int i = 0; i < np; ++i)
      if (planes.src[i] == src) return planes.dst[i];
    planes.src[np] = src;
    planes.dst[np] = dplanes + size_t(np) * RH;
    return planes.dst[np++];
  };
  for (int c = 0; c < n; ++c) {
    cur[c] = c > 0 && shared ? cur[0] : randv(RH);
    msg[c] = randv(RH);
    wd[c] = randv(size_t(rank) * 2 * H, 0.05);
    wgf[c] = randv(size_t(2 * H) * rank, 0.1);
    round_bf16(wd[c]);
    round_bf16(wgf[c]);
    dcur[c] = c > 0 && shared ? dcur[0] : up(cur[c]);
    dmsg[c] = up(msg[c]);
    dwd[c] = up_bf16(wd[c]);
    dwgf[c] = up_bf16(wgf[c]);
    // the controller's own launches
    loop_ctrl_prep_bf16(dcur[c], dmsg[c], R, H, TL.scratch->abuf, 0);
    cat[c] = down_bf16(TL.scratch->abuf, 2 * RH);
    gate_ref[c] = dev<float>(RK);
    gemm_presplit(dwd[c], rank, 2 * H, gate_ref[c], rank, R, false, TL);
    out_ref[c] = dev<float>(RH);
    loop_ctrl_up_apply(gate_ref[c], dwgf[c], rank, dcur[c], dmsg[c], R, H, out_ref[c], 0);
    gate[c] = dev<float>(RK);
    out[c] = dev<float>(RH);
    dn.cur[c] = plane_of(dcur[c]);
    dn.msg[c] = plane_of(dmsg[c]);
    dn.w[c] = dwd[c];
    dn.gate[c] = gate[c];
  }
  CK(cudaGetLastError());
  const bool planes_ok = np == (shared ? n + 1 : 2 * n);
  const bool takes = loop_ctrl_down_takes(dn, n, rank, R, H, TL);
  std::printf("  %-4s %s: %d planes, loop_ctrl_down takes it\n", planes_ok && takes ? "ok" : "FAIL", label.c_str(), np);
  g_fail += !(planes_ok && takes);
  loop_ctrl_prep_planes(planes, np, R, H, 0);
  for (int c = 0; c < n; ++c) {
    Vec want_cur(RH), want_msg(RH);
    for (int r = 0; r < R; ++r) {
      std::copy_n(cat[c].data() + size_t(r) * 2 * H, H, want_cur.data() + size_t(r) * H);
      std::copy_n(cat[c].data() + size_t(r) * 2 * H + H, H, want_msg.data() + size_t(r) * H);
    }
    expect_bits(label + " plane of cur " + std::to_string(c), down_bf16(dn.cur[c], RH), want_cur);
    expect_bits(label + " plane of msg " + std::to_string(c), down_bf16(dn.msg[c], RH), want_msg);
  }
  for (int c = 0; c < n; ++c) CK(cudaMemset(gate[c], 0xff, RK * sizeof(float)));
  loop_ctrl_down(dn, n, rank, R, H, 0);
  CK(cudaGetLastError());
  for (int c = 0; c < n; ++c)
    expect_bits(label + " down " + std::to_string(c) + " == gemm_presplit", down(gate[c], RK), down(gate_ref[c], RK));
  for (int c = 0; c < n; ++c) {
    loop_ctrl_up_apply(gate[c], dwgf[c], rank, dcur[c], dmsg[c], R, H, out[c], 0);
    CK(cudaGetLastError());
    expect_bits(label + " up + apply " + std::to_string(c) + " on the stacked gates", down(out[c], RH),
                down(out_ref[c], RH));
  }
  // float64
  for (int c = 0; c < n; ++c) {
    std::vector<uint16_t> sd, sg, sf;
    const Vec wg(wgf[c].begin(), wgf[c].begin() + size_t(H) * rank), wf(wgf[c].begin() + size_t(H) * rank, wgf[c].end());
    const flyx_tensor_view vd = view_of(wd[c], &sd, rank, 2 * H);
    const flyx_tensor_view vg = view_of(wg, &sg, H, rank), vf = view_of(wf, &sf, H, rank);
    Vec g64(RK), gain(RH), forget(RH), want(RH);
    ops::linear(cat[c].data(), R, 2 * H, &vd, rank, g64.data());
    Vec g = down(gate[c], RK);
    expect(label + " down " + std::to_string(c) + " f64", g, g64, 2e-5);
    round_bf16(g);
    ops::linear(g.data(), R, rank, &vg, H, gain.data());
    ops::linear(g.data(), R, rank, &vf, H, forget.data());
    for (size_t i = 0; i < RH; ++i)
      want[i] = cur[c][i] - std::tanh(forget[i]) * cur[c][i] + std::tanh(gain[i]) * msg[c][i];
    expect(label + " up + apply " + std::to_string(c) + " f64", down(out[c], RH), want, 2e-5);
  }
  for (int c = 0; c < n; ++c) {
    if (c == 0 || !shared) cudaFree(dcur[c]);
    for (void* q : {(void*)dmsg[c], (void*)gate_ref[c], (void*)out_ref[c], (void*)gate[c], (void*)out[c], (void*)dwd[c],
                    (void*)dwgf[c]})
      cudaFree(q);
  }
  cudaFree(dplanes);
}

}  // namespace

void test_inkling2_loop_ctrl() {
  std::printf("inkling2 loop_ctrl\n");
  const int R = 9, H = 256, rank = 64;
  seed("inkling2_loop_ctrl", R, H, rank);
  Vec cur = randv(size_t(R) * H, 1.0);
  Vec msg = randv(size_t(R) * H, 1.0);
  Vec w_down = randv(size_t(rank) * 2 * H, 0.05);
  Vec w_gain = randv(size_t(H) * rank, 0.1);
  Vec w_forget = randv(size_t(H) * rank, 0.1);
  round_bf16(w_down);
  round_bf16(w_gain);
  round_bf16(w_forget);

  std::vector<uint16_t> sd, sg, sf;
  flyx_tensor_view vd = view_of(w_down, &sd, rank, 2 * H);
  flyx_tensor_view vg = view_of(w_gain, &sg, H, rank);
  flyx_tensor_view vf = view_of(w_forget, &sf, H, rank);
  Vec want(size_t(R) * H, 0.0);
  ops::loop_control(cur.data(), msg.data(), R, H, rank, &vd, &vg, &vf, want.data());

  float* d_cur = up(cur);
  float* d_msg = up(msg);
  bf16* d_wd = up_bf16(w_down);
  bf16* d_wg = up_bf16(w_gain);
  bf16* d_wf = up_bf16(w_forget);
  float* d_cat = dev<float>(size_t(R) * 2 * H);
  float* d_gate = dev<float>(size_t(R) * rank);
  float* d_gf = dev<float>(size_t(R) * 2 * H);
  float* d_out = dev<float>(size_t(R) * H);

  loop_ctrl_prep(d_cur, d_msg, R, H, d_cat, 0);
  gemm(d_cat, 2 * H, d_wd, rank, 2 * H, d_gate, rank, R, false, TL);
  gemm(d_gate, rank, d_wg, H, rank, d_gf, 2 * H, R, false, TL);
  gemm(d_gate, rank, d_wf, H, rank, d_gf + H, 2 * H, R, false, TL);
  loop_ctrl_apply(d_cur, d_msg, d_gf, 2 * H, d_gf + H, 2 * H, R, H, d_out, 0);
  Vec got = down(d_out, size_t(R) * H);
  expect("loop_ctrl_prep + apply", got, want, 2e-5);

  // In-place apply (out == cur) must be bit-identical.
  loop_ctrl_apply(d_cur, d_msg, d_gf, 2 * H, d_gf + H, 2 * H, R, H, d_cur, 0);
  Vec got_ip = down(d_cur, size_t(R) * H);
  expect_bits("loop_ctrl_apply in-place", got_ip, got);

  // loop_ctrl_apply_norm: bit-identical to loop_ctrl_apply + rmsnorm (including H > 5120 tail loop) & matches f64.
  for (int Hn : {256, 2560, 5200}) {
    const int Rn = Hn == 256 ? 17 : 5;
    seed("inkling2_loop_apply_norm", Rn, Hn);
    Vec c = randv(size_t(Rn) * Hn, 1.0);
    Vec m = randv(size_t(Rn) * Hn, 1.0);
    Vec gf = randv(size_t(Rn) * 2 * Hn, 0.8);
    Vec nw = randv(Hn, 0.5);
    const float off = 1.f, eps = 1e-6f;
    float* dc = up(c);
    float* dm = up(m);
    float* dgf = up(gf);
    float* dnw = up(nw);
    float* dtmp = dev<float>(size_t(Rn) * Hn);
    float* dref = dev<float>(size_t(Rn) * Hn);
    float* dfused = dev<float>(size_t(Rn) * Hn);
    loop_ctrl_apply(dc, dm, dgf, 2 * Hn, dgf + Hn, 2 * Hn, Rn, Hn, dtmp, 0);
    rmsnorm(dtmp, Hn, dnw, off, eps, dref, Hn, Rn, Hn, 0);
    loop_ctrl_apply_norm(dc, dm, dgf, 2 * Hn, dgf + Hn, 2 * Hn, dnw, off, eps, Rn, Hn, dfused, Hn, 0);
    Vec g_fused = down(dfused, size_t(Rn) * Hn);
    Vec g_ref = down(dref, size_t(Rn) * Hn);
    expect_bits("loop_ctrl_apply_norm == apply+rmsnorm H=" + std::to_string(Hn), g_fused, g_ref);
    // Option prefill_proj_fuse's forms: the apply four columns a thread; the fused norm's bf16 copy of its output
    // (the router's input) the output's bf16 rounding; the normed concat of cur and msg in bf16 (LoopCtrl's down
    // GEMM's input) the bf16 rounding of loop_ctrl_prep's float32 rows.  The same bits.
    {
      float* dfast = dev<float>(size_t(Rn) * Hn);
      loop_ctrl_apply(dc, dm, dgf, 2 * Hn, dgf + Hn, 2 * Hn, Rn, Hn, dfast, 0, true);
      expect_bits("loop_ctrl_apply fast (float4) == generic H=" + std::to_string(Hn), down(dfast, size_t(Rn) * Hn),
                  down(dtmp, size_t(Rn) * Hn));
      bf16* dab = dev<bf16>(size_t(Rn) * Hn);
      loop_ctrl_apply_norm(dc, dm, dgf, 2 * Hn, dgf + Hn, 2 * Hn, dnw, off, eps, Rn, Hn, dfast, Hn, 0, dab);
      Vec y_also = down(dfast, size_t(Rn) * Hn), y_bf = y_also;
      round_bf16(y_bf);
      expect_bits("loop_ctrl_apply_norm with its bf16 copy: y H=" + std::to_string(Hn), y_also, g_ref);
      expect_bits("loop_ctrl_apply_norm with its bf16 copy: bf16(y) H=" + std::to_string(Hn),
                  down_bf16(dab, size_t(Rn) * Hn), y_bf);
      float* dcat = dev<float>(size_t(Rn) * 2 * Hn);
      bf16* dcat_bf = dev<bf16>(size_t(Rn) * 2 * Hn);
      loop_ctrl_prep(dc, dm, Rn, Hn, dcat, 0);
      loop_ctrl_prep_bf16(dc, dm, Rn, Hn, dcat_bf, 0);
      Vec cat_bf = down(dcat, size_t(Rn) * 2 * Hn);
      round_bf16(cat_bf);
      expect_bits("loop_ctrl_prep_bf16 == bf16(loop_ctrl_prep) H=" + std::to_string(Hn),
                  down_bf16(dcat_bf, size_t(Rn) * 2 * Hn), cat_bf);
      for (void* p : {(void*)dfast, (void*)dab, (void*)dcat, (void*)dcat_bf}) CK(cudaFree(p));
    }
    Vec w_f64(size_t(Rn) * Hn);
    for (int r = 0; r < Rn; ++r) {
      Vec row(Hn);
      for (int i = 0; i < Hn; ++i) {
        const double cv = c[size_t(r) * Hn + i], mv = m[size_t(r) * Hn + i];
        const double gn = std::tanh(gf[size_t(r) * 2 * Hn + i]);
        const double fg = std::tanh(gf[size_t(r) * 2 * Hn + Hn + i]);
        row[i] = cv - fg * cv + gn * mv;
      }
      ops::rmsnorm(row.data(), nw.data(), Hn, double(eps), double(off), &w_f64[size_t(r) * Hn]);
    }
    expect("loop_ctrl_apply_norm f64 H=" + std::to_string(Hn), g_fused, w_f64, 2e-5);
    cudaFree(dc);
    cudaFree(dm);
    cudaFree(dgf);
    cudaFree(dnw);
    cudaFree(dtmp);
    cudaFree(dref);
    cudaFree(dfused);
  }

  // Option loop_ctrl_up_fuse (a prompt pass's 150 rows): the stacked up projection and the apply in one kernel, the
  // bits of gemm + loop_ctrl_apply (also in place), and with loop_ctrl_norm_rows after it those of
  // loop_ctrl_apply_norm (its rows and their bf16 copy).
  {
    const int R2 = 150;
    Vec gate2 = randv(size_t(R2) * rank, 0.5), cur2 = randv(size_t(R2) * H), msg2 = randv(size_t(R2) * H);
    Vec stack(w_gain);
    stack.insert(stack.end(), w_forget.begin(), w_forget.end());
    Vec nw = randv(size_t(H), 0.3);
    float *dg2 = up(gate2), *dc2 = up(cur2), *dm2 = up(msg2), *dnw = up(nw);
    bf16* dws = up_bf16(stack);
    float* dgf2 = dev<float>(size_t(R2) * 2 * H);
    float *dwant = dev<float>(size_t(R2) * H), *dgot = dev<float>(size_t(R2) * H), *dv = dev<float>(size_t(R2) * H);
    bf16 *dab_want = dev<bf16>(size_t(R2) * H), *dab_got = dev<bf16>(size_t(R2) * H);
    KernelOptions fo = opts(TL);
    fo.loop_ctrl_up_fuse = true;
    Launch LF = TL;
    LF.opt = &fo;
    if (!loop_ctrl_up_apply_takes(dg2, dws, dc2, dm2, dgot, rank, R2, H, LF)) {
      std::printf("  FAIL loop_ctrl_up_apply does not take a 150-row pass\n");
      ++g_fail;
    }
    gemm(dg2, rank, dws, 2 * H, rank, dgf2, 2 * H, R2, false, TL);
    loop_ctrl_apply(dc2, dm2, dgf2, 2 * H, dgf2 + H, 2 * H, R2, H, dwant, 0, true);
    loop_ctrl_up_apply(dg2, dws, rank, dc2, dm2, R2, H, dgot, 0);
    CK(cudaGetLastError());
    const Vec want2 = down(dwant, size_t(R2) * H);
    expect_bits("loop_ctrl_up_apply == gemm + loop_ctrl_apply (150 rows)", down(dgot, size_t(R2) * H), want2);
    float* dcur_ip = up(cur2);
    loop_ctrl_up_apply(dg2, dws, rank, dcur_ip, dm2, R2, H, dcur_ip, 0);
    expect_bits("loop_ctrl_up_apply in place", down(dcur_ip, size_t(R2) * H), want2);
    loop_ctrl_apply_norm(dc2, dm2, dgf2, 2 * H, dgf2 + H, 2 * H, dnw, 1.f, 1e-6f, R2, H, dwant, H, 0, dab_want);
    loop_ctrl_up_apply(dg2, dws, rank, dc2, dm2, R2, H, dv, 0);
    loop_ctrl_norm_rows(dv, dnw, 1.f, 1e-6f, R2, H, dgot, H, 0, dab_got);
    CK(cudaGetLastError());
    expect_bits("loop_ctrl_up_apply + loop_ctrl_norm_rows == loop_ctrl_apply_norm (150 rows)",
                down(dgot, size_t(R2) * H), down(dwant, size_t(R2) * H));
    std::vector<uint16_t> ab_w(size_t(R2) * H), ab_g(ab_w.size());
    CK(cuda_copy(ab_w.data(), dab_want, ab_w.size() * 2, cudaMemcpyDeviceToHost));
    CK(cuda_copy(ab_g.data(), dab_got, ab_g.size() * 2, cudaMemcpyDeviceToHost));
    std::printf("  %-4s loop_ctrl_norm_rows' bf16 copy == loop_ctrl_apply_norm's\n", ab_w == ab_g ? "ok" : "FAIL");
    g_fail += ab_w != ab_g;
    for (void* q : {(void*)dg2, (void*)dc2, (void*)dm2, (void*)dnw, (void*)dws, (void*)dgf2, (void*)dwant,
                    (void*)dgot, (void*)dv, (void*)dab_want, (void*)dab_got, (void*)dcur_ip})
      cudaFree(q);
  }

  // Option loop_ctrl_stack: a block's controllers in one launch a step (Inkling-2-Mini's shape, a small one whose
  // rows fill part of one tile, the tiny model's with a rank the up projection's k-tiles take, and ranks of two
  // 64-column blocks of the down projection, the second one whole and in part).
  for (const auto& [Hs, rank_s, Rs] : {std::tuple{256, 64, 150}, std::tuple{2304, 64, 70}, std::tuple{64, 32, 40},
                                       std::tuple{512, 128, 70}, std::tuple{256, 96, 40}}) {
    check_loop_ctrl_stack(Hs, rank_s, Rs, 3, true);
    check_loop_ctrl_stack(Hs, rank_s, Rs, 3, false);
    check_loop_ctrl_stack(Hs, rank_s, Rs, 1, false);
  }
  check_loop_ctrl_stack(256, 64, 17, 2, true);

  cudaFree(d_cur);
  cudaFree(d_msg);
  cudaFree(d_wd);
  cudaFree(d_wg);
  cudaFree(d_wf);
  cudaFree(d_cat);
  cudaFree(d_gate);
  cudaFree(d_gf);
  cudaFree(d_out);
}

namespace {

// A float32 matrix [N][K] as a model file holds one (the reference reads these very values).
flyx_tensor_view view_f32(const std::vector<float>& w, int N, int K) {
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_F32;
  t.ndim = 2;
  t.shape[0] = N;
  t.shape[1] = K;
  t.data = w.data();
  t.nbytes = w.size() * sizeof(float);
  return t;
}

std::vector<float> randf(size_t n, double scale) {
  const Vec v = randv(n, scale);
  return std::vector<float>(v.begin(), v.end());
}

void expect_device_bits(const std::string& what, const float* got, const float* want, size_t count) {
  CK(cudaDeviceSynchronize());
  std::vector<uint32_t> a(count), b(count);
  CK(cuda_copy(a.data(), got, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cuda_copy(b.data(), want, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  const auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
  if (mismatch.first == a.end()) {
    std::printf("  ok   %-48s bit-identical\n", what.c_str());
  } else {
    std::printf("  FAIL %-48s word %zu: %08x != %08x\n", what.c_str(), size_t(mismatch.first - a.begin()),
                unsigned(*mismatch.first), unsigned(*mismatch.second));
    ++g_fail;
  }
}

// The reference and both device matrices use exactly the same weight values.
struct ExactTestMatrix {
  std::vector<float> values;
  flyx_tensor_view view;
  float* full;
  bf16* compact;

  ExactTestMatrix(int N, int K, double scale) {
    Vec w = randv(size_t(N) * K, scale);
    round_bf16(w);
    values.assign(w.begin(), w.end());
    view = view_f32(values, N, K);
    full = up(w);
    compact = up_bf16(w);
  }
  ~ExactTestMatrix() {
    cudaFree(full);
    cudaFree(compact);
  }
  ExactTestMatrix(const ExactTestMatrix&) = delete;
  ExactTestMatrix& operator=(const ExactTestMatrix&) = delete;
};

}  // namespace

// What every family's checks on what is written late share (op_test.cuh).
namespace {
// write_late's kernel: on entry it lets a programmatic dependent launched after it start, spends `spins` FMAs one
// after the other, then copies each span's source into it.
struct LateSpans {
  LateSpan s[6];
  int n;
};
__global__ void k_spans_late(const __grid_constant__ LateSpans t, int spins) {
  pdl_trigger();
  float spun = 1.f;
  for (int i = 0; i < spins; ++i) spun = __fmaf_rn(spun, 0.999999f, 1.f);
  if (!(spun > 0.f)) return;  // (never: the chain stays positive; it keeps the chain in the kernel)
  const size_t step = size_t(gridDim.x) * blockDim.x;
  for (int k = 0; k < t.n; ++k)
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < t.s[k].bytes; i += step)
      static_cast<unsigned char*>(t.s[k].dst)[i] = static_cast<const unsigned char*>(t.s[k].src)[i];
}
// A dependent that reads before it waits: whether dst's first value was still the poison.
__global__ void k_reads_unwaited(const float* dst, int* saw) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *saw = __float_as_uint(dst[0]) == 0xffffffffu;
}
}  // namespace

void write_late(const LateSpan* spans, int n, cudaStream_t st, int spins) {
  LateSpans t{};
  if (n > int(sizeof(t.s) / sizeof(t.s[0]))) {
    std::fprintf(stderr, "write_late: %d spans, 6 at most\n", n);
    std::abort();
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(st, &capture));
  if (capture == cudaStreamCaptureStatusNone) CK(cudaDeviceSynchronize());
  for (int k = 0; k < n; ++k) {
    CK(cudaMemsetAsync(spans[k].dst, 0xff, spans[k].bytes, st));
    t.s[t.n++] = spans[k];
  }
  k_spans_late<<<32, 256, 0, st>>>(t, spins);
}

cudaStream_t late_stream() {
  static cudaStream_t st = nullptr;
  if (!st) CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  return st;
}

bool wddm_device() {
#if defined(_WIN32)
  int dev = 0, tcc = 0;
  CK(cudaGetDevice(&dev));
  CK(cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, dev));
  return tcc == 0;
#else
  return windows_hosts_gpu();
#endif
}

// (Three tries, the spans written ten times later in each: the first launch of a kernel loads it, and a busy host may
// launch the dependent late.)
void expect_dependents_start_early() {
  if (wddm_device()) {
    std::printf("  skip a dependent starts before the kernel before it has written what it reads: not asked under "
                "WDDM, the checks on what is written late hold the bits alone\n");
    return;
  }
  float* dst = dev<float>(64);
  float* src = dev<float>(64);
  int* saw = dev<int>(1);
  const LateSpan span{dst, src, 64 * sizeof(float)};
  const auto starts_early = [&](bool graph, int spins) {
    cudaStream_t st = late_stream();
    if (graph) CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    write_late(&span, 1, st, spins);
    launch_dependent_if(true, k_reads_unwaited, dim3(1), dim3(32), 0, -1, st, dst, saw);
    if (graph) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamEndCapture(st, &g));
      CK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
      CK(cudaGraphLaunch(exec, st));
      CK(cudaStreamSynchronize(st));
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(g));
    }
    int seen = 0;  // (when a kernel ran, not what it computes: kept out of --bits' copies)
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&seen, saw, sizeof seen, cudaMemcpyDeviceToHost));
    return seen != 0;
  };
  bool ok = true;
  for (const bool graph : {false, true}) {
    bool early = false;
    for (int spins : {400000, 4000000, 40000000}) {
      early = starts_early(graph, spins);
      if (early || !sm90_or_newer()) break;
    }
    ok = ok && early == sm90_or_newer();
  }
  std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL",
              sm90_or_newer() ? "a dependent starts before the kernel before it has written what it reads, on a stream "
                                "and in a graph"
                              : "before sm_90 no launch starts before the kernel before it ends");
  if (!ok) ++g_fail;
  cudaFree(dst);
  cudaFree(src);
  cudaFree(saw);
}

namespace {

// A launch on late_stream() as a programmatic dependent of the kernel before it (the options: `o`, kept by the caller).
Launch late_launch(KernelOptions* o) {
  o->pdl = true;
  Launch L = TL;
  L.st = late_stream();
  L.opt = o;
  return L;
}

// The controllers' three matrices in bf16 against the same values in float32, bit for bit: 1 to 16 rows (a block's 1,
// 2 and 4, full and not), a gate block of 1, 2 and 4 outputs, ordinary launches and programmatic dependents, every
// launch into poisoned sums and outputs; then each controller of three with a different one of its matrices in
// float32.  H and rank off 8 take the single loads, multiples of 8 the 8-element ones (H = 4096: a thread's chunks past
// those it asks for at once).
void test_compact_loop_control(int H, int rank) {
  const int rows = 16;
  seed("inkling2_compact_loop_control", rows, H, rank);
  const std::string shape = " H=" + std::to_string(H) + " rank=" + std::to_string(rank);
  const auto cur = randf(size_t(rows) * H, 1.0), msg = randf(cur.size(), 0.5);
  ExactTestMatrix wd(rank, 2 * H, 0.05), wg(H, rank, 0.1), wf(H, rank, 0.1);
  const Vec cur32(cur.begin(), cur.end()), msg32(msg.begin(), msg.end());
  Vec want(cur.size());
  ops::loop_control(cur32.data(), msg32.data(), rows, H, rank, &wd.view, &wg.view, &wf.view, want.data());

  float* d_cur = up_plane(cur);
  float* d_msg = up_plane(msg);
  float* out_full = dev<float>(cur.size());
  float* out_compact = dev<float>(kLoopGates * cur.size());
  const size_t gate_size = rows * loop_row_floats(rank);
  float* gate_full = dev<float>(gate_size);
  float* gate_compact = dev<float>(kLoopGates * gate_size);
  LoopGate full{d_cur, d_msg, {wd.full}, {wg.full}, {wf.full}, out_full};
  LoopGate compact{d_cur, d_msg, {nullptr, wd.compact}, {nullptr, wg.compact}, {nullptr, wf.compact}, out_compact};
  LoopGate batch = compact;
  batch.out += cur.size();
  loop_control(&batch, 1, rows, H, rank, gate_compact + gate_size, TL);
  auto variant = [](int outs, bool pdl) {
    return (outs ? ", " + std::to_string(outs) + " outputs a gate block" : std::string()) +
           (pdl ? ", dependents" : "");
  };
  for (int R : {1, 2, 3, 4, 5, 8, 16}) {
    const std::string at = shape + " R=" + std::to_string(R);
    loop_control(&full, 1, R, H, rank, gate_full, TL);
    for (int outs : {0, 2, 4})
      for (bool pdl : {false, true}) {
        KernelOptions o = opts(TL);
        o.loop_gate_outs = outs;
        o.pdl = pdl;
        Launch L = TL;
        L.opt = &o;
        CK(cudaMemset(gate_compact, 0xff, R * loop_row_floats(rank) * sizeof(float)));
        CK(cudaMemset(out_compact, 0xff, size_t(R) * H * sizeof(float)));
        loop_control(&compact, 1, R, H, rank, gate_compact, L);
        expect_device_bits("compact loop gate = f32" + at + variant(outs, pdl), gate_compact, gate_full,
                           R * loop_row_floats(rank));
        expect_device_bits("compact loop apply = f32" + at + variant(outs, pdl), out_compact, out_full,
                           size_t(R) * H);
      }
    expect_device_bits("compact loop_control = 16-row prefix" + at, out_compact, batch.out, size_t(R) * H);
    expect("compact loop_control" + at, down(out_compact, size_t(R) * H), Vec(want.begin(), want.begin() + R * H),
           2e-5);
  }

  // Each controller keeps a different one of its three matrices in float32 in the same launch.
  loop_control(&full, 1, rows, H, rank, gate_full, TL);
  LoopGate mixed[kLoopGates] = {compact, compact, compact};
  mixed[0].down = full.down;
  mixed[1].gain = full.gain;
  mixed[2].forget = full.forget;
  for (int c = 0; c < kLoopGates; ++c) mixed[c].out = out_compact + c * cur.size();
  for (int outs : {0, 4})
    for (bool pdl : {false, true}) {
      KernelOptions o = opts(TL);
      o.loop_gate_outs = outs;
      o.pdl = pdl;
      Launch L = TL;
      L.opt = &o;
      CK(cudaMemset(gate_compact, 0xff, kLoopGates * gate_size * sizeof(float)));
      CK(cudaMemset(out_compact, 0xff, kLoopGates * cur.size() * sizeof(float)));
      loop_control(mixed, kLoopGates, rows, H, rank, gate_compact, L);
      for (int c = 0; c < kLoopGates; ++c) {
        const std::string at = shape + " controller " + std::to_string(c) + variant(outs, pdl);
        expect_device_bits("mixed loop gate = f32" + at, gate_compact + c * gate_size, gate_full, gate_size);
        expect_device_bits("mixed loop apply = f32" + at, mixed[c].out, out_full, cur.size());
      }
    }
  cudaFree(d_cur);
  cudaFree(d_msg);
  cudaFree(out_full);
  cudaFree(out_compact);
  cudaFree(gate_full);
  cudaFree(gate_compact);
}

void test_compact_loop_control() {
  test_compact_loop_control(259, 35);
  test_compact_loop_control(2304, 64);
  test_compact_loop_control(4096, 16);
}

void test_compact_linear_f32() {
  const int rows = 16, N = 37, K = 101;
  seed("inkling2_compact_linear_f32", rows, N, K);
  const auto x = randf(size_t(rows) * K, 1.0);
  const Vec x32(x.begin(), x.end());
  ExactTestMatrix w(N, K, 0.2);
  Vec want(size_t(rows) * N);
  ops::linear(x32.data(), rows, K, &w.view, N, want.data());
  float* dx = up_plane(x);
  float* full = dev<float>(want.size());
  float* compact = dev<float>(want.size());
  float* batch = dev<float>(want.size());
  linear_f32(dx, K, {nullptr, w.compact}, N, K, batch, N, rows, false, 0);
  for (int R : {1, 2, 3, 4, 5, 8, 16}) {
    const std::string at = " R=" + std::to_string(R);
    const size_t count = size_t(R) * N;
    linear_f32(dx, K, {w.full}, N, K, full, N, R, false, 0);
    linear_f32(dx, K, {nullptr, w.compact}, N, K, compact, N, R, false, 0);
    expect_device_bits("compact linear_f32 = f32" + at, compact, full, count);
    expect_device_bits("compact linear_f32 = 16-row prefix" + at, compact, batch, count);
    expect("compact linear_f32" + at, down(compact, count), Vec(want.begin(), want.begin() + R * N), 2e-5);
    linear_f32(dx, K, {w.full}, N, K, full, N, R, true, 0);
    linear_f32(dx, K, {nullptr, w.compact}, N, K, compact, N, R, true, 0);
    expect_device_bits("compact linear_f32 accumulate = f32" + at, compact, full, count);
  }
  cudaFree(dx);
  cudaFree(full);
  cudaFree(compact);
  cudaFree(batch);
}

void test_one_inexact_weight() {
  // Signed zero, a subnormal, infinities and NaN payloads are exact when their low halves are zero.
  const uint32_t words[] = {0x80000000u, 0x00010000u, 0x7f800000u, 0xff800000u, 0x7f810000u, 0xffc30000u};
  bool has_nan = false;
  const bool exact_words = all_exact_bf16(words, sizeof(words) / sizeof(words[0]), &has_nan) && has_nan;
  std::printf("  %-4s %-48s\n", exact_words ? "ok" : "FAIL", "all_exact_bf16 accepts exact special values");
  if (!exact_words) ++g_fail;

  const int K = 65;
  std::vector<float> w(K, 0.f);
  w.front() = -0.f;
  w.back() = 1.f;
  const bool exact = all_exact_bf16(w.data(), w.size(), &has_nan) && !has_nan;
  w.back() = std::nextafter(1.f, 2.f);  // only bit zero differs from the exact tensor
  const bool compact = all_exact_bf16(w.data(), w.size());
  const bool ok = exact && !compact;
  std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "all_exact_bf16 detects one low bit in last weight");
  if (!ok) ++g_fail;

  Vec x(K, 0.);
  x.back() = 1.;
  float* dx = up(x);
  float* dw = up_plane(w);
  bf16* db = up_bf16(Vec(w.begin(), w.end()));
  float* out = dev<float>(1);
  const RoundWeight selected = compact ? RoundWeight{nullptr, db} : RoundWeight{dw};
  linear_f32(dx, K, selected, 1, K, out, 1, 1, false, 0);
  expect_device_bits("linear_f32 keeps the single non-bf16 weight", out, dw + K - 1, 1);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(db);
  cudaFree(out);
}

}  // namespace

// loop_control against ops::loop_control on float32 weights the reference reads as they are: one controller and
// three in one launch, the real model's shape and sizes that fill no warp or block, a row alone and among others,
// out beside cur and on it.
namespace {

// warp_sum's tree on the host: 32 lanes' values, each adding its xor partner 16, 8, 4, 2 and 1 lanes away in turn.
float host_warp_sum(const float* lanes) {
  float v[32], t[32];
  std::copy_n(lanes, 32, v);
  for (int o = 16; o > 0; o >>= 1) {
    for (int l = 0; l < 32; ++l) t[l] = v[l] + v[l ^ o];
    std::copy_n(t, 32, v);
  }
  return v[0];
}

// The gate kernel's sums of one controller's row in float32 as it orders them (loop_control's scratch row:
// loop_row_floats(rank) values): output o's two halves (the down row's cur half on cur, its msg half on msg), then
// the rows' sums of squares; a sum is 128 threads' partials, thread t the chunks of eight values t, t + 128, ... (or,
// where H is no multiple of 8, the values t, t + 128, ...) in order, each warp's tree, then (w0 + w2) + (w1 + w3).
std::vector<float> host_loop_gate_row(const float* cur, const float* msg, const std::vector<float>& down, int H,
                                      int rank) {
  const bool vec8 = H % 8 == 0;
  auto block = [&](const float* a, const float* b) {  // sum of a[i] b[i] in the block's order
    float part[128];
    for (int t = 0; t < 128; ++t) {
      float acc = 0.f;
      if (vec8) {
        for (int i = t; i < H / 8; i += 128)
          for (int e = 0; e < 8; ++e) acc = std::fmaf(a[8 * i + e], b[8 * i + e], acc);
      } else {
        for (int i = t; i < H; i += 128) acc = std::fmaf(a[i], b[i], acc);
      }
      part[t] = acc;
    }
    float w[4];
    for (int q = 0; q < 4; ++q) w[q] = host_warp_sum(part + 32 * q);
    return (w[0] + w[2]) + (w[1] + w[3]);
  };
  std::vector<float> row(loop_row_floats(rank));
  for (int o = 0; o < rank; ++o) {
    row[size_t(2 * o)] = block(down.data() + size_t(o) * 2 * H, cur);
    row[size_t(2 * o + 1)] = block(down.data() + size_t(o) * 2 * H + H, msg);
  }
  row[size_t(2 * rank)] = block(cur, cur);
  row[size_t(2 * rank + 1)] = block(msg, msg);
  return row;
}

}  // namespace

void test_inkling2_loop_control() {
  std::printf("inkling2 loop_control\n");
  expect_dependents_start_early();
  struct Shape {
    int R, H, rank;
  };
  // (H = 4096: a thread's chunks past those it asks for at once; H = 30: no chunks of eight; 2, 4 and 8 rows of the
  // real model's shape: blocks of two rows and of four, full.)
  for (const Shape sh : {Shape{9, 256, 64}, Shape{3, 2304, 64}, Shape{20, 200, 12}, Shape{1, 2304, 64},
                         Shape{2, 2304, 64}, Shape{4, 2304, 64}, Shape{8, 2304, 64}, Shape{16, 2304, 64},
                         Shape{5, 4096, 16}, Shape{6, 30, 3}}) {
    const int R = sh.R, H = sh.H, rank = sh.rank, n = kLoopGates;
    seed("inkling2_loop_control", R, H, rank);
    const std::string at = " R=" + std::to_string(R) + " H=" + std::to_string(H) + " rank=" + std::to_string(rank);
    const size_t RH = size_t(R) * H;
    std::vector<Vec> cur(n), msg(n), want(n);
    std::vector<float*> d_cur(n), d_msg(n), d_down(n), d_gain(n), d_forget(n);
    std::vector<std::vector<float>> f_down(n);
    float* d_out = dev<float>(size_t(n) * RH);
    float* d_gate = dev<float>(size_t(n) * R * loop_row_floats(rank));
    LoopGate gates[kLoopGates];
    for (int c = 0; c < n; ++c) {
      cur[size_t(c)] = randv(RH, 1.0 + c);
      msg[size_t(c)] = randv(RH, 0.5 + c);
      const std::vector<float> w_down = randf(size_t(rank) * 2 * H, 0.05);
      const std::vector<float> w_gain = randf(size_t(H) * rank, 0.1), w_forget = randf(size_t(H) * rank, 0.1);
      const flyx_tensor_view vd = view_f32(w_down, rank, 2 * H), vg = view_f32(w_gain, H, rank);
      const flyx_tensor_view vf = view_f32(w_forget, H, rank);
      // the kernel's inputs are float32: the reference from the same values
      Vec cur32(RH), msg32(RH);
      for (size_t i = 0; i < RH; ++i) {
        cur32[i] = double(float(cur[size_t(c)][i]));
        msg32[i] = double(float(msg[size_t(c)][i]));
      }
      want[size_t(c)].assign(RH, 0.0);
      ops::loop_control(cur32.data(), msg32.data(), R, H, rank, &vd, &vg, &vf, want[size_t(c)].data());
      d_cur[size_t(c)] = up(cur[size_t(c)]);
      d_msg[size_t(c)] = up(msg[size_t(c)]);
      d_down[size_t(c)] = up_plane(w_down);
      f_down[size_t(c)] = w_down;
      d_gain[size_t(c)] = up_plane(w_gain);
      d_forget[size_t(c)] = up_plane(w_forget);
      gates[c] = {d_cur[size_t(c)], d_msg[size_t(c)], {d_down[size_t(c)]}, {d_gain[size_t(c)]}, {d_forget[size_t(c)]},
                  d_out + size_t(c) * RH};
    }

    loop_control(gates, n, R, H, rank, d_gate, TL);
    std::vector<Vec> got(n);
    for (int c = 0; c < n; ++c) {
      got[size_t(c)] = down(d_out + size_t(c) * RH, RH);
      expect("loop_control, three at once: controller " + std::to_string(c) + at, got[size_t(c)], want[size_t(c)],
             2e-5);
    }

    // The gate's sums, bit for bit the host's in the kernel's order: what every form of the kernel must give.
    const size_t raw_floats = size_t(n) * R * loop_row_floats(rank);
    const Vec raw = down(d_gate, raw_floats);
    {
      for (int c = 0; c < n; ++c) {
        std::vector<float> cur_f(RH), msg_f(RH);
        for (size_t i = 0; i < RH; ++i) cur_f[i] = float(cur[size_t(c)][i]), msg_f[i] = float(msg[size_t(c)][i]);
        Vec want_raw, got_raw;
        for (int r = 0; r < R; ++r) {
          const std::vector<float> row = host_loop_gate_row(cur_f.data() + size_t(r) * H, msg_f.data() + size_t(r) * H,
                                                            f_down[size_t(c)], H, rank);
          want_raw.insert(want_raw.end(), row.begin(), row.end());
          const auto from = raw.begin() + ptrdiff_t((size_t(c) * R + r) * loop_row_floats(rank));
          got_raw.insert(got_raw.end(), from, from + ptrdiff_t(loop_row_floats(rank)));
        }
        expect_bits("loop_control's gate sums = the host's in its order: controller " + std::to_string(c) + at, got_raw,
                    want_raw);
      }
    }

    // A gate block of 1, 2 or 4 outputs (option loop_gate_outs), the kernels programmatic dependents or not (pdl):
    // the same sums and outputs, each launch into poisoned ones.
    for (int outs : {1, 2, 4})
      for (bool pdl : {false, true}) {
        KernelOptions o = opts(TL);
        o.loop_gate_outs = outs;
        o.pdl = pdl;
        Launch L = TL;
        L.opt = &o;
        CK(cudaMemset(d_gate, 0xff, raw_floats * sizeof(float)));
        CK(cudaMemset(d_out, 0xff, size_t(n) * RH * sizeof(float)));
        loop_control(gates, n, R, H, rank, d_gate, L);
        const std::string form = std::to_string(outs) + " outputs a gate block" + (pdl ? ", dependents" : "");
        expect_bits("loop_control's gate sums, " + form + at, down(d_gate, raw_floats), raw);
        for (int c = 0; c < n; ++c)
          expect_bits("loop_control, " + form + ": controller " + std::to_string(c) + at,
                      down(d_out + size_t(c) * RH, RH), got[size_t(c)]);
      }

    // Programmatic dependents of a kernel that is still writing cur and msg: the sums and outputs of rows at rest
    // (the gate waits before it reads them, the apply before it reads the gate's sums).
    {
      std::vector<float> rows_f(size_t(2 * n) * RH);
      for (int c = 0; c < n; ++c)
        for (size_t i = 0; i < RH; ++i) {
          rows_f[size_t(2 * c) * RH + i] = float(cur[size_t(c)][i]);
          rows_f[size_t(2 * c + 1) * RH + i] = float(msg[size_t(c)][i]);
        }
      float* d_src = up_plane(rows_f);
      float* d_live = dev<float>(rows_f.size());
      LoopGate late[kLoopGates];
      for (int c = 0; c < n; ++c) {
        late[c] = gates[c];
        late[c].cur = d_live + size_t(2 * c) * RH;
        late[c].msg = d_live + size_t(2 * c + 1) * RH;
      }
      KernelOptions o = opts(TL);
      const Launch L = late_launch(&o);
      const LateSpan rows{d_live, d_src, rows_f.size() * sizeof(float)};
      CK(cudaMemset(d_gate, 0xff, raw_floats * sizeof(float)));
      CK(cudaMemset(d_out, 0xff, size_t(n) * RH * sizeof(float)));
      write_late(&rows, 1, late_stream());
      loop_control(late, n, R, H, rank, d_gate, L);
      expect_bits("loop_control's gate sums, dependents of a kernel writing the rows" + at, down(d_gate, raw_floats),
                  raw);
      for (int c = 0; c < n; ++c)
        expect_bits("loop_control, dependents of a kernel writing the rows: controller " + std::to_string(c) + at,
                    down(d_out + size_t(c) * RH, RH), got[size_t(c)]);
      // out on its own cur, written late: the apply writes cur only after the gate has read it.
      for (int c = 0; c < n; ++c) late[c].out = d_live + size_t(2 * c) * RH;
      CK(cudaMemset(d_gate, 0xff, raw_floats * sizeof(float)));
      write_late(&rows, 1, late_stream());
      loop_control(late, n, R, H, rank, d_gate, L);
      for (int c = 0; c < n; ++c)
        expect_bits("loop_control in place, dependents of a kernel writing the rows: controller " +
                        std::to_string(c) + at,
                    down(d_live + size_t(2 * c) * RH, RH), got[size_t(c)]);
      cudaFree(d_src);
      cudaFree(d_live);
    }

    // One controller a launch: the bits it has among three.
    float* d_one = dev<float>(RH);
    for (int c = 0; c < n; ++c) {
      LoopGate one = gates[c];
      one.out = d_one;
      loop_control(&one, 1, R, H, rank, d_gate, TL);
      expect_bits("loop_control alone = among three: controller " + std::to_string(c) + at, down(d_one, RH),
                  got[size_t(c)]);
    }

    // A row alone: the bits it has among the others (rule 4: every row count).
    const int rr = R / 2;
    {
      LoopGate one = gates[1];
      one.cur += size_t(rr) * H;
      one.msg += size_t(rr) * H;
      one.out = d_one;
      loop_control(&one, 1, 1, H, rank, d_gate, TL);
      const Vec& all = got[1];
      expect_bits("loop_control a row alone = among " + std::to_string(R) + at, down(d_one, size_t(H)),
                  Vec(all.begin() + ptrdiff_t(rr) * H, all.begin() + ptrdiff_t(rr + 1) * H));
    }

    // out on its own cur (the three at once, each in place).
    for (int c = 0; c < n; ++c) gates[c].out = d_cur[size_t(c)];
    loop_control(gates, n, R, H, rank, d_gate, TL);
    for (int c = 0; c < n; ++c)
      expect_bits("loop_control in place: controller " + std::to_string(c) + at, down(d_cur[size_t(c)], RH),
                  got[size_t(c)]);

    for (int c = 0; c < n; ++c) {
      cudaFree(d_cur[size_t(c)]);
      cudaFree(d_msg[size_t(c)]);
      cudaFree(d_down[size_t(c)]);
      cudaFree(d_gain[size_t(c)]);
      cudaFree(d_forget[size_t(c)]);
    }
    cudaFree(d_out);
    cudaFree(d_gate);
    cudaFree(d_one);
  }
  test_compact_loop_control();
}

// linear_f32_pass (prefill passes of a router moe_route_pass takes) against ops::linear: gpt-oss-20b's router, 24
// outputs of Inkling-2's width, 48 outputs (two blocks of 32, the second part full), Inkling-2's router (128 over
// 2,304), sizes off its 8-element chunks; a row the same bits in passes of any length and start (numerics.md K: its 2-,
// 4-, 8- and 32-row blocks and either side of where one gives way to the next, for outputs in one block of 32 and in
// more), the matrix in 16 or 32 bits, accumulation.
void test_linear_f32_pass() {
  std::printf("linear_f32_pass\n");
  struct Shape {
    int N, K, R;
  };
  for (const Shape sh : {Shape{32, 2880, 5000}, Shape{24, 2304, 700}, Shape{48, 1024, 4200}, Shape{128, 2304, 600},
                         Shape{37, 101, 300}, Shape{4, 64, 40}}) {
    const int N = sh.N, K = sh.K, R = sh.R;
    seed("linear_f32_pass", N, K, R);
    const std::string at = " " + std::to_string(N) + "x" + std::to_string(K);
    const auto x = randf(size_t(R) * K, 1.0);
    const Vec x32(x.begin(), x.end());
    ExactTestMatrix w(N, K, 0.2);
    Vec want(size_t(R) * N);
    ops::linear(x32.data(), R, K, &w.view, N, want.data());
    float* dx = up_plane(x);
    float* all = dev<float>(want.size());
    float* part = dev<float>(want.size());
    linear_f32_pass(dx, K, {w.full}, N, K, all, N, R, false, 0);
    expect("linear_f32_pass" + at + " rows " + std::to_string(R), down(all, want.size()), want, 2e-5);
    linear_f32_pass(dx, K, {nullptr, w.compact}, N, K, part, N, R, false, 0);
    expect_device_bits("linear_f32_pass" + at + ", the matrix in 16 bits: the same bits", part, all, want.size());
    // either side of each cut (outputs in more than one block of 32: 96, 160; in one: 224, 512; float32 weights:
    // 4,096), from rows off a block's, the matrix in 32 and in 16 bits
    for (int from : {0, 7, 300}) {
      for (int rows : {17, 96, 97, 160, 161, 224, 225, 383, 385, 512, 513, 4096, 4097}) {
        if (from + rows > R) continue;
        for (bool b16 : {false, true}) {
          const RoundWeight rw = b16 ? RoundWeight{nullptr, w.compact} : RoundWeight{w.full};
          linear_f32_pass(dx + size_t(from) * K, K, rw, N, K, part, N, rows, false, 0);
          expect_device_bits("linear_f32_pass" + at + ": rows " + std::to_string(from) + ".." +
                                 std::to_string(from + rows) + " as a pass of their own" + (b16 ? ", 16 bits" : ""),
                             part, all + size_t(from) * N, size_t(rows) * N);
        }
      }
    }
    CK(cuda_copy(part, all, want.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    linear_f32_pass(dx, K, {w.full}, N, K, part, N, R, true, 0);  // y = y + y
    const Vec once = down(all, want.size()), twice = down(part, want.size());
    Vec want2(once.size());
    for (size_t i = 0; i < once.size(); ++i) want2[i] = double(float(once[i]) + float(once[i]));
    expect_bits("linear_f32_pass accumulate" + at, twice, want2);
    cudaFree(dx);
    cudaFree(all);
    cudaFree(part);
  }
}

// linear_f32 against ops::linear on a float32 matrix: a router's and a sink's shapes of the real model, sizes that
// fill no warp, accumulation, and a row alone against the same row among others.
void test_inkling2_linear_f32() {
  std::printf("inkling2 linear_f32\n");
  struct Shape {
    int R, N, K;
  };
  for (const Shape sh : {Shape{1, 128, 2304}, Shape{8, 128, 2304}, Shape{20, 24, 2304}, Shape{5, 37, 100},
                         Shape{33, 4, 64}}) {
    const int R = sh.R, N = sh.N, K = sh.K;
    seed("inkling2_linear_f32", R, N, K);
    const std::string at = " " + std::to_string(R) + "x" + std::to_string(N) + "x" + std::to_string(K);
    const Vec x = randv(size_t(R) * K, 1.0);
    const std::vector<float> w = randf(size_t(N) * K, 0.2);
    const flyx_tensor_view vw = view_f32(w, N, K);
    Vec x32(x.size());
    for (size_t i = 0; i < x.size(); ++i) x32[i] = double(float(x[i]));
    Vec want(size_t(R) * N, 0.0);
    ops::linear(x32.data(), R, K, &vw, N, want.data());

    float* dx = up(x);
    float* dw = up_plane(w);
    const int ldy = N + 3;  // rows apart by more than their length
    float* dy = dev<float>(size_t(R) * ldy);
    linear_f32(dx, K, {dw}, N, K, dy, ldy, R, false, 0);
    const Vec all = down(dy, size_t(R) * ldy);
    Vec got(size_t(R) * N);
    for (int r = 0; r < R; ++r) std::copy_n(all.begin() + ptrdiff_t(r) * ldy, N, got.begin() + ptrdiff_t(r) * N);
    expect("linear_f32" + at, got, want, 2e-5);

    linear_f32(dx, K, {dw}, N, K, dy, ldy, R, true, 0);  // y = y + y
    const Vec twice = down(dy, size_t(R) * ldy);
    Vec got2(size_t(R) * N), want2(size_t(R) * N);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < N; ++c) {
        got2[size_t(r) * N + c] = twice[size_t(r) * ldy + c];
        want2[size_t(r) * N + c] = double(float(got[size_t(r) * N + c]) + float(got[size_t(r) * N + c]));
      }
    expect_bits("linear_f32 accumulate" + at, got2, want2);

    const int rr = R / 2;
    float* d1 = dev<float>(size_t(N));
    linear_f32(dx + size_t(rr) * K, K, {dw}, N, K, d1, N, 1, false, 0);
    expect_bits("linear_f32 a row alone = among " + std::to_string(R) + at, down(d1, size_t(N)),
                Vec(got.begin() + ptrdiff_t(rr) * N, got.begin() + ptrdiff_t(rr + 1) * N));
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);
    cudaFree(d1);
  }
  test_compact_linear_f32();
  test_one_inexact_weight();
}

// router_f32 against linear_f32, bit for bit, and ops::linear, on more than 128 outputs (gemm_router's routers: on 128
// or fewer linear_f32 takes k_linear_f32_split, whose order of sums is not router_f32's): Qwen4Exp's router (512
// outputs of 2560) and 160 outputs of Inkling-2-Mini's 2304 inputs, more outputs than a block's, a lane's chunks past
// those it asks for at once (K = 4096), sizes that fill no warp and take the single loads; 1 to 33 rows (a block's 1,
// 2 and 4, full and not); a matrix of any float32 values and one of bf16 values in 32 and in 16 bits; an ordinary
// launch and a programmatic dependent, each into a poisoned output; a row alone against the same row among others; a
// dependent of a kernel that is still writing the rows.
void test_inkling2_router_f32() {
  std::printf("inkling2 router_f32\n");
  expect_dependents_start_early();
  struct Shape {
    int R, N, K;
  };
  for (const Shape sh : {Shape{1, 160, 2304}, Shape{2, 160, 2304}, Shape{8, 160, 2304}, Shape{16, 160, 2304},
                         Shape{4, 512, 2560}, Shape{2, 200, 4096}, Shape{3, 137, 4096}, Shape{20, 152, 2304},
                         Shape{5, 165, 100}, Shape{33, 132, 64}}) {
    const int R = sh.R, N = sh.N, K = sh.K;
    seed("inkling2_router_f32", R, N, K);
    const std::string at = " " + std::to_string(R) + "x" + std::to_string(N) + "x" + std::to_string(K);
    const std::vector<float> x = randf(size_t(R) * K, 1.0);
    const std::vector<float> w = randf(size_t(N) * K, 0.2);
    const flyx_tensor_view vw = view_f32(w, N, K);
    const Vec x64(x.begin(), x.end());
    Vec want(size_t(R) * N, 0.0);
    ops::linear(x64.data(), R, K, &vw, N, want.data());
    ExactTestMatrix exact(N, K, 0.2);

    float* dx = up_plane(x);
    float* dw = up_plane(w);
    const int ldy = N + 3;  // rows apart by more than their length: what lies between them stays as it was
    const size_t ny = size_t(R) * ldy;
    float* ref = dev<float>(ny);
    float* dy = dev<float>(ny);
    float* d1 = dev<float>(size_t(N));
    float* live = dev<float>(x.size());
    struct Matrix {
      const char* name;
      RoundWeight w, linear;  // router_f32's, and the one linear_f32 takes for the reference
    };
    const Matrix matrices[] = {{"float32 values", {dw}, {dw}},
                               {"bf16 values in 32 bits", {exact.full}, {exact.full}},
                               {"bf16 values in 16 bits", {nullptr, exact.compact}, {exact.full}}};
    for (const Matrix& m : matrices) {
      const std::string of = std::string(", ") + m.name + at;
      CK(cudaMemset(ref, 0xff, ny * sizeof(float)));
      linear_f32(dx, K, m.linear, N, K, ref, ldy, R, false, 0);
      for (bool pdl : {false, true}) {
        KernelOptions o = opts(TL);
        o.pdl = pdl;
        Launch L = TL;
        L.opt = &o;
        CK(cudaMemset(dy, 0xff, ny * sizeof(float)));
        router_f32(dx, K, m.w, N, K, dy, ldy, R, L);
        expect_device_bits(std::string("router_f32 = linear_f32") + (pdl ? ", a dependent" : "") + of, dy, ref, ny);
      }
      const int rr = R / 2;
      CK(cudaMemset(d1, 0xff, size_t(N) * sizeof(float)));
      router_f32(dx + size_t(rr) * K, K, m.w, N, K, d1, N, 1, TL);
      expect_device_bits("router_f32 a row alone = among " + std::to_string(R) + of, d1, ref + size_t(rr) * ldy,
                         size_t(N));
      // a dependent of a kernel that is still writing the rows: it waits before it reads them
      KernelOptions o = opts(TL);
      const Launch L = late_launch(&o);
      CK(cudaMemset(dy, 0xff, ny * sizeof(float)));
      const LateSpan rows{live, dx, x.size() * sizeof(float)};
      write_late(&rows, 1, late_stream());
      router_f32(live, K, m.w, N, K, dy, ldy, R, L);
      expect_device_bits("router_f32 = linear_f32, a dependent of a kernel writing the rows" + of, dy, ref, ny);
    }
    CK(cudaMemset(dy, 0, ny * sizeof(float)));
    router_f32(dx, K, {dw}, N, K, dy, ldy, R, TL);
    const Vec all = down(dy, ny);
    Vec got(size_t(R) * N);
    for (int r = 0; r < R; ++r) std::copy_n(all.begin() + ptrdiff_t(r) * ldy, N, got.begin() + ptrdiff_t(r) * N);
    expect("router_f32" + at, got, want, 2e-5);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(ref);
    cudaFree(dy);
    cudaFree(d1);
    cudaFree(live);
  }
}

void test_inkling2_shortconv() {
  std::printf("inkling2 shortconv_pass + fold\n");
  for (int with_dyn : {0, 1}) {
    const int conv = 4, hist = conv - 1, nh = with_dyn ? 4 : 0;
    const int C = 128, ch_off = 64, ch_total = 256, R = 37;
    seed("inkling2_shortconv", with_dyn, C, R);
    Vec x = randv(size_t(R) * C, 1.0);
    Vec w = randv(size_t(C) * conv, 0.3);
    Vec dyn = with_dyn ? randv(size_t(R) * nh * conv, 0.2) : Vec{};
    Vec st0 = randv(size_t(hist) * ch_total, 0.5);
    Vec base_out = randv(size_t(R) * C, 0.7);

    // Reference on slice [ch_off, ch_off + C).
    Vec sub_st(size_t(hist) * C);
    for (int k = 0; k < hist; ++k)
      std::copy_n(st0.data() + size_t(k) * ch_total + ch_off, C, sub_st.data() + size_t(k) * C);
    Vec want_out(size_t(R) * C, 0.0);
    Vec sub_st_ref = sub_st;
    ops::shortconv(x.data(), w.data(), with_dyn ? dyn.data() : nullptr, sub_st_ref.data(), R, C, conv, nh,
                   want_out.data());

    // Prefill in-place update (multi-tile R = 37, in_sel == next_sel == kSlotCur).
    DevParams* P = params(0, 0);
    const size_t w_stride = size_t(hist) * ch_total;
    float* d_win = dev<float>(FLYX_ROUND_SLOTS * w_stride);
    std::vector<float> h_st0(st0.begin(), st0.end());
    CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    float* d_x = up(x);
    float* d_w = up(w);
    float* d_dyn = with_dyn ? up(dyn) : nullptr;
    float* d_out = up(base_out);

    shortconv_pass(d_x, C, d_w, d_dyn, d_win, w_stride, kSlotCur, kSlotCur, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, C, conv, nh, P, R, d_out, C, 0, false);
    Vec got_out = down(d_out, size_t(R) * C);
    expect(std::string("shortconv_pass dyn=") + std::to_string(with_dyn), got_out, want_out, 1e-5);

    // Verify updated window slice matches ref state.
    Vec got_win = down(d_win, w_stride);
    Vec got_sub(size_t(hist) * C);
    for (int k = 0; k < hist; ++k)
      std::copy_n(got_win.data() + size_t(k) * ch_total + ch_off, C, got_sub.data() + size_t(k) * C);
    expect(std::string("shortconv_pass state dyn=") + std::to_string(with_dyn), got_sub, sub_st_ref, 1e-6);

    // Verify accumulate=true fuses residual add cleanly.
    CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    float* d_acc = up(base_out);
    shortconv_pass(d_x, C, d_w, d_dyn, d_win, w_stride, kSlotCur, kSlotCur, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, C, conv, nh, P, R, d_acc, C, 0, true);
    Vec got_acc = down(d_acc, size_t(R) * C);
    Vec want_acc(size_t(R) * C);
    for (size_t i = 0; i < want_acc.size(); ++i) want_acc[i] = base_out[i] + want_out[i];
    expect(std::string("shortconv_pass accumulate dyn=") + std::to_string(with_dyn), got_acc, want_acc, 1e-5);

    // Option prefill_proj_fuse: the float4 kernel (conv 4, more than 16 rows; two tiles of 32 here, the second's
    // history from x) assigning, accumulating onto out and adding res_src: the generic kernel's outputs and window.
    {
      const Vec res = randv(size_t(R) * C, 0.6);
      float* d_res = up(res);
      for (int mode : {0, 1, 2}) {
        Vec outs[2], wins[2];
        for (int fast : {0, 1}) {
          CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
          float* o = up(base_out);
          shortconv_pass(d_x, C, d_w, d_dyn, d_win, w_stride, kSlotCur, kSlotCur, kSkipNever, nullptr, 0, kSlotCur,
                         ch_off, ch_total, C, conv, nh, P, R, o, C, 0, mode != 0, mode == 2 ? d_res : nullptr,
                         fast != 0);
          outs[fast] = down(o, size_t(R) * C);
          wins[fast] = down(d_win, w_stride);
          CK(cudaFree(o));
        }
        const std::string tag = std::string(mode == 0 ? "assign" : mode == 1 ? "accumulate" : "res_src") +
                                " dyn=" + std::to_string(with_dyn);
        expect_bits("shortconv_pass float4 == generic, " + tag, outs[1], outs[0]);
        expect_bits("shortconv_pass float4 == generic, window, " + tag, wins[1], wins[0]);
      }
      CK(cudaFree(d_res));
    }

    // Verify round replay + shortconv_fold matches direct prefill on accepted prefix (bit-identical, class P).
    const int R_round = 8, accepted = 5;
    const size_t r_stride = size_t(R_round) * ch_total;
    float* d_rep = dev<float>(kGdnReplaySlots * r_stride);
    CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    shortconv_pass(d_x, C, d_w, d_dyn, d_win, w_stride, kSlotCur, -1, kSkipNever, d_rep, r_stride, kSlotCur, ch_off,
                   ch_total, C, conv, nh, P, R_round, d_out, C, 0, false);
    ShortConvLayer layer_h{d_win, d_rep};
    ShortConvLayer* d_layer = dev<ShortConvLayer>(1);
    CK(cuda_copy(d_layer, &layer_h, sizeof(layer_h), cudaMemcpyHostToDevice));
    shortconv_fold(d_layer, 1, w_stride, r_stride, kSlotExplicit + 0, kSlotExplicit + 1, kSlotExplicit + 0, ch_total,
                   conv, P, accepted, nullptr, false, 0);
    Vec folded_win = down(d_win + w_stride, w_stride);
    Vec folded_sub(size_t(hist) * C);
    for (int k = 0; k < hist; ++k)
      std::copy_n(folded_win.data() + size_t(k) * ch_total + ch_off, C, folded_sub.data() + size_t(k) * C);

    // Direct run of `accepted` rows.
    CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    shortconv_pass(d_x, C, d_w, d_dyn, d_win, w_stride, kSlotCur, kSlotCur, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, C, conv, nh, P, accepted, d_out, C, 0, false);
    Vec direct_win = down(d_win, w_stride);
    Vec direct_sub(size_t(hist) * C);
    for (int k = 0; k < hist; ++k)
      std::copy_n(direct_win.data() + size_t(k) * ch_total + ch_off, C, direct_sub.data() + size_t(k) * C);
    expect_bits(std::string("shortconv_fold vs direct dyn=") + std::to_string(with_dyn), folded_sub, direct_sub);

    cudaFree(P);
    cudaFree(d_win);
    cudaFree(d_x);
    cudaFree(d_w);
    if (d_dyn) cudaFree(d_dyn);
    cudaFree(d_out);
    cudaFree(d_acc);
    cudaFree(d_rep);
    cudaFree(d_layer);
  }
}

// shortconv_pass_seqs: a round's rows of several sequences in one launch against shortconv_pass a sequence, byte for
// byte: the output rows (assigned, accumulated onto out, added to res_src), each sequence's replay rows and every
// window slot.  Sequences of 1 to 16 rows at different rounds (window slots) with and without dynamic taps: plain
// rounds (the next window written in the pass, one of them stopped: nothing written), rounds with drafts (the replay
// alone), and rows of no sequence left as they were.  And against the float64 convolution of each sequence's rows
// from its round's window (ops::shortconv): the output rows, the next window a plain round writes (the
// reference's state) and the replay rows (the rows' inputs).
void test_inkling2_shortconv_seqs() {
  std::printf("inkling2 shortconv_pass_seqs\n");
  struct Spec {
    int rows, round;
    bool plain, stopped;
  };
  const std::vector<std::pair<const char*, std::vector<Spec>>> sets = {
      {"one row", {{1, 0, true, false}}},
      {"3 + 8 + 1 + 4 rows", {{3, 1, false, false}, {8, 2, false, false}, {1, 4, true, false}, {4, 0, false, false}}},
      {"16 sequences of a row", {}},
      {"16 rows of one sequence", {{16, 5, false, false}}},
      {"2 + 5 + 1 rows and 3 of none", {{2, 3, false, false}, {5, 7, false, false}, {1, 2, true, false}}},
  };
  for (int with_dyn : {0, 1})
    for (const auto& set : sets) {
      std::vector<Spec> specs = set.second;
      if (specs.empty())
        for (int i = 0; i < 16; ++i) specs.push_back({1, i, true, i % 5 == 4});
      const int conv = 4, hist = conv - 1, nh = with_dyn ? 4 : 0;
      const int C = 320, ch_off = 64, ch_total = 448, kReplayRows = 16;
      int used = 0;
      for (const Spec& q : specs) used += q.rows;
      const int R = std::string(set.first).find("of none") != std::string::npos ? used + 3 : used;
      seed("inkling2_shortconv_seqs", with_dyn, R, int(specs.size()));
      const size_t w_stride = size_t(hist) * ch_total, r_stride = size_t(kReplayRows) * ch_total;
      const Vec x = randv(size_t(R) * C, 1.0), w = randv(size_t(C) * conv, 0.3);
      const Vec dyn = with_dyn ? randv(size_t(R) * nh * conv, 0.2) : Vec{};
      const Vec base = randv(size_t(R) * C, 0.7), res = randv(size_t(R) * C, 0.6);
      auto f32 = [](Vec v) {  // the values float32 holds: what the kernels read
        for (double& e : v) e = double(float(e));
        return v;
      };
      const Vec x32 = f32(x), w32 = f32(w), dyn32 = f32(dyn), base32 = f32(base), res32 = f32(res);
      float* d_x = up(x);
      float* d_w = up(w);
      float* d_dyn = with_dyn ? up(dyn) : nullptr;
      float* d_res = up(res);
      const size_t n = specs.size();
      std::vector<Vec> win0(n), rep0(n);
      std::vector<DevParams*> P(n);
      std::vector<float*> d_win(n), d_rep(n);
      for (size_t i = 0; i < n; ++i) {
        win0[i] = randv(FLYX_ROUND_SLOTS * w_stride, 0.5);
        rep0[i] = randv(kGdnReplaySlots * r_stride, 0.4);
        P[i] = params(40 + 9 * int(i), specs[i].round);
        if (specs[i].stopped) {
          DevParams h{};
          CK(cuda_copy(&h, P[i], sizeof h, cudaMemcpyDeviceToHost));
          h.stopped = 1;
          CK(cuda_copy(P[i], &h, sizeof h, cudaMemcpyHostToDevice));
        }
        d_win[i] = dev<float>(win0[i].size());
        d_rep[i] = dev<float>(rep0[i].size());
      }
      auto reset = [&] {
        for (size_t i = 0; i < n; ++i) {
          const std::vector<float> hw(win0[i].begin(), win0[i].end()), hr(rep0[i].begin(), rep0[i].end());
          CK(cuda_copy(d_win[i], hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
          CK(cuda_copy(d_rep[i], hr.data(), hr.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
      };
      std::vector<RelSeq> table(static_cast<size_t>(R), RelSeq{});
      for (size_t i = 0, at = 0; i < n; at += size_t(specs[i].rows), ++i) {
        RelSeq e;
        e.P = P[i];
        e.win = d_win[i];
        e.replay = d_rep[i];
        e.first = int(at);
        e.rows = specs[i].rows;
        e.next_sel = specs[i].plain ? kSlotNext : -1;
        e.skip = specs[i].plain ? kSkipIfStopped : kSkipNever;
        for (int r = 0; r < specs[i].rows; ++r) table[at + size_t(r)] = e;
      }
      RelSeq* d_table = dev<RelSeq>(size_t(R));
      CK(cuda_copy(d_table, table.data(), table.size() * sizeof(RelSeq), cudaMemcpyHostToDevice));
      for (int mode : {0, 1, 2}) {  // assign, accumulate onto out, add to res_src
        Vec outs[2], wins[2], reps[2];
        for (int together : {0, 1}) {
          reset();
          float* o = up(base);
          if (together) {
            shortconv_pass_seqs(table.data(), d_table, R, d_x, C, d_w, d_dyn, w_stride, kSlotCur, r_stride, kSlotCur,
                                ch_off, ch_total, C, conv, nh, o, C, 0, mode != 0, mode == 2 ? d_res : nullptr);
          } else {
            for (size_t i = 0, at = 0; i < n; at += size_t(specs[i].rows), ++i) {
              const RelSeq& q = table[at];  // the sequence's entry, at its first row
              const size_t f = size_t(q.first);
              shortconv_pass(d_x + f * C, C, d_w, d_dyn ? d_dyn + f * nh * conv : nullptr, q.win, w_stride, kSlotCur,
                             q.next_sel, q.skip, q.replay, r_stride, kSlotCur, ch_off, ch_total, C, conv, nh, q.P,
                             q.rows, o + f * C, C, 0, mode != 0, mode == 2 ? d_res + f * C : nullptr);
            }
          }
          outs[together] = down(o, size_t(R) * C);
          for (size_t i = 0; i < n; ++i) {  // every sequence's window slots and replay rows, one after the other
            const Vec win = down(d_win[i], win0[i].size()), rep = down(d_rep[i], rep0[i].size());
            wins[together].insert(wins[together].end(), win.begin(), win.end());
            reps[together].insert(reps[together].end(), rep.begin(), rep.end());
          }
          CK(cudaFree(o));
        }
        const std::string tag = std::string(set.first) + (mode == 0 ? ", assign" : mode == 1 ? ", accumulate" : ", res_src") +
                                " dyn=" + std::to_string(with_dyn);
        expect_bits("shortconv_pass_seqs == a launch a sequence, " + tag, outs[1], outs[0]);
        expect_bits("shortconv_pass_seqs: every sequence's window slots, " + tag, wins[1], wins[0]);
        expect_bits("shortconv_pass_seqs: every sequence's replay rows, " + tag, reps[1], reps[0]);
        if (R > used) {  // the rows of no sequence keep what they held
          const Vec tail(outs[1].begin() + size_t(used) * C, outs[1].end());
          expect_bits("shortconv_pass_seqs: rows of no sequence untouched, " + tag, tail,
                      Vec(base.begin() + size_t(used) * C, base.end()));
        }
        // The float64 convolution of each sequence's rows from the window of its round: the outputs within the
        // accumulation's tolerance; the next window of a plain round the reference's state and the replay rows the
        // rows' inputs, both copies (a stopped plain round writes neither).
        Vec want_out = outs[1];  // (the rows of no sequence: checked above)
        bool windows = true, replays = true;
        const size_t win_size = FLYX_ROUND_SLOTS * w_stride, rep_size = kGdnReplaySlots * r_stride;
        for (size_t i = 0, at = 0; i < n; at += size_t(specs[i].rows), ++i) {
          const Spec& q = specs[i];
          const size_t count = size_t(q.rows) * C;
          const bool skipped = q.plain && q.stopped;
          const size_t in = size_t(flyx_round_slot(q.round)) * w_stride;
          Vec st(size_t(hist) * C), y(count);
          for (int k = 0; k < hist; ++k)
            for (int c = 0; c < C; ++c)
              st[size_t(k) * C + c] = double(float(win0[i][in + size_t(k) * ch_total + ch_off + c]));
          ops::shortconv(x32.data() + at * C, w32.data(), with_dyn ? dyn32.data() + at * nh * conv : nullptr,
                         st.data(), q.rows, C, conv, nh, y.data());
          for (size_t e = 0; e < count; ++e)
            want_out[at * C + e] = mode == 0 ? y[e] : (mode == 1 ? base32 : res32)[at * C + e] + y[e];
          const double* win = wins[1].data() + i * win_size;
          const double* rep = reps[1].data() + i * rep_size;
          if (q.plain) {
            const size_t next = size_t(flyx_round_slot(q.round + 1)) * w_stride;
            for (int k = 0; k < hist; ++k)
              for (int c = 0; c < C; ++c) {
                const size_t e = next + size_t(k) * ch_total + ch_off + c;
                windows = windows && win[e] == (skipped ? double(float(win0[i][e])) : st[size_t(k) * C + c]);
              }
          }
          const size_t slot = size_t(q.round % kGdnReplaySlots) * r_stride;
          for (int r = 0; r < q.rows; ++r)
            for (int c = 0; c < C; ++c) {
              const size_t e = slot + size_t(r) * ch_total + ch_off + c;
              replays = replays && rep[e] == (skipped ? double(float(rep0[i][e])) : x32[(at + size_t(r)) * C + c]);
            }
        }
        expect("shortconv_pass_seqs vs float64, " + tag, outs[1], want_out, 1e-5);
        std::printf("  %-4s shortconv_pass_seqs vs float64, %s: the plain rounds' next windows, the replay rows\n",
                    windows && replays ? "ok" : "FAIL", tag.c_str());
        if (!(windows && replays)) ++g_fail;
      }
      for (size_t i = 0; i < n; ++i) {
        cudaFree(P[i]);
        cudaFree(d_win[i]);
        cudaFree(d_rep[i]);
      }
      cudaFree(d_table);
      cudaFree(d_x);
      cudaFree(d_w);
      if (d_dyn) cudaFree(d_dyn);
      cudaFree(d_res);
    }
}

namespace {
// The spacing of binary16 values at x (2^-24 below 2^-14, its subnormals').
double f16_spacing(double x) {
  int e = 0;
  std::frexp(x, &e);  // |x| in [2^(e-1), 2^e)
  return x == 0 ? 0x1p-24 : std::ldexp(1.0, std::max(e - 1, -14) - 10);
}

// A single visible key with zero logits and gate gives V/4 exactly. Binary16 cache values can therefore
// exercise Q8 rounding ties without moving across a tie because the float64 attention accumulated differently.
void test_inkling2_rel_q8() {
  constexpr int rows = 5, nh = 9, nkv = 3, hd = 128, K = nh * hd, splits = 16;
  seed("inkling2_rel_q8");
  Vec v = randv(size_t(rows) * nkv * hd, 10.0), zero(size_t(rows) * K);
  for (size_t i = 0; i < v.size(); i += 32) {
    if ((i / 32) % 4 == 0) {
      std::fill_n(v.data() + i, 32, 0.0);
    } else {
      v[i] = 127.0;
      v[i + 1] = 62.5;
      v[i + 2] = -63.5;
    }
  }
  round_f16(v);
  Vec want(size_t(rows) * K);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < nh; ++h) {
      double* head = want.data() + size_t(r) * K + h * hd;
      ops::attend_rel(zero.data(), zero.data(), zero.data(), v.data(), zero.data(), 0.0, r, 1, nkv, hd, 1, 1,
                      h / (nh / nkv), 1.0 / std::sqrt(double(hd)), head);
      for (int i = 0; i < hd; ++i) head[i] *= ops::sigmoid(0.0);
    }
  }
  const Q8Rows ref = reference_round_q8(want, K);  // 36 groups in each row, including a short final span
  KvRef kv{dev<kv16>(v.size()), up_f16(v)};
  float* d_zero = dev<float>(zero.size());
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  DevParams* P = params(0);
  CK(cudaMemset(TL.scratch->q8, 0x80, ref.q.size()));
  CK(cudaMemset(TL.scratch->q8_scale, 0xff, ref.d.size() * sizeof(float)));
  CK(cudaMemset(TL.scratch->q8_sums, 0xff, ref.sums.size() * sizeof(float)));
  rel_attention(d_zero, d_zero, kv, d_zero, d_zero, nh, d_zero, K, nh, nkv, hd, 1, 1, 1, rows, P, nullptr, K,
                part, splits, TL, 0, {}, true);
  const bool same = q8_rows(rows, K) == ref;
  std::printf("  %-4s rel_attention Q8 codes, scales and sums vs float64\n", same ? "ok" : "FAIL");
  g_fail += !same;
  cudaFree(kv.k);
  cudaFree(kv.v);
  cudaFree(d_zero);
  cudaFree(part);
  cudaFree(P);
}
}  // namespace

void test_inkling2_rel_attn() {
  std::printf("inkling2 rel_attn_prep + rel_attention\n");
  test_inkling2_rel_q8();
  struct Case {
    const char* name;
    int nh, nkv, hd, d_rel, rel_extent, window, ring, ctx, rows;
    bool fp8;
  };
  std::vector<Case> cases = {
      {"swa ring f16 hd128 R=9", 8, 2, 128, 16, 16, 16, 64, 90, 9, false},
      {"global fp8 hd128 R=1", 24, 8, 128, 16, 64, 0, 0, 129, 1, true},
      {"swa ring f16 hd128 R=37", 12, 4, 128, 16, 32, 32, 96, 110, 37, false},
      {"swa ring fp8 hd64 R=101", 4, 2, 64, 8, 48, 48, 160, 176, 101, true},
      {"global f16 hd128 R=37", 8, 2, 128, 16, 128, 0, 0, 50, 37, false},
      {"global fp8 hd128 R=37", 12, 4, 128, 16, 128, 0, 0, 50, 37, true},
      {"global f16 hd128 G3 R=70 skip-rel", 6, 2, 128, 16, 32, 0, 0, 256, 70, false},
      {"global fp8 hd128 G3 R=70 skip-rel", 6, 2, 128, 16, 32, 0, 0, 256, 70, true},
      {"swa fp8 hd64 R=5", 8, 4, 64, 8, 16, 16, 64, 70, 5, true},
      {"global f16 hd32 R=8", 4, 2, 32, 8, 16, 0, 0, 40, 8, false},
      {"global fp8 hd32 R=1", 4, 2, 32, 8, 32, 0, 0, 40, 1, true},
      // Three blocks of 64 rows of a query group of three (the prompt-pass options' block shapes), a bias extent
      // shorter than the span, a window that starts inside the tiles
      {"global fp8 G3 hd128 R=150", 6, 2, 128, 16, 64, 0, 0, 200, 150, true},
      {"swa ring fp8 G3 hd128 R=150", 6, 2, 128, 16, 96, 96, 256, 230, 150, true},
      // The head shape the tuning tables name ([[rel_flash_block]]: 24 query heads over 8 KV heads), both cache types
      {"swa ring f16 hd128 24/8 R=40", 24, 8, 128, 16, 32, 32, 96, 110, 40, false},
      {"swa ring fp8 hd128 24/8 R=40", 24, 8, 128, 16, 32, 32, 96, 110, 40, true},
      // Global passes with key tiles beyond the bias extent (option attn_far_tiles): that shape; a pass that starts
      // before the extent, so that its first groups of 16 rows have no far tile and a block's groups differ in
      // theirs; and one with 33 far tiles, a last block of 6 rows
      {"global f16 hd128 24/8 R=40 far", 24, 8, 128, 16, 32, 0, 0, 200, 40, false},
      {"global fp8 hd128 24/8 R=40 far", 24, 8, 128, 16, 32, 0, 0, 200, 40, true},
      {"global f16 G3 hd128 R=150 from 40", 6, 2, 128, 16, 64, 0, 0, 40, 150, false},
      {"global fp8 G3 hd128 R=150 from 40", 6, 2, 128, 16, 64, 0, 0, 40, 150, true},
      {"global f16 G3 hd128 R=70 far 1100", 6, 2, 128, 16, 32, 0, 0, 1100, 70, false},
      {"global fp8 G3 hd128 R=70 far 1100", 6, 2, 128, 16, 32, 0, 0, 1100, 70, true},
  };
  // Two KV heads exercise the cache/scales' head stride while keeping the long float64 checks inexpensive.
  for (bool fp8 : {false, true}) {
    const char* global = fp8 ? "global fp8 G3 R=16" : "global f16 G3 R=16";
    const char* ring = fp8 ? "ring fp8 G3 R=16" : "ring f16 G3 R=16";
    cases.push_back({global, 6, 2, 128, 16, 1024, 0, 0, 4088, 16, fp8});
    // The window first fills, then its newest and oldest keys cross the physical seam inside a 16-key tile.
    for (int ctx : {1016, 1033, 2057})
      cases.push_back({ring, 6, 2, 128, 16, 1024, 1024, 1041, ctx, 16, fp8});
  }
  for (const Case& c : cases) {
    if (!kernels_fit(rel_attention_fits(c.nh, c.nkv, c.hd, c.d_rel), c.name)) continue;
    seed("inkling2_rel_attn", c.hd, c.window, c.rows, int(c.fp8));
    const int total = c.ctx + c.rows;
    const int q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
    const float qk_clip = 6.f, rel_clip = 4.f, v_eps = 1e-6f;
    const int log_floor = 32;
    const float log_alpha = 0.25f;
    const bool is_swa = c.window > 0;

    Vec K_all = randv(size_t(total) * kv_dim, 0.5);
    Vec V_all = randv(size_t(total) * kv_dim, 0.5);
    Vec q_in = randv(size_t(c.rows) * q_dim, 1.0);
    Vec r_in = randv(size_t(c.rows) * c.nh * c.d_rel, 1.0);
    Vec gate = randv(size_t(c.rows) * q_dim, 1.0);
    Vec sink = randv(size_t(c.rows) * c.nh, 0.5);
    Vec q_cw = randv(size_t(q_dim), 0.5);
    Vec r_cw = randv(size_t(c.nh) * c.d_rel, 0.5);
    Vec rel_bias = randv(size_t(c.rel_extent) * c.d_rel, 0.3);

    // Prepare history K/V in reference (rounded to f16 or fp8 as stored) and upload to device KV (with ring!).
    const int kv_slots = c.ring > 0 ? c.ring : total;
    void *d_k = nullptr, *d_v = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr;
    if (c.fp8) {
      std::vector<uint8_t> hk(size_t(kv_slots) * kv_dim, 0), hv(size_t(kv_slots) * kv_dim, 0);
      std::vector<float> hks(size_t(kv_slots) * c.nkv, 0.f), hvs(size_t(kv_slots) * c.nkv, 0.f);
      for (int p = 0; p < c.ctx; ++p) {
        const int slot = c.ring > 0 ? (p % c.ring) : p;
        for (int kh = 0; kh < c.nkv; ++kh) {
          Vec kvec(c.hd), vvec(c.hd);
          for (int d = 0; d < c.hd; ++d) {
            kvec[d] = K_all[(size_t(p) * c.nkv + kh) * c.hd + d];
            vvec[d] = V_all[(size_t(p) * c.nkv + kh) * c.hd + d];
          }
          const float ksc = float(round_fp8_e4m3_vec(kvec));
          const float vsc = float(round_fp8_e4m3_vec(vvec));
          hks[size_t(slot) * c.nkv + kh] = ksc;
          hvs[size_t(slot) * c.nkv + kh] = vsc;
          for (int d = 0; d < c.hd; ++d) {
            K_all[(size_t(p) * c.nkv + kh) * c.hd + d] = kvec[d];
            V_all[(size_t(p) * c.nkv + kh) * c.hd + d] = vvec[d];
            hk[(size_t(slot) * c.nkv + kh) * c.hd + d] =
                ksc > 0.f ? __nv_cvt_float_to_fp8(float(kvec[d]) / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
            hv[(size_t(slot) * c.nkv + kh) * c.hd + d] =
                vsc > 0.f ? __nv_cvt_float_to_fp8(float(vvec[d]) / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
          }
        }
      }
      d_k = dev<uint8_t>(hk.size());
      d_v = dev<uint8_t>(hv.size());
      d_ks = dev<float>(hks.size());
      d_vs = dev<float>(hvs.size());
      CK(cuda_copy(d_k, hk.data(), hk.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_v, hv.data(), hv.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_ks, hks.data(), hks.size() * 4, cudaMemcpyHostToDevice));
      CK(cuda_copy(d_vs, hvs.data(), hvs.size() * 4, cudaMemcpyHostToDevice));
    } else {
      std::vector<uint16_t> hk(size_t(kv_slots) * kv_dim, 0), hv(size_t(kv_slots) * kv_dim, 0);
      for (int p = 0; p < c.ctx; ++p) {
        const int slot = c.ring > 0 ? (p % c.ring) : p;
        for (int i = 0; i < kv_dim; ++i) {
          const uint16_t ku = to_f16(K_all[size_t(p) * kv_dim + i]);
          const uint16_t vu = to_f16(V_all[size_t(p) * kv_dim + i]);
          K_all[size_t(p) * kv_dim + i] = from_f16(ku);
          V_all[size_t(p) * kv_dim + i] = from_f16(vu);
          hk[size_t(slot) * kv_dim + i] = ku;
          hv[size_t(slot) * kv_dim + i] = vu;
        }
      }
      d_k = dev<kv16>(hk.size());
      d_v = dev<kv16>(hv.size());
      CK(cuda_copy(d_k, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
      CK(cuda_copy(d_v, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    }
    KvRef kv{d_k, d_v, d_ks, d_vs};
    kv.ring = c.ring;

    // Extract raw K/V for the new rows [ctx, ctx + rows).
    Vec k_new(K_all.begin() + ptrdiff_t(c.ctx) * kv_dim, K_all.end());
    Vec v_new(V_all.begin() + ptrdiff_t(c.ctx) * kv_dim, V_all.end());

    // Reference prep (the new rows' K/V also before the cache's rounding: k_exact, v_exact).
    Vec q_ref(size_t(c.rows) * q_dim), r_ref(size_t(c.rows) * c.nh * c.d_rel);
    Vec k_exact(size_t(c.rows) * kv_dim), v_exact(size_t(c.rows) * kv_dim);
    for (int r = 0; r < c.rows; ++r) {
      const int pos = c.ctx + r;
      const double tau = is_swa ? 1.0 : ops::log_pos_scale(pos, log_floor, log_alpha);
      for (int hh = 0; hh < c.nh; ++hh) {
        ops::l2_clip(&q_in[(size_t(r) * c.nh + hh) * c.hd], &q_cw[size_t(hh) * c.hd], c.hd, qk_clip,
                     &q_ref[(size_t(r) * c.nh + hh) * c.hd]);
        for (int d = 0; d < c.hd; ++d) q_ref[(size_t(r) * c.nh + hh) * c.hd + d] *= tau;
        ops::l2_clip(&r_in[(size_t(r) * c.nh + hh) * c.d_rel], &r_cw[size_t(hh) * c.d_rel], c.d_rel, rel_clip,
                     &r_ref[(size_t(r) * c.nh + hh) * c.d_rel]);
        for (int d = 0; d < c.d_rel; ++d) r_ref[(size_t(r) * c.nh + hh) * c.d_rel + d] *= tau;
      }
      for (int kh = 0; kh < c.nkv; ++kh) {
        Vec ko(c.hd), vo(c.hd);
        ops::l2_clip(&k_new[(size_t(r) * c.nkv + kh) * c.hd], nullptr, c.hd, qk_clip, ko.data());
        ops::rmsnorm(&v_new[(size_t(r) * c.nkv + kh) * c.hd], nullptr, c.hd, v_eps, 0.0, vo.data());
        std::copy(ko.begin(), ko.end(), &k_exact[(size_t(r) * c.nkv + kh) * c.hd]);
        std::copy(vo.begin(), vo.end(), &v_exact[(size_t(r) * c.nkv + kh) * c.hd]);
        if (c.fp8) {
          round_fp8_e4m3_vec(ko);
          round_fp8_e4m3_vec(vo);
        } else {
          round_f16(ko);
          round_f16(vo);
        }
        std::copy(ko.begin(), ko.end(), &K_all[(size_t(pos) * c.nkv + kh) * c.hd]);
        std::copy(vo.begin(), vo.end(), &V_all[(size_t(pos) * c.nkv + kh) * c.hd]);
      }
    }
    // CUDA prep + attention.
    DevParams* P = params(c.ctx, 0);
    float* d_qin = up(q_in);
    float* d_kin = up(k_new);
    float* d_vin = up(v_new);
    float* d_rin = up(r_in);
    float* d_qcw = up(q_cw);
    float* d_rcw = up(r_cw);
    float* d_qout = dev<float>(size_t(c.rows) * q_dim);
    float* d_rout = dev<float>(size_t(c.rows) * c.nh * c.d_rel);
    float* d_rb = up(rel_bias);
    float* d_sink = up(sink);
    float* d_gate = up(gate);
    float* d_out = dev<float>(size_t(c.rows) * q_dim);
    const int splits = c.rows == 16 ? 64 : 16;
    float* d_part = dev<float>(attention_partial_floats(c.rows, c.nh, c.hd, splits));

    rel_attn_prep(d_qin, q_dim, d_kin, kv_dim, d_vin, kv_dim, d_rin, c.nh * c.d_rel, d_qcw, d_rcw, qk_clip, rel_clip,
                  v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd, c.d_rel, c.rows, P, kPosPosition, is_swa, d_qout,
                  d_rout, kv, 0);
    {  // option attn_prep_warp (head dim 128: rel_attn_prep gives every other head dim the block prep, which here
       // runs once more): q, r, every cache byte and scale the bits of the block prep's, with the new rows' cells
       // poisoned first so that a value it failed to write shows
      const bool warp = c.hd == 128;
      const size_t elem = c.fp8 ? 1 : 2, kv_bytes = size_t(kv_slots) * kv_dim * elem, cells = size_t(kv_slots) * c.nkv;
      std::vector<uint8_t> k0(kv_bytes), v0(kv_bytes);
      std::vector<float> ks0(c.fp8 ? cells : 0), vs0(ks0.size());
      CK(cuda_copy(k0.data(), d_k, kv_bytes, cudaMemcpyDeviceToHost));
      CK(cuda_copy(v0.data(), d_v, kv_bytes, cudaMemcpyDeviceToHost));
      if (c.fp8) {
        CK(cuda_copy(ks0.data(), d_ks, cells * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(vs0.data(), d_vs, cells * 4, cudaMemcpyDeviceToHost));
      }
      const Vec q0 = down(d_qout, size_t(c.rows) * q_dim), r0 = down(d_rout, size_t(c.rows) * c.nh * c.d_rel);
      std::vector<uint8_t> kp = k0, vp = v0;
      std::vector<float> ksp = ks0, vsp = vs0;
      for (int r = 0; r < c.rows; ++r) {
        const size_t pos = size_t(c.ctx + r), slot = c.ring > 0 ? pos % size_t(c.ring) : pos;
        std::fill_n(kp.begin() + slot * kv_dim * elem, kv_dim * elem, uint8_t(0x7B));
        std::fill_n(vp.begin() + slot * kv_dim * elem, kv_dim * elem, uint8_t(0x7B));
        if (c.fp8) {
          std::fill_n(ksp.begin() + slot * c.nkv, c.nkv, -1.f);
          std::fill_n(vsp.begin() + slot * c.nkv, c.nkv, -1.f);
        }
      }
      CK(cuda_copy(d_k, kp.data(), kv_bytes, cudaMemcpyHostToDevice));
      CK(cuda_copy(d_v, vp.data(), kv_bytes, cudaMemcpyHostToDevice));
      if (c.fp8) {
        CK(cuda_copy(d_ks, ksp.data(), cells * 4, cudaMemcpyHostToDevice));
        CK(cuda_copy(d_vs, vsp.data(), cells * 4, cudaMemcpyHostToDevice));
      }
      CK(cudaMemset(d_qout, 0xFF, size_t(c.rows) * q_dim * 4));
      CK(cudaMemset(d_rout, 0xFF, size_t(c.rows) * c.nh * c.d_rel * 4));
      rel_attn_prep(d_qin, q_dim, d_kin, kv_dim, d_vin, kv_dim, d_rin, c.nh * c.d_rel, d_qcw, d_rcw, qk_clip,
                    rel_clip, v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd, c.d_rel, c.rows, P, kPosPosition, is_swa,
                    d_qout, d_rout, kv, 0, 0, 0, nullptr, true);
      CK(cudaGetLastError());
      std::vector<uint8_t> k1(kv_bytes), v1(kv_bytes);
      std::vector<float> ks1(ks0.size()), vs1(vs0.size());
      CK(cuda_copy(k1.data(), d_k, kv_bytes, cudaMemcpyDeviceToHost));
      CK(cuda_copy(v1.data(), d_v, kv_bytes, cudaMemcpyDeviceToHost));
      if (c.fp8) {
        CK(cuda_copy(ks1.data(), d_ks, cells * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(vs1.data(), d_vs, cells * 4, cudaMemcpyDeviceToHost));
      }
      const bool same = k1 == k0 && v1 == v0 && ks1 == ks0 && vs1 == vs0 &&
                        down(d_qout, size_t(c.rows) * q_dim) == q0 &&
                        down(d_rout, size_t(c.rows) * c.nh * c.d_rel) == r0;
      std::printf("  %-4s rel_attn_prep %s (%s): q, r, K/V cache%s\n", same ? "ok" : "FAIL",
                  warp ? "attn_prep_warp == block prep" : "block prep over poisoned cells == its first run", c.name,
                  c.fp8 ? " and scales" : "");
      g_fail += !same;
      // Host-tiered KV cache (kv.host_writes = true): verify the prep writes and fences to host-pinned memory.
      void *hk_p = nullptr, *hv_p = nullptr;
      float *hks_p = nullptr, *hvs_p = nullptr;
      CK(cudaHostAlloc(&hk_p, kv_bytes, cudaHostAllocMapped));
      CK(cudaHostAlloc(&hv_p, kv_bytes, cudaHostAllocMapped));
      std::memcpy(hk_p, kp.data(), kv_bytes);
      std::memcpy(hv_p, vp.data(), kv_bytes);
      if (c.fp8) {
        CK(cudaHostAlloc(&hks_p, cells * sizeof(float), cudaHostAllocMapped));
        CK(cudaHostAlloc(&hvs_p, cells * sizeof(float), cudaHostAllocMapped));
        std::memcpy(hks_p, ksp.data(), cells * sizeof(float));
        std::memcpy(hvs_p, vsp.data(), cells * sizeof(float));
      }
      KvRef kv_host{hk_p, hv_p, hks_p, hvs_p};
      kv_host.ring = c.ring;
      kv_host.host_writes = true;
      rel_attn_prep(d_qin, q_dim, d_kin, kv_dim, d_vin, kv_dim, d_rin, c.nh * c.d_rel, d_qcw, d_rcw, qk_clip,
                    rel_clip, v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd, c.d_rel, c.rows, P, kPosPosition, is_swa,
                    d_qout, d_rout, kv_host, 0, 0, 0, nullptr, true);
      CK(cudaDeviceSynchronize());
      const bool host_same =
          std::memcmp(hk_p, k0.data(), kv_bytes) == 0 && std::memcmp(hv_p, v0.data(), kv_bytes) == 0 &&
          (!c.fp8 || (std::memcmp(hks_p, ks0.data(), cells * sizeof(float)) == 0 &&
                      std::memcmp(hvs_p, vs0.data(), cells * sizeof(float)) == 0));
      cudaFreeHost(hk_p);
      cudaFreeHost(hv_p);
      if (hks_p) cudaFreeHost(hks_p);
      if (hvs_p) cudaFreeHost(hvs_p);
      std::printf("  %-4s rel_attn_prep %s host-tiered KV (%s)\n", host_same ? "ok" : "FAIL",
                  warp ? "attn_prep_warp" : "block prep", c.name);
      g_fail += !host_same;
    }
    // The attention's reference reads what the kernels read (gate 1: the same rounding first): with a binary16 cache,
    // the q and r the prep wrote and the new rows' K/V as the cache holds them.  The prep rounds its float32 values
    // to binary16 and the float64 reference its own, so where a value sits at a tie between two binary16 neighbours
    // the two land on either side of it (up to 4 of a case's 1024 to 37888 new K/V, 100 over the 104 binary16 cases
    // of the default seed and FLYX_OPS_SEED 0 to 11), and the attention's reference moved by up to 1.2e-4 with them.
    // So the prep is held to float64 here on its own: q and r within float32's rounding, each binary16 K/V the
    // nearest to its float64 value, or the other side of a tie that value is within float32's error of (kTieSlack of
    // the value).  An FP8 cache's scales are each head's own maximum, which the two compute apart as well: its
    // reference stays the float64 prep's, under FP8's tolerance.
    Vec q_att = q_ref, r_att = r_ref, K_att = K_all, V_att = V_all;
    if (!c.fp8) {
      q_att = down(d_qout, size_t(c.rows) * q_dim);
      r_att = down(d_rout, size_t(c.rows) * c.nh * c.d_rel);
      std::vector<uint16_t> hk(size_t(kv_slots) * kv_dim), hv(hk.size());
      CK(cuda_copy(hk.data(), d_k, hk.size() * 2, cudaMemcpyDeviceToHost));
      CK(cuda_copy(hv.data(), d_v, hv.size() * 2, cudaMemcpyDeviceToHost));
      constexpr double kTieSlack = 0x1p-20;  // relative: a few float32 roundings of the norm and its product
      int ties = 0, wrong = 0;
      double worst = 0.0;  // the furthest past half a binary16 spacing, relative to the value
      for (int r = 0; r < c.rows; ++r) {
        const size_t pos = size_t(c.ctx + r), slot = c.ring > 0 ? pos % size_t(c.ring) : pos;
        for (int i = 0; i < kv_dim; ++i)
          for (bool v : {false, true}) {
            const double exact = (v ? v_exact : k_exact)[size_t(r) * kv_dim + i];
            const double got = from_f16((v ? hv : hk)[slot * kv_dim + i]);
            (v ? V_att : K_att)[pos * kv_dim + i] = got;
            const double past = std::fabs(got - exact) - 0.5 * f16_spacing(exact);
            if (past <= 0) continue;
            worst = std::max(worst, past / std::fabs(exact));
            ++(past <= kTieSlack * std::fabs(exact) ? ties : wrong);
          }
      }
      const double q_err = relative_error(q_att, q_ref), r_err = relative_error(r_att, r_ref);
      const bool ok = wrong == 0 && q_err <= 1e-6 && r_err <= 1e-6;
      std::printf("  %-4s rel_attn_prep vs float64 (%s): q %.1e, r %.1e; binary16 K/V: %d at ties, %d past them "
                  "(worst %.1e past half a spacing)\n",
                  ok ? "ok" : "FAIL", c.name, q_err, r_err, ties, wrong, worst);
      g_fail += !ok;
    }
    Vec want_o(size_t(c.rows) * q_dim, 0.0);
    const double scale = 1.0 / std::sqrt(double(c.hd));
    for (int r = 0; r < c.rows; ++r) {
      for (int hh = 0; hh < c.nh; ++hh) {
        ops::attend_rel(&q_att[(size_t(r) * c.nh + hh) * c.hd], &r_att[(size_t(r) * c.nh + hh) * c.d_rel], K_att.data(),
                        V_att.data(), rel_bias.data(), sink[size_t(r) * c.nh + hh], c.ctx + r, c.window, c.nkv, c.hd,
                        c.d_rel, c.rel_extent, hh / (c.nh / c.nkv), scale, &want_o[(size_t(r) * c.nh + hh) * c.hd]);
      }
    }
    for (size_t i = 0; i < want_o.size(); ++i) want_o[i] *= ops::sigmoid(gate[i]);

    rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                  c.window, c.rows, P, d_out, q_dim, d_part, splits, TL);
    Vec got_o = down(d_out, size_t(c.rows) * q_dim);
    const bool is_flash = c.rows > FLYX_MAX_ROWS;
    expect(std::string("rel_attn ") + c.name, got_o, want_o, is_flash ? (c.fp8 ? 3e-3 : 2e-3) : (c.fp8 ? 5e-4 : 3e-5));
    if (is_flash) {  // options attn_rb_stage and attn_kv_prefetch: the same bits
      KernelOptions staged = opts(TL);
      staged.attn_rb_stage = true;
      staged.attn_kv_prefetch = true;
      Launch Ls = TL;
      Ls.opt = &staged;
      float* d_os = dev<float>(size_t(c.rows) * q_dim);
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_rb_stage + attn_kv_prefetch == generic ") + c.name,
                  down(d_os, size_t(c.rows) * q_dim), got_o);
      staged.attn_rb_stage = false;  // the prefetch alone (also every case whose d_rel is not 16)
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_kv_prefetch == generic ") + c.name, down(d_os, size_t(c.rows) * q_dim),
                  got_o);
      // attn_gqa_block (a key/value head's query group in one block; cases with three query heads a group), alone and
      // with the other two
      staged.attn_kv_prefetch = false;
      staged.attn_gqa_block = 1;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_gqa_block == generic ") + c.name, down(d_os, size_t(c.rows) * q_dim),
                  got_o);
      staged.attn_rb_stage = staged.attn_kv_prefetch = true;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_gqa_block + rb_stage + kv_prefetch == generic ") + c.name,
                  down(d_os, size_t(c.rows) * q_dim), got_o);
      // attn_full_tiles (a warp's key tiles with every pair in range and all or none biased, without a branch a pair;
      // head dim 128): with the others, on one-head blocks, and alone (no staged bias: only its unbiased tiles)
      staged.attn_full_tiles = true;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_full_tiles + gqa_block + rb_stage + kv_prefetch == generic ") + c.name,
                  down(d_os, size_t(c.rows) * q_dim), got_o);
      staged.attn_gqa_block = 0;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_full_tiles + rb_stage + kv_prefetch == generic ") + c.name,
                  down(d_os, size_t(c.rows) * q_dim), got_o);
      staged.attn_rb_stage = staged.attn_kv_prefetch = false;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      expect_bits(std::string("rel_attn attn_full_tiles == generic ") + c.name, down(d_os, size_t(c.rows) * q_dim),
                  got_o);
      // The pass's block is a tuning table's to choose by default (rel_flash_block, asked as launch_rel_flash asks
      // it: a head, or the KV head's group with 32 or 64 rows of each head): under every table that gives this pass
      // another block than a GPU without a rule takes, with every option on, the same bits.
      staged.attn_rb_stage = staged.attn_kv_prefetch = staged.attn_full_tiles = true;
      staged.attn_gqa_block = -1;
      for (int tuning = 0; tuning < tables::kSkuCount; ++tuning) {
        staged.tuning = tuning;
        const int block = rel_flash_block(staged.tuning, own_table(staged), c.nh, c.nkv, c.hd, c.fp8, c.d_rel,
                                          c.rel_extent, c.window, c.rows);
        if (block == 1) continue;
        rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                      c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
        expect_bits(std::string("rel_attn table ") + tables::kSkus[tuning].name + " (attn_gqa_block " +
                        std::to_string(block) + ") == generic " + c.name,
                    down(d_os, size_t(c.rows) * q_dim), got_o);
      }
      staged.tuning = opts(TL).tuning;
      // attn_gqa_block=1 (head dim 128, three query heads a KV head): k_rel_flash_prefill_gqa3 with 64 rows of each
      // of the three heads a block (four row warps a head; 32 rows where d_rel > 32 or the pass has 32 rows or fewer),
      // whatever the other options say: a whole pass and a pass cut in two (Class K).
      if (c.hd == 128 && c.nh == 3 * c.nkv) {
        staged = opts(TL);
        staged.attn_gqa_block = 1;
        rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                      c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
        expect_bits(std::string("rel_attn attn_gqa_block=1 (64 rows a head) == generic ") + c.name,
                    down(d_os, size_t(c.rows) * q_dim), got_o);
        constexpr int wide_cut = FLYX_MAX_ROWS + 1;
        if (c.rows >= 2 * wide_cut) {
          CK(cudaMemset(d_os, 0xFF, size_t(c.rows) * q_dim * sizeof(float)));
          for (int start : {0, wide_cut}) {
            const int count = start == 0 ? wide_cut : c.rows - wide_cut;
            rel_attention(d_qout + start * q_dim, d_rout + start * c.nh * c.d_rel, kv, d_rb, d_sink + start * c.nh,
                          c.nh, d_gate + start * q_dim, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent, c.window,
                          count, P, d_os + start * q_dim, q_dim, d_part, splits, Ls, start);
          }
          expect_bits(std::string("rel_attn attn_gqa_block=1 (64 rows a head) cut vs whole ") + c.name,
                      down(d_os, got_o.size()), got_o);
        }
        staged = opts(TL);
      }
      // attn_far_tiles (head dim 128, three query heads a KV head, no window): each group of 16 rows' key tiles beyond
      // the bias extent on the far kernel, the rest from the softmax state it leaves, lent by the caller
      // (RelWindow::far_state, poisoned first): alone, with the group block, and with every option, on one-head
      // blocks and the group's; without the option the state stays untouched.
      if (c.hd == 128 && c.nh == 3 * c.nkv && c.window == 0) {
        const size_t state_n = size_t(c.rows) * c.nh * kFlashStateFloats(c.hd);
        float* d_fs = dev<float>(state_n);
        RelWindow lent;
        lent.far_state = d_fs;
        auto with_far = [&](const char* what) {
          CK(cudaMemset(d_fs, 0xFF, state_n * sizeof(float)));
          rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel,
                        c.rel_extent, c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls, 0, lent);
          expect_bits(std::string("rel_attn ") + what + " == generic " + c.name, down(d_os, size_t(c.rows) * q_dim),
                      got_o);
        };
        staged = opts(TL);
        with_far("far_state without attn_far_tiles");
        const Vec state = down(d_fs, state_n);
        const bool untouched = std::all_of(state.begin(), state.end(), [](double v) { return v != v; });
        std::printf("  %-4s rel_attn without attn_far_tiles leaves the lent state alone (%s)\n", untouched ? "ok" : "FAIL",
                    c.name);
        g_fail += !untouched;
        staged.attn_far_tiles = true;
        with_far("attn_far_tiles");
        staged.attn_gqa_block = 1;
        with_far("attn_far_tiles + gqa_block");
        staged.attn_rb_stage = staged.attn_kv_prefetch = staged.attn_full_tiles = true;
        with_far("attn_far_tiles + gqa_block + rb_stage + kv_prefetch + full_tiles");
        staged.attn_gqa_block = 0;
        with_far("attn_far_tiles + rb_stage + kv_prefetch + full_tiles");
        // Class K with the far kernel: a pass cut in two has other groups of 16 rows, so other far tiles a row.
        constexpr int far_cut = FLYX_MAX_ROWS + 1;
        if (c.rows >= 2 * far_cut) {
          for (int start : {0, far_cut}) {
            const int count = start == 0 ? far_cut : c.rows - far_cut;
            rel_attention(d_qout + start * q_dim, d_rout + start * c.nh * c.d_rel, kv, d_rb, d_sink + start * c.nh,
                          c.nh, d_gate + start * q_dim, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent, c.window,
                          count, P, d_os + start * q_dim, q_dim, d_part, splits, Ls, start, lent);
          }
          expect_bits(std::string("rel_attn attn_far_tiles cut vs whole ") + c.name, down(d_os, got_o.size()), got_o);
        }
        cudaFree(d_fs);
        staged = opts(TL);
      }
      // The far tiles in e4m3 over an FP8 cache (RelWindow::far_e4m3, sm_89 and later): each row's own far keys on
      // FP8 tensor cores (k_rel_flash_prefill_far_fp8), the rest from the state it leaves.  Against the reference
      // whose far keys take the query as the kernel rounds it (each row times 2^k, k = 3 - floor((e + 2) / 2) for
      // |q|^2 in [2^e, 2^(e + 1)), to the nearest e4m3, and back): within 2^-4 of those keys' p |v| (P's rounding to
      // e4m3) and the FP8 cache's tolerance; and a pass cut at a row off the groups of 16 rows gives the same bits.
      // Over a binary16 cache the flag leaves the far kernel's bits.
      int cc_major = 0, cc_minor = 0;
      CK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0));
      CK(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0));
      if (c.hd == 128 && c.nh == 3 * c.nkv && c.window == 0 && cc_major * 10 + cc_minor >= 89 &&
          compiled_arch() >= 89) {  // the device and the loaded code, as the backend keeps flash_fp8
        const size_t state_n = size_t(c.rows) * c.nh * kFlashStateFloats(c.hd);
        float* d_fs = dev<float>(state_n);
        RelWindow lent;
        lent.far_state = d_fs;
        lent.far_e4m3 = true;
        staged = opts(TL);
        staged.attn_far_tiles = staged.flash_fp8 = true;
        auto run = [&](int start, int count) {
          rel_attention(d_qout + start * q_dim, d_rout + start * c.nh * c.d_rel, kv, d_rb, d_sink + start * c.nh,
                        c.nh, d_gate + start * q_dim, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent, c.window,
                        count, P, d_os + start * q_dim, q_dim, d_part, splits, Ls, start, lent);
        };
        CK(cudaMemset(d_fs, 0xFF, state_n * sizeof(float)));
        run(0, c.rows);
        const Vec whole = down(d_os, size_t(c.rows) * q_dim);
        int far_rows = 0;
        for (int r = 0; r < c.rows; ++r) far_rows += ((c.ctx + r - c.rel_extent + 1) & ~31) > 0;
        if (!c.fp8 || far_rows == 0) {
          expect_bits(std::string("rel_attn far tiles in e4m3 asked, ") + (c.fp8 ? "no far keys" : "binary16 cache") +
                          " == generic " + c.name,
                      whole, got_o);
        } else {
          const Vec qk = down(d_qout, size_t(c.rows) * q_dim);
          Vec q8(qk.size());
          for (size_t at = 0; at < qk.size(); at += c.hd) {
            double n2 = 0;
            for (int d = 0; d < c.hd; ++d) n2 += qk[at + d] * qk[at + d];
            int ex = 0;
            std::frexp(n2, &ex);  // |q|^2 in [2^(ex - 1), 2^ex)
            const int k = 3 - int(std::floor((ex + 1) / 2.0));
            for (int d = 0; d < c.hd; ++d)
              q8[at + d] = std::ldexp(ops::e4m3_to_double(__nv_cvt_float_to_fp8(float(std::ldexp(qk[at + d], k)),
                                                                                 __NV_SATFINITE, __NV_E4M3)),
                                      -k);
          }
          Vec want8(size_t(c.rows) * q_dim), weighed(want8.size());
          for (int r = 0; r < c.rows; ++r) {
            const int far_keys = std::max(0, (c.ctx + r - c.rel_extent + 1) & ~31);
            for (int hh = 0; hh < c.nh; ++hh) {
              const size_t at = (size_t(r) * c.nh + hh) * c.hd;
              ops::attend_rel(&q_att[at], &r_att[(size_t(r) * c.nh + hh) * c.d_rel], K_att.data(), V_att.data(),
                              rel_bias.data(), sink[size_t(r) * c.nh + hh], c.ctx + r, c.window, c.nkv, c.hd,
                              c.d_rel, c.rel_extent, hh / (c.nh / c.nkv), scale, &want8[at], &q8[at], far_keys,
                              &weighed[at]);
            }
          }
          for (size_t i = 0; i < want8.size(); ++i) {
            const double gv = ops::sigmoid(gate[i]);
            want8[i] *= gv, weighed[i] *= gv;
          }
          double most = 1e-30, worst = 0;
          for (double w : want8) most = std::max(most, std::fabs(w));
          for (size_t i = 0; i < want8.size(); ++i)
            worst = std::max(worst, std::isfinite(whole[i])
                                        ? std::fabs(whole[i] - want8[i]) / (weighed[i] / 16 + 3e-3 * most)
                                        : INFINITY);
          const bool ok = worst <= 1.0;
          std::printf("  %-4s rel_attn far tiles on FP8 tensor cores (%s, %d rows with far keys): error / (P's half "
                      "step + 3e-3) %.2f (limit 1)\n",
                      ok ? "ok" : "FAIL", c.name, far_rows, worst);
          g_fail += !ok;
          constexpr int far_cut = FLYX_MAX_ROWS + 1;
          if (c.rows >= 2 * far_cut) {
            CK(cudaMemset(d_os, 0xFF, size_t(c.rows) * q_dim * sizeof(float)));
            run(0, far_cut);
            run(far_cut, c.rows - far_cut);
            expect_bits(std::string("rel_attn far tiles on FP8 tensor cores, cut vs whole ") + c.name,
                        down(d_os, whole.size()), whole);
          }
          // The pass's other kernels go on from each row's state as the per-head one does: the grouped kernel
          // (attn_gqa_block, either width) and the full-tile one (attn_full_tiles, 4 or 8 warps), with and without the
          // staged bias rows and prefetched key tiles, give `whole`'s bits, whole and cut off the groups of 16 rows.
          struct Form {
            const char* what;
            int gqa_block;
            bool full;
          };
          for (const Form f : {Form{"gqa_block", 1, false},
                               Form{"gqa_block + rb_stage + kv_prefetch + full_tiles", 1, true},
                               Form{"rb_stage + kv_prefetch + full_tiles", 0, true}}) {
            staged.attn_gqa_block = f.gqa_block;
            staged.attn_rb_stage = staged.attn_kv_prefetch = staged.attn_full_tiles = f.full;
            CK(cudaMemset(d_fs, 0xFF, state_n * sizeof(float)));
            CK(cudaMemset(d_os, 0xFF, size_t(c.rows) * q_dim * sizeof(float)));
            run(0, c.rows);
            const std::string tag = std::string("rel_attn far tiles on FP8 tensor cores + ") + f.what;
            expect_bits(tag + " == per-head " + c.name, down(d_os, whole.size()), whole);
            if (c.rows >= 2 * far_cut) {
              CK(cudaMemset(d_os, 0xFF, size_t(c.rows) * q_dim * sizeof(float)));
              run(0, far_cut);
              run(far_cut, c.rows - far_cut);
              expect_bits(tag + ", cut vs whole " + c.name, down(d_os, whole.size()), whole);
            }
          }
        }
        cudaFree(d_fs);
        staged = opts(TL);
      }
      // the output projection's 8-bit rows from the flash kernel (option attn_out_q8 in the layer, FP8 caches):
      // blocks_stage's bits of the generic kernel's float32 rows (d_out), with no options and with every attention
      // option; binary16 caches refuse them (the layer does not ask)
      if (c.hd % 32 == 0 && c.d_rel <= 64 && !kv.fp8()) {
        bool refused = false;
        try {
          rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel,
                        c.rel_extent, c.window, c.rows, P, nullptr, q_dim, d_part, splits, TL, 0, {}, true);
        } catch (const std::invalid_argument&) {
          refused = true;
        }
        std::printf("  %-4s rel_attn flash 8-bit output rows refused on binary16 caches (%s)\n",
                    refused ? "ok" : "FAIL", c.name);
        g_fail += !refused;
      }
      if (c.hd % 32 == 0 && c.d_rel <= 64 && kv.fp8()) {
        const size_t n = size_t(c.rows) * q_dim;
        std::vector<int8_t> q_want(n), q_got(n);
        std::vector<float> d_want(n / 32), d_got(n / 32);
        blocks_stage(d_out, q_dim, q_dim, c.rows, TL, true);
        CK(cuda_copy(q_want.data(), TL.scratch->q8, n, cudaMemcpyDeviceToHost));
        CK(cuda_copy(d_want.data(), TL.scratch->q8_scale, n / 32 * 4, cudaMemcpyDeviceToHost));
        staged.attn_rb_stage = staged.attn_kv_prefetch = staged.attn_full_tiles = staged.attn_far_tiles = true;
        staged.attn_gqa_block = 1;
        float* d_fs = dev<float>(size_t(c.rows) * c.nh * kFlashStateFloats(c.hd));
        RelWindow lent;  // the far kernel too, where the case has its tiles
        lent.far_state = d_fs;
        const struct {
          const Launch* L;
          const RelWindow* win;
          const char* what;
        } q8_runs[] = {{&TL, nullptr, "no options"},
                       {&Ls, nullptr, "every attention option"},
                       {&Ls, &lent, "every attention option, far state lent"}};
        for (const auto& run : q8_runs) {
          CK(cudaMemset(TL.scratch->q8, 0x55, n));
          CK(cudaMemset(TL.scratch->q8_scale, 0xFF, n / 32 * 4));
          rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel,
                        c.rel_extent, c.window, c.rows, P, nullptr, q_dim, d_part, splits, *run.L, 0,
                        run.win ? *run.win : RelWindow{}, true);
          CK(cudaGetLastError());
          CK(cuda_copy(q_got.data(), TL.scratch->q8, n, cudaMemcpyDeviceToHost));
          CK(cuda_copy(d_got.data(), TL.scratch->q8_scale, n / 32 * 4, cudaMemcpyDeviceToHost));
          const bool same = q_got == q_want &&
                            std::memcmp(d_got.data(), d_want.data(), d_got.size() * sizeof(float)) == 0;
          std::printf("  %-4s rel_attn flash 8-bit output rows == blocks_stage of the float32 rows (%s, %s)\n",
                      same ? "ok" : "FAIL", c.name, run.what);
          g_fail += !same;
        }
        cudaFree(d_fs);
      }
      cudaFree(d_os);
    }

    Q8Rows fused_q8;
    if (c.rows <= FLYX_MAX_ROWS) {
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, nullptr, q_dim, d_part, splits, TL, 0, {}, true);
      fused_q8 = q8_rows(c.rows, q_dim);
      blocks_stage(d_out, q_dim, q_dim, c.rows, TL, true);
      const bool same = fused_q8 == q8_rows(c.rows, q_dim);
      std::printf("  %-4s rel_attention Q8 vs float32 + blocks_stage (%s)\n", same ? "ok" : "FAIL", c.name);
      g_fail += !same;
    }
    // The same from the per-head kernels, which take a round's rows four at a time: nine rows end in a tile of one.
    if (c.rows > 1 && c.rows <= FLYX_MAX_ROWS && !c.fp8) {
      KernelOptions per_head{};
      per_head.attention = kAttnPerHead;
      Launch Lp = TL;
      Lp.opt = &per_head;
      float* d_op = dev<float>(size_t(c.rows) * q_dim);
      auto attend = [&](float* out, bool q8) {
        rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                      c.window, c.rows, P, out, q_dim, d_part, splits, Lp, 0, {}, q8);
      };
      attend(nullptr, true);
      const Q8Rows q8 = q8_rows(c.rows, q_dim);
      attend(d_op, false);
      blocks_stage(d_op, q_dim, q_dim, c.rows, TL, true);
      const bool same = q8 == q8_rows(c.rows, q_dim);
      std::printf("  %-4s rel_attention per head: Q8 vs float32 + blocks_stage (%s)\n", same ? "ok" : "FAIL", c.name);
      g_fail += !same;
      cudaFree(d_op);
    }

    if (is_flash) {
      // Class K: both sides of the cut use FlashAttention. Feed the same prepared Q/K/V to isolate its reduction.
      float* d_os = dev<float>(size_t(c.rows) * q_dim);
      constexpr int cut = FLYX_MAX_ROWS + 1;
      if (c.rows >= 2 * cut) {
        for (int start : {0, cut}) {
          const int count = start == 0 ? cut : c.rows - cut;
          rel_attention(d_qout + start * q_dim, d_rout + start * c.nh * c.d_rel, kv, d_rb, d_sink + start * c.nh,
                        c.nh, d_gate + start * q_dim, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent, c.window, count,
                        P, d_os + start * q_dim, q_dim, d_part, splits, TL, start);
        }
        expect_bits(std::string("rel_attn flash cut vs whole ") + c.name, down(d_os, got_o.size()), got_o);
      }

      // Also verify the float32 split path (GQA + per-head) and R=1 bit-identity.
      KernelOptions kopt{};
      kopt.attention = kAttnSplit;
      Launch Ls = TL;
      Ls.opt = &kopt;
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, d_os, q_dim, d_part, splits, Ls);
      Vec got_os = down(d_os, size_t(c.rows) * q_dim);
      expect(std::string("rel_attn split ") + c.name, got_os, want_o, c.fp8 ? 5e-4 : 3e-5);
      for (int rr : {0, c.rows - 1}) {
        DevParams* P1 = params(c.ctx + rr, 0);
        float* d_o1 = dev<float>(size_t(q_dim));
        rel_attention(d_qout + size_t(rr) * q_dim, d_rout + size_t(rr) * c.nh * c.d_rel, kv, d_rb,
                      d_sink + size_t(rr) * c.nh, c.nh, d_gate + size_t(rr) * q_dim, q_dim, c.nh, c.nkv, c.hd, c.d_rel,
                      c.rel_extent, c.window, 1, P1, d_o1, q_dim, d_part, splits, Ls);
        Vec got_1 = down(d_o1, size_t(q_dim));
        Vec got_rr(got_os.begin() + ptrdiff_t(rr) * q_dim, got_os.begin() + ptrdiff_t(rr + 1) * q_dim);
        expect_bits(std::string("rel_attn split R=1 vs multi r=") + std::to_string(rr) + " " + c.name, got_1, got_rr);
        cudaFree(P1);
        cudaFree(d_o1);
      }
      cudaFree(d_os);
    } else if (c.rows > 1) {
      // Round-sized rows: verify Gate 4 row-count bit-identity (GQA R=1 vs multi) and per-head fallback parity.
      for (int rr : {0, c.rows - 1}) {
        DevParams* P1 = params(c.ctx + rr, 0);
        float* d_o1 = dev<float>(size_t(q_dim));
        auto single_row = [&](float* out, bool q8) {
          rel_attention(d_qout + size_t(rr) * q_dim, d_rout + size_t(rr) * c.nh * c.d_rel, kv, d_rb,
                        d_sink + size_t(rr) * c.nh, c.nh, d_gate + size_t(rr) * q_dim, q_dim, c.nh, c.nkv, c.hd,
                        c.d_rel, c.rel_extent, c.window, 1, P1, out, q_dim, d_part, splits, TL, 0, {}, q8);
        };
        single_row(d_o1, false);
        Vec got_1 = down(d_o1, size_t(q_dim));
        Vec got_rr(got_o.begin() + ptrdiff_t(rr) * q_dim, got_o.begin() + ptrdiff_t(rr + 1) * q_dim);
        expect_bits(std::string("rel_attn R=1 vs multi r=") + std::to_string(rr) + " " + c.name, got_1, got_rr);
        single_row(nullptr, true);
        const Q8Rows one = q8_rows(1, q_dim);
        auto same_row = [rr](const auto& single, const auto& batch) {
          return std::memcmp(single.data(), batch.data() + rr * single.size(), single.size() * sizeof(single[0])) == 0;
        };
        const bool same = same_row(one.q, fused_q8.q) && same_row(one.d, fused_q8.d) && same_row(one.sums, fused_q8.sums);
        std::printf("  %-4s rel_attention Q8 R=1 vs row %d (%s)\n", same ? "ok" : "FAIL", rr, c.name);
        g_fail += !same;
        cudaFree(P1);
        cudaFree(d_o1);
      }
    }

    // Windowed prefill rel_attention (RelWindow) across 3 windows must match float64 ref and single-pass output.
    if (c.window == 0 && total >= 24) {
      float* d_wstate = dev<float>(size_t(c.rows) * c.nh * kFlashStateFloats(c.hd));
      float* d_wout = dev<float>(size_t(c.rows) * q_dim);
      const int w1 = total / 3, w2 = (2 * total) / 3;
      const int bounds[4] = {0, w1, w2, total};
      for (int wi = 0; wi < 3; ++wi) {
        RelWindow rw{bounds[wi], bounds[wi + 1], d_wstate, wi == 0, wi == 2};
        rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                      c.window, c.rows, P, d_wout, q_dim, d_part, splits, TL, 0, rw);
      }
      Vec got_w = down(d_wout, size_t(c.rows) * q_dim);
      expect(std::string("rel_attn windowed(3) vs ref ") + c.name, got_w, want_o,
             is_flash ? (c.fp8 ? 3e-3 : 2e-3) : (c.fp8 ? 5e-4 : 3e-5));
      expect(std::string("rel_attn windowed(3) vs single ") + c.name, got_w, got_o, is_flash ? 5e-4 : 2e-5);
      if (is_flash && c.hd == 128 && c.nh == 3 * c.nkv) {
        // The 64-row group carries the same state across the same windows: the generic kernel's bits window by window.
        KernelOptions wide = opts(TL);
        wide.attn_gqa_block = 1;
        Launch Lw = TL;
        Lw.opt = &wide;
        CK(cudaMemset(d_wout, 0xFF, size_t(c.rows) * q_dim * sizeof(float)));
        for (int wi = 0; wi < 3; ++wi) {
          RelWindow rw{bounds[wi], bounds[wi + 1], d_wstate, wi == 0, wi == 2};
          rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel,
                        c.rel_extent, c.window, c.rows, P, d_wout, q_dim, d_part, splits, Lw, 0, rw);
        }
        expect_bits(
            std::string("rel_attn attn_gqa_block=1 (64 rows a head) windowed(3) == generic windowed(3) ") + c.name,
            down(d_wout, size_t(c.rows) * q_dim), got_w);
      }
      cudaFree(d_wstate);
      cudaFree(d_wout);
    }

    // Fused split_out -> gemm_presplit == unfused -> gemm (Gate 2) for round-sized rows.
    if (c.rows <= 16 && q_dim % 64 == 0) {
      const int H_out = 128;
      Vec wo = randv(size_t(H_out) * q_dim, 0.2);
      round_bf16(wo);
      bf16* d_wo = up_bf16(wo);
      float* d_y0 = dev<float>(size_t(c.rows) * H_out);
      float* d_y1 = dev<float>(size_t(c.rows) * H_out);
      gemm(d_out, q_dim, d_wo, H_out, q_dim, d_y0, H_out, c.rows, false, TL);
      rel_attention(d_qout, d_rout, kv, d_rb, d_sink, c.nh, d_gate, q_dim, c.nh, c.nkv, c.hd, c.d_rel, c.rel_extent,
                    c.window, c.rows, P, nullptr, q_dim, d_part, splits, TL);
      gemm_presplit(d_wo, H_out, q_dim, d_y1, H_out, c.rows, false, TL);
      expect_bits(std::string("rel_attn fused==unfused ") + c.name, down(d_y1, size_t(c.rows) * H_out),
                  down(d_y0, size_t(c.rows) * H_out));
      cudaFree(d_wo);
      cudaFree(d_y0);
      cudaFree(d_y1);
    }

    if (c.rows == 16) {
      // One absolute key tile every 16 positions, including the first reuse of split slot zero after 512.
      // Before the cache wraps all earlier positions are available for the same queries. For a wrapped cache
      // only the original round is resident. Reference K_all and V_all always use absolute positions.
      std::vector<int> boundaries;
      if (c.ring && total > c.ring) {
        boundaries.push_back(c.ctx + 8);
      } else {
        boundaries.push_back(8);  // the two 8-key warp stripes of the first tile
        for (int keys = 16; keys <= c.ctx + 8; keys += 16) boundaries.push_back(keys);
      }
      float* d_decode = dev<float>(3 * q_dim);
      DevParams* P_round = params(0);
      Launch round = TL;
      round.round_rows = true;
      Launch separate = round;
      separate.scratch = nullptr;  // float output without the last-block counter uses the separate reducer
      auto launch = [&](int first_row, int count, const DevParams* base, int add, float* dst, const Launch& L,
                        int cap = -1) {
        if (cap < 0) cap = splits;
        CK(cudaMemsetAsync(dst, 0xff, size_t(count) * q_dim * sizeof(float), L.st));
        rel_attention(d_qout + size_t(first_row) * q_dim, d_rout + size_t(first_row) * c.nh * c.d_rel, kv, d_rb,
                      d_sink + size_t(first_row) * c.nh, c.nh, d_gate + size_t(first_row) * q_dim, q_dim, c.nh, c.nkv,
                      c.hd, c.d_rel, c.rel_extent, c.window, count, base, dst, q_dim, d_part, cap, L, add);
      };
      Launch replay = round;
      CK(cudaStreamCreateWithFlags(&replay.st, cudaStreamNonBlocking));
      cudaGraph_t graph;
      cudaGraphExec_t executable;
      CK(cudaStreamBeginCapture(replay.st, cudaStreamCaptureModeThreadLocal));
      launch(0, 16, P, 0, d_out, replay);
      CK(cudaStreamEndCapture(replay.st, &graph));
      CK(cudaGraphInstantiate(&executable, graph, 0));
      std::vector<float> decoded(3 * q_dim), got(decoded.size());
      auto matches_decode = [&](int offset) {
        CK(cuda_copy(got.data(), d_out + offset * q_dim, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return std::memcmp(got.data(), decoded.data(), got.size() * sizeof(float)) == 0;
      };
      double max_error = 0.0;
      int worst_pos = 0, mismatch_rows = -1, mismatch_pos = -1;
      for (int boundary : boundaries) {
        // Input rows 6, 7, 8 see boundary - 1, boundary, boundary + 1 causal keys. Move those three queries
        // between different indices (and across round widths 1..16) while keeping their absolute positions fixed.
        const int first_pos = boundary - 8;
        for (int i = 0; i < 3; ++i) {
          DevParams decode{};
          decode.position = first_pos + 6 + i;
          CK(cuda_copy(P, &decode, sizeof(decode), cudaMemcpyHostToDevice));
          launch(6 + i, 1, P, 0, d_decode + i * q_dim, round);  // a plain decode step at the query's position
        }
        CK(cuda_copy(decoded.data(), d_decode, decoded.size() * sizeof(float), cudaMemcpyDeviceToHost));
        // Rotate through all query heads and the three sides of each boundary for the independent reference.
        const int index = (boundary / 16) % 3, h = (boundary / 16) % c.nh, rr = 6 + index;
        const int pos = first_pos + rr;
        const size_t q_at = size_t(rr * c.nh + h);
        Vec ref(c.hd);
        ops::attend_rel(q_att.data() + q_at * c.hd, r_att.data() + q_at * c.d_rel, K_att.data(), V_att.data(),
                        rel_bias.data(), sink[q_at], pos, c.window, c.nkv, c.hd, c.d_rel, c.rel_extent,
                        h / (c.nh / c.nkv), scale, ref.data());
        for (int d = 0; d < c.hd; ++d) ref[d] *= ops::sigmoid(gate[q_at * c.hd + d]);
        const auto begin = decoded.begin() + index * q_dim + h * c.hd;
        const double error = relative_error(Vec(begin, begin + c.hd), ref);
        if (error > max_error) {
          max_error = error;
          worst_pos = pos;
        }

        // R=1 also exercises a query addressed by its offset from the graph's base position. Compare the
        // two-kernel fallback once per boundary with grouped rows live, using the same float output contract.
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 16}) {
          int offset = 0;
          if (rows == 1) {
            for (int i = 0; i < 3; ++i)
              launch(6 + i, 1, P_round, first_pos + 6 + i, d_out + i * q_dim, round);
          } else if (rows == 2) {
            launch(6, 2, P_round, first_pos + 6, d_out, round);
            launch(8, 1, P_round, first_pos + 8, d_out + 2 * q_dim, round);
            offset = 0;
          } else if (rows == 16) {
            DevParams base{};
            base.position = first_pos;
            CK(cuda_copy_async(P, &base, sizeof(base), cudaMemcpyHostToDevice, replay.st));
            CK(cudaGraphLaunch(executable, replay.st));
            CK(cudaStreamSynchronize(replay.st));
            offset = 6;
          } else {
            const int first_row = rows <= 4 ? (9 - rows) : (10 - rows);
            launch(first_row, rows, P_round, first_pos + first_row, d_out, round);
            offset = 6 - first_row;
          }
          if (!matches_decode(offset) && mismatch_pos < 0) {
            mismatch_rows = rows;
            mismatch_pos = first_pos + 6;
          }
        }
        launch(3, 8, P_round, first_pos + 3, d_out, separate);
        if (!matches_decode(3) && mismatch_pos < 0) {
          mismatch_rows = 0;  // separate reducer
          mismatch_pos = first_pos + 6;
        }
        // Exercise 1, 3, 32, 48 and 64 split caps at their first reuse and on both ring seams (including s >= 32
        // 2-splits/lane reduction in rel_round_output).
        for (int cap : {1, 3, 32, 48, 64}) {
          if (boundary != 16 * cap && !(c.ring && total > c.ring)) continue;
          launch(3, 8, P_round, first_pos + 3, d_out, round, cap);
          for (int i = 0; i < 3; ++i)
            launch(6 + i, 1, P_round, first_pos + 6 + i, d_decode + i * q_dim, round, cap);
          CK(cuda_copy(decoded.data(), d_decode, decoded.size() * sizeof(float), cudaMemcpyDeviceToHost));
          const bool same = matches_decode(3);
          const std::string tag = std::string(c.name) + " boundary=" + std::to_string(boundary) +
                                  " splits=" + std::to_string(cap);
          std::printf("  %-4s relative attention decode vs R=8 (%s)\n", same ? "ok" : "FAIL", tag.c_str());
          g_fail += !same;
          expect("rel_attn " + tag, Vec(begin, begin + c.hd), ref, c.fp8 ? 5e-4 : 3e-5);
        }
      }
      const double tol = c.fp8 ? 5e-4 : 3e-5;
      std::printf("  %-4s relative attention boundaries vs float64 (%s, ctx=%d): worst %.2e at position %d\n",
                  max_error <= tol ? "ok" : "FAIL", c.name, c.ctx, max_error, worst_pos);
      g_fail += max_error > tol;
      std::printf("  %-4s relative attention decode vs 1..8/16 and separate combine (%s, ctx=%d, %zu boundaries)\n",
                  mismatch_pos < 0 ? "ok" : "FAIL", c.name, c.ctx, boundaries.size());
      if (mismatch_pos >= 0) {
        std::printf("       mismatch in positions %d..%d, rows=%d (0 for separate combine)\n",
                    mismatch_pos, mismatch_pos + 2, mismatch_rows);
        ++g_fail;
      }
      const size_t counters = size_t(c.rows) * c.nkv;  // one query row per CTA: k_rel_round_gqa's grid
      const bool have_counters = round.scratch->round_count && round.scratch->round_count_cap >= counters;
      bool zero = false;
      if (have_counters) {
        const auto counts = down_i(round.scratch->round_count, counters);
        zero = std::all_of(counts.begin(), counts.end(), [](int count) { return count == 0; });
      }
      std::printf("  %-4s relative attention graph releases all split counters (%s, ctx=%d)\n",
                  have_counters && zero ? "ok" : "FAIL", c.name, c.ctx);
      g_fail += !(have_counters && zero);
      CK(cudaGraphExecDestroy(executable));
      CK(cudaGraphDestroy(graph));
      CK(cudaStreamDestroy(replay.st));
      cudaFree(d_decode);
      cudaFree(P_round);
    }

    cudaFree(P);
    cudaFree(d_k);
    cudaFree(d_v);
    if (d_ks) cudaFree(d_ks);
    if (d_vs) cudaFree(d_vs);
    cudaFree(d_qin);
    cudaFree(d_kin);
    cudaFree(d_vin);
    cudaFree(d_rin);
    cudaFree(d_qcw);
    cudaFree(d_rcw);
    cudaFree(d_qout);
    cudaFree(d_rout);
    cudaFree(d_rb);
    cudaFree(d_sink);
    cudaFree(d_gate);
    cudaFree(d_out);
    cudaFree(d_part);
  }
}

namespace {

// fmaxf of z[0] and z[1] taken both ways, as the device computes them.
__global__ void k_fmax_both_ways(const float* z, float* out) {
  out[0] = fmaxf(z[0], z[1]);
  out[1] = fmaxf(z[1], z[0]);
}

}  // namespace

void test_inkling2_rel_strata() {
  std::printf("inkling2 rel_bias_table + attention_strata (RelStrata)\n");
  struct Case {
    int hd, nh, nkv, d_rel, rel_extent, ctx, rows, bits;
    bool fp8;
  };
  {  // The warp prep takes a head's largest and smallest rotated value in another order than the block prep: the
     // same value in any order where fmaxf picks the same one of +0 and -0 whichever comes first.
    float* dz = up(Vec{0.0, -0.0});
    float* dm = dev<float>(2);
    k_fmax_both_ways<<<1, 1>>>(dz, dm);
    CK(cudaDeviceSynchronize());
    uint32_t bits[2];
    CK(cuda_copy(bits, dm, sizeof bits, cudaMemcpyDeviceToHost));
    std::printf("  %-4s fmaxf(+0, -0) == fmaxf(-0, +0) on this device (0x%08x, 0x%08x)\n",
                bits[0] == bits[1] ? "ok" : "FAIL", bits[0], bits[1]);
    g_fail += bits[0] != bits[1];
    cudaFree(dz);
    cudaFree(dm);
  }
  const Case cases[] = {
      {128, 12, 4, 16, 64, 260, 8, 2, true},   // Inkling-2 shape (hd=128, G=3), 2-bit FP8 + hot cache
      {128, 12, 4, 16, 64, 260, 8, 2, false},  // Inkling-2 shape (hd=128, G=3), 2-bit binary16
      {128, 12, 4, 16, 64, 701, 16, 2, true},  // Inkling-2 shape, 16 rows (prompt lookup's widest round), 2-bit FP8
      {128, 12, 4, 16, 64, 260, 6, 3, true},   // Inkling-2 shape (hd=128, G=3), 3-bit packed CTA FP8
      {128, 12, 4, 16, 64, 190, 5, 4, false},  // Inkling-2 shape (hd=128, G=3), 4-bit binary16
      {128, 6, 2, 16, 64, 140, 5, 2, false},   // hd=128, G=3, six query heads: a warp-prep block of query and KV heads
      {64, 6, 2, 8, 32, 140, 5, 2, true},      // hd=64, G=3, 2-bit FP8
  };
  for (const Case& c : cases) {
    const std::string tag = "hd" + std::to_string(c.hd) + " G=" + std::to_string(c.nh / c.nkv) + " b" +
                            std::to_string(c.bits) + (c.fp8 ? " fp8" : " f16");
    if (!kernels_fit(strata_supported(c.nh, c.nkv, c.hd, c.bits), "rel_strata " + tag)) continue;
    seed("inkling2_rel_strata", c.hd, c.nh, c.bits, int(c.fp8));
    const int total = c.ctx + c.rows, cap = total + 16, slots = 64;
    const int q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
    const int words = strata_words(c.hd, c.bits);
    const float qk_clip = 6.f, rel_clip = 4.f, v_eps = 1e-6f, log_alpha = 0.25f;
    const int log_floor = 32;
    const double scale = 1.0 / std::sqrt(double(c.hd));

    Vec q_all = randv(size_t(total) * q_dim, 0.8);
    Vec k_all = randv(size_t(total) * kv_dim, 0.8);
    Vec v_all = randv(size_t(total) * kv_dim, 0.8);
    Vec r_all = randv(size_t(total) * c.nh * c.d_rel, 0.8);
    Vec q_cw = randv(size_t(q_dim), 0.5);
    Vec r_cw = randv(size_t(c.nh) * c.d_rel, 0.5);
    Vec rel_bias = randv(size_t(c.rel_extent) * c.d_rel, 0.3);
    Vec sink = randv(size_t(c.rows) * c.nh, 0.8);
    Vec gate = randv(size_t(c.rows) * q_dim, 1.0);

    const size_t nv = size_t(cap) * kv_dim;
    void* dK = c.fp8 ? static_cast<void*>(dev<uint8_t>(nv)) : static_cast<void*>(dev<kv16>(nv));
    void* dV = c.fp8 ? static_cast<void*>(dev<uint8_t>(nv)) : static_cast<void*>(dev<kv16>(nv));
    float* dKs = c.fp8 ? dev<float>(size_t(cap) * c.nkv) : nullptr;
    float* dVs = c.fp8 ? dev<float>(size_t(cap) * c.nkv) : nullptr;
    const size_t ncode = size_t(strata_positions(cap)) * c.nkv * words;
    uint32_t *dkq = dev<uint32_t>(ncode), *dvq = dev<uint32_t>(ncode);
    __half2 *dkqs = dev<__half2>(size_t(cap) * c.nkv), *dvqs = dev<__half2>(size_t(cap) * c.nkv);
    KvRef kv{dK, dV, dKs, dVs, dkq, dvq, dkqs, dvqs, c.bits, words, 0};

    float *dq_in = up(q_all), *dk_in = up(k_all), *dv_in = up(v_all), *dr_in = up(r_all);
    float *d_qcw = up(q_cw), *d_rcw = up(r_cw), *d_rb = up(rel_bias), *d_sink = up(sink), *d_gate = up(gate);
    float* dq_out = dev<float>(size_t(total) * q_dim);
    float* dr_out = dev<float>(size_t(total) * c.nh * c.d_rel);
    DevParams* P0 = params(0, 0);
    rel_attn_prep(dq_in, q_dim, dk_in, kv_dim, dv_in, kv_dim, dr_in, c.nh * c.d_rel, d_qcw, d_rcw, qk_clip, rel_clip,
                  v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd, c.d_rel, total, P0, kPosPosition, false, dq_out,
                  dr_out, kv, 0);
    CK(cudaDeviceSynchronize());
    // The low-bit copy on the normal grid as well (option strata_grid), in buffers of its own: steps 2 to 6 read kv's,
    // on the range grid.
    KvRef normal = kv;
    normal.grid = 1;
    normal.kq = dev<uint32_t>(ncode);
    normal.vq = dev<uint32_t>(ncode);
    normal.kqs = dev<__half2>(size_t(cap) * c.nkv);
    normal.vqs = dev<__half2>(size_t(cap) * c.nkv);
    rel_attn_prep(dq_in, q_dim, dk_in, kv_dim, dv_in, kv_dim, dr_in, c.nh * c.d_rel, d_qcw, d_rcw, qk_clip, rel_clip,
                  v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd, c.d_rel, total, P0, kPosPosition, false, dq_out,
                  dr_out, normal, 0);
    CK(cudaDeviceSynchronize());
    const KvRef on_grid[2] = {kv, normal};

    // 1. A prompt pass's Strata writes through a staging whose first word is position 16's group's (strata_base =
    //    16): the words and grids of the pass's positions are the direct writes', and the staging's other words stay
    //    as they were (a layer flushes whole groups of 16 positions: what the staging holds for the positions a pass
    //    does not write goes home with them).  A pass of a whole group, one that starts and ends inside groups and
    //    one of fewer than 16 rows across a group's end; the block prep and, at head dim 128, the warp prep (option
    //    attn_prep_warp: from 16 rows its 16-position tiles, below that a warp a (row, head)).  Both grids.
    for (const KvRef& gkv : on_grid) {
      const std::string gtag = tag + (gkv.grid ? " normal grid" : " range grid");
      std::vector<uint32_t> kq_all(ncode), vq_all(ncode);
      std::vector<__half2> kqs_all(size_t(cap) * c.nkv), vqs_all(size_t(cap) * c.nkv);
      CK(cuda_copy(kq_all.data(), gkv.kq, ncode * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(vq_all.data(), gkv.vq, ncode * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(kqs_all.data(), gkv.kqs, kqs_all.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(vqs_all.data(), gkv.vqs, vqs_all.size() * 4, cudaMemcpyDeviceToHost));
      const StrataLayout SL(c.hd, c.bits);
      const int base = 16;
      const size_t woff = strata_words_at(base, 0, c.nkv, words), goff = size_t(base) * c.nkv;
      struct StagedPass {
        int first, rows;
      };
      for (const StagedPass sp : {StagedPass{16, 16}, StagedPass{21, 20}, StagedPass{29, 7}}) {
        const int lead = sp.first - base, groups = (lead + sp.rows + 15) / 16;
        const size_t sw = size_t(groups) * 16 * c.nkv * words, sg = size_t(lead + sp.rows) * c.nkv;
        KvRef staged = gkv;
        staged.kq = dev<uint32_t>(sw);
        staged.vq = dev<uint32_t>(sw);
        staged.kqs = dev<__half2>(sg);
        staged.vqs = dev<__half2>(sg);
        // The staging's words and grids that belong to the pass's positions.
        std::vector<char> own_k(sw, 0), own_v(sw, 0), own_g(sg, 0);
        for (int at = lead; at < lead + sp.rows; ++at)
          for (int kh = 0; kh < c.nkv; ++kh) {
            const size_t first_word = strata_words_at(at, kh, c.nkv, words);
            const int p16 = at & 15;
            own_g[size_t(at) * c.nkv + kh] = 1;
            for (int w = 0; w < words; ++w) {
              own_k[first_word + (w < SL.kwords() ? SL.k_index(p16, w) : w * 16 + p16)] = 1;
              own_v[first_word + (w < SL.vwords() ? SL.v_index(p16, w) : w * 16 + p16)] = 1;
            }
          }
        DevParams* Pb = params(sp.first, 0);
        auto pass = [&](bool warp) {
          CK(cudaMemset(staged.kq, 0xcd, sw * sizeof(uint32_t)));
          CK(cudaMemset(staged.vq, 0xcd, sw * sizeof(uint32_t)));
          CK(cudaMemset(staged.kqs, 0xcd, sg * sizeof(__half2)));
          CK(cudaMemset(staged.vqs, 0xcd, sg * sizeof(__half2)));
          rel_attn_prep(dq_in + size_t(sp.first) * q_dim, q_dim, dk_in + size_t(sp.first) * kv_dim, kv_dim,
                        dv_in + size_t(sp.first) * kv_dim, kv_dim, dr_in + size_t(sp.first) * c.nh * c.d_rel,
                        c.nh * c.d_rel, d_qcw, d_rcw, qk_clip, rel_clip, v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd,
                        c.d_rel, sp.rows, Pb, kPosPosition, false, dq_out + size_t(sp.first) * q_dim,
                        dr_out + size_t(sp.first) * c.nh * c.d_rel, staged, 0, 0, base, nullptr, warp);
          CK(cudaDeviceSynchronize());
          std::vector<uint32_t> skq(sw), svq(sw), skqs(sg), svqs(sg);  // a grid's two binary16 values as one word
          CK(cuda_copy(skq.data(), staged.kq, sw * 4, cudaMemcpyDeviceToHost));
          CK(cuda_copy(svq.data(), staged.vq, sw * 4, cudaMemcpyDeviceToHost));
          CK(cuda_copy(skqs.data(), staged.kqs, sg * 4, cudaMemcpyDeviceToHost));
          CK(cuda_copy(svqs.data(), staged.vqs, sg * 4, cudaMemcpyDeviceToHost));
          size_t differ = 0, touched = 0;
          auto hold = [&](bool own, uint32_t got, uint32_t direct) {
            if (own) differ += got != direct;
            else touched += got != 0xcdcdcdcdu;
          };
          for (size_t i = 0; i < sw; ++i) {
            hold(own_k[i], skq[i], kq_all[woff + i]);
            hold(own_v[i], svq[i], vq_all[woff + i]);
          }
          for (size_t i = 0; i < sg; ++i) {
            uint32_t gk, gv;
            std::memcpy(&gk, &kqs_all[goff + i], 4);
            std::memcpy(&gv, &vqs_all[goff + i], 4);
            hold(own_g[i], skqs[i], gk);
            hold(own_g[i], svqs[i], gv);
          }
          const bool eq = differ == 0 && touched == 0;
          std::printf("  %-4s rel_attn_prep %sstrata_base=16 staged==direct, positions [%d, %d) (%s)",
                      eq ? "ok" : "FAIL", warp ? "attn_prep_warp " : "", sp.first, sp.first + sp.rows, gtag.c_str());
          if (!eq) std::printf(": %zu of the pass's words and grids differ, %zu others touched", differ, touched);
          std::printf("\n");
          if (!eq) ++g_fail;
        };
        pass(false);
        if (c.hd == 128) pass(true);
        cudaFree(Pb);
        cudaFree(staged.kq);
        cudaFree(staged.vq);
        cudaFree(staged.kqs);
        cudaFree(staged.vqs);
      }
    }
    // 1b. Option attn_prep_warp (head dim 128) writes the block prep's low-bit copy: every word of codes and every
    //     grid, with the K/V cache, its scales, q and r, each from buffers filled alike first so that a value either
    //     failed to write shows; in one pass (its 16-position tiles) and in passes of 15 rows (a warp a (row, head)).
    //     And at every head dim the copy is the one materialize_strata_from_kv makes from that cache alone: the codes
    //     come from the values the cache holds (binary16, or FP8 times its scale), not from the float32 values before
    //     them.  Both grids; the buffers end as they were.
    for (const KvRef& gkv : on_grid) {
      const std::string gtag = tag + (gkv.grid ? " normal grid" : " range grid");
      const size_t kv_bytes = nv * (c.fp8 ? 1 : 2), ngrid = size_t(cap) * c.nkv;
      const size_t q_bytes = size_t(total) * q_dim * 4, r_bytes = size_t(total) * c.nh * c.d_rel * 4;
      struct Buf {
        void* p;
        size_t bytes;
        int fill;
      };
      std::vector<Buf> bufs = {{gkv.kq, ncode * 4, 0xcd},
                               {gkv.vq, ncode * 4, 0xcd},
                               {gkv.kqs, ngrid * sizeof(__half2), 0xcd},
                               {gkv.vqs, ngrid * sizeof(__half2), 0xcd},
                               {dK, kv_bytes, 0x7b},
                               {dV, kv_bytes, 0x7b},
                               {dq_out, q_bytes, 0xff},
                               {dr_out, r_bytes, 0xff}};
      if (c.fp8) {
        bufs.push_back({dKs, ngrid * 4, 0xff});
        bufs.push_back({dVs, ngrid * 4, 0xff});
      }
      auto take = [](const std::vector<Buf>& from) {
        std::vector<uint8_t> all;
        for (const Buf& b : from) {
          const size_t at = all.size();
          all.resize(at + b.bytes);
          CK(cuda_copy(all.data() + at, b.p, b.bytes, cudaMemcpyDeviceToHost));
        }
        return all;
      };
      auto shot = [&](bool warp, int rows) {  // every position, in passes of `rows` (pos_add: a pass's first)
        for (const Buf& b : bufs) CK(cudaMemset(b.p, b.fill, b.bytes));
        for (int first = 0; first < total; first += rows)
          rel_attn_prep(dq_in + size_t(first) * q_dim, q_dim, dk_in + size_t(first) * kv_dim, kv_dim,
                        dv_in + size_t(first) * kv_dim, kv_dim, dr_in + size_t(first) * c.nh * c.d_rel,
                        c.nh * c.d_rel, d_qcw, d_rcw, qk_clip, rel_clip, v_eps, log_floor, log_alpha, c.nh, c.nkv, c.hd,
                        c.d_rel, std::min(rows, total - first), P0, kPosPosition, false, dq_out + size_t(first) * q_dim,
                        dr_out + size_t(first) * c.nh * c.d_rel, gkv, 0, first, 0, nullptr, warp);
        CK(cudaDeviceSynchronize());
        return take(bufs);
      };
      // How many of the first n bytes of two takes differ, and the first that does.
      auto differ = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t n, size_t& first) {
        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i)
          if (a[i] != b[i] && !diffs++) first = i;
        return diffs;
      };
      CK(cudaDeviceSynchronize());
      const std::vector<uint8_t> before = take(bufs), block = shot(false, total);
      {  // the lazy copy, in buffers of its own filled as the eager copy's (bufs' first four) were
        KvRef lazy = gkv;
        lazy.kq = dev<uint32_t>(ncode);
        lazy.vq = dev<uint32_t>(ncode);
        lazy.kqs = dev<__half2>(ngrid);
        lazy.vqs = dev<__half2>(ngrid);
        const std::vector<Buf> lazy_bufs = {{lazy.kq, ncode * 4, 0xcd},
                                            {lazy.vq, ncode * 4, 0xcd},
                                            {lazy.kqs, ngrid * sizeof(__half2), 0xcd},
                                            {lazy.vqs, ngrid * sizeof(__half2), 0xcd}};
        for (const Buf& b : lazy_bufs) CK(cudaMemset(b.p, b.fill, b.bytes));
        materialize_strata_from_kv(lazy, c.nkv, c.hd, 0, total, 0);
        CK(cudaDeviceSynchronize());
        const std::vector<uint8_t> got = take(lazy_bufs);
        size_t first_diff = 0;
        const size_t diffs = differ(got, block, got.size(), first_diff);
        std::printf("  %-4s materialize_strata_from_kv == rel_attn_prep's copy (%s): %d positions' words and grids",
                    diffs ? "FAIL" : "ok", gtag.c_str(), total);
        if (diffs) std::printf(": %zu bytes differ, the first at %zu of %zu", diffs, first_diff, got.size());
        std::printf("\n");
        g_fail += diffs != 0;
        for (const Buf& b : lazy_bufs) cudaFree(b.p);
      }
      if (c.hd == 128)
        for (const int rows : {total, 15}) {
          const std::vector<uint8_t> warp = shot(true, rows);
          size_t first_diff = 0;
          const size_t diffs = differ(block, warp, block.size(), first_diff);
          std::printf("  %-4s rel_attn_prep attn_prep_warp == block prep (%s, passes of %d rows): %d positions' "
                      "low-bit copy (words, grids), K/V cache%s, q, r",
                      diffs ? "FAIL" : "ok", gtag.c_str(), rows, total, c.fp8 ? " and scales" : "");
          if (diffs) std::printf(": %zu bytes differ, the first at %zu of %zu", diffs, first_diff, block.size());
          std::printf("\n");
          g_fail += diffs != 0;
        }
      size_t at = 0;
      for (const Buf& b : bufs) {
        CK(cuda_copy(b.p, before.data() + at, b.bytes, cudaMemcpyHostToDevice));
        at += b.bytes;
      }
    }
    cudaFree(normal.kq);
    cudaFree(normal.vq);
    cudaFree(normal.kqs);
    cudaFree(normal.vqs);

    // 2. rel_bias_table vs float64 dot product.
    float* d_btab = dev<float>(size_t(c.rows) * c.nh * c.rel_extent);
    rel_bias_table(dr_out + size_t(c.ctx) * c.nh * c.d_rel, d_rb, c.nh, c.d_rel, c.rel_extent, c.rows, d_btab, 0);
    Vec got_bt = down(d_btab, size_t(c.rows) * c.nh * c.rel_extent);
    Vec rq_h = down(dr_out + size_t(c.ctx) * c.nh * c.d_rel, size_t(c.rows) * c.nh * c.d_rel);
    Vec want_bt(got_bt.size(), 0.0);
    for (int r = 0; r < c.rows; ++r)
      for (int h = 0; h < c.nh; ++h)
        for (int dist = 0; dist < c.rel_extent; ++dist) {
          double acc = 0.0;
          for (int m = 0; m < c.d_rel; ++m)
            acc += rel_bias[size_t(dist) * c.d_rel + m] * rq_h[(size_t(r) * c.nh + h) * c.d_rel + m];
          want_bt[(size_t(r) * c.nh + h) * c.rel_extent + dist] = acc;
        }
    expect("rel_bias_table " + tag, got_bt, want_bt, 1e-5);

    // Prepare exact float64 reference attend_rel over the stored cache (binary16 or FP8).
    Vec Kr(nv), Vr(nv);
    if (c.fp8) {
      std::vector<uint8_t> hk(nv), hv(nv);
      Vec hks = down(dKs, size_t(cap) * c.nkv), hvs = down(dVs, size_t(cap) * c.nkv);
      CK(cuda_copy(hk.data(), dK, nv, cudaMemcpyDeviceToHost));
      CK(cuda_copy(hv.data(), dV, nv, cudaMemcpyDeviceToHost));
      for (int p = 0; p < total; ++p)
        for (int kh = 0; kh < c.nkv; ++kh) {
          const double ks = hks[size_t(p) * c.nkv + kh], vs = hvs[size_t(p) * c.nkv + kh];
          for (int d = 0; d < c.hd; ++d) {
            const size_t idx = (size_t(p) * c.nkv + kh) * c.hd + d;
            Kr[idx] = double(ops::e4m3_to_double(hk[idx])) * ks;
            Vr[idx] = double(ops::e4m3_to_double(hv[idx])) * vs;
          }
        }
    } else {
      Kr = down_f16(static_cast<kv16*>(dK), nv);
      Vr = down_f16(static_cast<kv16*>(dV), nv);
    }
    Vec q_h = down(dq_out + size_t(c.ctx) * q_dim, size_t(c.rows) * q_dim);
    Vec want_exact(size_t(c.rows) * q_dim, 0.0);
    for (int r = 0; r < c.rows; ++r)
      for (int h = 0; h < c.nh; ++h)
        ops::attend_rel(&q_h[(size_t(r) * c.nh + h) * c.hd], &rq_h[(size_t(r) * c.nh + h) * c.d_rel], Kr.data(),
                        Vr.data(), rel_bias.data(), sink[size_t(r) * c.nh + h], c.ctx + r, 0, c.nkv, c.hd, c.d_rel,
                        c.rel_extent, h / (c.nh / c.nkv), scale, &want_exact[(size_t(r) * c.nh + h) * c.hd]);
    for (size_t i = 0; i < want_exact.size(); ++i) want_exact[i] *= ops::sigmoid(gate[i]);

    // Allocate StrataScratch.
    StrataScratch sc{};
    sc.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
    sc.sel_stride = (cap + 1) / 2;
    sc.chunks = 2;
    sc.lse = dev<__half>(size_t(c.rows) * c.nh * sc.lse_stride);
    sc.cand = dev<int>(size_t(c.rows) * c.nkv * sc.chunks * sc.sel_stride);
    sc.cand_key = dev<uint32_t>(size_t(c.rows) * c.nkv * sc.chunks * sc.sel_stride);
    sc.cand_n = dev<int>(size_t(c.rows) * c.nkv * sc.chunks);
    sc.sel = dev<int>(size_t(c.rows) * c.nkv * sc.sel_stride);
    sc.sel_n = dev<int>(size_t(c.rows) * c.nkv);
    sc.qr = dev<float>(size_t(c.rows) * c.nh * c.hd);
    sc.delta = dev<float>(size_t(c.rows) * c.nkv * kStrataSlices * (2 * size_t(c.nh / c.nkv * c.hd) + 8));

    float* d_part = dev<float>(attention_partial_floats(c.rows, c.nh, c.hd, slots));
    float* d_out = dev<float>(size_t(c.rows) * q_dim);
    DevParams* P = params(c.ctx, 0);
    const RelStrata rel{d_btab, c.rel_extent, d_sink, c.nh};

    // 3. Every pair refined (how.least = 100000) == exact attend_rel float64 ref (both MMA and cores scan).
    sc.how = {16, 100000, 16, 0};
    for (bool mma : {true, false}) {
      if (!mma && !kEveryKernel) continue;  // strata_scan=cores
      KernelOptions kopt{};
      kopt.strata_mma = mma;
      Launch L = TL;
      L.opt = &kopt;
      attention_strata(dq_out + size_t(c.ctx) * q_dim, kv, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P, d_gate,
                       q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
      expect(std::string("rel_strata all-refined ") + (mma ? "mma " : "cores ") + tag,
             down(d_out, size_t(c.rows) * q_dim), want_exact, 6e-3);
    }

    // 4. Partial refinement: Gate 4 bit-identity (R=1 vs R=rows) + FP8 hot-cache bit-identity.
    sc.how = {8, 4, 16, 64};
    for (bool mma : {true, false}) {
      if (!mma && !kEveryKernel) continue;  // strata_scan=cores
      KernelOptions kopt{};
      kopt.strata_mma = mma;
      Launch L = TL;
      L.opt = &kopt;
      attention_strata(dq_out + size_t(c.ctx) * q_dim, kv, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P, d_gate,
                       q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
      Vec multi = down(d_out, size_t(c.rows) * q_dim);
      for (int rr : {0, c.rows - 1}) {
        DevParams* P1 = params(c.ctx + rr, 0);
        float* d_o1 = dev<float>(size_t(q_dim));
        const RelStrata rel1{d_btab + size_t(rr) * c.nh * c.rel_extent, c.rel_extent, d_sink + size_t(rr) * c.nh, c.nh};
        attention_strata(dq_out + size_t(c.ctx + rr) * q_dim, kv, sc, c.nh, c.nkv, c.hd, 1, float(scale), P1,
                         d_gate + size_t(rr) * q_dim, q_dim, d_o1, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel1);
        Vec got1 = down(d_o1, size_t(q_dim));
        Vec slice(multi.begin() + ptrdiff_t(rr) * q_dim, multi.begin() + ptrdiff_t(rr + 1) * q_dim);
        expect_bits(std::string("rel_strata R=1 vs multi r=") + std::to_string(rr) + (mma ? " mma " : " cores ") + tag,
                    got1, slice);
        cudaFree(P1);
        cudaFree(d_o1);
      }

      if (c.fp8 && mma) {
        KvRef hkv = kv;
        hkv.hot_bits = 7;  // 128 slots per KV head
        hkv.host_from = 0;
        const size_t htags = size_t(c.nkv) << hkv.hot_bits;
        hkv.hot_tag = dev<int32_t>(htags);
        hkv.hot_claim = dev<int32_t>(htags);
        hkv.hot = dev<uint8_t>(htags * 4 * size_t(c.hd));
        hkv.hot_scale = dev<float>(htags * 4);
        std::vector<int32_t> neg1(htags, -1), freev(htags, kHotFree);
        CK(cuda_copy(hkv.hot_tag, neg1.data(), htags * 4, cudaMemcpyHostToDevice));
        CK(cuda_copy(hkv.hot_claim, freev.data(), htags * 4, cudaMemcpyHostToDevice));
        // Cold pass (claims & fills hot cache), then warm pass (reads from hot cache).
        attention_strata(dq_out + size_t(c.ctx) * q_dim, hkv, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P, d_gate,
                         q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
        Vec cold = down(d_out, size_t(c.rows) * q_dim);
        attention_strata(dq_out + size_t(c.ctx) * q_dim, hkv, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P, d_gate,
                         q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
        Vec warm = down(d_out, size_t(c.rows) * q_dim);
        expect_bits("rel_strata fp8 hot-cache cold==uncached " + tag, cold, multi);
        expect_bits("rel_strata fp8 hot-cache warm==uncached " + tag, warm, multi);
        cudaFree(hkv.hot_tag);
        cudaFree(hkv.hot_claim);
        cudaFree(hkv.hot);
        cudaFree(hkv.hot_scale);
      }
    }

    // 5. A copy in host memory read in chunks of the scan's splits (the copy ring, StrataChunks), its pairs' codes
    //    refined from the home in page-locked host memory: the copy whole's bits, both scans.
    {
      KvRef home = kv;
      home.kq = host_mapped(dkq, ncode);
      home.vq = host_mapped(dvq, ncode);
      home.kqs = host_mapped(dkqs, size_t(cap) * c.nkv);
      home.vqs = host_mapped(dvqs, size_t(cap) * c.nkv);
      for (bool mma : {true, false}) {
        if (!mma && !kEveryKernel) continue;  // strata_scan=cores
        KernelOptions kopt{};
        kopt.strata_mma = mma;
        Launch L = TL;
        L.opt = &kopt;
        attention_strata(dq_out + size_t(c.ctx) * q_dim, kv, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P, d_gate,
                         q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
        const Vec whole = down(d_out, size_t(c.rows) * q_dim);
        const int splits = strata_scan_splits(slots, mma);
        for (int n : {2, 8, 32}) {
          if (n > splits) continue;
          const StrataChunks chunks = chunked_copy(kv, c.nkv, cap, words, c.ctx, c.rows, splits, n, TL.st);
          attention_strata(dq_out + size_t(c.ctx) * q_dim, home, sc, c.nh, c.nkv, c.hd, c.rows, float(scale), P,
                           d_gate, q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel, &chunks);
          expect_bits(std::string("rel_strata, a copy in ") + std::to_string(n) + " chunks == whole" +
                          (mma ? " mma " : " cores ") + tag,
                      down(d_out, size_t(c.rows) * q_dim), whole);
        }
      }
      for (const void* h : {static_cast<const void*>(home.kq), static_cast<const void*>(home.vq),
                            static_cast<const void*>(home.kqs), static_cast<const void*>(home.vqs)})
        CK(cudaFreeHost(const_cast<void*>(h)));
    }

    // 6. The scan of the rows' columns on the CTA-packed kernel (2 bits: strata_cta2) and a warp each: the same bits,
    //    at every row count a round has up to the case's (the first rows of its round).
    for (const int rows : {1, 2, 3, 4, 6, 8, 16}) {
      if (rows > c.rows) break;
      Vec out[2];
      for (bool cta2 : {false, true}) {
        KernelOptions kopt{};
        kopt.strata_cta2 = cta2;
        Launch L = TL;
        L.opt = &kopt;
        attention_strata(dq_out + size_t(c.ctx) * q_dim, kv, sc, c.nh, c.nkv, c.hd, rows, float(scale), P, d_gate,
                         q_dim, d_out, q_dim, d_part, slots, L, 0, nullptr, nullptr, rel);
        out[cta2] = down(d_out, size_t(rows) * q_dim);
      }
      expect_bits("rel_strata CTA-packed == a warp each, " + std::to_string(rows) + " rows " + tag, out[1], out[0]);
    }

    cudaFree(P0);
    cudaFree(P);
    cudaFree(dK);
    cudaFree(dV);
    if (dKs) cudaFree(dKs);
    if (dVs) cudaFree(dVs);
    cudaFree(dkq);
    cudaFree(dvq);
    cudaFree(dkqs);
    cudaFree(dvqs);
    cudaFree(dq_in);
    cudaFree(dk_in);
    cudaFree(dv_in);
    cudaFree(dr_in);
    cudaFree(d_qcw);
    cudaFree(d_rcw);
    cudaFree(d_rb);
    cudaFree(d_sink);
    cudaFree(d_gate);
    cudaFree(dq_out);
    cudaFree(dr_out);
    cudaFree(d_btab);
    cudaFree(sc.lse);
    cudaFree(sc.cand);
    cudaFree(sc.cand_key);
    cudaFree(sc.cand_n);
    cudaFree(sc.sel);
    cudaFree(sc.sel_n);
    cudaFree(sc.qr);
    cudaFree(sc.delta);
    cudaFree(d_part);
    cudaFree(d_out);
  }
}

void test_inkling2_moe_norm() {
  for (int n : {2304, 5248}) {
    const int rows = n == 2304 ? 8 : 19;  // both spread and one-CTA-per-row generic RMSNorm
    const int ldx = n + 3, ldy = n == 2304 ? n : n + 5;
    const float offset = n == 2304 ? 0.f : 1.f, eps = n == 2304 ? 1e-6f : 0.f;
    seed("inkling2_moe_norm", n);
    Vec x = randv(size_t(rows) * ldx), w = randv(n, 0.5);
    for (double& v : x) v = float(v);
    for (double& v : w) v = float(v);
    // A zero group, and exact halfway values on the unit-RMS row with zero epsilon.
    std::fill_n(w.begin(), 32, -offset);
    std::fill_n(x.begin(), n, 1.);
    w[32] = 127.f - offset;
    w[33] = 0.5f - offset;
    w[34] = -1.5f - offset;
    const size_t elems = size_t(rows) * n;
    float *dx = up(x), *dw = up(w), *y = dev<float>(size_t(rows) * ldy), *y_ref = dev<float>(size_t(rows) * ldy);
    MoeScratch sc{};
    sc.q8_a = dev<int8_t>(elems);
    sc.q8_d = dev<float>(elems / 32);
    sc.q8_s = dev<float>(elems / 16);
    auto read_q8 = [&](size_t count) {
      Q8Rows h;
      h.q.resize(count);
      h.d.resize(count / 32);
      h.sums.resize(count / 16);
      CK(cuda_copy(h.q.data(), sc.q8_a, count, cudaMemcpyDeviceToHost));
      CK(cuda_copy(h.d.data(), sc.q8_d, h.d.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(h.sums.data(), sc.q8_s, h.sums.size() * sizeof(float), cudaMemcpyDeviceToHost));
      return h;
    };
    rmsnorm(dx, ldx, dw, offset, eps, y_ref, ldy, rows, n, 0);
    const Vec generic = down(y_ref, size_t(rows) * ldy);
    Vec ref(generic.size(), 0.);
    for (int r = 0; r < rows; ++r)
      ops::rmsnorm(x.data() + size_t(r) * ldx, w.data(), n, eps, offset, ref.data() + size_t(r) * ldy);
    for (bool mins : {false, true}) {
      // Leave a nonzero sentinel where a type without minima must skip the sums.
      CK(cudaMemset(sc.q8_s, 0x55, elems / 16 * sizeof(float)));
      moe_stage_q8(y_ref, ldy, n, rows, sc, mins, 0);
      const Q8Rows staged = read_q8(elems);
      for (int nr : {1, rows}) {
        const int first = nr == 1 ? rows / 2 : 0;
        const size_t at = size_t(first) * n, count = size_t(nr) * n, row_at = size_t(first) * ldy;
        CK(cudaMemset(y, 0, size_t(nr) * ldy * sizeof(float)));
        CK(cudaMemset(sc.q8_a, 0x80, count));
        CK(cudaMemset(sc.q8_d, 0xcd, count / 32 * sizeof(float)));
        CK(cudaMemset(sc.q8_s, mins ? 0xcd : 0x55, count / 16 * sizeof(float)));
        rmsnorm_moe_q8(dx + size_t(first) * ldx, ldx, dw, offset, eps, y, ldy, nr, n, sc, mins, 0);
        const Vec got = down(y, size_t(nr) * ldy);
        const std::string tag = " H=" + std::to_string(n) + " R=" + std::to_string(nr) + (mins ? " mins" : "");
        expect("MoE router norm vs float64" + tag, got, Vec(ref.begin() + row_at, ref.begin() + row_at + got.size()),
               1e-5);
        expect_bits("MoE router norm vs rmsnorm" + tag, got,
                    Vec(generic.begin() + row_at, generic.begin() + row_at + got.size()));
        const Q8Rows fused = read_q8(count);
        const bool same = std::equal(fused.q.begin(), fused.q.end(), staged.q.begin() + at) &&
                          !std::memcmp(fused.d.data(), staged.d.data() + at / 32, fused.d.size() * sizeof(float)) &&
                          !std::memcmp(fused.sums.data(), staged.sums.data() + at / 16, fused.sums.size() * sizeof(float));
        std::printf("  %-4s MoE norm Q8 bytes, scales and sums vs separate stage%s\n", same ? "ok" : "FAIL", tag.c_str());
        g_fail += !same;

        // Reference quantization uses the norm's float32 result on each side of a rounding boundary.
        std::vector<int8_t> q(count);
        std::vector<float> d(count / 32), sums(count / 16);
        for (int r = 0; r < nr; ++r)
          ops::round_q8(got.data() + size_t(r) * ldy, n, q.data() + size_t(r) * n, d.data() + size_t(r) * (n / 32));
        for (size_t h = 0; h < sums.size(); ++h) {
          int sum = 0;
          for (int i = 0; i < 16; ++i) sum += q[h * 16 + i];
          sums[h] = d[h / 2] * float(sum);
        }
        const bool rounded = q == fused.q && !std::memcmp(d.data(), fused.d.data(), d.size() * sizeof(float)) &&
                             (!mins || !std::memcmp(sums.data(), fused.sums.data(), sums.size() * sizeof(float)));
        std::printf("  %-4s MoE norm Q8 vs round_q8%s\n", rounded ? "ok" : "FAIL", tag.c_str());
        g_fail += !rounded;
      }
    }
    for (void* p : std::initializer_list<void*>{dx, dw, y, y_ref, sc.q8_a, sc.q8_d, sc.q8_s}) CK(cudaFree(p));
  }
}

namespace {

// The rules of a fused gate|up and down GEMM's configuration (variants: moe_gate_up, moe_down) give every block type,
// at every row count and K a pass may have on dp4a, a configuration (full-warp or half-warp) reachable on every
// architecture whose cubin runs that table, and compiled in this build for every table this build's cubin runs.
void test_moe_gate_up_rules() {
  namespace t = tables;
  auto runs = [&](int bucket, int arch) { return t::bucket_runs(bucket, arch); };  // whether its cubin runs the table
  const int arch = compiled_arch();
  std::vector<int> k_probes = {128, 256, t::kMoeDownHalfMaxK, t::kMoeDownHalfMaxK + 1, 1152};
  for (int i = 0; i < t::kMoeDownCount; ++i) {
    const int km = t::kMoeDown[i].k_max;
    if (km > 0 && km < std::numeric_limits<int>::max()) {
      k_probes.push_back(km);
      k_probes.push_back(km + 1);
    }
  }
  std::sort(k_probes.begin(), k_probes.end());
  k_probes.erase(std::unique(k_probes.begin(), k_probes.end()), k_probes.end());
  int bad = 0;
  for (int tuning = -1; tuning < t::kSkuCount; ++tuning) {
    const int tbl_arch = tuning < 0 ? 0 : t::kSkuArch[tuning];
    const bool live = arch > 0 && gemm_tuning_compiled_for(tuning, arch);
    auto check_type = [&](int dtype, const char* name) {
      const int di = t::ggml_type_index(dtype);
      for (int rows = 1; rows <= 64; ++rows) {
        const int cfg = moe_gate_up_dp4a(tuning, dtype, rows);
        const int band = rows == 1 ? 0 : 1;
        for (int b = 0; b < t::kArchBucketCount; ++b) {
          if (!runs(b, tbl_arch)) continue;
          if ((di < 0 || cfg < 0 || cfg >= 32 || !(t::kReachMoeDp4a[b][band][di] & (1u << cfg))) && bad++ < 4)
            std::printf("  FAIL table %s, bucket %d, %s, %d rows: moe_dp4a configuration %d not reachable\n",
                        tuning < 0 ? "defaults" : t::kSkus[tuning].name, b, name, rows, cfg);
        }
        if (live && !moe_dp4a_compiled(dtype, cfg, true, rows, false) && bad++ < 4)
          std::printf("  FAIL table %s, %s, %d rows: moe_dp4a configuration %d not compiled on sm_%d\n",
                      tuning < 0 ? "defaults" : t::kSkus[tuning].name, name, rows, cfg, arch);
        for (int K : k_probes) {
          const int cfg_dn = moe_down_dp4a(tuning, dtype, rows, K);
          const int half_c = moe_down_half(tuning, dtype, rows, K);
          if (K > t::kMoeDownHalfMaxK && half_c != 0 && bad++ < 4)
            std::printf("  FAIL table %s, %s, %d rows, K=%d: moe_down_half returned %d above max K\n",
                        tuning < 0 ? "defaults" : t::kSkus[tuning].name, name, rows, K, half_c);
          for (int b = 0; b < t::kArchBucketCount; ++b) {
            if (!runs(b, tbl_arch)) continue;
            if ((di < 0 || cfg_dn < 0 || cfg_dn >= 32 || !(t::kReachMoeDownDp4a[b][band][di] & (1u << cfg_dn))) &&
                bad++ < 4)
              std::printf("  FAIL table %s, bucket %d, %s, %d rows, K=%d: moe_down configuration %d not reachable\n",
                          tuning < 0 ? "defaults" : t::kSkus[tuning].name, b, name, rows, K, cfg_dn);
            if (half_c > 0 &&
                (di < 0 || (half_c != 1 && half_c != 2 && half_c != 4) ||
                 !(t::kReachMoeDownHalf[b][band][di] & (1u << half_c))) &&
                bad++ < 4)
              std::printf("  FAIL table %s, bucket %d, %s, %d rows, K=%d: moe_down half C=%d not reachable\n",
                          tuning < 0 ? "defaults" : t::kSkus[tuning].name, b, name, rows, K, half_c);
          }
          if (live && !moe_dp4a_compiled(dtype, cfg_dn, false, rows, true) && bad++ < 4)
            std::printf("  FAIL table %s, %s, %d rows, K=%d: moe_down configuration %d not compiled on sm_%d\n",
                        tuning < 0 ? "defaults" : t::kSkus[tuning].name, name, rows, K, cfg_dn, arch);
          if (live && half_c > 0 && !moe_down_half_compiled(dtype, half_c, rows) && bad++ < 4)
            std::printf("  FAIL table %s, %s, %d rows, K=%d: moe_down half C=%d not compiled on sm_%d\n",
                        tuning < 0 ? "defaults" : t::kSkus[tuning].name, name, rows, K, half_c, arch);
        }
      }
    };
    for (const BlockType& bt : kBlockTypes) check_type(bt.dtype, bt.name);
    check_type(FLYX_DT_GGML_NVFP4, "NVFP4");
  }
  std::printf("  %-4s %-48s\n", bad ? "FAIL" : "ok", "MoE gate|up and down rules: compiled configurations");
  if (bad) ++g_fail;
}

void test_moe_dp4a_variants() {
  // 72 units: U=2 must refill its first slot for just eight lanes. Odd widths exercise the final
  // partially occupied warp and column group. Padding after each float32 output catches extra stores.
  constexpr int R = 16, E = 7, top_k = 2, K = 2304, I = 35, H = 37, ldx = K + 3;
  constexpr int ld_down = H + 5;
  seed("inkling2_moe_dp4a");
  std::vector<int> ids(R * top_k);
  for (int r = 0; r < R; ++r) {
    // Expert 0 occurs in every row, in alternating slots. Expert 1 occurs once, the rest in threes.
    ids[r * top_k + r % 2] = 0;
    ids[r * top_k + 1 - r % 2] = r == 0 ? 1 : 2 + (r - 1) / 3;
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* weights = up(randv(ids.size(), 0.5));
  float* scales = up({0.75, 0.125, 0.625, 1.5, 0.5, 0.25, 1.25});
  float* x = up(randv(size_t(R) * ldx, 0.125));
  float* down_x = up(randv(size_t(R) * top_k * ldx, 0.125));
  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = ids.size() * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  float* pairs_out = dev<float>(ids.size() * H);
  float* sum_out = dev<float>(size_t(R) * ld_down);

  for (int dtype : kMoeDp4aTypes) {
    seed("inkling2_moe_dp4a_weights", dtype);
    const bool nvfp4 = dtype == FLYX_DT_GGML_NVFP4;
    const char* name = nvfp4 ? "NVFP4" : block_type(dtype).name;
    auto matrix = [&](int cols) {
      ExpertMat w{};
      w.n_experts = E;
      w.N = cols;
      w.rs = scales;
      if (nvfp4) {
        const size_t n_q = size_t(E) * cols * (K / 2), n_s = size_t(E) * cols * (K / 16);
        std::vector<uint8_t> hq(n_q), hs(n_s);
        for (size_t i = 0; i < n_q; ++i) hq[i] = uint8_t(rng() & 0xFFu);
        for (size_t i = 0; i < n_s; ++i) hs[i] = uint8_t(rng() & 0xFFu);  // exercises all 256 e4m3 bytes incl. subnormals & 0x7F/0xFF
        uint8_t* dq = dev<uint8_t>(n_q);
        uint8_t* ds = dev<uint8_t>(n_s);
        CK(cuda_copy(dq, hq.data(), n_q, cudaMemcpyHostToDevice));
        CK(cuda_copy(ds, hs.data(), n_s, cudaMemcpyHostToDevice));
        w.q = dq;
        w.s = ds;
      } else {
        const BlockType& bt = block_type(dtype);
        w.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * cols * (K / flyx_block_values(dtype))), E * cols);
        w.blk.q8 = true;
      }
      return w;
    };
    const ExpertMat gu = matrix(2 * I), dn = matrix(H);
    KernelOptions base_opts{};
    if (nvfp4) base_opts.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    Launch base_launch = TL;
    base_launch.opt = &base_opts;
    auto check = [&](const char* op, bool fused_gate_up, bool is_down, int words_per_row, auto run) {
      float* alone = dev<float>(R * words_per_row);
      float* got = dev<float>(R * words_per_row);
      CK(cudaMemset(alone, 0xff, R * words_per_row * sizeof(float)));
      for (int r = 0; r < R; ++r) run(r, 1, base_launch, alone + r * words_per_row);
      KernelOptions options = base_opts;
      Launch launch = TL;
      launch.opt = &options;
      // -1: the rules; then every configuration this build compiles for the type, op and row band (a release build:
      // fused gate|up and down configs reached on this architecture, and the original tiles everywhere)
      for (int v = -1; v < kMoeDp4aConfigCount; ++v) {
        options.moe_dp4a = v;
        for (int rows : {1, 2, 4, 8, R}) {
          if (v >= 0 && !moe_dp4a_compiled(dtype, v, fused_gate_up, rows, is_down)) continue;
          const size_t words = size_t(rows) * words_per_row;
          CK(cudaMemset(got, 0xff, words * sizeof(float)));
          run(0, rows, launch, got);
          const std::string label = std::string("MoE ") + name + " " + op + " " + moe_dp4a_name(v) +
                                    " R=" + std::to_string(rows) + " vs default R=1";
          expect_device_bits(label, got, alone, words);
        }
      }
      CK(cudaFree(alone));
      CK(cudaFree(got));
    };

    for (bool fused : {false, true}) {
      const int ld = (fused ? I : 2 * I) + 5;
      check(fused ? "SiTU" : "gate|up", fused, false, top_k * ld, [&](int r, int rows, const Launch& L, float* out) {
        moe_gate_up(x + r * ldx, ldx, gu, eidx + r * top_k, rows, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, fused,
                    out, ld, &sc, L);
      });
    }
    // Two BF16 expert slots per row occupy exactly I 32-bit words, so this compares the stored BF16 bits directly.
    check("BF16 SiTU", true, false, I, [&](int r, int rows, const Launch& L, float* out) {
      moe_stage_q8(x + r * ldx, ldx, K, rows, sc, moe_q8_mins(gu), L.st);
      moe_gate_up(x + r * ldx, ldx, gu, eidx + r * top_k, rows, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true,
                  nullptr, I, &sc, L,
                  true, reinterpret_cast<bf16*>(out));
    });
    // Inspect individual projections as well: rounding in the weighted sum can hide a difference in a single expert.
    for (bool per_expert : {true, false}) {
      check(per_expert ? "down experts" : "down sum", false, true, per_expert ? top_k * H : ld_down,
            [&](int r, int rows, const Launch& L, float* out) {
              MoeScratch down_sc = sc;
              down_sc.down_buf = per_expert ? out : pairs_out;
              moe_down(down_x + r * top_k * ldx, ldx, dn, eidx + r * top_k, weights + r * top_k, rows, top_k, H, K,
                       per_expert ? sum_out : out, ld_down, false, &down_sc, L);
            });
    }
    for (const ExpertMat& w : {gu, dn}) {
      if (nvfp4) {
        CK(cudaFree(const_cast<uint8_t*>(w.q)));
        CK(cudaFree(const_cast<uint8_t*>(w.s)));
      } else {
        CK(cudaFree(const_cast<uint8_t*>(w.blk.data)));
        CK(cudaFree(const_cast<uint16_t*>(w.blk.scales)));
      }
    }
  }
  for (void* p : std::initializer_list<void*>{eidx, weights, scales, x, down_x, sc.pairs, sc.tasks, sc.n_tasks,
                                              sc.q8_a, sc.q8_d, sc.q8_s, pairs_out, sum_out})
    CK(cudaFree(p));
}

// The down projection's half-warp tile where K <= 512 (moe_blocks_impl.cuh k_moe_blocks_q8_dp4a_half: half a warp a
// column group of C in {1, 2, 4} outputs, 2*C/warp, the tree 1, 2, 4, 8 then + 0.f) across default 32-value
// tables-free types (Q8_0, NVFP4, IQ4_NL, Q4_0, Q5_0) and, with FLYX_TUNE_CANDIDATES=1, 256-value kMoeDp4aTypes
// (IQ3_XXS, Q4_K, IQ3_S, IQ2_S, IQ2_XXS, IQ2_XS): K = 512 (Qwen4-35B-A3B's I), 256 (and 128 for 32-value types),
// over H of 2048, 27 and 131 (a warp's column groups cut by H): in rounds of 1, 2, 4, 8 and 16 rows each pair's down
// row the bits it has alone (R = 1), those of full-warp (moe_down_half=off and every forced moe_dp4a config), those of
// every compiled half-warp C in {1, 2, 4} with both PDL_PRELOAD=false (grouped=0) and PDL_PRELOAD=true (grouped=4),
// and those of experts in groups (ExpertGroupTable), nothing written past the pairs' rows; against float64 on the
// 8-bit inputs.
void test_moe_down_half_warp() {
  constexpr int R = 16, E = 8, top_k = 2, G = 2, kMaxK = 768, kPad = 64;
  constexpr int M = R * top_k;
  seed("moe_down_half_warp");
  std::vector<int> ids(M);
  for (int r = 0; r < R; ++r) {  // expert 0 in every row (tasks of 4 rows), expert 1 once (nb 1), the rest in threes
    ids[r * top_k + r % 2] = 0;
    ids[r * top_k + 1 - r % 2] = r == 0 ? 1 : 2 + (r - 1) / 3;
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* ew = up(randv(ids.size(), 0.5));
  const Vec rs_h = {0.75, 0.125, 0.625, 1.5, 0.5, 0.25, 1.25, 0.875};
  float* rs = up(rs_h);
  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * kMaxK;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };

  struct HalfCase {
    int dtype;
    std::vector<int> ks;
    std::vector<int> hs;
  };
  const HalfCase cases[] = {
      {FLYX_DT_GGML_Q8_0, {768, 512, 256, 128}, {2048, 27, 131}},
      {FLYX_DT_GGML_NVFP4, {768, 512, 256, 128}, {2048, 27, 131}},
      {FLYX_DT_GGML_IQ4_NL, {512, 256, 128}, {2048, 27, 131}},
      {FLYX_DT_GGML_Q4_0, {512, 128}, {27, 131}},
      {FLYX_DT_GGML_Q5_0, {512, 128}, {27, 131}},
      {FLYX_DT_GGML_IQ3_XXS, {768, 512, 256}, {2048, 27, 131}},
      {FLYX_DT_GGML_Q4_K, {768, 512, 256}, {2048, 27, 131}},
      {FLYX_DT_GGML_IQ3_S, {512, 256}, {27, 131}},
      {FLYX_DT_GGML_IQ2_S, {512, 256}, {27, 131}},
      {FLYX_DT_GGML_IQ2_XXS, {512, 256}, {27, 131}},
      {FLYX_DT_GGML_IQ2_XS, {512, 256}, {27, 131}},
  };

  for (const HalfCase& hc : cases) {
    const int dtype = hc.dtype;
    bool any_half = false;
    for (int c : {1, 2, 4})
      for (int r : {1, 2})
        if (moe_down_half_compiled(dtype, c, r)) any_half = true;
    if (!any_half) continue;
    const bool nvfp4 = dtype == FLYX_DT_GGML_NVFP4;
    const char* name = nvfp4 ? "NVFP4" : block_type(dtype).name;
    KernelOptions base_opts = opts(TL);
    if (nvfp4) base_opts.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    for (const int K : hc.ks) {
      for (const int H : hc.hs) {
        if (K > tables::kMoeDownHalfMaxK && H != 131) continue;  // K > 512 fallback check on odd H = 131
        seed("moe_down_half_warp_weights", dtype, K, H);
        const int ld_act = K + 3;
        const size_t n_w = size_t(E) * H * K;
        Vec w_f64(n_w);
        ExpertMat dn{};
        dn.n_experts = E;
        dn.N = H;
        dn.rs = rs;
        size_t data_stride = 0, scales_stride = 0;  // an expert's bytes in each plane
        if (nvfp4) {
          std::vector<uint8_t> hq(n_w / 2), hs(n_w / 16);
          for (auto& b : hq) b = uint8_t(rng() & 0xFFu);
          for (auto& b : hs) {  // every e4m3 byte (subnormals too) but the NaNs
            do b = uint8_t(rng() & 0xFFu);
            while ((b & 0x7Fu) == 0x7Fu);
          }
          static constexpr double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
          for (size_t i = 0; i < n_w; ++i) {
            const uint32_t code = (hq[i / 2] >> (4 * (i & 1))) & 0xFu;
            w_f64[i] = (code & 8u ? -1 : 1) * kE2m1[code & 7u] * ops::e4m3_to_double(hs[i / 16]);
          }
          uint8_t* dq = dev<uint8_t>(hq.size());
          uint8_t* ds = dev<uint8_t>(hs.size());
          CK(cuda_copy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
          CK(cuda_copy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
          dn.q = dq;
          dn.s = ds;
          data_stride = size_t(H) * K / 2;
          scales_stride = size_t(H) * K / 16;
        } else {
          const BlockType& bt = block_type(dtype);
          const BlockLayout l = blocks_layout(dtype);
          const std::vector<uint8_t> raw = random_blocks(bt, n_w / size_t(l.values));
          for (size_t i = 0; i < n_w; ++i) w_f64[i] = ops::ggml::value(dtype, raw.data(), i);
          dn.blk = up_blocks(dtype, raw, E * H);
          dn.blk.q8 = true;
          data_stride = size_t(H) * K / l.values * l.stride;
          scales_stride = size_t(H) * K / l.values * l.scales * sizeof(uint16_t);
        }
        // The experts in E / G groups of G, each group a buffer of its own (data, scales, gains).
        const uint8_t* w_data = nvfp4 ? dn.q : dn.blk.data;
        const uint8_t* w_scales = nvfp4 ? dn.s : reinterpret_cast<const uint8_t*>(dn.blk.scales);
        const size_t scales_off = align256(G * data_stride), rs_off = align256(scales_off + G * scales_stride);
        const size_t group_bytes = align256(rs_off + G * sizeof(float));
        std::vector<const uint8_t*> bases(E / G);
        for (int g = 0; g < E / G; ++g) {
          uint8_t* b = dev<uint8_t>(group_bytes);
          CK(cuda_copy(b, w_data + size_t(g) * G * data_stride, G * data_stride, cudaMemcpyDeviceToDevice));
          if (scales_stride > 0)
            CK(cuda_copy(b + scales_off, w_scales + size_t(g) * G * scales_stride, G * scales_stride,
                         cudaMemcpyDeviceToDevice));
          CK(cuda_copy(b + rs_off, rs + g * G, G * sizeof(float), cudaMemcpyDeviceToDevice));
          bases[size_t(g)] = b;
        }
        const uint8_t** d_bases = dev<const uint8_t*>(bases.size());
        CK(cuda_copy(d_bases, bases.data(), bases.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        const ExpertGroupTable gt{d_bases, 0, scales_off, rs_off, G, 1};

        const Vec act_h = randv(size_t(M) * ld_act, 0.125);
        float* act = up(act_h);
        const size_t words = size_t(M) * H;
        float* pairs_out = dev<float>(words + kPad);
        float* sum_out = dev<float>(size_t(R) * H);
        // Each pair's down row (down_buf) from rows [r0, r0 + rows), the weighted sum aside; kPad words past them.
        auto run = [&](int r0, int rows, int cfg, int half_cfg, bool grouped, int grouped_in = 0) {
          KernelOptions o = base_opts;
          o.moe_dp4a = cfg;
          o.moe_down_half = half_cfg;
          Launch l = TL;
          l.opt = &o;
          MoeScratch s = sc;
          s.down_buf = pairs_out;
          const size_t n = size_t(rows) * top_k * H;
          CK(cudaMemset(pairs_out, 0xff, (n + kPad) * sizeof(float)));
          const size_t p0 = size_t(r0) * top_k;
          if (grouped) {
            if (!moe_grouped_dp4a_takes(dn, rows, top_k, K, &s, l)) return Vec{};
            moe_bank_down_grouped(act + p0 * ld_act, ld_act, dn, gt, eidx + p0, ew + p0, rows, top_k, H, K, sum_out, H,
                                  false, &s, l, nullptr, grouped_in);
          } else {
            moe_down(act + p0 * ld_act, ld_act, dn, eidx + p0, ew + p0, rows, top_k, H, K, sum_out, H, false, &s, l,
                     nullptr, grouped_in);
          }
          return down(pairs_out, n + kPad);
        };
        auto check_tail = [&](const Vec& got, size_t n, const std::string& label) {
          bool tail = got.size() == n + kPad;
          for (size_t i = n; tail && i < got.size(); ++i) tail = std::isnan(got[i]);
          if (!tail) {
            std::printf("  FAIL %-48s\n", (label + ": wrote past the rows").c_str());
            ++g_fail;
          }
          return tail;
        };
        std::vector<Vec> alone(R);
        for (int r = 0; r < R; ++r) alone[size_t(r)] = run(r, 1, -1, -1, false);
        // float64 on the 8-bit inputs: rs[e] sum_k w[e, n, k] x8[k].
        Vec want(words);
        for (int p = 0; p < M; ++p) {
          Vec x(static_cast<size_t>(K));
          for (int k = 0; k < K; ++k) x[size_t(k)] = double(float(act_h[size_t(p) * ld_act + k]));
          round_q8_inplace(x.data(), K);
          const int e = ids[size_t(p)];
          for (int n = 0; n < H; ++n) {
            const double* w = w_f64.data() + (size_t(e) * H + n) * K;
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += w[k] * x[size_t(k)];
            want[size_t(p) * H + n] = double(float(rs_h[size_t(e)])) * acc;
          }
        }
        const std::string tag = std::string("moe_down half-warp ") + name + " K=" + std::to_string(K) +
                                " H=" + std::to_string(H);
        for (const int rows : {1, 2, 4, 8, R}) {
          const size_t n = size_t(rows) * top_k * H;
          Vec each;
          for (int r = 0; r < rows; ++r)
            each.insert(each.end(), alone[size_t(r)].begin(), alone[size_t(r)].begin() + ptrdiff_t(top_k) * H);
          const Vec got = run(0, rows, -1, -1, false);
          const std::string rt = tag + " R=" + std::to_string(rows);
          const bool tail = check_tail(got, n, rt);
          std::printf("  %-4s %-48s\n", tail ? "ok" : "FAIL", (rt + ": nothing past the rows").c_str());
          const Vec rows_got(got.begin(), got.begin() + ptrdiff_t(n));
          expect_bits(rt + " == each row alone", rows_got, each);
          expect(rt + " vs float64", rows_got, Vec(want.begin(), want.begin() + ptrdiff_t(n)), 5e-5);
          // Full-warp explicit off switch (moe_down_half=off).
          const Vec off_got = run(0, rows, 0, 0, false);
          expect_bits(rt + " == full warp off", rows_got, Vec(off_got.begin(), off_got.begin() + ptrdiff_t(n)));
          // Default grouped (ExpertGroupTable, grouped_in=0 -> PDL_PRELOAD=false for rows > 1).
          const Vec grp = run(0, rows, -1, -1, true, 0);
          if (grp.empty()) {
            std::printf("  FAIL %-48s\n", (rt + ": grouped experts not taken").c_str());
            ++g_fail;
          } else {
            check_tail(grp, n, rt + " grouped");
            expect_bits(rt + " grouped (G=" + std::to_string(G) + ") == unified",
                        Vec(grp.begin(), grp.begin() + ptrdiff_t(n)), rows_got);
          }
          // Every compiled half-warp C in {1, 2, 4}: unified (grouped_in=0 -> PDL_PRELOAD=false for R>1;
          // grouped_in=4 -> PDL_PRELOAD=true reusing sc.tasks) and grouped (ExpertGroupTable + PDL_PRELOAD=true).
          // When K > 512, moe_down_half=1|2|4 cleanly falls back to full-warp with identical bits.
          for (const int c : {1, 2, 4}) {
            if (!moe_down_half_compiled(dtype, c, rows)) continue;
            const std::string ct = rt + " half=" + moe_down_half_name(c);
            const Vec h0 = run(0, rows, -1, c, false, 0);
            check_tail(h0, n, ct);
            expect_bits(ct + " == default", Vec(h0.begin(), h0.begin() + ptrdiff_t(n)), rows_got);
            if (rows > 1) {
              const Vec h_pdl = run(0, rows, -1, c, false, 4);
              check_tail(h_pdl, n, ct + " pdl");
              expect_bits(ct + " pdl == default", Vec(h_pdl.begin(), h_pdl.begin() + ptrdiff_t(n)), rows_got);
            }
            const Vec h_grp = run(0, rows, -1, c, true, rows > 1 ? 4 : 0);
            if (h_grp.empty()) {
              std::printf("  FAIL %-48s\n", (ct + ": grouped experts not taken").c_str());
              ++g_fail;
            } else {
              check_tail(h_grp, n, ct + " grouped");
              expect_bits(ct + " grouped (G=" + std::to_string(G) + ") == default",
                          Vec(h_grp.begin(), h_grp.begin() + ptrdiff_t(n)), rows_got);
            }
          }
          // The forced configurations keep the full-warp tile (moe_dp4a_tile): the same bits.
          for (int v = 0; v < kMoeDp4aConfigCount; ++v) {
            if (v == tables::kMoeDp4aOriginal || !moe_dp4a_compiled(dtype, v, false, rows, true)) continue;
            const Vec forced = run(0, rows, v, -1, false);
            expect_bits(rt + " == full warp " + moe_dp4a_name(v), rows_got,
                        Vec(forced.begin(), forced.begin() + ptrdiff_t(n)));
          }
        }
        for (const uint8_t* b : bases) CK(cudaFree(const_cast<uint8_t*>(b)));
        for (void* p : std::initializer_list<void*>{d_bases, act, pairs_out, sum_out}) CK(cudaFree(p));
        if (nvfp4) {
          CK(cudaFree(const_cast<uint8_t*>(dn.q)));
          CK(cudaFree(const_cast<uint8_t*>(dn.s)));
        } else {
          CK(cudaFree(const_cast<uint8_t*>(dn.blk.data)));
          if (dn.blk.scales) CK(cudaFree(const_cast<uint16_t*>(dn.blk.scales)));
        }
      }
    }
  }
  for (void* p : std::initializer_list<void*>{eidx, ew, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s})
    CK(cudaFree(p));
}

// NVFP4 q8 rounds: non-allocating streaming u16 scale loads (ldg_stream_u16), pure-register U=2 prefetch for R=1
// q8out (0 B dynamic SMEM) with U=1 bm=4 multi-row parity across R=1..16, separate gate/up with distinct per-expert
// gains, moe_route_counted(bm=4), and overlapped paged separate gather (with CUDA Graph capture/replay across
// base/residency flips).  Verifies 0-ULP bit-identity across R=1..16 and Gate 1 vs float64.
void test_nvfp4_moe_q8_mma_and_gather() {
  std::printf("nvfp4 moe q8 (u2 r1, ldg_stream_u16, q8out, paged separate gather)\n");
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
  auto make_nvfp4_host = [&](size_t rows_total, int K, std::vector<uint8_t>& hq, std::vector<uint8_t>& hs, Vec* f64) {
    const size_t n_w = rows_total * size_t(K);
    hq.resize(n_w / 2);
    hs.resize(n_w / 16);
    for (auto& b : hq) b = uint8_t(rng() & 0xFFu);
    for (auto& b : hs) {
      do b = uint8_t(rng() & 0xFFu);
      while ((b & 0x7Fu) == 0x7Fu);
    }
    if (f64) {
      static constexpr double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
      f64->resize(n_w);
      for (size_t i = 0; i < n_w; ++i) {
        const uint32_t code = (hq[i / 2] >> (4 * (i & 1))) & 0xFu;
        (*f64)[i] = (code & 8u ? -1.0 : 1.0) * kE2m1[code & 7u] * ops::e4m3_to_double(hs[i / 16]);
      }
    }
  };
  auto upload_u8 = [&](const std::vector<uint8_t>& h) {
    uint8_t* d = dev<uint8_t>(h.size());
    CK(cuda_copy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return d;
  };
  auto expect_dev_bytes = [&](const std::string& what, const void* got, const void* want, size_t nbytes) {
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> a(nbytes), b(nbytes);
    CK(cuda_copy(a.data(), got, nbytes, cudaMemcpyDeviceToHost));
    CK(cuda_copy(b.data(), want, nbytes, cudaMemcpyDeviceToHost));
    const bool ok = std::memcmp(a.data(), b.data(), nbytes) == 0;
    std::printf("  %-4s %-56s %s\n", ok ? "ok" : "FAIL", what.c_str(), ok ? "bit-identical" : "BIT MISMATCH");
    if (!ok) ++g_fail;
  };

  // Part 1: Pure-register bm=4 dp4a/q8out/dp4a_half (U=2 R=1, U=1 R>1, ldg_stream_u16) across realistic & non-pow2 shapes.
  // (2048, 512): Qwen4 / Inkling-2 (U=2 R=1 prefetch, dp4a_half down).
  // (2304, 352): non-pow2 H (72 units: U=2 odd tail) & non-pow2 I (11 units: partial half-warp).
  // (2816, 704): Gemma 4 shape (88 units, down K=704 > 512 -> full-warp dp4a).
  struct Shape {
    int H, I;
    bool check_f64;
    bool check_mins;
    bool check_route;
  };
  for (const Shape& sh : {Shape{2048, 512, true, true, true}, Shape{2304, 352, true, false, false},
                          Shape{2816, 704, false, false, false}}) {
    constexpr int E = 12, G = 4, top_k = 3, Rmax = 16, Mmax = Rmax * top_k;
    const int H = sh.H, I = sh.I;
    seed("nvfp4_moe_q8_mma", H, I);
    // Mixed multiplicities in one R=16 round: nb in {1, 2, 3, 5, 8, 16}, every row has 3 distinct experts.
    static constexpr int kThird[16] = {4, 5, 5, 6, 7, 7, 8, 8, 8, 9, 9, 9, 9, 9, 10, 10};
    std::vector<int> ids_h(Mmax);
    for (int r = 0; r < Rmax; ++r) {
      ids_h[r * top_k + (r % 3)] = 0;                                   // nb = 16
      ids_h[r * top_k + ((r + 1) % 3)] = r < 8 ? 1 : (r < 13 ? 2 : 3);  // nb = 8, 5, 3
      ids_h[r * top_k + ((r + 2) % 3)] = kThird[r];                     // nb = 1, 2, 1, 2, 3, 5, 2
    }
    int* eidx = dev<int>(Mmax);
    CK(cuda_copy(eidx, ids_h.data(), Mmax * sizeof(int), cudaMemcpyHostToDevice));
    const Vec x_h = randv(size_t(Rmax) * H, 0.005);
    const Vec ew_h = randv(Mmax, 0.5);
    const Vec rsg_h = {0.75, 0.5, 1.25, 0.625, 1.0, 0.875, 1.5, 0.25, 0.375, 1.125, 0.9375, 0.6875};
    const Vec rsu_h = {0.5, 1.125, 0.75, 0.875, 1.25, 0.625, 0.375, 1.5, 0.9375, 0.25, 1.0, 0.5625};
    const Vec rsd_h = {1.0, 0.625, 0.875, 1.25, 0.5, 0.75, 1.125, 0.9375, 0.375, 0.6875, 1.5, 0.25};
    float* x = up(x_h);
    float* ew = up(ew_h);
    float* d_rsg = up(rsg_h);
    float* d_rsu = up(rsu_h);
    float* d_rsd = up(rsd_h);

    std::vector<uint8_t> g_q, g_s, u_q, u_s, d_q, d_s;
    Vec g_f64, u_f64, d_f64;
    make_nvfp4_host(size_t(E) * I, H, g_q, g_s, sh.check_f64 ? &g_f64 : nullptr);
    make_nvfp4_host(size_t(E) * I, H, u_q, u_s, sh.check_f64 ? &u_f64 : nullptr);
    make_nvfp4_host(size_t(E) * H, I, d_q, d_s, sh.check_f64 ? &d_f64 : nullptr);
    // Stacked gate|up sharing rsg: per expert [I gate rows; I up rows].
    const size_t g_q_e = size_t(I) * (H / 2), g_s_e = size_t(I) * (H / 16);
    const size_t dn_q_e = size_t(H) * (I / 2), dn_s_e = size_t(H) * (I / 16);
    std::vector<uint8_t> gu_q(size_t(E) * 2 * g_q_e), gu_s(size_t(E) * 2 * g_s_e);
    for (int e = 0; e < E; ++e) {
      std::memcpy(gu_q.data() + size_t(e) * 2 * g_q_e, g_q.data() + size_t(e) * g_q_e, g_q_e);
      std::memcpy(gu_q.data() + (size_t(e) * 2 + 1) * g_q_e, u_q.data() + size_t(e) * g_q_e, g_q_e);
      std::memcpy(gu_s.data() + size_t(e) * 2 * g_s_e, g_s.data() + size_t(e) * g_s_e, g_s_e);
      std::memcpy(gu_s.data() + (size_t(e) * 2 + 1) * g_s_e, u_s.data() + size_t(e) * g_s_e, g_s_e);
    }
    ExpertMat w_g{}, w_u{}, w_gu{}, w_dn{};
    w_g.n_experts = w_u.n_experts = w_gu.n_experts = w_dn.n_experts = E;
    w_g.N = w_u.N = I;
    w_gu.N = 2 * I;
    w_dn.N = H;
    w_g.q = upload_u8(g_q);
    w_g.s = upload_u8(g_s);
    w_g.rs = d_rsg;
    w_u.q = upload_u8(u_q);
    w_u.s = upload_u8(u_s);
    w_u.rs = d_rsu;
    w_gu.q = upload_u8(gu_q);
    w_gu.s = upload_u8(gu_s);
    w_gu.rs = d_rsg;
    w_dn.q = upload_u8(d_q);
    w_dn.s = upload_u8(d_s);
    w_dn.rs = d_rsd;

    // Paged groups (E / G = 3 groups) holding separate gate, up, stacked gate|up, and down planes.
    const size_t g_q_off = 0;
    const size_t g_s_off = align256(g_q_off + G * g_q_e);
    const size_t g_rs_off = align256(g_s_off + G * g_s_e);
    const size_t u_q_off = align256(g_rs_off + G * sizeof(float));
    const size_t u_s_off = align256(u_q_off + G * g_q_e);
    const size_t u_rs_off = align256(u_s_off + G * g_s_e);
    const size_t gu_q_off = align256(u_rs_off + G * sizeof(float));
    const size_t gu_s_off = align256(gu_q_off + G * 2 * g_q_e);
    const size_t dn_q_off = align256(gu_s_off + G * 2 * g_s_e);
    const size_t dn_s_off = align256(dn_q_off + G * dn_q_e);
    const size_t dn_rs_off = align256(dn_s_off + G * dn_s_e);
    const size_t grp_bytes = align256(dn_rs_off + G * sizeof(float));
    std::vector<const uint8_t*> grp_bases(E / G);
    for (int g = 0; g < E / G; ++g) {
      uint8_t* b = dev<uint8_t>(grp_bytes);
      CK(cuda_copy(b + g_q_off, w_g.q + size_t(g) * G * g_q_e, G * g_q_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + g_s_off, w_g.s + size_t(g) * G * g_s_e, G * g_s_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + g_rs_off, d_rsg + g * G, G * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + u_q_off, w_u.q + size_t(g) * G * g_q_e, G * g_q_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + u_s_off, w_u.s + size_t(g) * G * g_s_e, G * g_s_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + u_rs_off, d_rsu + g * G, G * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + gu_q_off, w_gu.q + size_t(g) * G * 2 * g_q_e, G * 2 * g_q_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + gu_s_off, w_gu.s + size_t(g) * G * 2 * g_s_e, G * 2 * g_s_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + dn_q_off, w_dn.q + size_t(g) * G * dn_q_e, G * dn_q_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + dn_s_off, w_dn.s + size_t(g) * G * dn_s_e, G * dn_s_e, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(b + dn_rs_off, d_rsd + g * G, G * sizeof(float), cudaMemcpyDeviceToDevice));
      grp_bases[g] = b;
    }
    const uint8_t** d_bases = dev<const uint8_t*>(grp_bases.size());
    CK(cuda_copy(d_bases, grp_bases.data(), grp_bases.size() * sizeof(void*), cudaMemcpyHostToDevice));
    const ExpertGroupTable gt_g{d_bases, g_q_off, g_s_off, g_rs_off, G, 1};
    const ExpertGroupTable gt_u{d_bases, u_q_off, u_s_off, u_rs_off, G, 1};
    const ExpertGroupTable gt_gu{d_bases, gu_q_off, gu_s_off, g_rs_off, G, 1};
    const ExpertGroupTable gt_dn{d_bases, dn_q_off, dn_s_off, dn_rs_off, G, 1};

    MoeScratch sc{};
    sc.chunk_rows = Rmax;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = dev<int>(Mmax);
    sc.tasks = dev<MoeTask>(256);
    sc.n_tasks = dev<int>(1);
    sc.stage_elems = std::max(size_t(Rmax) * H, size_t(Mmax) * I);
    sc.q8_a = dev<int8_t>(sc.stage_elems);
    sc.q8_d = dev<float>(sc.stage_elems / 32);
    sc.q8_s = dev<float>(sc.stage_elems / 16);
    sc.down_buf = dev<float>(size_t(Mmax) * H);

    KernelOptions ko = opts(TL);
    ko.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    ko.moe_dp4a = -1;
    Launch Lq = TL;
    Lq.opt = &ko;
    Lq.round_rows = true;
    KernelOptions ko_dp4a = ko;
    ko_dp4a.moe_dp4a = 0;  // forced dp4a (bm=4) baseline
    Launch Ldp = Lq;
    Ldp.opt = &ko_dp4a;

    const MoeAct mact = (H == 2304) ? MoeAct{FLYX_MOE_SITU, 6.f, 8.f} : MoeAct{FLYX_MOE_SWIGLU};
    float* ref_act_sep = dev<float>(size_t(Mmax) * I);
    float* ref_out_sep = dev<float>(size_t(Rmax) * H);
    float* ref_act_stk = dev<float>(size_t(Mmax) * I);
    float* ref_out_stk = dev<float>(size_t(Rmax) * H);
    bf16* ref_bf16 = dev<bf16>(size_t(Mmax) * I);
    float* ref_q8_buf = dev<float>(size_t(Mmax) * I);
    float* got_act = dev<float>(size_t(Mmax) * I);
    float* got_out = dev<float>(size_t(Rmax) * H);
    bf16* got_bf16 = dev<bf16>(size_t(Mmax) * I);
    float* got_q8_buf = dev<float>(size_t(Mmax) * I);
    float* ref_q8_sbuf = dev<float>(size_t(Mmax) * I);
    float* got_q8_sbuf = dev<float>(size_t(Mmax) * I);

    // Row-by-row R=1 references (pure dp4a, 0-ULP Gate 4 ground truth).
    for (int r = 0; r < Rmax; ++r) {
      moe_bank_gate_up(x + size_t(r) * H, H, w_g, eidx + r * top_k, 1, top_k, I, H, mact, true,
                       ref_act_sep + size_t(r) * top_k * I, I, &sc, Lq, false, nullptr, BankRange{}, nullptr, &w_u);
      moe_down(ref_act_sep + size_t(r) * top_k * I, I, w_dn, eidx + r * top_k, ew + r * top_k, 1, top_k, H, I,
               ref_out_sep + size_t(r) * H, H, false, &sc, Lq);
      moe_gate_up(x + size_t(r) * H, H, w_gu, eidx + r * top_k, 1, top_k, I, H, mact, true,
                  ref_act_stk + size_t(r) * top_k * I, I, &sc, Lq);
      moe_down(ref_act_stk + size_t(r) * top_k * I, I, w_dn, eidx + r * top_k, ew + r * top_k, 1, top_k, H, I,
               ref_out_stk + size_t(r) * H, H, false, &sc, Lq);
      moe_gate_up(x + size_t(r) * H, H, w_gu, eidx + r * top_k, 1, top_k, I, H, mact, true, nullptr, I, &sc, Lq, false,
                  ref_bf16 + size_t(r) * top_k * I);
      // R=1 q8out reference packed into contiguous per-pair layout of ref_q8_buf (and mins layout when checked).
      const MoeQ8Out one_q = moe_q8_out_in(got_q8_buf, top_k, I, sh.check_mins);
      moe_bank_gate_up_q8out(x + size_t(r) * H, H, w_g, eidx + r * top_k, 1, top_k, I, H, mact, one_q, &sc, Lq, false,
                             BankRange{}, &w_u);
      const MoeQ8Out full_q = moe_q8_out_in(ref_q8_buf, Mmax, I, sh.check_mins);
      CK(cuda_copy(full_q.q8_a + size_t(r) * top_k * I, one_q.q8_a, size_t(top_k) * I, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(full_q.q8_d + size_t(r) * top_k * (I / 32), one_q.q8_d, size_t(top_k) * (I / 32) * sizeof(float),
                   cudaMemcpyDeviceToDevice));
      if (sh.check_mins)
        CK(cuda_copy(full_q.q8_s + size_t(r) * top_k * (I / 16), one_q.q8_s, size_t(top_k) * (I / 16) * sizeof(float),
                     cudaMemcpyDeviceToDevice));
    }

    const std::string stag = "NVFP4 q8 (" + std::to_string(H) + "x" + std::to_string(I) + ")";
    for (const int rows : {1, 2, 3, 4, 8, 12, 16}) {
      const int M = rows * top_k;
      const std::string rtag = stag + " R=" + std::to_string(rows);
      // 1. Separate gate/up -> q8out -> grouped down (hits U=2, SMEM cache_act, bm=16 MMA q8out + TW=2/4 MMA down).
      CK(cudaMemset(got_q8_buf, 0xee, size_t(Mmax) * I * sizeof(float)));
      CK(cudaMemset(got_out, 0x7f, size_t(Rmax) * H * sizeof(float)));
      const MoeQ8Out q8_out = moe_q8_out_in(got_q8_buf, M, I, sh.check_mins);
      const int grp_sep = moe_bank_gate_up_q8out(x, H, w_g, eidx, rows, top_k, I, H, mact, q8_out, &sc, Lq, false,
                                                 BankRange{}, &w_u, &gt_g, &gt_u);
      MoeScratch dn_sc = sc;
      dn_sc.q8_a = q8_out.q8_a;
      dn_sc.q8_d = q8_out.q8_d;
      dn_sc.q8_s = q8_out.q8_s;
      dn_sc.stage_elems = size_t(M) * I;
      moe_bank_down_grouped(got_act, I, w_dn, gt_dn, eidx, ew, rows, top_k, H, I, got_out, H, false, &dn_sc, Lq,
                            nullptr, grp_sep, {BankRange{}, false}, /*q8_ready=*/true);
      const MoeQ8Out ref_q = moe_q8_out_in(ref_q8_buf, Mmax, I, sh.check_mins);
      expect_dev_bytes(rtag + " sep q8out q8_a == R=1", q8_out.q8_a, ref_q.q8_a, size_t(M) * I);
      expect_dev_bytes(rtag + " sep q8out q8_d == R=1", q8_out.q8_d, ref_q.q8_d, size_t(M) * (I / 32) * sizeof(float));
      if (sh.check_mins)
        expect_dev_bytes(rtag + " sep q8out q8_s == R=1", q8_out.q8_s, ref_q.q8_s,
                         size_t(M) * (I / 16) * sizeof(float));
      expect_device_bits(rtag + " sep q8out+down == R=1", got_out, ref_out_sep, size_t(rows) * H);

      // 2. Stacked gate|up -> q8out -> grouped down.
      CK(cudaMemset(got_q8_sbuf, 0xee, size_t(Mmax) * I * sizeof(float)));
      CK(cudaMemset(got_out, 0x7f, size_t(Rmax) * H * sizeof(float)));
      const MoeQ8Out q8_stk = moe_q8_out_in(got_q8_sbuf, M, I, false);
      const int grp_stk = moe_bank_gate_up_q8out(x, H, w_gu, eidx, rows, top_k, I, H, mact, q8_stk, &sc, Lq, false,
                                                 BankRange{}, nullptr, &gt_gu);
      dn_sc = sc;
      dn_sc.q8_a = q8_stk.q8_a;
      dn_sc.q8_d = q8_stk.q8_d;
      dn_sc.q8_s = nullptr;
      dn_sc.stage_elems = size_t(M) * I;
      moe_bank_down_grouped(got_act, I, w_dn, gt_dn, eidx, ew, rows, top_k, H, I, got_out, H, false, &dn_sc, Lq,
                            nullptr, grp_stk, {BankRange{}, false}, /*q8_ready=*/true);
      expect_device_bits(rtag + " stk q8out+down == R=1", got_out, ref_out_stk, size_t(rows) * H);

      // 3. Separate gate/up fused float32 + down, and stacked act_bf16.
      CK(cudaMemset(got_act, 0x7f, size_t(Mmax) * I * sizeof(float)));
      CK(cudaMemset(got_out, 0x7f, size_t(Rmax) * H * sizeof(float)));
      const int grp_f = moe_bank_gate_up(x, H, w_g, eidx, rows, top_k, I, H, mact, true, got_act, I, &sc, Lq, false,
                                         nullptr, BankRange{}, nullptr, &w_u, &gt_g, &gt_u);
      moe_bank_down_grouped(got_act, I, w_dn, gt_dn, eidx, ew, rows, top_k, H, I, got_out, H, false, &sc, Lq, nullptr,
                            grp_f, {BankRange{}, false}, false);
      expect_device_bits(rtag + " sep f32 act == R=1", got_act, ref_act_sep, size_t(M) * I);
      expect_device_bits(rtag + " sep f32 down == R=1", got_out, ref_out_sep, size_t(rows) * H);

      CK(cudaMemset(got_bf16, 0x7f, size_t(Mmax) * I * sizeof(bf16)));
      moe_bank_gate_up_grouped(x, H, w_gu, gt_gu, eidx, rows, top_k, I, H, mact, true, nullptr, I, &sc, Lq, false,
                               got_bf16);
      expect_dev_bytes(rtag + " stk act_bf16 == R=1", got_bf16, ref_bf16, size_t(M) * I * sizeof(bf16));

      // 4. Forced dp4a-only (moe_dp4a=0) at R=16 must match default q8out+down bit-for-bit.
      if (rows == Rmax) {
        CK(cudaMemset(got_out, 0x7f, size_t(Rmax) * H * sizeof(float)));
        moe_bank_gate_up(x, H, w_g, eidx, rows, top_k, I, H, mact, true, got_act, I, &sc, Ldp, false, nullptr,
                         BankRange{}, nullptr, &w_u, &gt_g, &gt_u);
        moe_bank_down_grouped(got_act, I, w_dn, gt_dn, eidx, ew, rows, top_k, H, I, got_out, H, false, &sc, Ldp,
                              nullptr, 0, {BankRange{}, false}, false);
        expect_device_bits(rtag + " default q8out == forced dp4a (bm=4)", ref_out_sep, got_out, size_t(rows) * H);
      }
    }

    // 5. Fused moe_route_counted(group_bm=4) -> q8out(grouped_in=4) -> down(grouped=4).
    if (sh.check_route) {
      const Vec logits_h = randv(size_t(Rmax) * E, 1.5);
      float* d_logits = up(logits_h);
      int* r_ids = dev<int>(Mmax);
      float* r_w = dev<float>(Mmax);
      uint32_t* r_hist = dev<uint32_t>(E);
      const bool pre = moe_route_counted(d_logits, nullptr, Rmax, E, top_k, false, true, 1e-20f, 1.f, r_ids, r_w,
                                         r_hist, Lq, &sc, 4);
      const MoeQ8Out q8_r = moe_q8_out_in(got_q8_buf, Mmax, I, false);
      const int g_r = moe_bank_gate_up_q8out(x, H, w_g, r_ids, Rmax, top_k, I, H, mact, q8_r, &sc, Lq, false,
                                             BankRange{}, &w_u, &gt_g, &gt_u, pre ? 4 : 0);
      MoeScratch dn_sc = sc;
      dn_sc.q8_a = q8_r.q8_a;
      dn_sc.q8_d = q8_r.q8_d;
      dn_sc.q8_s = nullptr;
      dn_sc.stage_elems = size_t(Mmax) * I;
      moe_bank_down_grouped(got_act, I, w_dn, gt_dn, r_ids, r_w, Rmax, top_k, H, I, got_out, H, false, &dn_sc, Lq,
                            nullptr, g_r, {BankRange{}, false}, true);
      // Compare against R=1 row-by-row on the same routed ids/weights (using got_act so ref_act_sep stays intact).
      float* r1_out = dev<float>(size_t(Rmax) * H);
      for (int r = 0; r < Rmax; ++r) {
        moe_bank_gate_up(x + size_t(r) * H, H, w_g, r_ids + r * top_k, 1, top_k, I, H, mact, true,
                         got_act + size_t(r) * top_k * I, I, &sc, Lq, false, nullptr, BankRange{}, nullptr, &w_u);
        moe_down(got_act + size_t(r) * top_k * I, I, w_dn, r_ids + r * top_k, r_w + r * top_k, 1, top_k, H, I,
                 r1_out + size_t(r) * H, H, false, &sc, Lq);
      }
      const bool route_ok = pre && g_r == 4;
      std::printf("  %-4s %-56s\n", route_ok ? "ok" : "FAIL", (stag + " moe_route_counted(bm=4) pregrouped").c_str());
      if (!route_ok) ++g_fail;
      expect_device_bits(stag + " route_counted(bm=4)+q8out+down == R=1", got_out, r1_out, size_t(Rmax) * H);
      for (void* p : std::initializer_list<void*>{d_logits, r_ids, r_w, r_hist, r1_out}) CK(cudaFree(p));
    }

    // 6. Gate 1 float64 reference on Q8-rounded inputs for R=16 separate gate/up and down.
    if (sh.check_f64) {
      Vec x_q8 = x_h;
      for (int r = 0; r < Rmax; ++r) round_q8_inplace(&x_q8[size_t(r) * H], H);
      Vec want_act(size_t(Mmax) * I, 0.0);
      Vec gv(I), uv(I);
      for (int r = 0; r < Rmax; ++r) {
        for (int k = 0; k < top_k; ++k) {
          const int e = ids_h[r * top_k + k];
          ops::linear_expert_f64(&x_q8[size_t(r) * H], H, g_f64.data(), e, I, gv.data());
          ops::linear_expert_f64(&x_q8[size_t(r) * H], H, u_f64.data(), e, I, uv.data());
          for (int i = 0; i < I; ++i) {
            const double gval = gv[i] * rsg_h[e], uval = uv[i] * rsu_h[e];
            want_act[size_t(r * top_k + k) * I + i] =
                (mact.kind == FLYX_MOE_SITU)
                    ? ops::situ(gval, uval, double(moe_situ_beta(mact)), double(moe_situ_linear_beta(mact)))
                    : (ops::silu(gval) * uval);
          }
        }
      }
      const Vec got_act_f64 = down(ref_act_sep, size_t(Mmax) * I);
      expect(stag + " R=16 sep gate/up+act vs float64", got_act_f64, want_act, 5e-5);
      // Compare down on Q8-rounded activations (matching the kernel's staged down inputs) against float64.
      Vec want_out(size_t(Rmax) * H, 0.0);
      Vec av(I), dv(H);
      for (int r = 0; r < Rmax; ++r) {
        for (int k = 0; k < top_k; ++k) {
          const int e = ids_h[r * top_k + k];
          for (int i = 0; i < I; ++i) av[i] = got_act_f64[size_t(r * top_k + k) * I + i];
          round_q8_inplace(av.data(), I);
          ops::linear_expert_f64(av.data(), I, d_f64.data(), e, H, dv.data());
          for (int h = 0; h < H; ++h) want_out[size_t(r) * H + h] += ew_h[r * top_k + k] * (dv[h] * rsd_h[e]);
        }
      }
      expect(stag + " R=16 sep down vs float64", down(ref_out_sep, size_t(Rmax) * H), want_out, 5e-5);
    }

    for (const uint8_t* b : grp_bases) CK(cudaFree(const_cast<uint8_t*>(b)));
    for (void* p : std::initializer_list<void*>{
             d_bases, eidx, x, ew, d_rsg, d_rsu, d_rsd, const_cast<uint8_t*>(w_g.q), const_cast<uint8_t*>(w_g.s),
             const_cast<uint8_t*>(w_u.q), const_cast<uint8_t*>(w_u.s), const_cast<uint8_t*>(w_gu.q),
             const_cast<uint8_t*>(w_gu.s), const_cast<uint8_t*>(w_dn.q), const_cast<uint8_t*>(w_dn.s), sc.pairs,
             sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s, sc.down_buf, ref_act_sep, ref_out_sep, ref_act_stk,
             ref_out_stk, ref_bf16, ref_q8_buf, got_act, got_out, got_bf16, got_q8_buf, ref_q8_sbuf, got_q8_sbuf})
      CK(cudaFree(p));
  }

  // Part 2: Paged separate NVFP4 q8 gather (side-stream PCIe gather + on_down_wait callback + CUDA Graph replay).
  struct GatherCase {
    int H, I, E, G, top_k, Rmax;
    bool has_rs;
  };
  for (const GatherCase& gc :
       {GatherCase{2048, 512, 16, 6, 2, 8, true}, GatherCase{2048, 512, 16, 6, 2, 8, false},
        GatherCase{640, 352, 32, 12, 2, 16, true}}) {
    const int H = gc.H, I = gc.I, E = gc.E, G = gc.G, top_k = gc.top_k, Rmax = gc.Rmax, Mmax = Rmax * top_k;
    const int groups = (E + G - 1) / G;
    seed("nvfp4_sep_gather", H, I, E, int(gc.has_rs));
    std::vector<uint8_t> g_q, g_s, u_q, u_s, d_q, d_s;
    make_nvfp4_host(size_t(E) * I, H, g_q, g_s, nullptr);
    make_nvfp4_host(size_t(E) * I, H, u_q, u_s, nullptr);
    make_nvfp4_host(size_t(E) * H, I, d_q, d_s, nullptr);
    Vec rsg_h(E, 1.0), rsu_h(E, 1.0), rsd_h(E, 1.0);
    if (gc.has_rs) {
      rsg_h = randv(E, 0.5);
      rsu_h = randv(E, 0.5);
      rsd_h = randv(E, 0.5);
      for (int e = 0; e < E; ++e) {
        rsg_h[e] = 0.5 + std::fabs(rsg_h[e]);
        rsu_h[e] = 0.5 + std::fabs(rsu_h[e]);
        rsd_h[e] = 0.5 + std::fabs(rsd_h[e]);
      }
    }
    float* d_rsg = gc.has_rs ? up(rsg_h) : nullptr;
    float* d_rsu = gc.has_rs ? up(rsu_h) : nullptr;
    float* d_rsd = gc.has_rs ? up(rsd_h) : nullptr;
    ExpertMat gate{}, upm{}, downm{};
    gate.n_experts = upm.n_experts = downm.n_experts = E;
    gate.N = upm.N = I;
    downm.N = H;
    gate.q = upload_u8(g_q);
    gate.s = upload_u8(g_s);
    gate.rs = d_rsg;
    upm.q = upload_u8(u_q);
    upm.s = upload_u8(u_s);
    upm.rs = d_rsu;
    downm.q = upload_u8(d_q);
    downm.s = upload_u8(d_s);
    downm.rs = d_rsd;

    const size_t gu_q_s = size_t(I) * (H / 2), gu_s_s = size_t(I) * (H / 16);
    const size_t dn_q_s = size_t(H) * (I / 2), dn_s_s = size_t(H) * (I / 16);
    size_t cur_off = 0;
    auto place_plane = [&](size_t stride) {
      const size_t at = cur_off;
      cur_off = align256(cur_off + size_t(G) * stride);
      return at;
    };
    PagedProjectionPlanes gp{}, up_p{}, dp{};
    gp.data_stride = gu_q_s;
    gp.scales_stride = gu_s_s;
    gp.data_off = place_plane(gu_q_s);
    gp.scales_off = place_plane(gu_s_s);
    if (gc.has_rs) gp.rs_off = place_plane(sizeof(float));
    up_p.data_stride = gu_q_s;
    up_p.scales_stride = gu_s_s;
    up_p.data_off = place_plane(gu_q_s);
    up_p.scales_off = place_plane(gu_s_s);
    if (gc.has_rs) up_p.rs_off = place_plane(sizeof(float));
    dp.data_stride = dn_q_s;
    dp.scales_stride = dn_s_s;
    dp.data_off = place_plane(dn_q_s);
    dp.scales_off = place_plane(dn_s_s);
    if (gc.has_rs) dp.rs_off = place_plane(sizeof(float));
    const size_t group_bytes = cur_off;

    // Group 0 in VRAM (with pinned host backing for the residency flip); groups 1..groups-1 in pinned host (cold).
    std::vector<uint8_t*> hosts(groups, nullptr);
    uint8_t* vram0 = dev<uint8_t>(group_bytes);
    for (int g = 0; g < groups; ++g) {
      CK(cudaHostAlloc(&hosts[g], group_bytes, cudaHostAllocMapped));
      std::memset(hosts[g], 0, group_bytes);
      const int e0 = g * G, cnt = std::min(G, E - e0);
      auto fill_proj = [&](const std::vector<uint8_t>& qh, const std::vector<uint8_t>& sh_s, const Vec& rsh,
                           const PagedProjectionPlanes& p) {
        std::memcpy(hosts[g] + p.data_off, qh.data() + size_t(e0) * p.data_stride, size_t(cnt) * p.data_stride);
        std::memcpy(hosts[g] + p.scales_off, sh_s.data() + size_t(e0) * p.scales_stride,
                    size_t(cnt) * p.scales_stride);
        if (gc.has_rs) {
          auto* dst = reinterpret_cast<float*>(hosts[g] + p.rs_off);
          for (int i = 0; i < cnt; ++i) dst[i] = float(rsh[e0 + i]);
        }
      };
      fill_proj(g_q, g_s, rsg_h, gp);
      fill_proj(u_q, u_s, rsu_h, up_p);
      fill_proj(d_q, d_s, rsd_h, dp);
    }
    CK(cuda_copy(vram0, hosts[0], group_bytes, cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> hosts_d_vec(groups), bases_h(groups);
    for (int g = 0; g < groups; ++g) {
      void* dp_ptr = nullptr;
      CK(cudaHostGetDevicePointer(&dp_ptr, hosts[g], 0));
      hosts_d_vec[g] = static_cast<const uint8_t*>(dp_ptr);
      bases_h[g] = (g == 0) ? vram0 : hosts_d_vec[g];
    }
    const uint8_t** bases_d = dev<const uint8_t*>(groups);
    const uint8_t** hosts_d = dev<const uint8_t*>(groups);
    CK(cuda_copy(bases_d, bases_h.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cuda_copy(hosts_d, hosts_d_vec.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
    std::vector<uint8_t> res_h(E, 0), all_cold(E, 0);
    for (int e = 0; e < G && e < E; ++e) res_h[e] = 1;
    uint8_t* res_d = dev<uint8_t>(E);
    CK(cuda_copy(res_d, res_h.data(), E, cudaMemcpyHostToDevice));

    PagedGatherLayer l{};
    l.gate = gate;
    l.up = upm;
    l.down = downm;
    l.gate_planes = gp;
    l.up_planes = up_p;
    l.down_planes = dp;
    l.group_bases = bases_d;
    l.group_hosts = hosts_d;
    l.resident = res_d;
    l.group_experts = G;
    l.has_rs = gc.has_rs;
    l.hidden = H;
    l.inter = I;
    l.n_experts = E;
    l.top_k = top_k;
    l.act = MoeAct{FLYX_MOE_SWIGLU};

    MoeScratch sc{};
    sc.chunk_rows = Rmax;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = dev<int>(Mmax);
    sc.tasks = dev<MoeTask>(256);
    sc.n_tasks = dev<int>(1);
    sc.stage_elems = std::max(size_t(Rmax) * H, size_t(Mmax) * I);
    sc.q8_a = dev<int8_t>(sc.stage_elems);
    sc.q8_d = dev<float>(sc.stage_elems / 32);
    sc.q8_s = dev<float>(sc.stage_elems / 16);
    sc.down_buf = dev<float>(size_t(Mmax) * std::max(2 * I, H));

    KernelOptions ko_q8 = opts(TL), ko_mma = opts(TL), ko_vec = opts(TL);
    ko_q8.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    ko_q8.moe_dp4a = -1;
    ko_mma.moe_nvfp4_rounds = kNvfp4RoundsMma;
    ko_vec.moe_nvfp4_rounds = kNvfp4RoundsVec;
    Launch RL = TL;
    RL.opt = &ko_q8;
    RL.round_rows = true;
    Launch RL_mma = RL;
    RL_mma.opt = &ko_mma;

    const std::string tag = "NVFP4 sep_gather (" + std::to_string(H) + "x" + std::to_string(I) +
                            (gc.has_rs ? " rs)" : ")");
    const bool gate_ok = paged_gather_shape_refusal(l) != nullptr &&
                         paged_gather_shape_refusal(l, &ko_mma) != nullptr &&
                         paged_gather_shape_refusal(l, &ko_vec) != nullptr &&
                         paged_gather_shape_refusal(l, &ko_q8) == nullptr &&
                         paged_gather_refusal(l, Rmax, &sc, RL) == nullptr &&
                         paged_gather_refusal(l, Rmax, &sc, RL_mma) != nullptr;
    std::printf("  %-4s %-56s\n", gate_ok ? "ok" : "FAIL", (tag + " admits q8 only, refuses default/mma/vec").c_str());
    if (!gate_ok) ++g_fail;

    float* x = up(randv(size_t(Rmax) * H, 0.25));
    float* w = up(randv(Mmax, 0.5));
    int* ids = dev<int>(Mmax);
    float* gu = dev<float>(size_t(Mmax) * 2 * I);
    float* act = dev<float>(size_t(Mmax) * I);
    float* out = dev<float>(size_t(Rmax) * H);
    const size_t scratch_bytes = paged_layer_gather_bytes(l, Mmax, /*fuse=*/true);
    PagedGatherRound r{};
    r.x = x;
    r.ids = ids;
    r.weights = w;
    r.gu = gu;
    r.act = act;
    r.out = out;
    r.sc = &sc;
    r.L = RL;
    r.gather_ids = dev<int>(Mmax);
    r.gather_slot = dev<int>(Mmax);
    r.gathered = dev<uint8_t>(scratch_bytes);
    r.gathered_bytes = scratch_bytes;
    CK(cudaStreamCreateWithFlags(&r.side.st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&r.side.fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&r.side.join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&r.copied, cudaEventDisableTiming));

    auto snap_out = [&](int R) {
      CK(cudaDeviceSynchronize());
      std::vector<float> v(size_t(R) * H);
      CK(cuda_copy(v.data(), out, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
      return v;
    };
    auto poison = [&] {
      CK(cudaMemset(gu, 0x7f, size_t(Mmax) * 2 * I * sizeof(float)));
      CK(cudaMemset(out, 0x7f, size_t(Rmax) * H * sizeof(float)));
    };
    // Build test routes exercising R=1, 2, 4, Rmax with mixed resident (0..G-1) and cold (G..E-1, incl. tail group),
    // including repeated cold & resident experts (up to nb = Rmax across bm=4 tasks) on BOTH banks.
    std::vector<int> r_full(Mmax);
    for (int row = 0; row < Rmax; ++row) {
      // Slot 0: cold expert E-1 (in partial tail group!) hit by ALL Rmax rows.
      // Slot 1: mix of resident experts (0 hit nb>=4, 1 hit nb=1, 2 hit nb=2) and cold (G hit nb=1..2).
      r_full[row * top_k + (row & 1)] = E - 1;
      int other = (row < Rmax / 2) ? 0 : (row == Rmax / 2 ? 1 : (row < Rmax / 2 + 3 ? 2 : G + (row % 2)));
      r_full[row * top_k + 1 - (row & 1)] = other;
    }
    const std::vector<std::pair<const char*, std::vector<int>>> cases = {
        {"R=1 all resident", {0, 2}},
        {"R=1 mixed", {1, E - 1}},
        {"R=1 all cold", {G, E - 1}},
        {"R=2 mixed", {0, E - 1, G, 1}},
        {"R=4 cold nb=4 + res nb=3", {0, E - 1, E - 1, 0, 0, E - 1, G, E - 1}},
        {"R=max mixed nb=1..max", r_full},
    };
    for (const auto& [what, route] : cases) {
      const int R = int(route.size()) / top_k;
      r.rows = R;
      CK(cuda_copy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
      poison();
      // R=1 row-by-row unified reference.
      std::vector<float> r1_ref(size_t(R) * H);
      for (int row = 0; row < R; ++row) {
        moe_bank_gate_up(x + size_t(row) * H, H, gate, ids + row * top_k, 1, top_k, I, H, l.act, false, gu, 2 * I, &sc,
                         RL, false, nullptr, BankRange{});
        moe_bank_gate_up(x + size_t(row) * H, H, upm, ids + row * top_k, 1, top_k, I, H, l.act, false, gu + I, 2 * I,
                         &sc, RL, false, nullptr, BankRange{});
        moe_act_rows(gu, 2 * I, I, l.act, ids + row * top_k, act, I, top_k, RL.st, false);
        moe_bank_down(act, I, downm, ids + row * top_k, w + row * top_k, 1, top_k, H, I, out + size_t(row) * H, H,
                      false, &sc, RL, nullptr, 0, {BankRange{}, false});
      }
      r1_ref = snap_out(R);
      poison();
      run_paged_direct(l, r, /*fuse=*/false);
      const auto dir_u = snap_out(R);
      poison();
      run_paged_direct(l, r, /*fuse=*/true);
      const auto dir_f = snap_out(R);
      poison();
      CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
      int cb_hits = 0;
      run_paged_gather(l, r, [&]() { ++cb_hits; }, /*fuse=*/false);
      const auto gath = snap_out(R);
      poison();
      CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
      int cb_hits_f = 0;
      run_paged_gather(l, r, [&]() { ++cb_hits_f; }, /*fuse=*/true);
      const auto gath_f = snap_out(R);
      // Verify capped copy_slots (max_copies < M) and defer_reduce + moe_sum_slots stay 0-ULP bit-exact.
      poison();
      CK(cudaMemset(r.gathered, 0xee, scratch_bytes));
      PagedGatherRound rc = r;
      rc.max_copies = std::max(1, (R * top_k) / 2);
      rc.defer_reduce = true;
      int cb_hits_c = 0;
      run_paged_gather(l, rc, [&]() { ++cb_hits_c; }, /*fuse=*/true);
      moe_sum_slots(sc.down_buf, w, R, top_k, H, out, false, RL.st);
      const auto gath_c = snap_out(R);
      const bool ok = cb_hits == 1 && cb_hits_f == 1 && cb_hits_c == 1 &&
                      std::memcmp(r1_ref.data(), dir_u.data(), r1_ref.size() * sizeof(float)) == 0 &&
                      std::memcmp(r1_ref.data(), dir_f.data(), r1_ref.size() * sizeof(float)) == 0 &&
                      std::memcmp(r1_ref.data(), gath.data(), r1_ref.size() * sizeof(float)) == 0 &&
                      std::memcmp(r1_ref.data(), gath_f.data(), r1_ref.size() * sizeof(float)) == 0 &&
                      std::memcmp(r1_ref.data(), gath_c.data(), r1_ref.size() * sizeof(float)) == 0;
      std::printf("  %-4s %-56s\n", ok ? "ok" : "FAIL",
                  (tag + " " + what + " == R=1 (direct/q8out/gather/fused/cap)").c_str());
      if (!ok) ++g_fail;
    }

    // CUDA Graph capture + replay across residency/base flip (group 0 VRAM -> host, old VRAM poisoned with 0xa5),
    // exercising fused q8out separate gather inside a CUDA graph.
    {
      r.rows = Rmax;
      CK(cuda_copy(ids, r_full.data(), r_full.size() * sizeof(int), cudaMemcpyHostToDevice));
      poison();
      run_paged_direct(l, r, /*fuse=*/false);
      const auto plain_g = snap_out(Rmax);
      cudaStream_t gst = nullptr;
      CK(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking));
      PagedGatherRound gr = r;
      gr.rows = Rmax;
      gr.L = RL;
      gr.L.st = gst;
      poison();
      CK(cudaDeviceSynchronize());
      run_paged_gather(l, gr, paged_gather_detail::NoopDownWait{}, /*fuse=*/true);  // warm-up outside capture
      CK(cudaStreamSynchronize(gst));
      CK(cudaDeviceSynchronize());
      cudaGraph_t cap = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal));
      run_paged_gather(l, gr, paged_gather_detail::NoopDownWait{}, /*fuse=*/true);
      CK(cudaStreamEndCapture(gst, &cap));
      CK(cudaGraphInstantiate(&exec, cap, 0));
      CK(cudaGraphDestroy(cap));
      poison();
      CK(cudaDeviceSynchronize());
      CK(cudaGraphLaunch(exec, gst));
      CK(cudaStreamSynchronize(gst));
      const auto before = snap_out(Rmax);
      // Flip group 0 from VRAM to host and poison old VRAM.
      bases_h[0] = hosts_d_vec[0];
      CK(cuda_copy(bases_d, bases_h.data(), groups * sizeof(void*), cudaMemcpyHostToDevice));
      CK(cuda_copy(res_d, all_cold.data(), E, cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());
      CK(cudaMemset(vram0, 0xa5, group_bytes));
      CK(cudaDeviceSynchronize());
      poison();
      CK(cudaDeviceSynchronize());
      CK(cudaGraphLaunch(exec, gst));
      CK(cudaStreamSynchronize(gst));
      const auto after = snap_out(Rmax);
      const bool g_ok = std::memcmp(plain_g.data(), before.data(), plain_g.size() * sizeof(float)) == 0 &&
                        std::memcmp(plain_g.data(), after.data(), plain_g.size() * sizeof(float)) == 0;
      std::printf("  %-4s %-56s\n", g_ok ? "ok" : "FAIL",
                  (tag + " CUDA Graph capture+replay across base flip").c_str());
      if (!g_ok) ++g_fail;
      CK(cudaGraphExecDestroy(exec));
      CK(cudaStreamDestroy(gst));
    }

    CK(cudaEventDestroy(r.copied));
    CK(cudaEventDestroy(r.side.join));
    CK(cudaEventDestroy(r.side.fork));
    CK(cudaStreamDestroy(r.side.st));
    for (uint8_t* h : hosts) CK(cudaFreeHost(h));
    for (void* p : std::initializer_list<void*>{
             vram0, bases_d, hosts_d, res_d, d_rsg, d_rsu, d_rsd, const_cast<uint8_t*>(gate.q),
             const_cast<uint8_t*>(gate.s), const_cast<uint8_t*>(upm.q), const_cast<uint8_t*>(upm.s),
             const_cast<uint8_t*>(downm.q), const_cast<uint8_t*>(downm.s), sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a,
             sc.q8_d, sc.q8_s, sc.down_buf, x, w, ids, gu, act, out, r.gather_ids, r.gather_slot, r.gathered})
      if (p) CK(cudaFree(p));
  }
}

// BF16 experts whose rows do not all start on 16 bytes and whose widths end inside a load (K of 100 and 52): the
// one-value loads sum as the 16-byte ones do; a round of 5 rows and a prefill pass of 37 (whose widths keep it off the
// tensor cores, moe_bf16_pass_takes, though its scratch holds the bf16 rows they would take) against float64, and
// each row alone as in a grouped pass, bit for bit.
void test_moe_bf16_unaligned() {
  const int P = 37, E = 4, top_k = 2, H = 100, I = 52;
  seed("moe_bf16_unaligned", P, E, top_k, H, I);
  Vec gu = randv(size_t(E) * 2 * I * H, 0.1), dn = randv(size_t(E) * H * I, 0.1), x = randv(size_t(P) * H, 1.0);
  round_bf16(gu);
  round_bf16(dn);
  std::vector<int> eidx(size_t(P) * top_k);
  Vec ew(size_t(P) * top_k);
  for (int r = 0; r < P; ++r)
    for (int k = 0; k < top_k; ++k) {
      eidx[size_t(r) * top_k + k] = (r + 3 * k) % E;
      ew[size_t(r) * top_k + k] = 0.25 + 0.5 * k;
    }
  ExpertMat w_gu{}, w_dn{};
  w_gu.n_experts = w_dn.n_experts = E;
  w_gu.N = 2 * I;
  w_gu.w = up_bf16(gu);
  w_dn.N = H;
  w_dn.w = up_bf16(dn);
  float* d_x = up(x);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * 4, cudaMemcpyHostToDevice));
  float* d_ew = up(ew);
  const MoeScratch msc = moe_scratch(P, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_SWIGLU, 0.f, 0.f, nullptr};

  Vec want_act(size_t(P) * top_k * I), want_y(size_t(P) * H, 0.0);
  for (int r = 0; r < P; ++r)
    for (int k = 0; k < top_k; ++k) {
      const int slot = r * top_k + k, e = eidx[size_t(slot)];
      Vec g(size_t(2) * I), d(static_cast<size_t>(H));
      ops::linear_expert_f64(x.data() + size_t(r) * H, H, gu.data(), e, 2 * I, g.data());
      for (int i = 0; i < I; ++i) want_act[size_t(slot) * I + i] = ops::silu(g[i]) * g[I + i];
      ops::linear_expert_f64(want_act.data() + size_t(slot) * I, I, dn.data(), e, H, d.data());
      for (int c = 0; c < H; ++c) want_y[size_t(r) * H + c] += ew[size_t(slot)] * d[c];
    }

  float* d_act = dev<float>(size_t(P) * top_k * I);
  float* d_y = dev<float>(size_t(P) * H);
  Vec act1(want_act.size()), y1(want_y.size());  // each row alone
  for (int r = 0; r < P; ++r) {
    moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H, act, true, d_act, I, &msc,
                TL);
    moe_down(d_act, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y, H, false,
             &msc, TL);
    const Vec a1 = down(d_act, size_t(top_k) * I), o1 = down(d_y, size_t(H));
    std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
    std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
  }
  for (int R : {5, P}) {  // a round, then a prefill pass
    const std::string tag = ", R=" + std::to_string(R);
    const ptrdiff_t na = ptrdiff_t(R) * top_k * I, ny = ptrdiff_t(R) * H;
    const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act, I, &msc, TL);
    const Vec act_r = down(d_act, size_t(na));
    moe_down(d_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL, nullptr, grouped);
    const Vec y_r = down(d_y, size_t(ny));
    expect("moe_gate_up bf16 unaligned" + tag, act_r, Vec(want_act.begin(), want_act.begin() + na), 3e-5);
    expect("moe_down bf16 unaligned" + tag, y_r, Vec(want_y.begin(), want_y.begin() + ny), 3e-5);
    expect_bits("moe_gate_up bf16 unaligned, each row alone" + tag, act_r, Vec(act1.begin(), act1.begin() + na));
    expect_bits("moe_down bf16 unaligned, each row alone" + tag, y_r, Vec(y1.begin(), y1.begin() + ny));
  }
  free_scratch(msc);
  for (void* p : {static_cast<void*>(const_cast<bf16*>(w_gu.w)), static_cast<void*>(const_cast<bf16*>(w_dn.w)),
                  static_cast<void*>(d_x), static_cast<void*>(d_eidx), static_cast<void*>(d_ew),
                  static_cast<void*>(d_act), static_cast<void*>(d_y)})
    cudaFree(p);
}

}  // namespace

// Option moe_pairs_f16: a prompt pass's down GEMM with its pairs in binary16, against the host's sums of the pass's
// float32 pairs each rounded to binary16 once (the device's FMAs, in pair order): through moe_down, and through one
// bank over every expert leaving the pairs at their places, summed by moe_sum_slots (scalar and float4).
static void check_pairs16(const std::string& what, const ExpertMat& w_dn, bool nvfp4, int dtype, bool q8,
                          const float* act, int I, const int* d_eidx, const float* d_ew, int R, int top_k, int H,
                          MoeScratch sc, const Launch& L, float* y) {
  const int E = w_dn.n_experts;
  if (!moe_down_pairs16(nvfp4, dtype, q8, R, top_k, H, I, &sc, L)) {
    std::printf("  FAIL moe_pairs_f16 %s: the pass does not take binary16 pairs\n", what.c_str());
    ++g_fail;
    return;
  }
  if (nvfp4) {
    const bool odd_rejected = !moe_down_pairs16(true, dtype, q8, R, top_k, H | 1, I, &sc, L);
    std::printf("  %-4s moe_pairs_f16 %s: rejects odd H for NVFP4\n", odd_rejected ? "ok" : "FAIL", what.c_str());
    g_fail += !odd_rejected;
  }
  auto clamp_f16 = [](float x) { return std::isfinite(x) ? std::fmin(std::fmax(x, -65504.f), 65504.f) : x; };
  const size_t n_pairs = size_t(R) * top_k;
  CK(cudaMemset(sc.down_buf, 0, n_pairs * H * sizeof(float)));
  moe_bank_down(act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y, H, false, &sc, L, nullptr, 0, {{0, E}, true});
  const Vec pairs = down(sc.down_buf, n_pairs * H), ew = down(d_ew, n_pairs);
  Vec want(size_t(R) * H);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < H; ++c) {
      float t = 0.f;
      for (int k = 0; k < top_k; ++k) {
        const size_t pr = size_t(r) * top_k + k;
        t = std::fmaf(float(ew[pr]), float(from_f16(to_f16(clamp_f16(float(pairs[pr * H + c]))))), t);
      }
      want[size_t(r) * H + c] = t;
    }
  MoeScratch s16 = sc;
  s16.down16 = reinterpret_cast<__half*>(sc.down_buf);
  CK(cudaMemset(y, 0xFF, size_t(R) * H * sizeof(float)));
  moe_down(act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y, H, false, &s16, L);
  CK(cudaGetLastError());
  const bool direct = down(y, size_t(R) * H) == want;
  bool slots = true;
  for (bool fast : {false, true}) {
    CK(cudaMemset(sc.down_buf, 0, n_pairs * H * sizeof(float)));
    moe_bank_down(act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y, H, false, &s16, L, nullptr, 0, {{0, E}, true});
    CK(cudaMemset(y, 0xFF, size_t(R) * H * sizeof(float)));
    moe_sum_slots(sc.down_buf, d_ew, R, top_k, H, y, false, L.st, fast, s16.down16);
    CK(cudaGetLastError());
    slots = slots && down(y, size_t(R) * H) == want;
  }
  std::printf("  %-4s moe_pairs_f16 %s: moe_down == the host's sums of binary16 pairs\n", direct ? "ok" : "FAIL",
              what.c_str());
  std::printf("  %-4s moe_pairs_f16 %s: deferred bank + moe_sum_slots (scalar, float4) == the same\n",
              slots ? "ok" : "FAIL", what.c_str());
  g_fail += !direct + !slots;

  // Finite FP16 overflow clamp: huge activations produce finite f32 pairs > 65504, which must clamp to +/-65504
  // rather than +/-Inf (so 0 * pair stays finite rather than NaN).
  Vec big_act = down(act, n_pairs * I);
  for (double& v : big_act) v *= 1e5;
  float* d_big_act = up(big_act);
  Vec zero_ew = ew;
  for (int r = 0; r < R; ++r) zero_ew[size_t(r) * top_k] = 0.0;
  float* d_zero_ew = up(zero_ew);
  CK(cudaMemset(sc.down_buf, 0, n_pairs * H * sizeof(float)));
  moe_bank_down(d_big_act, I, w_dn, d_eidx, d_zero_ew, R, top_k, H, I, y, H, false, &sc, L, nullptr, 0, {{0, E}, true});
  const Vec big_pairs = down(sc.down_buf, n_pairs * H);
  bool saw_overflow = false;
  Vec big_want(size_t(R) * H);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < H; ++c) {
      float t = 0.f;
      for (int k = 0; k < top_k; ++k) {
        const size_t pr = size_t(r) * top_k + k;
        const float pv = float(big_pairs[pr * H + c]);
        if (std::fabs(pv) > 65504.f && std::isfinite(pv)) saw_overflow = true;
        t = std::fmaf(float(zero_ew[pr]), float(from_f16(to_f16(clamp_f16(pv)))), t);
      }
      big_want[size_t(r) * H + c] = t;
    }
  CK(cudaMemset(y, 0xFF, size_t(R) * H * sizeof(float)));
  moe_down(d_big_act, I, w_dn, d_eidx, d_zero_ew, R, top_k, H, I, y, H, false, &s16, L);
  CK(cudaGetLastError());
  const Vec big_got = down(y, size_t(R) * H);
  bool all_finite = true;
  for (double v : big_got) all_finite = all_finite && std::isfinite(v);
  const bool clamp_ok = saw_overflow && all_finite && big_got == big_want;
  std::printf("  %-4s moe_pairs_f16 %s: finite overflow clamps to +/-65504 (no Inf/NaN)\n", clamp_ok ? "ok" : "FAIL",
              what.c_str());
  g_fail += !clamp_ok;
  CK(cudaFree(d_big_act));
  CK(cudaFree(d_zero_ew));
}

// The routed gate|up's dp4a tile on NVFP4 planes in 8 bits (k_moe_blocks_q8_dp4a_q8out) with two units a lane in
// flight at 2..16 rows (KernelOptions::moe_gu_units2) against one: a round's groups in 8 bits byte for byte at rows
// 1..16, routes drawn at random, tied (every row the same experts: tasks of four rows) and half tied, and
// moe_route_counted's pregrouped tasks on tied logits; stacked and separate gate|up, flat and paged planes, SwiGLU,
// SiTU with the fast and the exact activation and the gateless ReLU2 (the activations the kernel takes), with and
// without the groups' sums.  Then two units' 16-row groups, dequantized, against float64 on the inputs rounded to 8
// bits as the kernel takes them.
void test_moe_gu_units2() {
  std::printf("moe gate|up, two units a lane (moe_gu_units2) vs one\n");
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
  auto upload_u8 = [](const uint8_t* h, size_t n) {
    uint8_t* d = dev<uint8_t>(n);
    CK(cuda_copy(d, h, n, cudaMemcpyHostToDevice));
    return d;
  };
  // NVFP4 planes of `rows` rows of K: random codes, scales other than NaN; f64 the weights they give.
  auto planes = [](size_t rows, int K, std::vector<uint8_t>& q, std::vector<uint8_t>& s, Vec& f64) {
    const size_t n = rows * size_t(K);
    q.resize(n / 2);
    s.resize(n / 16);
    for (auto& b : q) b = uint8_t(rng() & 0xFFu);
    for (auto& b : s) {
      do b = uint8_t(rng() & 0xFFu);
      while ((b & 0x7Fu) == 0x7Fu);
    }
    static constexpr double kE2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    f64.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t code = (q[i / 2] >> (4 * (i & 1))) & 0xFu;
      f64[i] = (code & 8u ? -1.0 : 1.0) * kE2m1[code & 7u] * ops::e4m3_to_double(s[i / 16]);
    }
  };
  auto same_bytes = [](const void* a, const void* b, size_t n) {
    std::vector<uint8_t> ha(n), hb(n);
    CK(cuda_copy(ha.data(), a, n, cudaMemcpyDeviceToHost));
    CK(cuda_copy(hb.data(), b, n, cudaMemcpyDeviceToHost));
    return std::memcmp(ha.data(), hb.data(), n) == 0;
  };
  struct Shape {
    int H, I, E, G, top_k;
  };
  for (const Shape& sh :
       {Shape{2048, 512, 16, 4, 8}, Shape{512, 1152, 8, 2, 4}, Shape{2304, 96, 12, 4, 4}, Shape{256, 64, 8, 2, 3}}) {
    const int H = sh.H, I = sh.I, E = sh.E, G = sh.G, top_k = sh.top_k;
    constexpr int Rmax = 16;
    const int Mmax = Rmax * top_k;
    seed("moe_gu_units2", H, I, E, top_k);
    std::vector<uint8_t> g_q, g_s, u_q, u_s;
    Vec g_f64, u_f64;
    planes(size_t(E) * I, H, g_q, g_s, g_f64);
    planes(size_t(E) * I, H, u_q, u_s, u_f64);
    const size_t q_e = size_t(I) * (H / 2), s_e = size_t(I) * (H / 16);
    std::vector<uint8_t> gu_q(2 * E * q_e), gu_s(2 * E * s_e);  // stacked: an expert's I gate rows, then its I up rows
    for (int e = 0; e < E; ++e) {
      std::memcpy(&gu_q[2 * e * q_e], &g_q[e * q_e], q_e);
      std::memcpy(&gu_q[(2 * e + 1) * q_e], &u_q[e * q_e], q_e);
      std::memcpy(&gu_s[2 * e * s_e], &g_s[e * s_e], s_e);
      std::memcpy(&gu_s[(2 * e + 1) * s_e], &u_s[e * s_e], s_e);
    }
    Vec rsg_h(E), rsu_h(E);
    for (int e = 0; e < E; ++e) {
      rsg_h[e] = 0.25 + 0.0625 * double(rng() % 21);
      rsu_h[e] = 0.25 + 0.0625 * double(rng() % 21);
    }
    float* d_rsg = up(rsg_h);
    float* d_rsu = up(rsu_h);
    ExpertMat w_g{}, w_u{}, w_gu{};
    w_g.n_experts = w_u.n_experts = w_gu.n_experts = E;
    w_g.N = w_u.N = I;
    w_gu.N = 2 * I;
    w_g.q = upload_u8(g_q.data(), g_q.size());
    w_g.s = upload_u8(g_s.data(), g_s.size());
    w_g.rs = d_rsg;
    w_u.q = upload_u8(u_q.data(), u_q.size());
    w_u.s = upload_u8(u_s.data(), u_s.size());
    w_u.rs = d_rsu;
    w_gu.q = upload_u8(gu_q.data(), gu_q.size());
    w_gu.s = upload_u8(gu_s.data(), gu_s.size());
    w_gu.rs = d_rsg;
    // Paged: E / G groups, each its G experts' gate, up and stacked planes and gains at 256-byte offsets.
    const size_t g_s_off = align256(G * q_e), g_rs_off = align256(g_s_off + G * s_e);
    const size_t u_q_off = align256(g_rs_off + G * sizeof(float)), u_s_off = align256(u_q_off + G * q_e);
    const size_t u_rs_off = align256(u_s_off + G * s_e), gu_q_off = align256(u_rs_off + G * sizeof(float));
    const size_t gu_s_off = align256(gu_q_off + 2 * G * q_e), grp_bytes = align256(gu_s_off + 2 * G * s_e);
    std::vector<const uint8_t*> bases(E / G);
    std::vector<float> rsg_f(rsg_h.begin(), rsg_h.end()), rsu_f(rsu_h.begin(), rsu_h.end());
    for (int g = 0; g < E / G; ++g) {
      uint8_t* b = dev<uint8_t>(grp_bytes);
      CK(cuda_copy(b, &g_q[g * G * q_e], G * q_e, cudaMemcpyHostToDevice));
      CK(cuda_copy(b + g_s_off, &g_s[g * G * s_e], G * s_e, cudaMemcpyHostToDevice));
      CK(cuda_copy(b + g_rs_off, &rsg_f[g * G], G * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(b + u_q_off, &u_q[g * G * q_e], G * q_e, cudaMemcpyHostToDevice));
      CK(cuda_copy(b + u_s_off, &u_s[g * G * s_e], G * s_e, cudaMemcpyHostToDevice));
      CK(cuda_copy(b + u_rs_off, &rsu_f[g * G], G * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(b + gu_q_off, &gu_q[2 * g * G * q_e], 2 * G * q_e, cudaMemcpyHostToDevice));
      CK(cuda_copy(b + gu_s_off, &gu_s[2 * g * G * s_e], 2 * G * s_e, cudaMemcpyHostToDevice));
      bases[g] = b;
    }
    const uint8_t** d_bases = dev<const uint8_t*>(bases.size());
    CK(cuda_copy(d_bases, bases.data(), bases.size() * sizeof(void*), cudaMemcpyHostToDevice));
    const ExpertGroupTable gt_g{d_bases, 0, g_s_off, g_rs_off, G, 1};
    const ExpertGroupTable gt_u{d_bases, u_q_off, u_s_off, u_rs_off, G, 1};
    const ExpertGroupTable gt_gu{d_bases, gu_q_off, gu_s_off, g_rs_off, G, 1};

    MoeScratch sc{};
    sc.chunk_rows = Rmax;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = dev<int>(Mmax);
    sc.tasks = dev<MoeTask>(Mmax + E);
    sc.n_tasks = dev<int>(8);
    sc.stage_elems = std::max(size_t(Rmax) * H, size_t(Mmax) * I);
    sc.q8_a = dev<int8_t>(sc.stage_elems);
    sc.q8_d = dev<float>(sc.stage_elems / 32);
    sc.q8_s = dev<float>(sc.stage_elems / 16);
    const Vec x_h = randv(size_t(Rmax) * H, 0.005);
    float* x = up(x_h);
    KernelOptions ko = opts(TL);
    ko.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    ko.moe_dp4a = -1;
    Launch L = TL;
    L.opt = &ko;
    L.round_rows = true;
    float* q8_one = dev<float>(size_t(Mmax) * I);
    float* q8_two = dev<float>(size_t(Mmax) * I);
    int* d_ids = dev<int>(Mmax);

    struct Weights {
      const char* name;
      const ExpertMat* w;
      const ExpertMat* w_up;
      const ExpertGroupTable* gt;
      const ExpertGroupTable* gt_up;
    };
    const Weights gated[] = {{"stacked", &w_gu, nullptr, nullptr, nullptr},
                             {"stacked paged", &w_gu, nullptr, &gt_gu, nullptr},
                             {"separate", &w_g, &w_u, nullptr, nullptr},
                             {"separate paged", &w_g, &w_u, &gt_g, &gt_u}};
    const Weights gateless[] = {{"gateless", &w_g, nullptr, nullptr, nullptr},
                                {"gateless paged", &w_g, nullptr, &gt_g, nullptr}};
    const MoeAct swiglu{FLYX_MOE_SWIGLU}, situ{FLYX_MOE_SITU, 6.f, 8.f}, relu2{FLYX_MOE_RELU2};
    struct Case {
      const Weights* wt;
      MoeAct mact;
      const char* act;
      int situ_mode;
    };
    std::vector<Case> cases;
    for (const Weights& wt : gated) {
      cases.push_back({&wt, swiglu, "SwiGLU", kSituFast});
      cases.push_back({&wt, situ, "SiTU fast", kSituFast});
      cases.push_back({&wt, situ, "SiTU exact", kSituExact});
    }
    for (const Weights& wt : gateless) cases.push_back({&wt, relu2, "ReLU2", kSituFast});
    // One round both ways (grouped_in: the route's tasks); true when two units' bytes are one's.
    auto round_both = [&](const Weights& wt, const MoeAct& mact, int rows, bool sums, int grouped_in) {
      const int M = rows * top_k;
      ko.moe_gu_units2 = false;
      CK(cudaMemset(q8_one, 0xee, size_t(Mmax) * I * sizeof(float)));
      const MoeQ8Out a = moe_q8_out_in(q8_one, M, I, sums);
      moe_bank_gate_up_q8out(x, H, *wt.w, d_ids, rows, top_k, I, H, mact, a, &sc, L, false, BankRange{}, wt.w_up, wt.gt,
                             wt.gt_up, grouped_in);
      ko.moe_gu_units2 = true;
      CK(cudaMemset(q8_two, 0x5a, size_t(Mmax) * I * sizeof(float)));
      const MoeQ8Out b = moe_q8_out_in(q8_two, M, I, sums);
      moe_bank_gate_up_q8out(x, H, *wt.w, d_ids, rows, top_k, I, H, mact, b, &sc, L, false, BankRange{}, wt.w_up, wt.gt,
                             wt.gt_up, grouped_in);
      CK(cudaDeviceSynchronize());
      return same_bytes(a.q8_a, b.q8_a, size_t(M) * I) &&
             same_bytes(a.q8_d, b.q8_d, size_t(M) * (I / 32) * sizeof(float)) &&
             (!sums || same_bytes(a.q8_s, b.q8_s, size_t(M) * (I / 16) * sizeof(float)));
    };
    const std::string stag = "units2 " + std::to_string(H) + "x" + std::to_string(I) + " E=" + std::to_string(E) +
                             " top_k=" + std::to_string(top_k);

    // Routes: random; tied (every row the experts tied(0..top_k-1)); half tied (the first top_k / 2 tied).
    auto tied = [&](int k) { return (5 * k + 3) % E; };
    const char* route_names[] = {"random", "tied", "half tied"};
    std::vector<int> ids_h[3];
    for (int ri = 0; ri < 3; ++ri) {
      ids_h[ri].resize(size_t(Mmax));
      for (int r = 0; r < Rmax; ++r) {
        std::vector<int> row;
        const int n_tied = ri == 0 ? 0 : (ri == 1 ? top_k : top_k / 2);
        for (int k = 0; k < n_tied; ++k) row.push_back(tied(k));
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int e : perm)
          if (int(row.size()) < top_k && std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
        std::copy(row.begin(), row.end(), ids_h[ri].begin() + r * top_k);
      }
    }
    for (int ri = 0; ri < 3; ++ri) {
      CK(cuda_copy(d_ids, ids_h[ri].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));
      int rounds = 0;
      std::string first_bad;
      for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        ko.moe_situ = c.situ_mode;
        for (int rows = 1; rows <= Rmax; ++rows, ++rounds) {
          const bool sums = (rows + int(ci)) % 2 == 1;
          if (!round_both(*c.wt, c.mact, rows, sums, 0) && first_bad.empty())
            first_bad =
                std::string(c.wt->name) + " " + c.act + " R=" + std::to_string(rows) + (sums ? " with sums" : "");
        }
      }
      const bool ok = first_bad.empty();
      std::printf("  %-4s %-56s %s\n", ok ? "ok" : "FAIL",
                  (stag + " " + route_names[ri] + ": " + std::to_string(rounds) + " rounds == one").c_str(),
                  ok ? "bit-identical" : ("BIT MISMATCH at " + first_bad).c_str());
      if (!ok) ++g_fail;
    }

    // moe_route_counted's pregrouped tasks (bm = 4) on logits of five levels: ties the route breaks by expert index.
    {
      Vec logits_h(size_t(Rmax) * E);
      for (auto& v : logits_h) v = 0.5 * double(int(rng() % 5));
      float* d_logits = up(logits_h);
      float* r_w = dev<float>(Mmax);
      uint32_t* r_hist = dev<uint32_t>(E);
      bool ok = true, pregrouped = true;
      for (const int rows : {2, 3, 5, 8, 13, 16}) {
        const bool pre = moe_route_counted(d_logits, nullptr, rows, E, top_k, false, true, 1e-20f, 1.f, d_ids, r_w,
                                           r_hist, L, &sc, 4);
        pregrouped = pregrouped && pre;
        for (const Case& c : cases) {
          ko.moe_situ = c.situ_mode;
          ok = round_both(*c.wt, c.mact, rows, rows % 3 == 0, pre ? 4 : 0) && ok;
        }
      }
      std::printf("  %-4s %-56s %s\n", ok && pregrouped ? "ok" : "FAIL",
                  (stag + " moe_route_counted(bm=4) tasks == one").c_str(),
                  ok ? (pregrouped ? "bit-identical" : "NOT PREGROUPED") : "BIT MISMATCH");
      if (!ok || !pregrouped) ++g_fail;
      for (void* p : std::initializer_list<void*>{d_logits, r_w, r_hist}) CK(cudaFree(p));
    }

    // Gate 4 row invariance (R = 1 == R in {2, 3, 4, 8, 12, 16}) for both U = 1 and U = 2 across tied and half-tied
    // routes with half-group sums enabled: directly cross-checks BT = 1 (C = 1, 2-pass cached-act / streaming,
    // DIRECT_R1 U = 2 and multi-row nb = 1 U = 1 & U = 2) against BT = 2 (C = 2, 1-pass: gated U = 1 PING_PONG,
    // U = 2 & gateless raw[U][NC]) and BT = 4 (partial nb = 3 & full nb = 4: pair-streaming C = 1 2-pass gated for
    // U = 1 and C = 2 1-pass gateless for U = 1 & U = 2; gated U = 2 C = 2 1-pass PING_PONG).
    {
      float* q8_r1 = dev<float>(size_t(top_k) * I);
      const Case inv_cases[] = {
          {&gated[0], swiglu, "stacked SwiGLU", kSituFast},
          {&gated[3], situ, "separate paged SiTU exact", kSituExact},
          {&gateless[1], relu2, "gateless paged ReLU2", kSituFast},
      };
      bool ok = true;
      std::string first_bad;
      for (const int ri : {1, 2}) {
        CK(cuda_copy(d_ids, ids_h[ri].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));
        for (const Case& c : inv_cases) {
          ko.moe_situ = c.situ_mode;
          ko.moe_gu_units2 = false;
          const MoeQ8Out ref_q = moe_q8_out_in(q8_one, Mmax, I, true);
          const MoeQ8Out one_q = moe_q8_out_in(q8_r1, top_k, I, true);
          for (int r = 0; r < Rmax; ++r) {
            moe_bank_gate_up_q8out(x + size_t(r) * H, H, *c.wt->w, d_ids + r * top_k, 1, top_k, I, H, c.mact, one_q,
                                   &sc, L, false, BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up);
            CK(cuda_copy(ref_q.q8_a + size_t(r) * top_k * I, one_q.q8_a, size_t(top_k) * I, cudaMemcpyDeviceToDevice));
            CK(cuda_copy(ref_q.q8_d + size_t(r) * top_k * (I / 32), one_q.q8_d,
                         size_t(top_k) * (I / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(ref_q.q8_s + size_t(r) * top_k * (I / 16), one_q.q8_s,
                         size_t(top_k) * (I / 16) * sizeof(float), cudaMemcpyDeviceToDevice));
          }
          for (const bool u2 : {false, true}) {
            ko.moe_gu_units2 = u2;
            for (const int rows : {1, 2, 3, 4, 8, 12, 16}) {
              const int M = rows * top_k;
              CK(cudaMemset(q8_two, 0x5a, size_t(Mmax) * I * sizeof(float)));
              const MoeQ8Out got_q = moe_q8_out_in(q8_two, M, I, true);
              moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, rows, top_k, I, H, c.mact, got_q, &sc, L, false,
                                     BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up);
              CK(cudaDeviceSynchronize());
              const bool same = same_bytes(got_q.q8_a, ref_q.q8_a, size_t(M) * I) &&
                                same_bytes(got_q.q8_d, ref_q.q8_d, size_t(M) * (I / 32) * sizeof(float)) &&
                                same_bytes(got_q.q8_s, ref_q.q8_s, size_t(M) * (I / 16) * sizeof(float));
              if (!same) {
                ok = false;
                if (first_bad.empty())
                  first_bad = std::string(route_names[ri]) + " " + c.act + " u2=" + std::to_string(int(u2)) +
                              " R=" + std::to_string(rows);
              }
            }
          }
        }
      }
      std::printf("  %-4s %-56s %s\n", ok ? "ok" : "FAIL",
                  (stag + " row invariance R=1..16 (U=1 & U=2)").c_str(),
                  ok ? "bit-identical" : ("BIT MISMATCH at " + first_bad).c_str());
      if (!ok) ++g_fail;
      CK(cudaFree(q8_r1));
    }

    // Active PDL Rule 5 verification (write_late poisoning all producer-written buffers) for both U = 1 and U = 2:
    //   A) DIRECT_R1: poisons q8_a, q8_d, eidx;
    //   B) !DIRECT_R1 R=16 grouped_in=4: poisons q8_a, q8_d, tasks, n_tasks, pairs on half-tied routes (BT=1/2/4).
    if (H == 2048 || H == 256) {
      int8_t* d_q8a_src = dev<int8_t>(size_t(Rmax) * H);
      float* d_q8d_src = dev<float>(size_t(Rmax) * (H / 32));
      int* d_ids_src = dev<int>(Mmax);
      MoeTask* d_tasks_src = dev<MoeTask>(Mmax + E);
      int* d_ntasks_src = dev<int>(8);
      int* d_pairs_src = dev<int>(Mmax);
      CK(cuda_copy(d_ids_src, ids_h[2].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));

      moe_stage_q8(x, H, H, Rmax, sc, false, TL.st);
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(d_q8a_src, sc.q8_a, size_t(Rmax) * H, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(d_q8d_src, sc.q8_d, size_t(Rmax) * (H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));

      // Populate valid bm=4 grouped tasks for half-tied routes (ids_h[2]) so Test B can write them late.
      ko.moe_situ = kSituFast;
      ko.moe_gu_units2 = false;
      const MoeQ8Out tmp_q = moe_q8_out_in(q8_one, Mmax, I, false);
      moe_bank_gate_up_q8out(x, H, *gated[0].w, d_ids_src, Rmax, top_k, I, H, swiglu, tmp_q, &sc, L, true);
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(d_tasks_src, sc.tasks, size_t(Mmax + E) * sizeof(MoeTask), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(d_ntasks_src, sc.n_tasks, sizeof(int), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(d_pairs_src, sc.pairs, size_t(Mmax) * sizeof(int), cudaMemcpyDeviceToDevice));

      KernelOptions ko_late = ko;
      Launch L_late = late_launch(&ko_late);
      L_late.round_rows = true;

      const Case pdl_cases[] = {
          {&gated[0], swiglu, "stacked SwiGLU", kSituFast},
          {&gated[3], situ, "separate paged SiTU exact", kSituExact},
          {&gateless[1], relu2, "gateless paged ReLU2", kSituFast},
      };

      bool pdl_ok = true;
      std::string pdl_bad;
      auto check_q8 = [&](const MoeQ8Out& a, const MoeQ8Out& b, int M, bool sums) {
        return same_bytes(a.q8_a, b.q8_a, size_t(M) * I) &&
               same_bytes(a.q8_d, b.q8_d, size_t(M) * (I / 32) * sizeof(float)) &&
               (!sums || same_bytes(a.q8_s, b.q8_s, size_t(M) * (I / 16) * sizeof(float)));
      };

      for (const bool u2 : {false, true}) {
        ko.moe_gu_units2 = u2;
        ko_late.moe_gu_units2 = u2;
        for (const Case& c : pdl_cases) {
          ko.moe_situ = c.situ_mode;
          ko_late.moe_situ = c.situ_mode;
          const bool sums = (c.situ_mode == kSituExact);

          // Reference for R = 1 on d_ids_src.
          CK(cuda_copy(sc.q8_a, d_q8a_src, size_t(H), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.q8_d, d_q8d_src, size_t(H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(d_ids, d_ids_src, size_t(top_k) * sizeof(int), cudaMemcpyDeviceToDevice));
          CK(cudaMemset(q8_one, 0xee, size_t(Mmax) * I * sizeof(float)));
          const MoeQ8Out ref1 = moe_q8_out_in(q8_one, top_k, I, sums);
          moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, 1, top_k, I, H, c.mact, ref1, &sc, L, true, BankRange{},
                                 c.wt->w_up, c.wt->gt, c.wt->gt_up, 0);
          CK(cudaDeviceSynchronize());

          // Test A: DIRECT_R1 with q8_a, q8_d, eidx all written late.
          {
            CK(cudaMemsetAsync(q8_two, 0x5a, size_t(Mmax) * I * sizeof(float), late_stream()));
            const MoeQ8Out got = moe_q8_out_in(q8_two, top_k, I, sums);
            const LateSpan sp[3] = {{sc.q8_a, d_q8a_src, size_t(H)},
                                    {sc.q8_d, d_q8d_src, size_t(H / 32) * sizeof(float)},
                                    {d_ids, d_ids_src, size_t(top_k) * sizeof(int)}};
            write_late(sp, 3, late_stream());
            moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, 1, top_k, I, H, c.mact, got, &sc, L_late, true, BankRange{},
                                   c.wt->w_up, c.wt->gt, c.wt->gt_up, 0);
            CK(cudaStreamSynchronize(late_stream()));
            if (!check_q8(ref1, got, top_k, sums)) {
              pdl_ok = false;
              if (pdl_bad.empty()) pdl_bad = std::string("A(R1 write_late) ") + c.act + " u2=" + std::to_string(int(u2));
            }
          }

          // Test B: !DIRECT_R1 (R = 16, grouped_in = 4) with q8_a, q8_d, tasks, n_tasks, pairs all written late.
          {
            CK(cuda_copy(sc.q8_a, d_q8a_src, size_t(Rmax) * H, cudaMemcpyDeviceToDevice));
            CK(cuda_copy(sc.q8_d, d_q8d_src, size_t(Rmax) * (H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(sc.tasks, d_tasks_src, size_t(Mmax + E) * sizeof(MoeTask), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(sc.n_tasks, d_ntasks_src, sizeof(int), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(sc.pairs, d_pairs_src, size_t(Mmax) * sizeof(int), cudaMemcpyDeviceToDevice));
            CK(cudaMemset(q8_one, 0xee, size_t(Mmax) * I * sizeof(float)));
            const MoeQ8Out ref16 = moe_q8_out_in(q8_one, Mmax, I, sums);
            moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids_src, Rmax, top_k, I, H, c.mact, ref16, &sc, L, true,
                                   BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up, 4);
            CK(cudaDeviceSynchronize());

            CK(cudaMemsetAsync(q8_two, 0x5a, size_t(Mmax) * I * sizeof(float), late_stream()));
            const MoeQ8Out got = moe_q8_out_in(q8_two, Mmax, I, sums);
            const LateSpan sp[5] = {{sc.q8_a, d_q8a_src, size_t(Rmax) * H},
                                    {sc.q8_d, d_q8d_src, size_t(Rmax) * (H / 32) * sizeof(float)},
                                    {sc.tasks, d_tasks_src, size_t(Mmax + E) * sizeof(MoeTask)},
                                    {sc.n_tasks, d_ntasks_src, sizeof(int)},
                                    {sc.pairs, d_pairs_src, size_t(Mmax) * sizeof(int)}};
            write_late(sp, 5, late_stream());
            moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids_src, Rmax, top_k, I, H, c.mact, got, &sc, L_late, true,
                                   BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up, 4);
            CK(cudaStreamSynchronize(late_stream()));
            if (!check_q8(ref16, got, Mmax, sums)) {
              pdl_ok = false;
              if (pdl_bad.empty()) pdl_bad = std::string("B(R16 write_late) ") + c.act + " u2=" + std::to_string(int(u2));
            }
          }
        }
      }
      std::printf("  %-4s %-56s %s\n", pdl_ok ? "ok" : "FAIL",
                  (stag + " PDL write_late (R=1 & R=16)").c_str(),
                  pdl_ok ? "bit-identical" : ("BIT MISMATCH at " + pdl_bad).c_str());
      if (!pdl_ok) ++g_fail;
      for (void* p : std::initializer_list<void*>{d_q8a_src, d_q8d_src, d_ids_src, d_tasks_src, d_ntasks_src,
                                                  d_pairs_src})
        CK(cudaFree(p));
    }

    // Gate 1: R = 1 (BT = 1, C = 1 2-pass cached-act), tied R = 2 (BT = 2, C = 2 1-pass), and 16-row groups
    // (BT = 1, 2, 4), dequantized, against float64 (gate and up on the inputs rounded to 8 bits, the gains, the
    // activation); a group's 8 bits round each value by at most half a step of its largest / 127.
    if (H == 2048 || H == 512 || H == 2304) {
      Vec x_q8 = x_h;
      for (int r = 0; r < Rmax; ++r) round_q8_inplace(&x_q8[size_t(r) * H], H);
      struct F64Case {
        const Weights* wt;
        MoeAct mact;
        const char* label;
        bool u2;
        int ri;
        int rows;
      };
      const F64Case f64_cases[] = {
          {&gated[0], swiglu, "SwiGLU", false, 0, 1},
          {&gateless[1], relu2, "ReLU2", false, 1, 1},
          {&gated[0], swiglu, "SwiGLU", false, 1, 2},
          {&gated[0], swiglu, "SwiGLU", false, 0, Rmax},
          {&gated[3], situ, "SiTU", true, 0, Rmax},
          {&gateless[1], relu2, "ReLU2", true, 1, Rmax},
      };
      for (const F64Case& fc : f64_cases) {
        const int M = fc.rows * top_k;
        CK(cuda_copy(d_ids, ids_h[fc.ri].data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice));
        ko.moe_situ = kSituExact;
        ko.moe_gu_units2 = fc.u2;
        CK(cudaMemset(q8_two, 0x5a, size_t(Mmax) * I * sizeof(float)));
        const MoeQ8Out b = moe_q8_out_in(q8_two, M, I, false);
        moe_bank_gate_up_q8out(x, H, *fc.wt->w, d_ids, fc.rows, top_k, I, H, fc.mact, b, &sc, L, false, BankRange{},
                               fc.wt->w_up, fc.wt->gt, fc.wt->gt_up);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> qa(size_t(M) * I);
        std::vector<float> qd(size_t(M) * (I / 32));
        CK(cuda_copy(qa.data(), b.q8_a, qa.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(qd.data(), b.q8_d, qd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Vec got(size_t(M) * I), want(size_t(M) * I);
        Vec gv(static_cast<size_t>(I)), uv(static_cast<size_t>(I));
        for (int p = 0; p < M; ++p) {
          const int r = p / top_k, e = ids_h[fc.ri][size_t(p)];
          ops::linear_expert_f64(&x_q8[size_t(r) * H], H, g_f64.data(), e, I, gv.data());
          if (fc.mact.kind != FLYX_MOE_RELU2)
            ops::linear_expert_f64(&x_q8[size_t(r) * H], H, u_f64.data(), e, I, uv.data());
          const double rs_u = fc.wt->w_up ? rsu_h[e] : rsg_h[e];
          for (int i = 0; i < I; ++i) {
            const double gval = gv[i] * rsg_h[e];
            if (fc.mact.kind == FLYX_MOE_RELU2) {
              want[size_t(p) * I + i] = ops::relu2(gval);
            } else {
              const double uval = uv[i] * rs_u;
              want[size_t(p) * I + i] =
                  fc.mact.kind == FLYX_MOE_SITU
                      ? ops::situ(gval, uval, double(moe_situ_beta(fc.mact)), double(moe_situ_linear_beta(fc.mact)))
                      : ops::silu(gval) * uval;
            }
            got[size_t(p) * I + i] = double(qa[size_t(p) * I + i]) * double(qd[size_t(p) * (I / 32) + i / 32]);
          }
        }
        expect(stag + " R=" + std::to_string(fc.rows) + " " + fc.wt->name + " " + fc.label + " vs float64", got, want,
               5e-3);
      }
    }

    for (const uint8_t* b : bases) CK(cudaFree(const_cast<uint8_t*>(b)));
    for (void* p : std::initializer_list<void*>{d_bases, d_rsg, d_rsu, const_cast<uint8_t*>(w_g.q),
                                                const_cast<uint8_t*>(w_g.s), const_cast<uint8_t*>(w_u.q),
                                                const_cast<uint8_t*>(w_u.s), const_cast<uint8_t*>(w_gu.q),
                                                const_cast<uint8_t*>(w_gu.s), sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a,
                                                sc.q8_d, sc.q8_s, x, q8_one, q8_two, d_ids})
      CK(cudaFree(p));
  }
}

// 0-ULP UnitLocal/Q8Local support in k_moe_blocks_q8_dp4a_q8out across all five 256-value kMoeDp4aTypes with shared
// Q8 LUTs (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS; FIQ2_S exercises 8-lane warp shuffles inside unit_codes and
// unit_factors, FIQ2_S/IQ2_XS exercise SUB=16): verifies moe_dp4a_q8out_takes, 0-ULP parity against
// k_moe_blocks_q8_dp4a + moe_stage_q8 (gated SwiGLU/SiTU fast & exact, stacked & separate, flat & paged, gateless
// ReLU2 plain & capped, with and without half-group sums), Gate 4 row-count invariance across every R = 1..16
// (explicitly including w7 and w15) on tied and half-tied routes, Gate 1 against float64 across K = 256, 512, 2048,
// 2560 and I = 64, 512, and active PDL Rule 5 verification via write_late (including end-to-end gu_q8out ->
// pdl_preload moe_bank_down_grouped).
void test_moe_q8out_unitlocal() {
  std::printf("moe q8out UnitLocal (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS)\n");
  expect_dependents_start_early();
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
  auto same_bytes = [](const void* a, const void* b, size_t n) {
    std::vector<uint8_t> ha(n), hb(n);
    CK(cuda_copy(ha.data(), a, n, cudaMemcpyDeviceToHost));
    CK(cuda_copy(hb.data(), b, n, cudaMemcpyDeviceToHost));
    return std::memcmp(ha.data(), hb.data(), n) == 0;
  };
  auto check_q8 = [&](const MoeQ8Out& a, const MoeQ8Out& b, int M, int I, bool sums) {
    return same_bytes(a.q8_a, b.q8_a, size_t(M) * I) &&
           same_bytes(a.q8_d, b.q8_d, size_t(M) * (I / 32) * sizeof(float)) &&
           (!sums || same_bytes(a.q8_s, b.q8_s, size_t(M) * (I / 16) * sizeof(float)));
  };

  constexpr int dtypes[] = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ2_XS,
                            FLYX_DT_GGML_IQ2_XXS};
  struct Shape {
    int H, I, E, G, top_k;
  };
  const Shape shapes[] = {
      {256, 64, 8, 2, 4},    // units=8 (1 8-lane group), I=64
      {512, 512, 8, 2, 4},   // units=16 (2 8-lane groups), I=512 (half-warp down K=512)
      {2048, 512, 8, 2, 4},  // Qwen4 exact K=2048 (units=64 == 32*CACHE_U), I=512
      {2560, 64, 8, 2, 4},   // units=80 > 32*2 (streaming fallback gated, CACHE_U=3 partial tail gateless)
  };

  for (const int dtype : dtypes) {
    const BlockType& bt = block_type(dtype);
    const BlockLayout lo = blocks_layout(dtype);
    for (const Shape& sh : shapes) {
      const int H = sh.H, I = sh.I, E = sh.E, G = sh.G, top_k = sh.top_k;
      constexpr int Rmax = 16;
      const int Mmax = Rmax * top_k;
      const bool has_dn = (I % lo.values == 0);
      seed("moe_q8out_unitlocal", dtype, H, I, E, top_k);

      const size_t n_w = size_t(E) * size_t(I) * size_t(H);
      const std::vector<uint8_t> g_raw = random_blocks(bt, n_w / size_t(lo.values));
      const std::vector<uint8_t> u_raw = random_blocks(bt, n_w / size_t(lo.values));
      const size_t file_e = size_t(I) * size_t(H / lo.values) * size_t(lo.bytes);
      std::vector<uint8_t> gu_raw(2 * size_t(E) * file_e);
      for (int e = 0; e < E; ++e) {
        std::memcpy(&gu_raw[2 * size_t(e) * file_e], &g_raw[size_t(e) * file_e], file_e);
        std::memcpy(&gu_raw[(2 * size_t(e) + 1) * file_e], &u_raw[size_t(e) * file_e], file_e);
      }

      Vec g_f64(n_w), u_f64(n_w);
      for (size_t i = 0; i < n_w; ++i) {
        g_f64[i] = ops::ggml::value(dtype, g_raw.data(), i);
        u_f64[i] = ops::ggml::value(dtype, u_raw.data(), i);
      }

      Vec rsg_h(E), rsu_h(E);
      for (int e = 0; e < E; ++e) {
        rsg_h[e] = 0.25 + 0.0625 * double(rng() % 21);
        rsu_h[e] = 0.25 + 0.0625 * double(rng() % 21);
      }
      float* d_rsg = up(rsg_h);
      float* d_rsu = up(rsu_h);

      ExpertMat w_g{}, w_u{}, w_gu{}, w_dn{};
      w_g.n_experts = w_u.n_experts = w_gu.n_experts = E;
      w_g.N = w_u.N = I;
      w_gu.N = 2 * I;
      w_g.blk = up_blocks(dtype, g_raw, E * I);
      w_g.blk.q8 = true;
      w_g.rs = d_rsg;
      w_u.blk = up_blocks(dtype, u_raw, E * I);
      w_u.blk.q8 = true;
      w_u.rs = d_rsu;
      w_gu.blk = up_blocks(dtype, gu_raw, 2 * E * I);
      w_gu.blk.q8 = true;
      w_gu.rs = d_rsg;
      if (has_dn) {
        const size_t n_dn = size_t(E) * size_t(H) * size_t(I);
        const std::vector<uint8_t> dn_raw = random_blocks(bt, n_dn / size_t(lo.values));
        w_dn.n_experts = E;
        w_dn.N = H;
        w_dn.blk = up_blocks(dtype, dn_raw, E * H);
        w_dn.blk.q8 = true;
        w_dn.rs = d_rsg;
      }

      const size_t q_e = size_t(I) * size_t(H / lo.values) * size_t(lo.stride);
      const size_t s_e = size_t(I) * size_t(H / lo.values) * size_t(lo.scales) * sizeof(uint16_t);
      const size_t dn_q_e = has_dn ? size_t(H) * size_t(I / lo.values) * size_t(lo.stride) : 0;
      const size_t dn_s_e = has_dn ? size_t(H) * size_t(I / lo.values) * size_t(lo.scales) * sizeof(uint16_t) : 0;

      const size_t g_s_off = align256(G * q_e);
      const size_t g_rs_off = align256(g_s_off + G * s_e);
      const size_t u_q_off = align256(g_rs_off + G * sizeof(float));
      const size_t u_s_off = align256(u_q_off + G * q_e);
      const size_t u_rs_off = align256(u_s_off + G * s_e);
      const size_t gu_q_off = align256(u_rs_off + G * sizeof(float));
      const size_t gu_s_off = align256(gu_q_off + 2 * G * q_e);
      const size_t dn_q_off = align256(gu_s_off + 2 * G * s_e);
      const size_t dn_s_off = align256(dn_q_off + G * dn_q_e);
      const size_t grp_bytes = align256(dn_s_off + G * dn_s_e);

      std::vector<const uint8_t*> bases(E / G);
      std::vector<float> rsg_f(rsg_h.begin(), rsg_h.end()), rsu_f(rsu_h.begin(), rsu_h.end());
      for (int g = 0; g < E / G; ++g) {
        uint8_t* b = dev<uint8_t>(grp_bytes);
        CK(cuda_copy(b, w_g.blk.data + size_t(g) * G * q_e, G * q_e, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(b + g_s_off, reinterpret_cast<const uint8_t*>(w_g.blk.scales) + size_t(g) * G * s_e, G * s_e,
                     cudaMemcpyDeviceToDevice));
        CK(cuda_copy(b + g_rs_off, &rsg_f[g * G], G * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(b + u_q_off, w_u.blk.data + size_t(g) * G * q_e, G * q_e, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(b + u_s_off, reinterpret_cast<const uint8_t*>(w_u.blk.scales) + size_t(g) * G * s_e, G * s_e,
                     cudaMemcpyDeviceToDevice));
        CK(cuda_copy(b + u_rs_off, &rsu_f[g * G], G * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(b + gu_q_off, w_gu.blk.data + 2 * size_t(g) * G * q_e, 2 * G * q_e, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(b + gu_s_off, reinterpret_cast<const uint8_t*>(w_gu.blk.scales) + 2 * size_t(g) * G * s_e,
                     2 * G * s_e, cudaMemcpyDeviceToDevice));
        if (has_dn) {
          CK(cuda_copy(b + dn_q_off, w_dn.blk.data + size_t(g) * G * dn_q_e, G * dn_q_e, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(b + dn_s_off, reinterpret_cast<const uint8_t*>(w_dn.blk.scales) + size_t(g) * G * dn_s_e,
                       G * dn_s_e, cudaMemcpyDeviceToDevice));
        }
        bases[g] = b;
      }
      const uint8_t** d_bases = dev<const uint8_t*>(bases.size());
      CK(cuda_copy(d_bases, bases.data(), bases.size() * sizeof(void*), cudaMemcpyHostToDevice));
      const ExpertGroupTable gt_g{d_bases, 0, g_s_off, g_rs_off, G, 1};
      const ExpertGroupTable gt_u{d_bases, u_q_off, u_s_off, u_rs_off, G, 1};
      const ExpertGroupTable gt_gu{d_bases, gu_q_off, gu_s_off, g_rs_off, G, 1};
      const ExpertGroupTable gt_dn{d_bases, dn_q_off, dn_s_off, g_rs_off, G, 1};

      MoeScratch sc{};
      sc.chunk_rows = Rmax;
      sc.max_experts = E;
      sc.max_top_k = top_k;
      sc.pairs = dev<int>(Mmax);
      sc.tasks = dev<MoeTask>(Mmax + E);
      sc.n_tasks = dev<int>(8);
      sc.down_buf = dev<float>(size_t(Mmax) * size_t(std::max(H, I)));
      sc.stage_elems = std::max(size_t(Rmax) * H, size_t(Mmax) * I);
      sc.q8_a = dev<int8_t>(sc.stage_elems);
      sc.q8_d = dev<float>(sc.stage_elems / 32);
      sc.q8_s = dev<float>(sc.stage_elems / 16);

      const Vec x_h = randv(size_t(Rmax) * H, 0.05);
      float* x = up(x_h);
      float* d_ew = up(randv(size_t(Mmax), 0.5));
      float* q8_got = dev<float>(size_t(Mmax) * I);
      float* q8_ref = dev<float>(size_t(Mmax) * I);
      float* q8_r1 = dev<float>(size_t(top_k) * I);
      float* ref_raw = dev<float>(size_t(Mmax) * I);
      float* ref_act = dev<float>(size_t(Mmax) * I);
      float* ref_down = dev<float>(size_t(Rmax) * H);
      float* got_down = dev<float>(size_t(Rmax) * H);
      int* d_ids = dev<int>(Mmax);

      KernelOptions ko = opts(TL);
      ko.moe_dp4a = -1;
      Launch L = TL;
      L.opt = &ko;
      L.round_rows = true;

      KernelOptions ko_ref = opts(TL);
      ko_ref.moe_dp4a = 0;  // forces k_moe_blocks_q8_dp4a (original tile)
      Launch L_ref = TL;
      L_ref.opt = &ko_ref;
      L_ref.round_rows = true;

      const std::string stag = std::string("q8out ") + bt.name + " " + std::to_string(H) + "x" + std::to_string(I);

      // Verify moe_dp4a_q8out_takes accepts all 5 UnitLocal types (stacked, separate, gateless) and respects moe_dp4a.
      const bool takes_ok = moe_dp4a_q8out_takes(w_gu, 1, top_k, I, H, &sc, L, nullptr, FLYX_MOE_SWIGLU) &&
                            moe_dp4a_q8out_takes(w_g, Rmax, top_k, I, H, &sc, L, &w_u, FLYX_MOE_SITU) &&
                            moe_dp4a_q8out_takes(w_g, Rmax, top_k, I, H, &sc, L, nullptr, FLYX_MOE_RELU2) &&
                            !moe_dp4a_q8out_takes(w_gu, 1, top_k, I, H, &sc, L_ref, nullptr, FLYX_MOE_SWIGLU);
      std::printf("  %-4s %-56s\n", takes_ok ? "ok" : "FAIL", (stag + " moe_dp4a_q8out_takes").c_str());
      if (!takes_ok) ++g_fail;

      // Routes: random (0), tied (1: forces full nb=4 and nb=2/3 boundaries), half-tied (2: mixes nb=1,2,3,4).
      auto tied = [&](int k) { return (5 * k + 3) % E; };
      const char* route_names[] = {"random", "tied", "half-tied"};
      std::vector<int> ids_h[3];
      for (int ri = 0; ri < 3; ++ri) {
        ids_h[ri].resize(size_t(Mmax));
        for (int r = 0; r < Rmax; ++r) {
          std::vector<int> row;
          const int n_tied = ri == 0 ? 0 : (ri == 1 ? top_k : top_k / 2);
          for (int k = 0; k < n_tied; ++k) row.push_back(tied(k));
          std::vector<int> perm(E);
          for (int e = 0; e < E; ++e) perm[e] = e;
          std::shuffle(perm.begin(), perm.end(), rng);
          for (int e : perm)
            if (int(row.size()) < top_k && std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
          std::copy(row.begin(), row.end(), ids_h[ri].begin() + r * top_k);
        }
      }

      struct Weights {
        const char* name;
        const ExpertMat* w;
        const ExpertMat* w_up;
        const ExpertGroupTable* gt;
        const ExpertGroupTable* gt_up;
      };
      const Weights w_stk{"stacked", &w_gu, nullptr, nullptr, nullptr};
      const Weights w_stk_p{"stacked paged", &w_gu, nullptr, &gt_gu, nullptr};
      const Weights w_sep_p{"separate paged", &w_g, &w_u, &gt_g, &gt_u};
      const Weights w_gl{"gateless", &w_g, nullptr, nullptr, nullptr};
      const Weights w_gl_p{"gateless paged", &w_g, nullptr, &gt_g, nullptr};

      const MoeAct swiglu{FLYX_MOE_SWIGLU};
      const MoeAct situ{FLYX_MOE_SITU, 6.f, 8.f};
      const MoeAct relu2_plain{FLYX_MOE_RELU2, 0.f, 0.f};
      const MoeAct relu2_lim{FLYX_MOE_RELU2, 0.f, 16.f};

      struct Case {
        const Weights* wt;
        MoeAct mact;
        const char* act;
        int situ_mode;
      };
      const Case parity_cases[] = {
          {&w_stk, swiglu, "SwiGLU fast", kSituFast},
          {&w_stk_p, swiglu, "SwiGLU exact", kSituExact},
          {&w_sep_p, situ, "SiTU fast", kSituFast},
          {&w_sep_p, situ, "SiTU exact", kSituExact},
          {&w_gl, relu2_plain, "ReLU2", kSituFast},
          {&w_gl_p, relu2_lim, "ReLU2 lim=16", kSituFast},
      };

      // 1. 0-ULP parity: gu_q8out == k_moe_blocks_q8_dp4a (+ moe_act_rows) + moe_stage_q8.
      {
        CK(cuda_copy(d_ids, ids_h[2].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));
        bool ok = true;
        std::string first_bad;
        const std::vector<bool> sum_modes = (I % 128 == 0) ? std::vector<bool>{false, true} : std::vector<bool>{false};
        for (const Case& c : parity_cases) {
          ko.moe_situ = c.situ_mode;
          ko_ref.moe_situ = c.situ_mode;
          const bool gl = c.mact.kind == FLYX_MOE_RELU2;
          for (const int rows : {1, 2, 3, 4, 7, 8, 15, 16}) {
            const int M = rows * top_k;
            if (gl) {
              moe_gate_up(x, H, *c.wt->w, d_ids, rows, top_k, I, H, c.mact, false, ref_raw, I, &sc, L_ref, false);
              moe_act_rows(ref_raw, I, I, c.mact, d_ids, ref_act, I, M, TL.st);
            } else {
              moe_gate_up(x, H, *c.wt->w, d_ids, rows, top_k, I, H, c.mact, true, ref_act, I, &sc, L_ref, false, nullptr,
                          nullptr, c.wt->w_up);
            }
            for (const bool sums : sum_modes) {
              CK(cudaMemset(q8_ref, 0xee, size_t(Mmax) * I * sizeof(float)));
              const MoeQ8Out rq = moe_q8_out_in(q8_ref, M, I, sums);
              const MoeScratch rsc = moe_down_scratch(sc, rq, M, I);
              moe_stage_q8(ref_act, I, I, M, rsc, sums, TL.st);

              CK(cudaMemset(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float)));
              const MoeQ8Out gq = moe_q8_out_in(q8_got, M, I, sums);
              moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, rows, top_k, I, H, c.mact, gq, &sc, L, false, BankRange{},
                                     c.wt->w_up, c.wt->gt, c.wt->gt_up);
              CK(cudaDeviceSynchronize());
              if (!check_q8(gq, rq, M, I, sums)) {
                ok = false;
                if (first_bad.empty())
                  first_bad = std::string(c.wt->name) + " " + c.act + " R=" + std::to_string(rows) +
                              (sums ? " sums" : "");
              }
            }
          }
        }
        std::printf("  %-4s %-56s %s\n", ok ? "ok" : "FAIL", (stag + " == blocks_q8 + stage_q8").c_str(),
                    ok ? "bit-identical" : ("BIT MISMATCH at " + first_bad).c_str());
        if (!ok) ++g_fail;
      }

      // 2. Gate 4 row-count invariance across every R = 1..16 (explicitly including w7 and w15) on random, tied & half-tied.
      {
        const Case inv_cases[] = {
            {&w_stk, swiglu, "stacked SwiGLU", kSituFast},
            {&w_sep_p, situ, "separate paged SiTU exact", kSituExact},
            {&w_gl_p, relu2_plain, "gateless paged ReLU2", kSituFast},
        };
        bool ok = true;
        std::string first_bad;
        for (const int ri : {0, 1, 2}) {
          CK(cuda_copy(d_ids, ids_h[ri].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));
          for (const Case& c : inv_cases) {
            ko.moe_situ = c.situ_mode;
            const MoeQ8Out ref_q = moe_q8_out_in(q8_ref, Mmax, I, true);
            const MoeQ8Out one_q = moe_q8_out_in(q8_r1, top_k, I, true);
            for (int r = 0; r < Rmax; ++r) {
              moe_bank_gate_up_q8out(x + size_t(r) * H, H, *c.wt->w, d_ids + r * top_k, 1, top_k, I, H, c.mact, one_q,
                                     &sc, L, false, BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up);
              CK(cuda_copy(ref_q.q8_a + size_t(r) * top_k * I, one_q.q8_a, size_t(top_k) * I,
                           cudaMemcpyDeviceToDevice));
              CK(cuda_copy(ref_q.q8_d + size_t(r) * top_k * (I / 32), one_q.q8_d,
                           size_t(top_k) * (I / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
              CK(cuda_copy(ref_q.q8_s + size_t(r) * top_k * (I / 16), one_q.q8_s,
                           size_t(top_k) * (I / 16) * sizeof(float), cudaMemcpyDeviceToDevice));
            }
            for (int rows = 1; rows <= Rmax; ++rows) {
              const int M = rows * top_k;
              CK(cudaMemset(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float)));
              const MoeQ8Out got_q = moe_q8_out_in(q8_got, M, I, true);
              moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, rows, top_k, I, H, c.mact, got_q, &sc, L, false,
                                     BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up);
              CK(cudaDeviceSynchronize());
              if (!check_q8(got_q, ref_q, M, I, true)) {
                ok = false;
                if (first_bad.empty())
                  first_bad = std::string(route_names[ri]) + " " + c.act + " R=" + std::to_string(rows);
              }
            }
          }
        }
        std::printf("  %-4s %-56s %s\n", ok ? "ok" : "FAIL", (stag + " Gate 4 R=1..16 (w7/w15)").c_str(),
                    ok ? "bit-identical" : ("BIT MISMATCH at " + first_bad).c_str());
        if (!ok) ++g_fail;
      }

      // 3. Gate 1 vs float64 on Q8-rounded inputs across R = 1, 2 (tied), 7 (w7), 15 (w15), 16.
      {
        Vec x_q8 = x_h;
        for (int r = 0; r < Rmax; ++r) round_q8_inplace(&x_q8[size_t(r) * H], H);
        struct F64Case {
          const Weights* wt;
          MoeAct mact;
          const char* label;
          int ri;
          int rows;
        };
        const F64Case f64_cases[] = {
            {&w_stk, swiglu, "SwiGLU", 2, 1},
            {&w_stk, swiglu, "SwiGLU", 1, 2},
            {&w_sep_p, situ, "SiTU", 1, 7},
            {&w_gl_p, relu2_plain, "ReLU2", 1, 15},
            {&w_gl_p, relu2_lim, "ReLU2 lim=16", 2, Rmax},
        };
        for (const F64Case& fc : f64_cases) {
          const int M = fc.rows * top_k;
          CK(cuda_copy(d_ids, ids_h[fc.ri].data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice));
          ko.moe_situ = kSituExact;
          CK(cudaMemset(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float)));
          const MoeQ8Out gq = moe_q8_out_in(q8_got, M, I, false);
          moe_bank_gate_up_q8out(x, H, *fc.wt->w, d_ids, fc.rows, top_k, I, H, fc.mact, gq, &sc, L, false, BankRange{},
                                 fc.wt->w_up, fc.wt->gt, fc.wt->gt_up);
          CK(cudaDeviceSynchronize());
          std::vector<int8_t> qa(size_t(M) * I);
          std::vector<float> qd(size_t(M) * (I / 32));
          CK(cuda_copy(qa.data(), gq.q8_a, qa.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(qd.data(), gq.q8_d, qd.size() * sizeof(float), cudaMemcpyDeviceToHost));
          Vec got(size_t(M) * I), want(size_t(M) * I);
          Vec gv(static_cast<size_t>(I)), uv(static_cast<size_t>(I));
          for (int p = 0; p < M; ++p) {
            const int r = p / top_k, e = ids_h[fc.ri][size_t(p)];
            ops::linear_expert_f64(&x_q8[size_t(r) * H], H, g_f64.data(), e, I, gv.data());
            if (fc.mact.kind != FLYX_MOE_RELU2)
              ops::linear_expert_f64(&x_q8[size_t(r) * H], H, u_f64.data(), e, I, uv.data());
            const double rs_u = fc.wt->w_up ? rsu_h[e] : rsg_h[e];
            for (int i = 0; i < I; ++i) {
              const double gval = gv[i] * rsg_h[e];
              if (fc.mact.kind == FLYX_MOE_RELU2) {
                want[size_t(p) * I + i] = ops::relu2(gval, double(fc.mact.b));
              } else {
                const double uval = uv[i] * rs_u;
                want[size_t(p) * I + i] =
                    fc.mact.kind == FLYX_MOE_SITU
                        ? ops::situ(gval, uval, double(moe_situ_beta(fc.mact)), double(moe_situ_linear_beta(fc.mact)))
                        : ops::silu(gval) * uval;
              }
              got[size_t(p) * I + i] = double(qa[size_t(p) * I + i]) * double(qd[size_t(p) * (I / 32) + i / 32]);
            }
          }
          expect(stag + " R=" + std::to_string(fc.rows) + " " + fc.label + " vs f64", got, want, 5e-3);
        }
      }

      // 4. Active PDL Rule 5 verification (write_late poisoning all producer-written buffers) for s_local prefill
      //    before pdl_wait(), plus end-to-end gu_q8out -> pdl_preload moe_bank_down_grouped when has_dn (I=512).
      if (H == 2048 || H == 256) {
        int8_t* d_q8a_src = dev<int8_t>(size_t(Rmax) * H);
        float* d_q8d_src = dev<float>(size_t(Rmax) * (H / 32));
        int* d_ids_src = dev<int>(Mmax);
        MoeTask* d_tasks_src = dev<MoeTask>(Mmax + E);
        int* d_ntasks_src = dev<int>(8);
        int* d_pairs_src = dev<int>(Mmax);
        CK(cuda_copy(d_ids_src, ids_h[2].data(), size_t(Mmax) * sizeof(int), cudaMemcpyHostToDevice));

        moe_stage_q8(x, H, H, Rmax, sc, false, TL.st);
        CK(cudaDeviceSynchronize());
        CK(cuda_copy(d_q8a_src, sc.q8_a, size_t(Rmax) * H, cudaMemcpyDeviceToDevice));
        CK(cuda_copy(d_q8d_src, sc.q8_d, size_t(Rmax) * (H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));

        // Populate valid bm=4 grouped tasks for half-tied routes (ids_h[2]) so Tests B/C can write them late.
        ko.moe_situ = kSituFast;
        const MoeQ8Out tmp_q = moe_q8_out_in(q8_ref, Mmax, I, false);
        moe_bank_gate_up_q8out(x, H, *w_stk.w, d_ids_src, Rmax, top_k, I, H, swiglu, tmp_q, &sc, L, true);
        CK(cudaDeviceSynchronize());
        CK(cuda_copy(d_tasks_src, sc.tasks, size_t(Mmax + E) * sizeof(MoeTask), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(d_ntasks_src, sc.n_tasks, sizeof(int), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(d_pairs_src, sc.pairs, size_t(Mmax) * sizeof(int), cudaMemcpyDeviceToDevice));

        KernelOptions ko_late = ko;
        Launch L_late = late_launch(&ko_late);
        L_late.round_rows = true;

        const Case pdl_cases[] = {
            {&w_stk, swiglu, "stacked SwiGLU", kSituFast},
            {&w_sep_p, situ, "separate paged SiTU exact", kSituExact},
            {&w_gl_p, relu2_plain, "gateless paged ReLU2", kSituFast},
        };

        bool pdl_ok = true;
        std::string pdl_bad;
        for (const Case& c : pdl_cases) {
          ko.moe_situ = c.situ_mode;
          ko_late.moe_situ = c.situ_mode;
          const bool sums = (c.situ_mode == kSituExact);

          // Test A: DIRECT_R1 with q8_a, q8_d, eidx all written late while s_local loads ahead of pdl_wait().
          CK(cuda_copy(sc.q8_a, d_q8a_src, size_t(H), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.q8_d, d_q8d_src, size_t(H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(d_ids, d_ids_src, size_t(top_k) * sizeof(int), cudaMemcpyDeviceToDevice));
          CK(cudaMemset(q8_ref, 0xee, size_t(Mmax) * I * sizeof(float)));
          const MoeQ8Out ref1 = moe_q8_out_in(q8_ref, top_k, I, sums);
          moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, 1, top_k, I, H, c.mact, ref1, &sc, L, true, BankRange{},
                                 c.wt->w_up, c.wt->gt, c.wt->gt_up, 0);
          CK(cudaDeviceSynchronize());

          CK(cudaMemsetAsync(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float), late_stream()));
          const MoeQ8Out got1 = moe_q8_out_in(q8_got, top_k, I, sums);
          const LateSpan sp1[3] = {{sc.q8_a, d_q8a_src, size_t(H)},
                                   {sc.q8_d, d_q8d_src, size_t(H / 32) * sizeof(float)},
                                   {d_ids, d_ids_src, size_t(top_k) * sizeof(int)}};
          write_late(sp1, 3, late_stream());
          moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids, 1, top_k, I, H, c.mact, got1, &sc, L_late, true, BankRange{},
                                 c.wt->w_up, c.wt->gt, c.wt->gt_up, 0);
          CK(cudaStreamSynchronize(late_stream()));
          if (!check_q8(ref1, got1, top_k, I, sums)) {
            pdl_ok = false;
            if (pdl_bad.empty()) pdl_bad = std::string("A(R1) ") + c.act;
          }

          // Test B: !DIRECT_R1 (R=16, grouped_in=4) with q8_a, q8_d, tasks, n_tasks, pairs all written late.
          CK(cuda_copy(sc.q8_a, d_q8a_src, size_t(Rmax) * H, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.q8_d, d_q8d_src, size_t(Rmax) * (H / 32) * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.tasks, d_tasks_src, size_t(Mmax + E) * sizeof(MoeTask), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.n_tasks, d_ntasks_src, sizeof(int), cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sc.pairs, d_pairs_src, size_t(Mmax) * sizeof(int), cudaMemcpyDeviceToDevice));
          CK(cudaMemset(q8_ref, 0xee, size_t(Mmax) * I * sizeof(float)));
          const MoeQ8Out ref16 = moe_q8_out_in(q8_ref, Mmax, I, sums);
          moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids_src, Rmax, top_k, I, H, c.mact, ref16, &sc, L, true, BankRange{},
                                 c.wt->w_up, c.wt->gt, c.wt->gt_up, 4);
          CK(cudaDeviceSynchronize());

          CK(cudaMemsetAsync(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float), late_stream()));
          const MoeQ8Out got16 = moe_q8_out_in(q8_got, Mmax, I, sums);
          const LateSpan sp16[5] = {{sc.q8_a, d_q8a_src, size_t(Rmax) * H},
                                    {sc.q8_d, d_q8d_src, size_t(Rmax) * (H / 32) * sizeof(float)},
                                    {sc.tasks, d_tasks_src, size_t(Mmax + E) * sizeof(MoeTask)},
                                    {sc.n_tasks, d_ntasks_src, sizeof(int)},
                                    {sc.pairs, d_pairs_src, size_t(Mmax) * sizeof(int)}};
          write_late(sp16, 5, late_stream());
          moe_bank_gate_up_q8out(x, H, *c.wt->w, d_ids_src, Rmax, top_k, I, H, c.mact, got16, &sc, L_late, true,
                                 BankRange{}, c.wt->w_up, c.wt->gt, c.wt->gt_up, 4);
          CK(cudaStreamSynchronize(late_stream()));
          if (!check_q8(ref16, got16, Mmax, I, sums)) {
            pdl_ok = false;
            if (pdl_bad.empty()) pdl_bad = std::string("B(R16) ") + c.act;
          }
        }

        // Test C: end-to-end write_late -> gu_q8out -> pdl_preload moe_bank_down_grouped (default & half=2).
        if (has_dn) {
          ko.moe_situ = kSituFast;
          ko_ref.moe_situ = kSituFast;
          ko_late.moe_situ = kSituFast;
          for (const int rows : {1, Rmax}) {
            const int M = rows * top_k;
            const int* ids_use = (rows == 1) ? d_ids : d_ids_src;
            if (rows == 1) CK(cuda_copy(d_ids, d_ids_src, size_t(top_k) * sizeof(int), cudaMemcpyDeviceToDevice));
            // Non-PDL reference: k_moe_blocks_q8_dp4a + moe_stage_q8 + moe_down.
            moe_gate_up(x, H, w_g, ids_use, rows, top_k, I, H, swiglu, true, ref_act, I, &sc, L_ref, false, nullptr,
                        nullptr, &w_u);
            const MoeQ8Out ref_q = moe_q8_out_in(q8_ref, M, I, false);
            const MoeScratch ref_dn_sc = moe_down_scratch(sc, ref_q, M, I);
            moe_stage_q8(ref_act, I, I, M, ref_dn_sc, false, TL.st);
            CK(cudaMemset(ref_down, 0xee, size_t(rows) * H * sizeof(float)));
            moe_down(ref_act, I, w_dn, ids_use, d_ew, rows, top_k, H, I, ref_down, H, false, &ref_dn_sc, L_ref, nullptr,
                     0, nullptr, nullptr, {}, /*q8_ready=*/true);
            CK(cudaDeviceSynchronize());

            for (const int half_c : {-1, 2}) {
              if (half_c > 0 && !moe_down_half_compiled(dtype, half_c, rows)) continue;
              ko_late.moe_down_half = half_c;
              CK(cudaMemsetAsync(q8_got, 0x5a, size_t(Mmax) * I * sizeof(float), late_stream()));
              CK(cudaMemsetAsync(sc.down_buf, 0xff, size_t(M) * H * sizeof(float), late_stream()));
              CK(cudaMemsetAsync(got_down, 0xff, size_t(rows) * H * sizeof(float), late_stream()));
              const MoeQ8Out got_q = moe_q8_out_in(q8_got, M, I, false);
              if (rows == 1) {
                const LateSpan sp[3] = {{sc.q8_a, d_q8a_src, size_t(H)},
                                        {sc.q8_d, d_q8d_src, size_t(H / 32) * sizeof(float)},
                                        {d_ids, d_ids_src, size_t(top_k) * sizeof(int)}};
                write_late(sp, 3, late_stream());
              } else {
                const LateSpan sp[5] = {{sc.q8_a, d_q8a_src, size_t(Rmax) * H},
                                        {sc.q8_d, d_q8d_src, size_t(Rmax) * (H / 32) * sizeof(float)},
                                        {sc.tasks, d_tasks_src, size_t(Mmax + E) * sizeof(MoeTask)},
                                        {sc.n_tasks, d_ntasks_src, sizeof(int)},
                                        {sc.pairs, d_pairs_src, size_t(Mmax) * sizeof(int)}};
                write_late(sp, 5, late_stream());
              }
              const int grp = moe_bank_gate_up_q8out(x, H, w_g, ids_use, rows, top_k, I, H, swiglu, got_q, &sc, L_late,
                                                     true, BankRange{}, &w_u, &gt_g, &gt_u, rows > 1 ? 4 : 0);
              const MoeScratch dn_sc = moe_down_scratch(sc, got_q, M, I);
              moe_bank_down_grouped(ref_act, I, w_dn, gt_dn, ids_use, d_ew, rows, top_k, H, I, got_down, H, false,
                                    &dn_sc, L_late, nullptr, grp, {BankRange{}, false}, /*q8_ready=*/true);
              CK(cudaStreamSynchronize(late_stream()));
              if (!same_bytes(got_down, ref_down, size_t(rows) * H * sizeof(float))) {
                pdl_ok = false;
                if (pdl_bad.empty())
                  pdl_bad = "C(R" + std::to_string(rows) + " half=" + std::to_string(half_c) + ")";
              }
            }
          }
          ko_late.moe_down_half = -1;
        }

        std::printf("  %-4s %-56s %s\n", pdl_ok ? "ok" : "FAIL",
                    (stag + " PDL write_late (R=1, R=16, down)").c_str(),
                    pdl_ok ? "bit-identical" : ("BIT MISMATCH at " + pdl_bad).c_str());
        if (!pdl_ok) ++g_fail;

        for (void* p :
             std::initializer_list<void*>{d_q8a_src, d_q8d_src, d_ids_src, d_tasks_src, d_ntasks_src, d_pairs_src})
          CK(cudaFree(p));
      }

      for (const uint8_t* b : bases) CK(cudaFree(const_cast<uint8_t*>(b)));
      for (const ExpertMat& w : {w_g, w_u, w_gu}) {
        CK(cudaFree(const_cast<uint8_t*>(w.blk.data)));
        if (w.blk.scales) CK(cudaFree(const_cast<uint16_t*>(w.blk.scales)));
      }
      if (has_dn) {
        CK(cudaFree(const_cast<uint8_t*>(w_dn.blk.data)));
        if (w_dn.blk.scales) CK(cudaFree(const_cast<uint16_t*>(w_dn.blk.scales)));
      }
      for (void* p : std::initializer_list<void*>{d_bases, d_rsg, d_rsu, sc.pairs, sc.tasks, sc.n_tasks, sc.down_buf,
                                                  sc.q8_a, sc.q8_d, sc.q8_s, x, d_ew, q8_got, q8_ref, q8_r1, ref_raw,
                                                  ref_act, ref_down, got_down, d_ids})
        CK(cudaFree(p));
    }
  }
}

void test_inkling2_moe() {
  {
    const std::vector<int> ids = {2, 5, 0, 3, 4, 1};
    int* d = dev<int>(ids.size());
    std::vector<int> actual(ids.size());
    int* slots = dev<int>(ids.size());
    auto* histogram = dev<uint32_t>(ids.size());
    const std::vector<int> permutation = {4, 1, 2, 0, 5, 3};
    CK(cuda_copy(d, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cuda_copy(slots, permutation.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    moe_place_ids(d, int(ids.size()), int(permutation.size()), slots, histogram, nullptr, 0);
    CK(cuda_copy(actual.data(), d, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != std::vector<int>({2, 3, 4, 0, 5, 1})) throw std::runtime_error("expert permutation");
    std::vector<uint32_t> counts(ids.size());
    CK(cuda_copy(counts.data(), histogram, counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (counts != std::vector<uint32_t>(ids.size(), 1)) throw std::runtime_error("expert histogram");
    const std::vector<int> invalid_ids = {-1, 6, 5, 2, 2, 0};
    int* invalid = dev<int>(1);
    counts.assign(ids.size(), UINT32_MAX);
    CK(cuda_copy(d, invalid_ids.data(), invalid_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cuda_copy(histogram, counts.data(), counts.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    moe_place_ids(d, int(ids.size()), int(permutation.size()), slots, histogram, invalid, 0);
    int flag = 0;
    CK(cuda_copy(&flag, invalid, sizeof(flag), cudaMemcpyDeviceToHost));
    CK(cuda_copy(actual.data(), d, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cuda_copy(counts.data(), histogram, counts.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (!flag || actual != std::vector<int>({0, 0, 3, 2, 2, 4}) || counts != std::vector<uint32_t>(6, UINT32_MAX))
      throw std::runtime_error("invalid expert ID or histogram saturation");
    {
      // A prompt pass's many pairs (shared-memory counts over several blocks): the same counts, saturating where a
      // count starts near UINT_MAX, and the same permuted IDs.
      const int many = 5000;
      std::vector<int> routes(many), want_ids(many);
      std::vector<uint32_t> start{0, 7, UINT32_MAX - 3, 0, UINT32_MAX, 1}, want = start;
      for (int p = 0; p < many; ++p) {
        routes[size_t(p)] = (p * 7 + p / 11) % 6;
        want_ids[size_t(p)] = permutation[size_t(routes[size_t(p)])];
        uint32_t& w = want[size_t(routes[size_t(p)])];
        if (w != UINT32_MAX) ++w;
      }
      int* pass = dev<int>(many);
      CK(cuda_copy(pass, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
      CK(cuda_copy(histogram, start.data(), start.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      moe_place_ids(pass, many, int(permutation.size()), slots, histogram, nullptr, 0);
      std::vector<uint32_t> got(start.size());
      CK(cuda_copy(got.data(), histogram, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      if (got != want || down_i(pass, many) != want_ids) throw std::runtime_error("prompt pass expert histogram");
      cudaFree(pass);
    }
    cudaFree(invalid);
    cudaFree(slots);
    cudaFree(histogram);
    cudaFree(d);
  }
  {
    // A gathered round's plan: resident experts and those past the copies keep their ids; the others take copies in
    // order of first occurrence, each copied once by its first pair.  An id outside the bank stays as it is.
    const std::vector<int> ids{5, 2, 5, 7, 2, 9, 1, 7, -1, 1};
    const std::vector<uint8_t> resident{0, 0, 1, 0, 0, 0, 0, 0, 0, 1};  // experts 2 and 9
    const int split = 10, copies = 2, pairs = int(ids.size());
    const std::vector<int> want_ids{10, 2, 10, 11, 2, 9, 1, 11, -1, 1}, want_slot{0, -1, -1, 1, -1, -1, -1, -1, -1, -1};
    auto* routes = dev<int>(ids.size());
    auto* bank = dev<uint8_t>(resident.size());
    auto* out = dev<int>(ids.size());
    auto* slot = dev<int>(ids.size());
    CK(cuda_copy(routes, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cuda_copy(bank, resident.data(), resident.size(), cudaMemcpyHostToDevice));
    gather_plan(routes, pairs, bank, split, copies, out, slot, 0);
    if (down_i(out, ids.size()) != want_ids || down_i(slot, ids.size()) != want_slot)
      throw std::runtime_error("gather plan ids or copy slots");
    // The copies via gather_copy_grouped: experts 5 and 7 into slots 0 and 1, nothing else written.
    const size_t stride = 4100;
    std::vector<uint8_t> source(size_t(split) * stride), want(size_t(copies) * stride);
    for (size_t k = 0; k < source.size(); ++k) source[k] = uint8_t(7 * k + k / stride);
    std::copy_n(source.data() + 5 * stride, stride, want.data());
    std::copy_n(source.data() + 7 * stride, stride, want.data() + stride);
    auto* input = dev<uint8_t>(source.size());
    CK(cuda_copy(input, source.data(), source.size(), cudaMemcpyHostToDevice));
    const uint8_t** base_table = dev<const uint8_t*>(1);
    const uint8_t* h_base = input;
    CK(cuda_copy(base_table, &h_base, sizeof(h_base), cudaMemcpyHostToDevice));
    for (int count : {1, 4}) {  // one plane; four in one launch (the first of three blocks, the others of one each)
      GroupedGatherPlanes planes;
      planes.group_experts = split;
      uint8_t* targets[4];
      for (int j = 0; j < count; ++j) {
        targets[j] = dev<uint8_t>(want.size() + 64);
        CK(cudaMemset(targets[j], 0xee, want.size() + 64));
        const int blocks = j ? 1 : 3;
        planes.plane[planes.count++] = {base_table, 0, targets[j], stride, blocks};
        planes.blocks += blocks;
      }
      gather_copy_grouped(planes, routes, slot, pairs, 0);  // the invalid id's pair has no copy slot
      for (int j = 0; j < count; ++j) {
        std::vector<uint8_t> got(want.size() + 64);
        CK(cuda_copy(got.data(), targets[j], got.size(), cudaMemcpyDeviceToHost));
        if (!std::equal(want.begin(), want.end(), got.begin()) ||
            std::any_of(got.begin() + ptrdiff_t(want.size()), got.end(), [](uint8_t b) { return b != 0xee; }))
          throw std::runtime_error("gathered copy bytes or a write past the copies");
        cudaFree(targets[j]);
      }
    }
    for (void* q : {(void*)routes, (void*)bank, (void*)out, (void*)slot, (void*)input, (void*)base_table}) cudaFree(q);
  }
  test_inkling2_moe_norm();
  test_moe_gate_up_rules();
  test_moe_dp4a_variants();
  test_moe_down_half_warp();
  test_nvfp4_moe_q8_mma_and_gather();
  test_moe_gu_units2();
  test_moe_q8out_unitlocal();
  test_moe_bf16_unaligned();
  std::printf("inkling2 moe (route, situ, gate_up, down)\n");
  {
    const int rows = 3, top_k = 5, hidden = 37;
    seed("moe_sum_slots", rows, top_k, hidden);
    const Vec slots = randv(rows * top_k * hidden), weights = randv(rows * top_k), residual = randv(rows * hidden);
    float* ds = up(slots);
    float* dw = up(weights);
    for (bool accumulate : {false, true}) {
      Vec expected(rows * hidden);
      float* out = up(residual);
      for (int r = 0; r < rows; ++r)
        for (int col = 0; col < hidden; ++col) {
          double sum = 0;
          for (int k = 0; k < top_k; ++k) {
            const int slot = r * top_k + k;
            sum += double(float(weights[slot])) * float(slots[slot * hidden + col]);
          }
          expected[r * hidden + col] = sum + (accumulate ? float(residual[r * hidden + col]) : 0.f);
        }
      moe_sum_slots(ds, dw, rows, top_k, hidden, out, accumulate, 0);
      expect("moe_sum_slots vs float64", down(out, rows * hidden), expected, 4e-7);
      cudaFree(out);
    }
    cudaFree(dw);
    cudaFree(ds);
  }
  // 1. moe_route: sigmoid+bias and softmax; Qwen4-35B-A3B's (softmax over 256, top 8, renormalized, and with
  // norm_topk_prob false) and Qwen3.8-Flash-Next's (512, top 10).
  struct Route {
    int sig, E, top_k, norm;
    float scale;
  };
  for (const Route& rt : {Route{1, 64, 4, 1, 2.5f}, Route{0, 64, 4, 1, 2.5f}, Route{0, 256, 8, 1, 1.f},
                          Route{0, 256, 8, 0, 1.f}, Route{0, 512, 10, 1, 1.f}}) {
    const int R = 11, E = rt.E, top_k = rt.top_k, sig = rt.sig;
    if (E == 64) seed("inkling2_moe_route", sig, R, E, top_k);
    else seed("inkling2_moe_route", sig, R, E, top_k, rt.norm);
    Vec logits = randv(size_t(R) * E, 1.5);
    Vec bias = sig ? randv(size_t(E), 0.2) : Vec{};
    float* dl = up(logits);
    float* db = sig ? up(bias) : nullptr;
    int* di = dev<int>(size_t(R) * top_k);
    float* dw = dev<float>(size_t(R) * top_k);
    moe_route(dl, db, R, E, top_k, sig != 0, rt.norm != 0, 1e-20f, rt.scale, di, dw, TL);
    auto got_i = down_i(di, size_t(R) * top_k);
    Vec got_w = down(dw, size_t(R) * top_k);

    std::vector<int> want_i(size_t(R) * top_k);
    Vec want_w(size_t(R) * top_k);
    for (int r = 0; r < R; ++r)
      ops::moe_route(&logits[size_t(r) * E], sig ? bias.data() : nullptr, E, top_k, sig != 0, rt.norm != 0, 1e-20,
                     rt.scale, &want_i[size_t(r) * top_k], &want_w[size_t(r) * top_k]);
    const std::string what = std::string(sig ? "moe_route sigmoid+bias" : "moe_route softmax") +
                             (E == 64 ? "" : " E=" + std::to_string(E) + " top " + std::to_string(top_k) +
                                                 (rt.norm ? "" : " unnormalized"));
    bool idx_ok = (got_i == want_i);
    std::printf("  %-4s %-48s\n", idx_ok ? "ok" : "FAIL", (what + " indices").c_str());
    if (!idx_ok) ++g_fail;
    expect(what + " weights", got_w, want_w, 1e-5);
    cudaFree(dl);
    if (db) cudaFree(db);
    cudaFree(di);
    cudaFree(dw);
  }

  {
    const Vec logits(9, std::numeric_limits<double>::quiet_NaN());
    float* scores = up(logits);
    int* ids = dev<int>(4);
    float* weights = dev<float>(4);
    moe_route(scores, nullptr, 1, 9, 4, false, true, 1e-20f, 1.f, ids, weights, TL);
    if (down_i(ids, 4) != std::vector<int>({0, 1, 2, 3})) throw std::runtime_error("NaN softmax route ranks");
    cudaFree(scores);
    cudaFree(ids);
    cudaFree(weights);
  }

  // Force the merge to take 32 consecutive heads from one warp, then use equal scores from other warps.
  // Nonfinite softmax rows also tie at the bottom while retaining their NaN weights.
  {
    constexpr int R = 5, E = 512, top_k = 48;
    const double inf = std::numeric_limits<double>::infinity();
    Vec logits(R * E, -10000.0);
    std::fill_n(logits.begin(), 32, 10000.0);
    std::fill_n(logits.begin() + E, E, -inf);
    for (int e : {31, 32, 63, 64}) logits[E + e] = 10000.0;
    logits[3 * E - 1] = inf;
    logits[4 * E - 1] = std::numeric_limits<double>::quiet_NaN();
    std::fill_n(logits.begin() + 4 * E, E, -inf);
    float* dl = up(logits);
    int* di = dev<int>(R * top_k);
    float* dw = dev<float>(R * top_k);
    moe_route(dl, nullptr, R, E, top_k, false, true, 1e-20f, 1.f, di, dw, TL);
    const auto got_i = down_i(di, R * top_k);
    const Vec got_w = down(dw, R * top_k);
    for (int r = 0; r < 2; ++r) {
      std::vector<int> want_i(top_k);
      Vec want_w(top_k);
      ops::moe_route(&logits[r * E], nullptr, E, top_k, false, true, 1e-20, 1.0, want_i.data(), want_w.data());
      const std::string what = "moe_route softmax extreme row " + std::to_string(r);
      if (!std::equal(want_i.begin(), want_i.end(), got_i.begin() + r * top_k))
        throw std::runtime_error(what + " ranks");
      expect(what + " weights", Vec(got_w.begin() + r * top_k, got_w.begin() + (r + 1) * top_k), want_w, 1e-5);
    }
    for (int r = 2; r < R; ++r) {
      for (int k = 0; k < top_k; ++k) {
        if (got_i[r * top_k + k] != k || !std::isnan(got_w[r * top_k + k]))
          throw std::runtime_error("moe_route nonfinite softmax row " + std::to_string(r) + " rank " +
                                   std::to_string(k));
      }
    }
    cudaFree(dl);
    cudaFree(di);
    cudaFree(dw);
  }

  // Exact tie-breaking across warps (including 31/32 and 63/64 boundaries), partial-warp E in {1, 17, 33, 60, 511},
  // top_k == E, multi-warp top_k > 32, E > 512 fallback, direct bit-for-bit parity between k_moe_route_512 and
  // k_moe_route for both sigmoid and softmax, and Gate 4 row-count invariance.
  {
    for (const Route& rt :
         {Route{1, 1, 1, 1, 1.f}, Route{0, 1, 1, 1, 1.f}, Route{1, 17, 17, 1, 1.f}, Route{0, 17, 8, 1, 1.f},
          Route{1, 33, 33, 1, 1.5f}, Route{0, 33, 10, 1, 1.f}, Route{1, 60, 8, 1, 1.f}, Route{0, 60, 12, 0, 2.f},
          Route{1, 128, 8, 1, 1.f}, Route{0, 511, 16, 1, 1.f}, Route{1, 511, 10, 1, 1.f}, Route{0, 512, 32, 1, 1.f},
          Route{0, 512, 48, 1, 1.5f}, Route{1, 512, 10, 1, 2.f}, Route{0, 768, 10, 1, 1.f}}) {
      const int R = 8, E = rt.E, top_k = rt.top_k;
      seed("inkling2_moe_route_ext", rt.sig, R, E, top_k);
      Vec logits = randv(size_t(R) * E, 1.5);
      // Row 0: exact ties spanning multiple 32-lane warps.
      for (int e = 7; e < E; e += 32) logits[size_t(e)] = 3.25;
      // Row 1: exact ties straddling warp boundaries 31/32 and 63/64.
      if (E > 32) {
        logits[size_t(E) + 31] = 3.5;
        logits[size_t(E) + 32] = 3.5;
      }
      if (E > 64) {
        logits[size_t(E) + 63] = 3.5;
        logits[size_t(E) + 64] = 3.5;
      }
      Vec bias = rt.sig ? randv(size_t(E), 0.2) : Vec{};
      if (rt.sig) {
        for (int e = 7; e < E; e += 32) bias[size_t(e)] = 0.125;
        if (E > 32) {
          bias[31] = 0.125;
          bias[32] = 0.125;
        }
        if (E > 64) {
          bias[63] = 0.125;
          bias[64] = 0.125;
        }
      }
      float* dl = up(logits);
      float* db = rt.sig ? up(bias) : nullptr;
      int* di = dev<int>(size_t(R) * top_k);
      float* dw = dev<float>(size_t(R) * top_k);
      moe_route(dl, db, R, E, top_k, rt.sig != 0, rt.norm != 0, 1e-20f, rt.scale, di, dw, TL);
      const auto got_i = down_i(di, size_t(R) * top_k);
      const Vec got_w = down(dw, size_t(R) * top_k);

      std::vector<int> want_i(size_t(R) * top_k);
      Vec want_w(size_t(R) * top_k);
      for (int r = 0; r < R; ++r)
        ops::moe_route(&logits[size_t(r) * E], rt.sig ? bias.data() : nullptr, E, top_k, rt.sig != 0, rt.norm != 0,
                       1e-20, rt.scale, &want_i[size_t(r) * top_k], &want_w[size_t(r) * top_k]);
      const std::string what = std::string(rt.sig ? "moe_route sig" : "moe_route smax") + " E=" + std::to_string(E) +
                               " k=" + std::to_string(top_k);
      bool idx_ok = (got_i == want_i);
      std::printf("  %-4s %-48s\n", idx_ok ? "ok" : "FAIL", (what + " indices").c_str());
      if (!idx_ok) ++g_fail;
      expect(what + " weights", got_w, want_w, 1e-5);

      // Direct bit-for-bit comparison of k_moe_route_512 vs generic k_moe_route for both sigmoid and softmax.
      if (E <= 512) {
        int* di_gen = dev<int>(size_t(R) * top_k);
        float* dw_gen = dev<float>(size_t(R) * top_k);
        moe_route(dl, db, R, E, top_k, rt.sig != 0, rt.norm != 0, 1e-20f, rt.scale, di_gen, dw_gen, TL, nullptr, true);
        const auto gen_i = down_i(di_gen, size_t(R) * top_k);
        const Vec gen_w = down(dw_gen, size_t(R) * top_k);
        const bool same_i = (got_i == gen_i);
        std::printf("  %-4s %-48s\n", same_i ? "ok" : "FAIL", (what + " 512==generic idx").c_str());
        if (!same_i) ++g_fail;
        expect_bits(what + " 512==generic weights", got_w, gen_w);
        cudaFree(di_gen);
        cudaFree(dw_gen);
      }

      // Gate 4: R=1 row 0 must be bit-identical to R=8 row 0.
      int* di1 = dev<int>(size_t(top_k));
      float* dw1 = dev<float>(size_t(top_k));
      moe_route(dl, db, 1, E, top_k, rt.sig != 0, rt.norm != 0, 1e-20f, rt.scale, di1, dw1, TL);
      const auto got_i1 = down_i(di1, size_t(top_k));
      const Vec got_w1 = down(dw1, size_t(top_k));
      bool g4_i = std::equal(got_i1.begin(), got_i1.end(), got_i.begin());
      std::printf("  %-4s %-48s\n", g4_i ? "ok" : "FAIL", (what + " Gate 4 R=1==R=8 idx").c_str());
      if (!g4_i) ++g_fail;
      expect_bits(what + " Gate 4 R=1==R=8 weights", got_w1, Vec(got_w.begin(), got_w.begin() + top_k));

      cudaFree(di1);
      cudaFree(dw1);
      cudaFree(dl);
      if (db) cudaFree(db);
      cudaFree(di);
      cudaFree(dw);
    }
  }

  {
    constexpr int pairs = 65537;
    float* input = up(Vec(size_t(pairs) * 2, 1.));
    float* output = dev<float>(pairs);
    situ_rows(input, 2, 1, 0.f, 0.f, output, 1, pairs, 0);
    expect("streamed pair activation beyond CUDA grid.y", down(output, pairs), Vec(pairs, ops::silu(1.)), 1e-6);
    float* weights = up(Vec(pairs, 1.));
    moe_sum_slots(input, weights, pairs, 1, 1, output, false, 0);
    expect_bits("streamed slot reduction beyond CUDA grid.y", down(output, pairs), Vec(pairs, 1.));
    cudaFree(weights);
    cudaFree(output);
    cudaFree(input);
  }
  // 2. situ_rows: SiTU and SwiGLU fallback.
  {
    const int R = 13, I = 192;
    seed("inkling2_situ", R, I);
    Vec gu = randv(size_t(R) * 2 * I, 2.0);
    float* d_gu = up(gu);
    float* d_out = dev<float>(size_t(R) * I);
    for (float beta : {6.f, 0.f}) {
      const float lb = beta > 0.f ? 8.f : 0.f;
      situ_rows(d_gu, 2 * I, I, beta, lb, d_out, I, R, 0);
      Vec got = down(d_out, size_t(R) * I);
      Vec want(size_t(R) * I);
      for (int r = 0; r < R; ++r)
        for (int i = 0; i < I; ++i) {
          const double g = gu[size_t(r) * 2 * I + i], u = gu[size_t(r) * 2 * I + I + i];
          want[size_t(r) * I + i] = beta > 0.f ? ops::situ(g, u, beta, lb) : ops::silu(g) * u;
        }
      expect(beta > 0.f ? "situ_rows SiTU" : "situ_rows SwiGLU fallback", got, want, 1e-5);
    }
    cudaFree(d_gu);
    cudaFree(d_out);
  }

  // 2b. More (row, expert) pairs than gridDim.y's 65,535 (8200 rows of 8 experts; a pass of 8192 rows of a model with 8
  // experts a token has 65,536): situ_rows after the unfused gate|up GEMM gives the activations the fused GEMM does,
  // bit for bit, on Q8_0 experts with 8-bit inputs, the GEMMs taking the rows 256 at a time (the pairs past 65,535
  // are situ_rows' alone: the GEMMs run as many rows either way).
  {
    const int E = 16, top_k = 8, H = 64, I = 96, R = 8200, chunk = 256;
    const float beta = 6.f, lb = 8.f;
    seed("inkling2_situ_pairs", E, top_k, H, I, R);
    ExpertMat w_gu{};
    w_gu.n_experts = E;
    w_gu.N = 2 * I;
    w_gu.blk = up_blocks(FLYX_DT_GGML_Q8_0, random_blocks(block_type(FLYX_DT_GGML_Q8_0), size_t(E) * 2 * I * (H / 32)),
                         E * 2 * I);
    w_gu.blk.q8 = true;
    const Vec x = randv(size_t(R) * H, 1.0), logits = randv(size_t(R) * E, 1.0);
    std::vector<int> eidx(size_t(R) * top_k);
    Vec ew(size_t(R) * top_k);
    for (int r = 0; r < R; ++r)
      ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, true, true, 1e-20, 1.0, &eidx[size_t(r) * top_k],
                     &ew[size_t(r) * top_k]);
    float* d_x = up(x);
    int* d_eidx = dev<int>(eidx.size());
    CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
    const size_t pairs = size_t(R) * top_k;
    float* d_gu = dev<float>(pairs * 2 * I);
    float* d_act = dev<float>(pairs * I);
    float* d_fused = dev<float>(pairs * I);
    MoeScratch sc{};  // 256 rows of pairs at a time
    sc.pairs = dev<int>(size_t(chunk) * top_k);
    sc.tasks = dev<MoeTask>(size_t(chunk) * top_k);
    sc.n_tasks = dev<int>(1);
    sc.down_buf = dev<float>(size_t(chunk) * top_k * std::max(2 * I, H));
    sc.stage_elems = std::max(size_t(chunk) * H, size_t(chunk) * top_k * I);
    const size_t qa = (sc.stage_elems + 255) / 256 * 256;
    const size_t qd = (((sc.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
    const size_t qs = (((sc.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
    uint8_t* stage = dev<uint8_t>(std::max(sc.stage_elems * sizeof(bf16), qa + qd + qs));
    sc.q8_a = reinterpret_cast<int8_t*>(stage);
    sc.q8_d = reinterpret_cast<float*>(stage + qa);
    sc.q8_s = reinterpret_cast<float*>(stage + qa + qd);
    sc.bf16_a = reinterpret_cast<bf16*>(stage);
    sc.chunk_rows = chunk;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    const MoeAct act{FLYX_MOE_SITU, beta, lb};
    moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &sc, TL);
    situ_rows(d_gu, 2 * I, I, beta, lb, d_act, I, int(pairs), TL.st);
    moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_fused, I, &sc, TL);
    CK(cudaGetLastError());
    expect_bits("situ_rows, 65,600 (row, expert) pairs: as fused in the GEMM", down(d_act, pairs * I),
                down(d_fused, pairs * I));
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_eidx), static_cast<void*>(d_gu),
                    static_cast<void*>(d_act), static_cast<void*>(d_fused), static_cast<void*>(sc.pairs),
                    static_cast<void*>(sc.tasks), static_cast<void*>(sc.n_tasks), static_cast<void*>(sc.down_buf),
                    static_cast<void*>(stage), const_cast<void*>(static_cast<const void*>(w_gu.blk.data)),
                    const_cast<void*>(static_cast<const void*>(w_gu.blk.scales))})
      CK(cudaFree(p));
  }

  // 3. moe_gate_up + moe_down across NVFP4 (per-expert rs), GGML blocks (MXFP4, Q2_0, Q4_K, Q8_0 in q8 & a16h), BF16.
  const int R = 37, E = 8, top_k = 2, H = 256, I = 256;
  const float beta = 6.f, lb = 8.f;
  seed("inkling2_moe_gemm", R, E, top_k, H, I);
  Vec x = randv(size_t(R) * H, 1.0);
  Vec r_logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&r_logits[size_t(r) * E], nullptr, E, top_k, true, true, 1e-20, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);

  float* d_x = up(x);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * 4, cudaMemcpyHostToDevice));
  float* d_ew = up(ew);
  MoeScratch msc{};
  msc.pairs = dev<int>(size_t(R) * top_k);
  msc.tasks = dev<MoeTask>(size_t(R) * top_k);
  msc.n_tasks = dev<int>(1);
  msc.down_buf = dev<float>(size_t(R) * top_k * std::max(H, 2 * I));
  msc.stage_elems = std::max(size_t(R) * H, size_t(R) * top_k * I);
  const size_t q8_a_b = (msc.stage_elems + 255) / 256 * 256;
  const size_t q8_d_b = (((msc.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
  const size_t q8_s_b = (((msc.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
  const size_t stg_b = std::max(msc.stage_elems * sizeof(bf16), q8_a_b + q8_d_b + q8_s_b);
  uint8_t* msc_stage = dev<uint8_t>(stg_b);
  msc.q8_a = reinterpret_cast<int8_t*>(msc_stage);
  msc.q8_d = reinterpret_cast<float*>(msc_stage + q8_a_b);
  msc.q8_s = reinterpret_cast<float*>(msc_stage + q8_a_b + q8_d_b);
  msc.bf16_a = reinterpret_cast<bf16*>(msc_stage);
  msc.chunk_rows = R;
  msc.max_experts = E;
  msc.max_top_k = top_k;

  // NVFP4 experts in either arithmetic contract at every width: bf16 inputs on tensor cores (the default,
  // moe_nvfp4_rounds=mma) or float32 inputs on the vector kernels (moe_vec=1), each against float64 with its own input
  // rounding.  moe_nvfp4_rounds=vec takes the vector kernels for rounds and passes of 16 rows or fewer and the tensor
  // cores for longer prompt passes (checked below against both).
  bool vec_nvfp4 = false;
  const KernelOptions* const default_opts = TL.opt;
  KernelOptions vec_opts = opts(TL), mma_opts = opts(TL);
  vec_opts.moe_vec = true;
  mma_opts.moe_nvfp4_rounds = kNvfp4RoundsMma;
  auto set_moe_vec = [&](bool vec) {
    vec_nvfp4 = vec;
    TL.opt = vec ? &vec_opts : &mma_opts;
  };
  ExpertMat nvfp4_down{};
  // Single-launch grouped-expert decode and grouped gather (backends/cuda/kernels/expert_groups.h): split the E
  // experts across independent fixed-VA buffers (first half on device, second half in mapped pinned host memory
  // simulating host_read) at any group size G (default E/4, and G=1 for per-expert objects, B2) and verify exact
  // bit-identity against unified moe_gate_up / moe_down for R=1 (DIRECT_R1), R=4 (!DIRECT_R1), fused & unfused,
  // and the paged layer's direct and gathered rounds.
  auto check_grouped_experts = [&](const std::string& tag, const ExpertMat& w_gu, const ExpertMat& w_dn,
                                   const Launch& L, int force_G = 0) {
    if (!moe_grouped_dp4a_takes(w_gu, 4, top_k, H, &msc, L) || !moe_grouped_dp4a_takes(w_dn, 4, top_k, I, &msc, L))
      return;
    const int G = force_G > 0 ? force_G : (E / 4);
    const int n_groups = E / G;
    const int dev_groups_n = n_groups / 2;
    const std::string gtag = tag + " G=" + std::to_string(G);
    auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
    struct PlaneInfo {
      const uint8_t* data = nullptr;
      const uint8_t* scales = nullptr;
      const uint8_t* rs = nullptr;
      size_t data_stride = 0, scales_stride = 0, rs_stride = 0;
    };
    auto plane_of = [](const ExpertMat& w, int K) {
      PlaneInfo p;
      const size_t n = size_t(w.N) * K;
      if (w.packed()) {
        const BlockLayout l = blocks_layout(w.blk.dtype);
        p.data = w.blk.data;
        p.scales = reinterpret_cast<const uint8_t*>(w.blk.scales);
        p.data_stride = n / l.values * l.stride;
        p.scales_stride = n / l.values * l.scales * sizeof(uint16_t);
      } else {
        p.data = w.q;
        p.scales = w.s;
        p.data_stride = n / 2;
        p.scales_stride = n / 16;
      }
      if (w.rs) {
        p.rs = reinterpret_cast<const uint8_t*>(w.rs);
        p.rs_stride = sizeof(float);
      }
      return p;
    };
    const PlaneInfo gu_p = plane_of(w_gu, H), dn_p = plane_of(w_dn, I);
    const size_t gu_data_off = 0;
    const size_t gu_scales_off = align256(gu_data_off + size_t(G) * gu_p.data_stride);
    const size_t gu_rs_off = align256(gu_scales_off + size_t(G) * gu_p.scales_stride);
    const size_t dn_data_off = align256(gu_rs_off + size_t(G) * gu_p.rs_stride);
    const size_t dn_scales_off = align256(dn_data_off + size_t(G) * dn_p.data_stride);
    const size_t dn_rs_off = align256(dn_scales_off + size_t(G) * dn_p.scales_stride);
    const size_t group_bytes = align256(dn_rs_off + size_t(G) * dn_p.rs_stride);

    std::vector<uint8_t*> dev_groups(n_groups, nullptr);
    std::vector<uint8_t*> host_groups(n_groups, nullptr);
    std::vector<const uint8_t*> h_bases(n_groups, nullptr), h_hosts(n_groups, nullptr);
    for (int g = 0; g < n_groups; ++g) {
      CK(cudaHostAlloc(reinterpret_cast<void**>(&host_groups[g]), group_bytes, cudaHostAllocMapped));
      void* host_dev_ptr = nullptr;
      CK(cudaHostGetDevicePointer(&host_dev_ptr, host_groups[g], 0));
      h_hosts[g] = static_cast<const uint8_t*>(host_dev_ptr);
      auto pack_to = [&](uint8_t* dst, cudaMemcpyKind kind) {
        const size_t e0 = size_t(g) * G;
        if (gu_p.data_stride)
          CK(cuda_copy(dst + gu_data_off, gu_p.data + e0 * gu_p.data_stride, size_t(G) * gu_p.data_stride, kind));
        if (gu_p.scales_stride)
          CK(cuda_copy(dst + gu_scales_off, gu_p.scales + e0 * gu_p.scales_stride, size_t(G) * gu_p.scales_stride,
                       kind));
        if (gu_p.rs_stride)
          CK(cuda_copy(dst + gu_rs_off, gu_p.rs + e0 * gu_p.rs_stride, size_t(G) * gu_p.rs_stride, kind));
        if (dn_p.data_stride)
          CK(cuda_copy(dst + dn_data_off, dn_p.data + e0 * dn_p.data_stride, size_t(G) * dn_p.data_stride, kind));
        if (dn_p.scales_stride)
          CK(cuda_copy(dst + dn_scales_off, dn_p.scales + e0 * dn_p.scales_stride, size_t(G) * dn_p.scales_stride,
                       kind));
        if (dn_p.rs_stride)
          CK(cuda_copy(dst + dn_rs_off, dn_p.rs + e0 * dn_p.rs_stride, size_t(G) * dn_p.rs_stride, kind));
      };
      pack_to(host_groups[g], cudaMemcpyDeviceToHost);
      if (g < dev_groups_n) {
        dev_groups[g] = dev<uint8_t>(group_bytes);
        pack_to(dev_groups[g], cudaMemcpyDeviceToDevice);
        h_bases[g] = dev_groups[g];
      } else {
        h_bases[g] = h_hosts[g];  // host_read: mapped pinned host pointer
      }
    }
    const uint8_t** d_bases = dev<const uint8_t*>(n_groups);
    const uint8_t** d_hosts = dev<const uint8_t*>(n_groups);
    CK(cuda_copy(d_bases, h_bases.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cuda_copy(d_hosts, h_hosts.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    const ExpertGroupTable gu_gt{d_bases, gu_data_off, gu_scales_off, gu_rs_off, G, gu_p.rs_stride ? 1 : 0};
    const ExpertGroupTable dn_gt{d_bases, dn_data_off, dn_scales_off, dn_rs_off, G, dn_p.rs_stride ? 1 : 0};

    // 1. Direct single-launch grouped decode for R=1 (DIRECT_R1) and R=4 (!DIRECT_R1), fused and unfused.
    for (int rows : {1, 4}) {
      const int r0 = rows == 1 ? 19 : 0;
      const size_t pair0 = size_t(r0) * top_k, M = size_t(rows) * top_k;
      float* raw_ref = dev<float>(M * 2 * I);
      float* raw_grp = dev<float>(M * 2 * I);
      float* act_ref = dev<float>(M * I);
      float* act_grp = dev<float>(M * I);
      float* y_ref = dev<float>(size_t(rows) * H);
      float* y_grp = dev<float>(size_t(rows) * H);
      moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair0, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                  false, raw_ref, 2 * I, &msc, L);
      moe_bank_gate_up_grouped(d_x + size_t(r0) * H, H, w_gu, gu_gt, d_eidx + pair0, rows, top_k, I, H,
                               MoeAct{FLYX_MOE_SITU, beta, lb}, false, raw_grp, 2 * I, &msc, L);
      moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair0, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                  true, act_ref, I, &msc, L);
      const int g_tok = moe_bank_gate_up_grouped(d_x + size_t(r0) * H, H, w_gu, gu_gt, d_eidx + pair0, rows, top_k, I,
                                                 H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_grp, I, &msc, L);
      moe_down(act_ref, I, w_dn, d_eidx + pair0, d_ew + pair0, rows, top_k, H, I, y_ref, H, false, &msc, L);
      moe_bank_down_grouped(act_grp, I, w_dn, dn_gt, d_eidx + pair0, d_ew + pair0, rows, top_k, H, I, y_grp, H, false,
                            &msc, L, nullptr, g_tok);
      const std::string rtag = gtag + " R=" + std::to_string(rows);
      expect_bits("grouped gate|up raw == unified " + rtag, down(raw_grp, M * 2 * I), down(raw_ref, M * 2 * I));
      expect_bits("grouped gate|up SiTU == unified " + rtag, down(act_grp, M * I), down(act_ref, M * I));
      expect_bits("grouped down == unified " + rtag, down(y_grp, size_t(rows) * H), down(y_ref, size_t(rows) * H));
      for (void* q : {(void*)raw_ref, (void*)raw_grp, (void*)act_ref, (void*)act_grp, (void*)y_ref, (void*)y_grp})
        cudaFree(q);
    }

    // 2. The paged layer's rounds (paged_gather.h) of a gate|up matrix: resident groups 0..1 in VRAM, cold groups 2..3
    // on mapped host, read in place or gathered (copies=2: the other cold experts in place; 0: every one gathered).
    {
      const int rows = 4, pairs = rows * top_k, copies = 2;
      int r0 = 0;
      for (int cand = 0; cand + rows <= R; ++cand) {
        int res_mask = 0, cold_mask = 0;
        for (int p = 0; p < pairs; ++p) {
          const int e = eidx[size_t(cand) * top_k + p];
          if (e < dev_groups_n * G) res_mask |= (1 << e);
          else cold_mask |= (1 << e);
        }
        int cold_cnt = 0;
        for (int b = 0; b < E; ++b) cold_cnt += (cold_mask >> b) & 1;
        if (res_mask && cold_cnt >= 3) {
          r0 = cand;
          break;
        }
      }
      const size_t pair0 = size_t(r0) * top_k;
      std::vector<uint8_t> resident(E, 0);
      for (int e = 0; e < dev_groups_n * G; ++e) resident[size_t(e)] = 1;
      auto* d_resident = dev<uint8_t>(E);
      CK(cuda_copy(d_resident, resident.data(), E, cudaMemcpyHostToDevice));
      PagedGatherLayer l;
      l.gate = w_gu;
      l.down = w_dn;
      l.gate_planes = {gu_data_off, gu_scales_off, gu_rs_off, gu_p.data_stride, gu_p.scales_stride};
      l.down_planes = {dn_data_off, dn_scales_off, dn_rs_off, dn_p.data_stride, dn_p.scales_stride};
      l.group_bases = d_bases;
      l.group_hosts = d_hosts;
      l.resident = d_resident;
      l.group_experts = G;
      l.has_rs = w_gu.rs || w_dn.rs;
      l.hidden = H;
      l.inter = I;
      l.n_experts = E;
      l.top_k = top_k;
      l.act = MoeAct{FLYX_MOE_SITU, beta, lb};
      if (const char* why = paged_gather_refusal(l, rows, &msc, L))
        throw std::runtime_error("grouped gathered round test refused: " + std::string(why));
      float* act_one = dev<float>(size_t(pairs) * I);
      float* y_one = dev<float>(size_t(rows) * H);
      moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair0, rows, top_k, I, H, l.act, true, act_one, I, &msc, L);
      moe_down(act_one, I, w_dn, d_eidx + pair0, d_ew + pair0, rows, top_k, H, I, y_one, H, false, &msc, L);
      const auto want = down(y_one, size_t(rows) * H);
      PagedGatherRound r;
      r.x = d_x + size_t(r0) * H;
      r.ids = d_eidx + pair0;
      r.weights = d_ew + pair0;
      r.rows = rows;
      r.gu = dev<float>(size_t(pairs) * 2 * I);
      r.act = dev<float>(size_t(pairs) * I);
      r.out = dev<float>(size_t(rows) * H);
      r.sc = &msc;
      r.L = L;
      r.exact_situ = moe_situ_exact(L, rows, w_gu);
      r.gather_ids = dev<int>(pairs);
      r.gather_slot = dev<int>(pairs);
      r.gathered_bytes = paged_layer_gather_bytes(l, pairs);
      r.gathered = dev<uint8_t>(r.gathered_bytes);
      CK(cudaStreamCreateWithFlags(&r.side.st, cudaStreamNonBlocking));
      for (cudaEvent_t* e : {&r.side.fork, &r.side.join, &r.copied})
        CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
      for (const bool fuse : {true, false}) {
        const std::string rtag = gtag + (fuse ? " fused" : " unfused");
        run_paged_direct(l, r, fuse);
        expect_bits("paged direct == unified " + rtag, down(r.out, size_t(rows) * H), want);
        for (const int max_copies : {copies, 0}) {
          int waits = 0;
          r.max_copies = max_copies;
          r.defer_reduce = max_copies == 0;
          CK(cudaMemset(r.gathered, 0xee, r.gathered_bytes));
          CK(cudaMemset(r.out, 0x7f, size_t(rows) * H * sizeof(float)));
          run_paged_gather(l, r, [&] { ++waits; }, fuse);
          if (r.defer_reduce) moe_sum_slots(msc.down_buf, r.weights, rows, top_k, H, r.out, false, L.st);
          expect_bits("paged gather == unified " + rtag + " copies=" + std::to_string(max_copies),
                      down(r.out, size_t(rows) * H), want);
          const std::vector<int> planned = down_i(r.gather_ids, pairs);
          if (waits != 1 || std::none_of(planned.begin(), planned.end(), [&](int id) { return id >= E; }))
            throw std::runtime_error("grouped gathered round test copies no expert, or skips the caller's wait");
        }
      }
      CK(cudaDeviceSynchronize());
      for (cudaEvent_t e : {r.side.fork, r.side.join, r.copied}) CK(cudaEventDestroy(e));
      CK(cudaStreamDestroy(r.side.st));
      for (void* q : {(void*)d_resident, (void*)r.gather_ids, (void*)r.gather_slot, (void*)r.gathered, (void*)act_one,
                      (void*)y_one, (void*)r.gu, (void*)r.act, (void*)r.out})
        cudaFree(q);
    }

    cudaFree(d_bases);
    cudaFree(d_hosts);
    for (int g = 0; g < n_groups; ++g) {
      if (dev_groups[g]) cudaFree(dev_groups[g]);
      if (host_groups[g]) cudaFreeHost(host_groups[g]);
    }
  };
  // prefill_bf16: the pass of R rows (a prefill pass) on bf16 tensor cores, its inputs rounded to bf16 (bf16 experts),
  // while rounds keep float32 inputs: the pass against its own reference and its rows against another pass's, the
  // rounds' rows against float64 on float32 inputs.
  auto run_and_check = [&](const std::string& label, const ExpertMat& w_gu, const ExpertMat& w_dn, const Vec& gu_f64,
                           const Vec& dn_f64, bool round_a16, bool round_q8, bool round_a16h, double tol,
                           bool prefill_bf16 = false) {
    // Reference in float64 with the exact input rounding contract of this weight format (a16: bf16 inputs).
    auto reference = [&](bool a16, Vec* want_gu, Vec* want_act, Vec* want_out) {
      want_gu->assign(size_t(R) * top_k * 2 * I, 0.0);
      want_act->assign(size_t(R) * top_k * I, 0.0);
      want_out->assign(size_t(R) * H, 0.0);
      for (int r = 0; r < R; ++r) {
        Vec xr(x.begin() + ptrdiff_t(r) * H, x.begin() + ptrdiff_t(r + 1) * H);
        if (a16) round_bf16(xr);
        else if (round_q8) round_q8_inplace(xr.data(), H);
        else if (round_a16h) ops::round_a16h(xr.data(), H);
        for (int k = 0; k < top_k; ++k) {
          const int e = eidx[size_t(r) * top_k + k];
          Vec gu(static_cast<size_t>(2 * I), 0.0);
          ops::linear_expert_f64(xr.data(), H, gu_f64.data(), e, 2 * I, gu.data());
          std::copy(gu.begin(), gu.end(), want_gu->begin() + ptrdiff_t(r * top_k + k) * 2 * I);
          Vec a(static_cast<size_t>(I));
          for (int i = 0; i < I; ++i) a[i] = ops::situ(gu[i], gu[I + i], beta, lb);
          std::copy(a.begin(), a.end(), want_act->begin() + ptrdiff_t(r * top_k + k) * I);
          Vec a_in = a;
          if (a16) round_bf16(a_in);
          else if (round_q8) round_q8_inplace(a_in.data(), I);
          else if (round_a16h) ops::round_a16h(a_in.data(), I);
          Vec dn(static_cast<size_t>(H), 0.0);
          ops::linear_expert_f64(a_in.data(), I, dn_f64.data(), e, H, dn.data());
          for (int c = 0; c < H; ++c) (*want_out)[size_t(r) * H + c] += ew[size_t(r) * top_k + k] * dn[c];
        }
      }
    };
    Vec want_gu, want_act, want_out;
    reference(round_a16 || prefill_bf16, &want_gu, &want_act, &want_out);
    Vec round_gu, round_act, round_out;  // prefill_bf16: a round's, on the caller's (float32) inputs
    if (prefill_bf16) reference(round_a16, &round_gu, &round_act, &round_out);
    auto round_rows = [&](int r0, int n) {
      return Vec(round_out.begin() + ptrdiff_t(r0) * H, round_out.begin() + ptrdiff_t(r0 + n) * H);
    };

    // Prefill grouped fused (R = 37, sc = &msc).
    float* d_act_fused = dev<float>(size_t(R) * top_k * I);
    float* d_gu_raw = dev<float>(size_t(R) * top_k * 2 * I);
    float* d_act_unfused = dev<float>(size_t(R) * top_k * I);
    float* d_y_grouped = dev<float>(size_t(R) * H);
    float* d_y_direct = dev<float>(size_t(R) * H);

    moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_fused, I, &msc, TL);
    moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, d_gu_raw, 2 * I, &msc,
                TL);
    situ_rows(d_gu_raw, 2 * I, I, beta, lb, d_act_unfused, I, R * top_k, 0);
    Vec got_gu = down(d_gu_raw, size_t(R) * top_k * 2 * I);
    Vec got_act_f = down(d_act_fused, size_t(R) * top_k * I);
    Vec got_act_u = down(d_act_unfused, size_t(R) * top_k * I);
    expect("moe_gate_up raw " + label, got_gu, want_gu, tol);
    // situ clamps output to [-beta*lb, +beta*lb] even when random_blocks (e.g. Q6_K) raw dots reach ~1000.
    expect("moe_gate_up " + label, got_act_f, want_act, std::max(tol, 1.5e-4));
    expect_bits("moe_gate_up fused==unfused " + label, got_act_f, got_act_u);

    // GGML block experts in 8-bit inputs: a pass of more than 16 rows takes the 64-row kernel (option moe_mmq; the
    // types moe_mmq_type lists, the others the 16-row kernel, which the checks below hold too), whose sums are not
    // the rounds' (numerics.md).  Its rows against float64 (above, and the down GEMM here), the same
    // rows as passes of 17 and 20 rows, and the pass again: the same bits.  Then the rest with moe_mmq=0, whose 16-row
    // kernel keeps the rounds' bits.
    // NVFP4 experts with bf16 inputs likewise (option moe_nvfp4=1: the 16-row kernel over the whole pass; 0, the same
    // kernel in the scratch's chunks: the same bits, checked below).
    const KernelOptions* entry_opts = TL.opt;
    KernelOptions legacy_opts = opts(TL);
    const bool nvfp4_tiles = round_a16 && w_gu.q && !w_gu.packed() && !vec_nvfp4;
    const std::string pk = w_gu.packed() ? "moe_mmq " : "moe_nvfp4 ";
    if ((round_q8 && w_gu.packed()) || nvfp4_tiles) {
      float* d_want_in = up(want_act);
      float* act_split = dev<float>(size_t(R) * top_k * I);
      float* y_full = dev<float>(size_t(R) * H);
      float* y_split = dev<float>(size_t(R) * H);
      moe_down(d_want_in, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y_full, H, false, &msc, TL);
      expect(pk + "down " + label, down(y_full, size_t(R) * H), want_out, tol);
      moe_down(d_act_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y_full, H, false, &msc, TL);
      for (const auto& [r0, n] : {std::pair{0, 17}, std::pair{17, R - 17}}) {
        const size_t pair = size_t(r0) * top_k;
        moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, n, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                    act_split + pair * I, I, &msc, TL);
        moe_down(d_act_fused + pair * I, I, w_dn, d_eidx + pair, d_ew + pair, n, top_k, H, I, y_split + size_t(r0) * H,
                 H, false, &msc, TL);
      }
      expect_bits(pk + "gate|up 17 + 20 rows == 37 " + label, down(act_split, size_t(R) * top_k * I), got_act_f);
      expect_bits(pk + "down 17 + 20 rows == 37 " + label, down(y_split, size_t(R) * H), down(y_full, size_t(R) * H));
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_split, I, &msc, TL);
      expect_bits(pk + "gate|up again " + label, down(act_split, size_t(R) * top_k * I), got_act_f);
      // MXFP4 experts with 8-bit inputs on the scratch of a model whose MoE layers are all MXFP4 (gpt-oss:
      // MoeScratch::mxfp4_passes, moe_mxfp4_q8_pass): this kernel's bits, gate|up and down.
      if (w_gu.packed() && w_gu.blk.dtype == FLYX_DT_GGML_MXFP4 && w_gu.blk.q8) {
        MoeScratch alone = msc;
        alone.mxfp4_passes = true;
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_split, I, &alone,
                    TL);
        moe_down(d_act_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y_split, H, false, &alone, TL);
        expect_bits("moe_mxfp4_q8_pass gate|up == the 64-row kernel " + label, down(act_split, size_t(R) * top_k * I),
                    got_act_f);
        expect_bits("moe_mxfp4_q8_pass down == the 64-row kernel " + label, down(y_split, size_t(R) * H),
                    down(y_full, size_t(R) * H));
      }
      // A caller's split of the pass into calls of 33 and 4 rows (the CPU path's staged prompt pass): the calls name
      // the pass (Launch::pass_rows), so the call of 4 rows takes the prompt kernel too and keeps the pass's bits.
      {
        Launch split = TL;
        split.pass_rows = R;
        for (const auto& [r0, n] : {std::pair{0, R - 4}, std::pair{R - 4, 4}}) {
          const size_t pair = size_t(r0) * top_k;
          moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, n, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                      true,
                      act_split + pair * I, I, &msc, split);
          moe_down(d_act_fused + pair * I, I, w_dn, d_eidx + pair, d_ew + pair, n, top_k, H, I,
                   y_split + size_t(r0) * H, H, false, &msc, split);
        }
        expect_bits(pk + "gate|up 33 + 4 rows of a 37-row pass == 37 " + label,
                    down(act_split, size_t(R) * top_k * I), got_act_f);
        expect_bits(pk + "down 33 + 4 rows of a 37-row pass == 37 " + label, down(y_split, size_t(R) * H),
                    down(y_full, size_t(R) * H));
      }
      // A wide round (Launch::round_rows: a lookup or tree round of 17..64 rows) keeps the rounds' bits, never the
      // prompt kernel's: each of its 37 rows has the bits it has alone (numerics class R), gate|up and down.
      {
        Launch round = TL;
        round.round_rows = true;
        float* act_round = dev<float>(size_t(R) * top_k * I);
        float* act_one = dev<float>(size_t(R) * top_k * I);
        float* y_round = dev<float>(size_t(R) * H);
        float* y_one = dev<float>(size_t(R) * H);
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_round, I, &msc,
                    round);
        moe_down(act_round, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y_round, H, false, &msc, round);
        for (int r = 0; r < R; ++r) {
          const size_t pair = size_t(r) * top_k;
          moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + pair, 1, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                      true,
                      act_one + pair * I, I, &msc, round);
          moe_down(act_round + pair * I, I, w_dn, d_eidx + pair, d_ew + pair, 1, top_k, H, I, y_one + size_t(r) * H,
                   H, false, &msc, round);
        }
        expect_bits("moe wide round of 37 rows gate|up == each row alone " + label,
                    down(act_round, size_t(R) * top_k * I), down(act_one, size_t(R) * top_k * I));
        expect_bits("moe wide round of 37 rows down == each row alone " + label, down(y_round, size_t(R) * H),
                    down(y_one, size_t(R) * H));
        for (void* q : {(void*)act_round, (void*)act_one, (void*)y_round, (void*)y_one}) cudaFree(q);
      }
      // The 37 rows over and over in one pass of 300 (some 75 rows an expert: several 16-row slices and tasks), and
      // in passes of 260 and 257 rows the scratch splits as a sequence's does where a MoE block has an NVFP4 expert
      // (MoeScratch::chunk_rows: min(R, 256) there, the pass's rows in any other model; moe_stage_chunk_rows),
      // into 256 rows and a last chunk of 4 or 1: each row has its bits of the 37-row pass.
      // NVFP4 experts also on rows staged in bf16 (the 64-row tasks, k_moe_nvfp4_mma_wide, where they hold some 75
      // rows an expert: several row tiles a task), then again on 16-row tasks (option moe_nvfp4_tile=16): each row's
      // bits of the 37-row pass either way.
      KernelOptions tile16_opts = opts(TL);
      tile16_opts.moe_nvfp4_tile = 16;
      for (const int form : {0, 1, 2})
      for (const auto& [RR, chunk] : {std::pair{300, 300}, std::pair{260, 256}, std::pair{257, 256}}) {
        if (form > 0 && !nvfp4_tiles) continue;
        const KernelOptions* form_entry = TL.opt;
        if (form == 2) TL.opt = &tile16_opts;
        Vec xs(size_t(RR) * H), ws(size_t(RR) * top_k);
        std::vector<int> ids(size_t(RR) * top_k);
        for (int r = 0; r < RR; ++r) {
          std::copy_n(x.data() + size_t(r % R) * H, H, xs.data() + size_t(r) * H);
          std::copy_n(eidx.data() + size_t(r % R) * top_k, top_k, ids.data() + size_t(r) * top_k);
          std::copy_n(ew.data() + size_t(r % R) * top_k, top_k, ws.data() + size_t(r) * top_k);
        }
        float* d_xs = up(xs);
        float* d_ws = up(ws);
        int* d_ids = dev<int>(ids.size());
        CK(cuda_copy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        MoeScratch big = msc;
        big.pairs = dev<int>(size_t(RR) * top_k);
        big.tasks = dev<MoeTask>(size_t(RR) * top_k);
        big.down_buf = dev<float>(size_t(RR) * top_k * H);
        big.stage_elems = std::max(size_t(RR) * H, size_t(RR) * top_k * I);
        const size_t a_b = (big.stage_elems + 255) / 256 * 256;
        const size_t d_b = (((big.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
        const size_t s_b = (((big.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
        auto* stage = dev<uint8_t>(a_b + d_b + s_b);
        big.q8_a = reinterpret_cast<int8_t*>(stage);
        big.q8_d = reinterpret_cast<float*>(stage + a_b);
        big.q8_s = reinterpret_cast<float*>(stage + a_b + d_b);
        big.bf16_a = form > 0 ? dev<bf16>(big.stage_elems) : nullptr;
        big.chunk_rows = chunk;
        if (w_gu.packed() && moe_mmq_type(w_gu.blk.dtype) && RR == 300) {
          big.chunk_rows = 256;
          big.group_rows = RR;
          big.prompt_q8_elems = big.stage_elems;
          big.stage_elems = big.prompt_q8_elems / RR * big.chunk_rows;
        }
        float* acts = dev<float>(size_t(RR) * top_k * I);
        float* ys = dev<float>(size_t(RR) * H);
        const int grouped = moe_gate_up(d_xs, H, w_gu, d_ids, RR, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                                        acts, I, &big, TL);
        if (big.group_rows && grouped != kMoeMmqRows) throw std::runtime_error("whole-pass MMQ grouping was split");
        moe_down(acts, I, w_dn, d_ids, d_ws, RR, top_k, H, I, ys, H, false, &big, TL, nullptr, grouped);
        const Vec got_acts = down(acts, size_t(RR) * top_k * I), got_ys = down(ys, size_t(RR) * H);
        const Vec y37 = down(y_full, size_t(R) * H);
        bool same = true;
        for (int r = 0; r < RR && same; ++r) {
          const int s = r % R;
          same = std::memcmp(got_acts.data() + size_t(r) * top_k * I, got_act_f.data() + size_t(s) * top_k * I,
                             size_t(top_k) * I * sizeof(double)) == 0 &&
                 std::memcmp(got_ys.data() + size_t(r) * H, y37.data() + size_t(s) * H, size_t(H) * sizeof(double)) == 0;
        }
        const char* how = form == 0 ? "" : form == 1 ? "bf16 rows, 64-row tasks, " : "bf16 rows, 16-row tasks, ";
        std::printf("  %-4s %s%s%d rows of the 37 in chunks of %d == their 37-row pass %s\n", same ? "ok" : "FAIL",
                    pk.c_str(), how, RR, chunk, label.c_str());
        if (!same) ++g_fail;
        // The experts in groups of E / 4 (ExpertGroupTable: the GROUPED kernels), the pass's bits.
        if (form > 0 && RR == 300 && w_dn.q && !w_dn.packed() &&
            moe_grouped_nvfp4_takes(w_gu, RR, top_k, H, &big, TL) &&
            moe_grouped_nvfp4_takes(w_dn, RR, top_k, I, &big, TL)) {
          const int G = E / 4, n_groups = E / G;
          const size_t gu_q = size_t(w_gu.N) * H / 2, gu_s = size_t(w_gu.N) * H / 16;
          const size_t dn_q = size_t(w_dn.N) * I / 2, dn_s = size_t(w_dn.N) * I / 16;
          auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
          const size_t gu_s_off = align256(size_t(G) * gu_q), gu_rs_off = align256(gu_s_off + size_t(G) * gu_s);
          const size_t dn_d_off = align256(gu_rs_off + (w_gu.rs ? size_t(G) * sizeof(float) : 0));
          const size_t dn_s_off = align256(dn_d_off + size_t(G) * dn_q);
          const size_t dn_rs_off = align256(dn_s_off + size_t(G) * dn_s);
          const size_t bytes = align256(dn_rs_off + (w_dn.rs ? size_t(G) * sizeof(float) : 0));
          std::vector<const uint8_t*> bases(n_groups);
          for (int gi = 0; gi < n_groups; ++gi) {
            uint8_t* b = dev<uint8_t>(bytes);
            const size_t e0 = size_t(gi) * G;
            CK(cuda_copy(b, w_gu.q + e0 * gu_q, size_t(G) * gu_q, cudaMemcpyDeviceToDevice));
            CK(cuda_copy(b + gu_s_off, w_gu.s + e0 * gu_s, size_t(G) * gu_s, cudaMemcpyDeviceToDevice));
            if (w_gu.rs)
              CK(cuda_copy(b + gu_rs_off, w_gu.rs + e0, size_t(G) * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(b + dn_d_off, w_dn.q + e0 * dn_q, size_t(G) * dn_q, cudaMemcpyDeviceToDevice));
            CK(cuda_copy(b + dn_s_off, w_dn.s + e0 * dn_s, size_t(G) * dn_s, cudaMemcpyDeviceToDevice));
            if (w_dn.rs)
              CK(cuda_copy(b + dn_rs_off, w_dn.rs + e0, size_t(G) * sizeof(float), cudaMemcpyDeviceToDevice));
            bases[size_t(gi)] = b;
          }
          const uint8_t** d_bases = dev<const uint8_t*>(n_groups);
          CK(cuda_copy(d_bases, bases.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
          const ExpertGroupTable gu_gt{d_bases, 0, gu_s_off, gu_rs_off, G, w_gu.rs ? 1 : 0};
          const ExpertGroupTable dn_gt{d_bases, dn_d_off, dn_s_off, dn_rs_off, G, w_dn.rs ? 1 : 0};
          float* acts_g = dev<float>(size_t(RR) * top_k * I);
          float* ys_g = dev<float>(size_t(RR) * H);
          const int gtok = moe_bank_gate_up_grouped_nvfp4(d_xs, H, w_gu, gu_gt, d_ids, RR, top_k, I, H,
                                                          MoeAct{FLYX_MOE_SITU, beta, lb}, true, acts_g, I, &big, TL);
          moe_bank_down_grouped_nvfp4(acts_g, I, w_dn, dn_gt, d_ids, d_ws, RR, top_k, H, I, ys_g, H, false, &big, TL,
                                      gtok);
          const std::string gtag = pk + how + std::to_string(RR) + " rows, experts in groups of " +
                                   std::to_string(G) + " == the pass " + label;
          expect_bits(gtag + " (gate|up)", down(acts_g, size_t(RR) * top_k * I), got_acts);
          expect_bits(gtag + " (down)", down(ys_g, size_t(RR) * H), got_ys);
          for (void* q : {(void*)acts_g, (void*)ys_g, (void*)d_bases}) cudaFree(q);
          for (const uint8_t* b : bases) cudaFree(const_cast<uint8_t*>(b));
        }
        for (void* q : {(void*)d_xs, (void*)d_ws, (void*)d_ids, (void*)big.pairs, (void*)big.tasks,
                        (void*)big.down_buf, (void*)stage, (void*)acts, (void*)ys, (void*)big.bf16_a})
          if (q) cudaFree(q);
        TL.opt = form_entry;
      }
      for (void* q : {(void*)d_want_in, (void*)act_split, (void*)y_full, (void*)y_split}) cudaFree(q);

      const Vec act_prompt = got_act_f;  // the prompt kernels' (NVFP4: the 16-row kernel over the whole pass)
      legacy_opts.moe_mmq = false;
      legacy_opts.moe_nvfp4 = 0;
      TL.opt = &legacy_opts;
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_fused, I, &msc,
                  TL);
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, d_gu_raw, 2 * I, &msc,
                  TL);
      situ_rows(d_gu_raw, 2 * I, I, beta, lb, d_act_unfused, I, R * top_k, 0);
      got_gu = down(d_gu_raw, size_t(R) * top_k * 2 * I);
      got_act_f = down(d_act_fused, size_t(R) * top_k * I);
      got_act_u = down(d_act_unfused, size_t(R) * top_k * I);
      const std::string off = w_gu.packed() ? "moe_mmq=0 " : "moe_nvfp4=0 ";
      expect("moe_gate_up raw " + off + label, got_gu, want_gu, tol);
      expect("moe_gate_up " + off + label, got_act_f, want_act, std::max(tol, 1.5e-4));
      expect_bits("moe_gate_up fused==unfused " + off + label, got_act_f, got_act_u);
      // NVFP4: grouping a pass whole (moe_nvfp4=1) changes no bit of the 16-row kernel's chunks (0).
      if (nvfp4_tiles) expect_bits("moe_nvfp4=1 gate|up == moe_nvfp4=0 " + label, act_prompt, got_act_f);
    }

    if (round_q8 && w_gu.packed()) {
      Vec expert_scales(E);
      for (int e = 0; e < E; ++e) expert_scales[e] = 0.5 + e / 16.0;
      ExpertMat scaled_gu = w_gu;
      scaled_gu.rs = up(expert_scales);
      bf16* packed_act = reinterpret_cast<bf16*>(d_act_unfused);
      Vec solo;
      for (int rows : {1, 8, 16}) {
        const std::string tag = label + " R=" + std::to_string(rows);
        const size_t elems = size_t(rows) * top_k * I;
        moe_gate_up(d_x, H, scaled_gu, d_eidx, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, d_gu_raw,
                    2 * I, &msc, TL);
        situ_rows(d_gu_raw, 2 * I, I, beta, lb, d_act_unfused, I, rows * top_k, TL.st);
        moe_down(d_act_unfused, I, nvfp4_down, d_eidx, d_ew, rows, top_k, H, I, d_y_direct, H, false, &msc, TL);
        Vec staged = down(d_act_unfused, elems);
        const Vec y = down(d_y_direct, size_t(rows) * H);

        const bool bf16_down = moe_round_bf16_down(nvfp4_down, rows, top_k, I, &msc, TL);
        if (bf16_down == vec_nvfp4) {
          std::printf("  FAIL mixed MoE down input representation %s\n", tag.c_str());
          ++g_fail;
        }
        if (bf16_down) round_bf16(staged);
        moe_stage_q8(d_x, H, H, rows, msc, moe_q8_mins(scaled_gu), TL.st);
        CK(cudaMemset(d_y_direct, 0, size_t(rows) * H * sizeof(float)));  // an accidental restage sees zeros
        CK(cudaMemset(d_act_unfused, 0xFF, elems * sizeof(float)));
        moe_gate_up(d_y_direct, H, scaled_gu, d_eidx, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                    bf16_down ? nullptr : d_act_unfused, I, &msc, TL, true, bf16_down ? packed_act : nullptr);
        const Vec got = bf16_down ? down_bf16(packed_act, elems) : down(d_act_unfused, elems);
        expect_bits("mixed MoE fused SiTU == generic " + tag, got, staged);
        moe_down(bf16_down ? nullptr : d_act_unfused, I, nvfp4_down, d_eidx, d_ew, rows, top_k, H, I,
                 d_y_direct, H, false, &msc, TL, bf16_down ? packed_act : nullptr);
        expect_bits("mixed MoE NVFP4 down fused == generic " + tag, down(d_y_direct, size_t(rows) * H), y);
        if (rows == 1) solo = got;
        else expect_bits("mixed SiTU row alone == grouped " + tag, solo, Vec(got.begin(), got.begin() + solo.size()));

        // Only allow BF16 neighbors when the existing float accumulation tolerance spans their rounding boundary.
        Vec ref(elems);
        double magnitude = 0.0;
        for (int slot = 0; slot < rows * top_k; ++slot) {
          const double rs = expert_scales[eidx[slot]];
          const double* gu = want_gu.data() + size_t(slot) * 2 * I;
          for (int i = 0; i < I; ++i) {
            const double a = ops::situ(rs * gu[i], rs * gu[I + i], beta, lb);
            ref[size_t(slot) * I + i] = a;
            magnitude = std::max(magnitude, std::fabs(a));
          }
        }
        const double tolerance = magnitude * 1.5e-4;
        bool within = true;
        for (size_t i = 0; i < elems; ++i) {
          const double lo = from_bf16(to_bf16(ref[i] - tolerance)), hi = from_bf16(to_bf16(ref[i] + tolerance));
          within &= bf16_down ? (lo <= got[i] && got[i] <= hi) : std::fabs(ref[i] - got[i]) <= tolerance;
        }
        std::printf("  %-4s mixed MoE SiTU against float64 %s\n", within ? "ok" : "FAIL", tag.c_str());
        if (!within) ++g_fail;
      }
      cudaFree(const_cast<float*>(scaled_gu.rs));
    }

    float* d_want_act = up(want_act);
    moe_down(d_want_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y_grouped, H, false, &msc, TL);
    Vec got_y_grp_clean = down(d_y_grouped, size_t(R) * H);
    expect("moe_down " + label, got_y_grp_clean, want_out, tol);
    cudaFree(d_want_act);

    // Gate 4 includes prefill, verify and scratch-free calls.
    moe_down(d_act_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y_grouped, H, false, &msc, TL);
    Vec got_y_grp = down(d_y_grouped, size_t(R) * H);
    // Three banks with a singleton final expert. Each slice sees the original logical route IDs.
    auto slice_bank = [&](ExpertMat m, int first, int count, int cols) {
      const size_t values = size_t(first) * m.N * cols;
      if (m.w) m.w += values;
      if (m.q) m.q += values / 2;
      if (m.s) m.s += values / 16;
      if (m.rs) m.rs += first;
      if (m.packed()) {
        const auto format = blocks_layout(m.blk.dtype);
        const size_t blocks = values / format.values;
        m.blk.data += blocks * format.stride;
        m.blk.scales += blocks * format.scales;
        m.blk.rows = count * m.N;
      }
      m.n_experts = count;
      return m;
    };
    {
      auto gu = slice_bank(w_gu, E - 1, 1, H);
      auto dn = slice_bank(w_dn, E - 1, 1, I);
      int* zero_ids = dev<int>(2 * top_k);
      auto* untouched = up(Vec(size_t(2) * top_k * std::max(I, H), -17.));
      auto scratch = msc;
      scratch.down_buf = untouched;
      moe_bank_gate_up(d_x, H, gu, zero_ids, 2, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, untouched, I,
                       &scratch, TL, false, nullptr,
                       {E - 1, 1});
      moe_bank_down(d_act_fused, I, dn, zero_ids, d_ew, 2, top_k, H, I, d_y_direct, H, false, &scratch, TL, nullptr, 0,
                    {{E - 1, 1}, true});
      expect_bits("zero-hit bank leaves slots untouched " + label, down(untouched, size_t(2) * top_k * std::max(I, H)),
                  Vec(size_t(2) * top_k * std::max(I, H), -17.));
      cudaFree(untouched);
      cudaFree(zero_ids);
    }
    // The banks below take the rows 8 at a time, rounds: the pass's bits, but for bf16 experts, whose pass takes its
    // inputs in bf16 on tensor cores.  Theirs are held to one GEMM a chunk of 8 rows; so are their banks over a whole
    // pass further down, which keep the rounds' kernels and float32 inputs (moe_gate_up's pass is not a bank's call).
    Vec chunks_act, chunks_y;
    if (prefill_bf16) {
      for (int base = 0; base < R; base += 8) {
        const int rows = std::min(8, R - base);
        const size_t pair = size_t(base) * top_k;
        moe_gate_up(d_x + size_t(base) * H, H, w_gu, d_eidx + pair, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                    true, d_act_unfused + pair * I, I, &msc, TL);
        moe_down(d_act_fused + pair * I, I, w_dn, d_eidx + pair, d_ew + pair, rows, top_k, H, I,
                 d_y_direct + size_t(base) * H, H, false, &msc, TL);
      }
      chunks_act = down(d_act_unfused, size_t(R) * top_k * I);
      chunks_y = down(d_y_direct, size_t(R) * H);
      CK(cudaMemset(d_act_unfused, 0, size_t(R) * top_k * I * sizeof(float)));  // the banks write every pair again
    }
    for (int base = 0; base < R;) {
      const int rows = std::min(8, R - base);
      const size_t pair = size_t(base) * top_k;
      auto scratch = msc;
      scratch.down_buf += pair * H;
      for (int first = 0; first < E; first += 7) {
        for (int at = first; at < std::min(first + 7, E); at += 4) {
          const int count = std::min({4, E - at, first + 7 - at});
          auto gu = slice_bank(w_gu, at, count, H);
          moe_bank_gate_up(d_x + size_t(base) * H, H, gu, d_eidx + pair, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU,
                                                                                                   beta, lb}, true,
                           d_act_unfused + pair * I, I, &scratch, TL, false, nullptr, {at, count});
          auto dn = slice_bank(w_dn, at, count, I);
          moe_bank_down(d_act_fused + pair * I, I, dn, d_eidx + pair, d_ew + pair, rows, top_k, H, I,
                        d_y_direct + size_t(base) * H, H, false, &scratch, TL, nullptr, 0, {{at, count}, true});
        }
      }
      base += rows;
    }
    moe_sum_slots(msc.down_buf, d_ew, R, top_k, H, d_y_direct, false, TL.st);
    expect_bits("expert bank gate/up " + label, down(d_act_unfused, size_t(R) * top_k * I),
                prefill_bf16 ? chunks_act : got_act_f);
    expect_bits("expert bank down " + label, down(d_y_direct, size_t(R) * H), prefill_bf16 ? chunks_y : got_y_grp);
    // A staged prompt pass's banks (the CPU cold-expert path's streamed_prefill): each bank takes the whole pass, which
    // the dispatcher splits into its own chunks (8 rows a chunk, room staged for 16 to 32), the deferred down pairs
    // each at its place for the one sum.  The one GEMM's bits.  (NVFP4's vector kernels take 16 rows a call there.)
    Launch whole_pass = TL;
    whole_pass.pass_rows = R;
    if (!(w_gu.q && moe_nvfp4_vec(whole_pass, R))) {
      auto whole = msc;
      whole.chunk_rows = 8;
      whole.group_rows = R;
      whole.stage_elems = size_t(16) * top_k * I;
      CK(cudaMemset(d_act_unfused, 0, size_t(R) * top_k * I * sizeof(float)));
      CK(cudaMemset(whole.down_buf, 0, size_t(R) * top_k * H * sizeof(float)));
      for (int at = 0; at < E; at += 3) {
        const int count = std::min(3, E - at);
        moe_bank_gate_up(d_x, H, slice_bank(w_gu, at, count, H), d_eidx, R, top_k, I, H,
                         MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_unfused, I, &whole, whole_pass, false, nullptr,
                         {at, count});
        moe_bank_down(d_act_fused, I, slice_bank(w_dn, at, count, I), d_eidx, d_ew, R, top_k, H, I, d_y_direct, H,
                      false, &whole, whole_pass, nullptr, 0, {{at, count}, true});
      }
      moe_sum_slots(whole.down_buf, d_ew, R, top_k, H, d_y_direct, false, TL.st);
      expect_bits("expert banks over a whole 37-row pass, chunked by the dispatcher: gate/up " + label,
                  down(d_act_unfused, size_t(R) * top_k * I), prefill_bf16 ? chunks_act : got_act_f);
      expect_bits("expert banks over a whole 37-row pass, chunked by the dispatcher: down " + label,
                  down(d_y_direct, size_t(R) * H), prefill_bf16 ? chunks_y : got_y_grp);
    }
    // Stage records (BankRange::staged; streamed_prefill's order): every gate|up bank, then every down bank, over the
    // whole pass in one chunk, one record for each projection.  The first call of a projection stages its rows and the rest
    // read them from the stage buffer: the input rows are poisoned (NaN) after that first call wherever it left them
    // staged whole, so a later call that staged again, or read them directly, would read the poison.  Types whose
    // kernels read the float32 rows (bf16, a16h) stage nothing and keep their inputs.  The one GEMM's bits.
    if (!(w_gu.q && moe_nvfp4_vec(whole_pass, R))) {
      auto once = msc;  // chunk_rows R: one chunk for the whole pass
      once.group_rows = R;
      float* x_in = dev<float>(size_t(R) * H);
      float* act_in = dev<float>(size_t(R) * top_k * I);
      CK(cuda_copy(x_in, d_x, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(act_in, d_act_fused, size_t(R) * top_k * I * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cudaMemset(d_act_unfused, 0, size_t(R) * top_k * I * sizeof(float)));
      CK(cudaMemset(once.down_buf, 0, size_t(R) * top_k * H * sizeof(float)));
      MoeStaged gu_staged = MoeStaged::none, dn_staged = MoeStaged::none;
      for (int at = 0; at < E; at += 3) {
        const int count = std::min(3, E - at);
        moe_bank_gate_up(x_in, H, slice_bank(w_gu, at, count, H), d_eidx, R, top_k, I, H,
                         MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_unfused, I, &once, whole_pass, false, nullptr,
                         {at, count, &gu_staged});
        if (at == 0 && gu_staged != MoeStaged::none) CK(cudaMemset(x_in, 0xFF, size_t(R) * H * sizeof(float)));
      }
      for (int at = 0; at < E; at += 3) {
        const int count = std::min(3, E - at);
        moe_bank_down(act_in, I, slice_bank(w_dn, at, count, I), d_eidx, d_ew, R, top_k, H, I, d_y_direct, H, false,
                      &once, whole_pass, nullptr, 0, {{at, count, &dn_staged}, true});
        if (at == 0 && dn_staged != MoeStaged::none)
          CK(cudaMemset(act_in, 0xFF, size_t(R) * top_k * I * sizeof(float)));
      }
      moe_sum_slots(once.down_buf, d_ew, R, top_k, H, d_y_direct, false, TL.st);
      const std::string forms = " (staged: gate|up " + std::to_string(int(gu_staged)) + ", down " +
                                std::to_string(int(dn_staged)) + ") " + label;
      expect_bits("banks, inputs staged once: gate/up" + forms,
                  down(d_act_unfused, size_t(R) * top_k * I), prefill_bf16 ? chunks_act : got_act_f);
      expect_bits("banks, inputs staged once: down" + forms, down(d_y_direct, size_t(R) * H),
                  prefill_bf16 ? chunks_y : got_y_grp);
      // The kernels that stage must have left their inputs whole (the reuse above actually ran).
      const bool stages = w_gu.q || (w_gu.packed() && w_gu.blk.q8);
      if (stages && (gu_staged == MoeStaged::none || dn_staged == MoeStaged::none)) {
        std::printf("  FAIL banks: no whole staging recorded %s\n", label.c_str());
        ++g_fail;
      }
      cudaFree(x_in);
      cudaFree(act_in);
    }
    const int rr = 19;
    float* d_act_1 = dev<float>(size_t(top_k) * I);
    float* d_y_1 = dev<float>(size_t(H));
    const MoeScratch* sc_gu_1 = (w_gu.packed() && w_gu.blk.q8) ? &msc : nullptr;
    // NVFP4 weights' tensor-core down GEMM refuses to run without a scratch.
    const MoeScratch* sc_dn_1 = (w_dn.q ? !vec_nvfp4 : w_dn.packed() && w_dn.blk.q8) ? &msc : nullptr;
    moe_gate_up(d_x + size_t(rr) * H, H, w_gu, d_eidx + size_t(rr) * top_k, 1, top_k, I, H, MoeAct{FLYX_MOE_SITU,
                beta, lb}, true, d_act_1, I,
                sc_gu_1, TL);
    moe_down(d_act_1, I, w_dn, d_eidx + size_t(rr) * top_k, d_ew + size_t(rr) * top_k, 1, top_k, H, I, d_y_1, H, false,
             sc_dn_1, TL);
    Vec got_y1 = down(d_y_1, size_t(H));
    Vec got_ygrp_rr(got_y_grp.begin() + ptrdiff_t(rr) * H, got_y_grp.begin() + ptrdiff_t(rr + 1) * H);
    if (!prefill_bf16) {
      expect_bits("moe R=1 direct == R=37 grouped " + label, got_y1, got_ygrp_rr);
    } else {  // bf16 experts' passes take their inputs in bf16, a round float32 ones: the round against those
      expect("moe R=1 direct vs float64 on float32 inputs " + label, got_y1, round_rows(rr, 1), tol);
    }
    if (prefill_bf16) {  // rows 16 .. 34 in a pass of their own: R=37's bits
      const int p0 = 16, pr = 19;
      float* d_act_p = dev<float>(size_t(pr) * top_k * I);
      float* d_y_p = dev<float>(size_t(pr) * H);
      const int gp = moe_gate_up(d_x + size_t(p0) * H, H, w_gu, d_eidx + size_t(p0) * top_k, pr, top_k, I, H,
                                 MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_p, I, &msc, TL);
      moe_down(d_act_p, I, w_dn, d_eidx + size_t(p0) * top_k, d_ew + size_t(p0) * top_k, pr, top_k, H, I, d_y_p, H,
               false, &msc, TL, nullptr, gp);
      const Vec yp = down(d_y_p, size_t(pr) * H);
      expect_bits("moe R=19 pass == R=37 pass " + label, yp,
                  Vec(got_y_grp.begin() + ptrdiff_t(p0) * H, got_y_grp.begin() + ptrdiff_t(p0 + pr) * H));
      cudaFree(d_act_p);
      cudaFree(d_y_p);
      // every configuration of the experts' GEMMs (tiles, stages, k-tiles of 32 or 64) gives the pass's bits
      float* d_act_c = dev<float>(size_t(R) * top_k * I);
      float* d_y_c = dev<float>(size_t(R) * H);
      for (const int c : kMoeBf16PassConfigs) {
        KernelOptions oc = opts(TL);
        oc.moe_tc = c;
        Launch Lc = TL;
        Lc.opt = &oc;
        const int gc = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_c,
                                   I, &msc, Lc);
        moe_down(d_act_c, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y_c, H, false, &msc, Lc, nullptr, gc);
        expect_bits("moe R=37 pass, experts' configuration " + std::to_string(c) + " " + label,
                    down(d_y_c, size_t(R) * H), got_y_grp);
      }
      // the default by GPU table: k-tiles of 64 where the table says moe_bf16_k64 (the RTX PRO 6000's, inherited by
      // the Workstation Edition's, and the L40S's), else 2 stages of 32 (the H100's, no table)
      const bool k64_where_measured =
          gemm_tuning_moe_bf16_k64(gemm_tuning_named("rtxpro6000")) &&
          gemm_tuning_moe_bf16_k64(gemm_tuning_named("rtxpro6000ws")) &&
          gemm_tuning_moe_bf16_k64(gemm_tuning_named("l40s")) &&
          !gemm_tuning_moe_bf16_k64(gemm_tuning_named("h100sxm")) && !gemm_tuning_moe_bf16_k64(-1);
      std::printf("  %-4s the tables that say moe_bf16_k64 %s\n", k64_where_measured ? "ok" : "FAIL", label.c_str());
      g_fail += !k64_where_measured;
      for (const char* table : {"rtxpro6000", "h100sxm", ""}) {
        KernelOptions oc = opts(TL);
        oc.moe_tc = -1;
        oc.tuning = *table ? gemm_tuning_named(table) : -1;
        Launch Lc = TL;
        Lc.opt = &oc;
        const int gc = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_c,
                                   I, &msc, Lc);
        moe_down(d_act_c, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y_c, H, false, &msc, Lc, nullptr, gc);
        expect_bits(std::string("moe R=37 pass, the experts' default of table ") + (*table ? table : "none") + " " +
                        label,
                    down(d_y_c, size_t(R) * H), got_y_grp);
      }
      cudaFree(d_act_c);
      cudaFree(d_y_c);
      // A wide round (Launch::round_rows, 17..64 rows: lookup's `wide` rounds) takes a round's kernels and float32
      // inputs, not a pass's tensor cores: its rows are each row's alone (R = 1).
      Launch wide = TL;
      wide.round_rows = true;
      float* d_wa = dev<float>(size_t(R) * top_k * I);
      float* d_wy = dev<float>(size_t(R) * H);
      const int gw = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_wa, I,
                                 &msc, wide);
      moe_down(d_wa, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_wy, H, false, &msc, wide, nullptr, gw);
      Vec act1(size_t(R) * top_k * I), y1(size_t(R) * H);
      for (int r = 0; r < R; ++r) {
        moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H,
                    MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_1, I, &msc, wide);
        moe_down(d_act_1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y_1, H,
                 false, &msc, wide);
        const Vec a1 = down(d_act_1, size_t(top_k) * I), o1 = down(d_y_1, size_t(H));
        std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
        std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
      }
      expect_bits("moe_gate_up in a wide round of 37 rows, as each row alone " + label, down(d_wa, act1.size()), act1);
      expect_bits("moe_down in a wide round of 37 rows, as each row alone " + label, down(d_wy, y1.size()), y1);
      cudaFree(d_wa);
      cudaFree(d_wy);
    }

    moe_gate_up(d_x + size_t(rr) * H, H, w_gu, d_eidx + size_t(rr) * top_k, 1, top_k, I, H, MoeAct{FLYX_MOE_SITU,
                beta, lb}, true, d_act_1, I,
                &msc, TL);
    moe_down(d_act_1, I, w_dn, d_eidx + size_t(rr) * top_k, d_ew + size_t(rr) * top_k, 1, top_k, H, I, d_y_1, H, false,
             &msc, TL);
    const Vec got_y1_staged = down(d_y_1, size_t(H));
    if (!prefill_bf16)
      expect_bits("moe R=1 staged == R=37 grouped " + label, got_y1_staged, got_ygrp_rr);
    else
      expect("moe R=1 staged vs float64 on float32 inputs " + label, got_y1_staged, round_rows(rr, 1), tol);

    const int r8_0 = 16;  // covers rr = 19 at offset 3
    float* d_act_8 = dev<float>(size_t(16) * top_k * I);  // 16 rows: the grouping checks below
    float* d_y_8 = dev<float>(size_t(16) * H);
    moe_gate_up(d_x + size_t(r8_0) * H, H, w_gu, d_eidx + size_t(r8_0) * top_k, 8, top_k, I, H, MoeAct{FLYX_MOE_SITU,
                beta, lb}, true, d_act_8,
                I, &msc, TL);
    moe_down(d_act_8, I, w_dn, d_eidx + size_t(r8_0) * top_k, d_ew + size_t(r8_0) * top_k, 8, top_k, H, I, d_y_8, H,
             false, &msc, TL);
    Vec got_y8 = down(d_y_8, size_t(8) * H);
    if (prefill_bf16) expect("moe R=8 grouped vs float64 on float32 inputs " + label, got_y8, round_rows(r8_0, 8), tol);
    if (w_gu.q && !w_gu.packed() && vec_nvfp4) {
      const auto a = want_act.begin() + ptrdiff_t(r8_0) * top_k * I;
      const auto y = want_out.begin() + ptrdiff_t(r8_0) * H;
      expect("NVFP4 R=8 SiTU vs float64", down(d_act_8, size_t(8) * top_k * I), Vec(a, a + 8 * top_k * I), 1.5e-4);
      expect("NVFP4 R=8 down vs float64", got_y8, Vec(y, y + 8 * H), 1.5e-4);
    }
    Vec got_y8_rr(got_y8.begin() + ptrdiff_t(rr - r8_0) * H, got_y8.begin() + ptrdiff_t(rr - r8_0 + 1) * H);
    if (!prefill_bf16) expect_bits("moe R=8 grouped == R=37 grouped " + label, got_y8_rr, got_ygrp_rr);
    expect_bits("moe R=8 grouped == R=1 staged " + label, got_y8_rr, got_y1_staged);

    if (w_gu.q && !w_gu.packed() && vec_nvfp4) {
      // Repeat reference rows across the scratch/microtile boundaries. Shift the input and output of gate/up
      // by a float and pad the input stride so both aligned and scalar loads must produce the same bits.
      constexpr int max_rows = 257;
      const int stride = H + 1;
      Vec padded(1 + size_t(max_rows) * stride), weights(size_t(max_rows) * top_k);
      std::vector<int> ids(size_t(max_rows) * top_k);
      Vec acts(size_t(max_rows) * top_k * I), outputs(size_t(max_rows) * H);
      for (int r = 0; r < max_rows; ++r) {
        const int src = r % R;
        std::copy_n(x.data() + src * H, H, padded.data() + 1 + r * stride);
        std::copy_n(eidx.data() + src * top_k, top_k, ids.data() + r * top_k);
        std::copy_n(ew.data() + src * top_k, top_k, weights.data() + r * top_k);
        std::copy_n(got_act_f.data() + src * top_k * I, top_k * I, acts.data() + r * top_k * I);
        std::copy_n(got_y_grp.data() + src * H, H, outputs.data() + r * H);
      }
      float* input = up(padded);
      float* weight = up(weights);
      int* expert = dev<int>(ids.size());
      CK(cuda_copy(expert, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
      float* activation = dev<float>(1 + acts.size());
      float* output = dev<float>(outputs.size());
      const MoeScratch* scratch_modes[] = {&msc, nullptr};
      for (const MoeScratch* scratch : scratch_modes) {
        for (int nr : {1, 8, 16, 17, 37, 256, 257}) {
          const int grouped = moe_gate_up(input + 1, stride, w_gu, expert, nr, top_k, I, H, MoeAct{FLYX_MOE_SITU,
                                          beta, lb}, true,
                                          activation + 1, I, scratch, TL);
          moe_down(activation + 1, I, w_dn, expert, weight, nr, top_k, H, I, output, H, false, scratch, TL,
                   nullptr, grouped);
          const size_t ac = size_t(nr) * top_k * I, yc = size_t(nr) * H;
          const std::string tag = std::to_string(nr) + (scratch ? " with scratch" : " without scratch");
          expect_bits("NVFP4 gate/up R=" + tag, down(activation + 1, ac), Vec(acts.begin(), acts.begin() + ac));
          expect_bits("NVFP4 down R=" + tag, down(output, yc), Vec(outputs.begin(), outputs.begin() + yc));
        }
      }
      CK(cudaFree(input));
      CK(cudaFree(weight));
      CK(cudaFree(expert));
      CK(cudaFree(activation));
      CK(cudaFree(output));
    }

    // The down GEMM takes over the grouping by expert that the gate|up GEMM leaves (moe_gate_up's return) where its
    // tiles are the ones it would make, else groups again: the same bits either way, at row counts where the two
    // GEMMs' tiles are alike and where they are not.
    for (int rows : {2, 4, 8, 16}) {
      const std::string tag = label + " R=" + std::to_string(rows);
      const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                                      d_act_8, I, &msc, TL);
      moe_down(d_act_8, I, w_dn, d_eidx, d_ew, rows, top_k, H, I, d_y_8, H, false, &msc, TL, nullptr, grouped);
      const Vec taken = down(d_y_8, size_t(rows) * H);
      moe_down(d_act_8, I, w_dn, d_eidx, d_ew, rows, top_k, H, I, d_y_8, H, false, &msc, TL);
      expect_bits("moe down on gate|up's grouping == its own " + tag, taken, down(d_y_8, size_t(rows) * H));
    }
    cudaFree(d_act_8);
    cudaFree(d_y_8);

    // A gathered round (gathers_beside): device-resident experts in place, copies of two host-resident ones, a third
    // in place past the copies, as two expert banks and one weighted sum, against one GEMM a projection.  Same bits.
    {
      const int rows = 4, pairs = rows * top_k, copies = 2;
      // The round's first three experts have host pages: two get copies, the third is read in place.
      std::vector<uint8_t> resident(E, 1);
      for (int p = 0, cold = 0; p < pairs && cold < 3; ++p)
        if (resident[eidx[size_t(p)]]) resident[eidx[size_t(p)]] = 0, ++cold;
      auto* d_resident = dev<uint8_t>(E);
      CK(cuda_copy(d_resident, resident.data(), E, cudaMemcpyHostToDevice));
      int* d_ids = dev<int>(pairs);
      int* d_slot = dev<int>(pairs);
      gather_plan(d_eidx, pairs, d_resident, E, copies, d_ids, d_slot, TL.st);
      // The copies of a projection with K inputs, gather's layout: codes, scales, gains, each aligned.
      std::vector<const uint8_t**> base_tables;
      auto copies_of = [&](const ExpertMat& w, int K, uint8_t** buffer, GroupedGatherPlanes* planes) {
        ExpertMat c = w;
        *planes = {};
        planes->group_experts = E;
        const size_t n = size_t(w.N) * K;
        size_t strides[3] = {}, at = 0;
        if (w.packed()) {
          const BlockLayout l = blocks_layout(w.blk.dtype);
          strides[0] = n / l.values * l.stride;
          strides[1] = n / l.values * l.scales * sizeof(uint16_t);
        } else if (w.q) {
          strides[0] = n / 2;
          strides[1] = n / 16;
        } else {
          strides[0] = n * sizeof(bf16);
        }
        strides[2] = w.rs ? sizeof(float) : 0;
        *buffer = dev<uint8_t>((strides[0] + strides[1] + strides[2]) * copies + 1024);
        auto plane = [&](auto& ptr, size_t stride) {
          if (!ptr || !stride) return;
          const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
          const uint8_t** tbl = dev<const uint8_t*>(1);
          const uint8_t* h_ptr = reinterpret_cast<const uint8_t*>(ptr);
          CK(cuda_copy(tbl, &h_ptr, sizeof(h_ptr), cudaMemcpyHostToDevice));
          base_tables.push_back(tbl);
          planes->plane[planes->count++] = {tbl, 0, *buffer + at, stride, blocks};
          planes->blocks += blocks;
          ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(*buffer + at);
          at += (stride * copies + 255) / 256 * 256;
        };
        plane(c.blk.data, strides[0]);
        plane(c.q, strides[0]);
        plane(c.w, strides[0]);
        plane(c.blk.scales, strides[1]);
        plane(c.s, strides[1]);
        plane(c.rs, strides[2]);
        c.n_experts = copies;
        if (c.blk.data) c.blk.rows = copies * c.N;
        return c;
      };
      uint8_t *gu_buffer = nullptr, *dn_buffer = nullptr;
      GroupedGatherPlanes gu_planes, dn_planes;
      const ExpertMat gu_copies = copies_of(w_gu, H, &gu_buffer, &gu_planes);
      const ExpertMat dn_copies = copies_of(w_dn, I, &dn_buffer, &dn_planes);
      gather_copy_grouped(gu_planes, d_eidx, d_slot, pairs, TL.st);
      gather_copy_grouped(dn_planes, d_eidx, d_slot, pairs, TL.st);
      float* act_one = dev<float>(size_t(pairs) * I);
      float* act_banks = dev<float>(size_t(pairs) * I);
      float* y_one = dev<float>(size_t(rows) * H);
      float* y_banks = dev<float>(size_t(rows) * H);
      moe_gate_up(d_x, H, w_gu, d_eidx, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_one, I, &msc, TL);
      moe_down(act_one, I, w_dn, d_eidx, d_ew, rows, top_k, H, I, y_one, H, false, &msc, TL);
      const BankRange in_place{0, E}, copied{E, copies};
      moe_bank_gate_up(d_x, H, w_gu, d_ids, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_banks, I,
                       &msc, TL, false,
                       nullptr, in_place);
      moe_bank_gate_up(d_x, H, gu_copies, d_ids, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_banks,
                       I, &msc, TL, false,
                       nullptr, copied);
      moe_bank_down(act_banks, I, w_dn, d_ids, d_ew, rows, top_k, H, I, y_banks, H, false, &msc, TL, nullptr, 0,
                    {in_place, true});
      moe_bank_down(act_banks, I, dn_copies, d_ids, d_ew, rows, top_k, H, I, y_banks, H, false, &msc, TL, nullptr, 0,
                    {copied, true});
      moe_sum_slots(msc.down_buf, d_ew, rows, top_k, H, y_banks, false, TL.st);
      const std::vector<int> planned = down_i(d_ids, pairs);
      if (std::none_of(planned.begin(), planned.end(), [&](int id) { return id >= E; }))
        throw std::runtime_error("gathered round test copies no expert");
      expect_bits("gathered round gate|up banks == one GEMM " + label, down(act_banks, size_t(pairs) * I),
                  down(act_one, size_t(pairs) * I));
      expect_bits("gathered round down banks == one GEMM " + label, down(y_banks, size_t(rows) * H),
                  down(y_one, size_t(rows) * H));
      for (const uint8_t** tbl : base_tables) cudaFree(tbl);
      for (void* q : {(void*)d_resident, (void*)d_ids, (void*)d_slot, (void*)gu_buffer, (void*)dn_buffer,
                      (void*)act_one, (void*)act_banks, (void*)y_one, (void*)y_banks})
        cudaFree(q);
    }

    check_grouped_experts(label, w_gu, w_dn, TL);
    if (label == "Q8_0") {
      // B2: group size 1 (per-expert objects) on Q8_0 decode & gather.
      check_grouped_experts(label, w_gu, w_dn, TL, /*force_G=*/1);
      // M2: prefill per-group fallback loop (moe_bank_gate_up + moe_bank_down + moe_sum_slots fast=true & fast=false)
      // against unified moe_gate_up / moe_down at R=37, including a non-uniform group split.
      const size_t M_all = size_t(R) * top_k;
      float* act_u = dev<float>(M_all * I);
      float* y_u = dev<float>(size_t(R) * H);
      float* act_loop = dev<float>(M_all * I);
      float* y_fast = dev<float>(size_t(R) * H);
      float* y_slow = dev<float>(size_t(R) * H);
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_u, I, &msc, TL);
      moe_down(act_u, I, w_dn, d_eidx, d_ew, R, top_k, H, I, y_u, H, false, &msc, TL);
      const BlockLayout lo = blocks_layout(w_gu.blk.dtype);
      const size_t gu_d_s = size_t(w_gu.N) * H / lo.values * lo.stride;
      const size_t gu_s_s = size_t(w_gu.N) * H / lo.values * lo.scales;
      const size_t dn_d_s = size_t(w_dn.N) * I / lo.values * lo.stride;
      const size_t dn_s_s = size_t(w_dn.N) * I / lo.values * lo.scales;
      // Non-uniform split covering all E experts: [3, 1, E - 4] exercises arbitrary manifest [expert_first, expert_count).
      const std::vector<std::pair<int, int>> splits = {{0, 3}, {3, 1}, {4, E - 4}};
      MoeStaged gu_st = MoeStaged::none, dn_st = MoeStaged::none;
      for (const auto& [first_e, cnt] : splits) {
        ExpertMat gg = w_gu;
        gg.n_experts = cnt;
        gg.blk.rows = cnt * gg.N;
        gg.blk.data = w_gu.blk.data + size_t(first_e) * gu_d_s;
        gg.blk.scales = w_gu.blk.scales + size_t(first_e) * gu_s_s;
        moe_bank_gate_up(d_x, H, gg, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_loop, I, &msc,
                         TL, false, nullptr, BankRange{first_e, cnt, &gu_st});
      }
      for (const auto& [first_e, cnt] : splits) {
        ExpertMat gd = w_dn;
        gd.n_experts = cnt;
        gd.blk.rows = cnt * gd.N;
        gd.blk.data = w_dn.blk.data + size_t(first_e) * dn_d_s;
        gd.blk.scales = w_dn.blk.scales + size_t(first_e) * dn_s_s;
        moe_bank_down(act_loop, I, gd, d_eidx, d_ew, R, top_k, H, I, y_fast, H, false, &msc, TL, nullptr, 0,
                      {BankRange{first_e, cnt, &dn_st}, true});
      }
      moe_sum_slots(msc.down_buf, d_ew, R, top_k, H, y_fast, false, TL.st, /*fast=*/true);
      moe_sum_slots(msc.down_buf, d_ew, R, top_k, H, y_slow, false, TL.st, /*fast=*/false);
      expect_bits("prefill fallback loop gate|up == unified Q8_0 R=37", down(act_loop, M_all * I),
                  down(act_u, M_all * I));
      expect_bits("prefill fallback loop down (fast sum) == unified Q8_0 R=37", down(y_fast, size_t(R) * H),
                  down(y_u, size_t(R) * H));
      expect_bits("prefill fallback loop down (slow sum) == unified Q8_0 R=37", down(y_slow, size_t(R) * H),
                  down(y_u, size_t(R) * H));
      for (void* q : {(void*)act_u, (void*)y_u, (void*)act_loop, (void*)y_fast, (void*)y_slow}) cudaFree(q);
    }

    // Also verify accumulate=true on moe_down.
    Vec bias_y = randv(size_t(H), 0.5);
    float* d_y_acc = up(bias_y);
    moe_down(d_act_1, I, w_dn, d_eidx + size_t(rr) * top_k, d_ew + size_t(rr) * top_k, 1, top_k, H, I, d_y_acc, H, true,
             sc_dn_1, TL);
    Vec got_acc = down(d_y_acc, size_t(H));
    Vec want_acc(static_cast<size_t>(H));
    for (int c = 0; c < H; ++c) want_acc[c] = bias_y[c] + got_y1[c];
    expect("moe_down accumulate " + label, got_acc, want_acc, 1e-6);
    TL.opt = entry_opts;

    cudaFree(d_act_fused);
    cudaFree(d_gu_raw);
    cudaFree(d_act_unfused);
    cudaFree(d_y_grouped);
    cudaFree(d_y_direct);
    cudaFree(d_act_1);
    cudaFree(d_y_1);
    cudaFree(d_y_acc);
  };

  // (a) BF16 experts.
  {
    Vec gu = randv(size_t(E) * 2 * I * H, 0.1);
    Vec dn = randv(size_t(E) * H * I, 0.1);
    round_bf16(gu);
    round_bf16(dn);
    ExpertMat w_gu{}, w_dn{};
    w_gu.n_experts = E;
    w_gu.N = 2 * I;
    w_gu.w = up_bf16(gu);
    w_dn.n_experts = E;
    w_dn.N = H;
    w_dn.w = up_bf16(dn);
    run_and_check("bf16", w_gu, w_dn, gu, dn, false, false, false, 3e-5, true);
    cudaFree(const_cast<bf16*>(w_gu.w));
    cudaFree(const_cast<bf16*>(w_dn.w));
  }

  // (b) NVFP4 experts with distinct per-expert F32 scales!
  {
    Vec gu_raw = randv(size_t(E) * 2 * I * H, 0.2);
    Vec dn_raw = randv(size_t(E) * H * I, 0.2);
    auto make_nvfp4_experts = [&](const Vec& raw, int N, int K, ExpertMat* out, Vec* f64_out) {
      std::vector<uint8_t> q(size_t(E) * N * (K / 2)), s(size_t(E) * N * (K / 16));
      std::vector<float> rs(static_cast<size_t>(E));
      f64_out->resize(size_t(E) * N * K);
      for (int e = 0; e < E; ++e) {
        const float rscale = 0.5f + 0.35f * float(e);
        Vec e_f(size_t(N) * K);
        for (size_t i = 0; i < size_t(N) * K; ++i) e_f[i] = raw[size_t(e) * N * K + i];
        bf16* d_bf = up_bf16(e_f);
        uint8_t* dq = dev<uint8_t>(size_t(N) * (K / 2));
        uint8_t* ds = dev<uint8_t>(size_t(N) * (K / 16));
        float* drs = dev<float>(size_t(N));
        quantize_nvfp4(d_bf, N, K, dq, ds, drs, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> hq(size_t(N) * (K / 2)), hs(size_t(N) * (K / 16));
        float hrs = 1.f;
        CK(cuda_copy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(hs.data(), ds, hs.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(&hrs, drs, 4, cudaMemcpyDeviceToHost));
        rs[size_t(e)] = hrs * rscale;
        std::copy(hq.begin(), hq.end(), q.begin() + ptrdiff_t(e) * N * (K / 2));
        std::copy(hs.begin(), hs.end(), s.begin() + ptrdiff_t(e) * N * (K / 16));
        flyx_tensor_view qv{}, sv{}, s2v{};
        qv.dtype = FLYX_DT_U8;
        qv.ndim = 2;
        qv.shape[0] = N;
        qv.shape[1] = K;
        qv.data = hq.data();
        sv.dtype = FLYX_DT_U8;
        sv.ndim = 2;
        sv.shape[0] = N;
        sv.shape[1] = K / 16;
        sv.data = hs.data();
        s2v.dtype = FLYX_DT_F32;
        s2v.ndim = 1;
        s2v.shape[0] = 1;
        s2v.data = &rs[size_t(e)];
        Vec eq = ops::dequant_nvfp4(&qv, &sv, &s2v);
        std::copy(eq.begin(), eq.end(), f64_out->begin() + ptrdiff_t(e) * N * K);
        cudaFree(d_bf);
        cudaFree(dq);
        cudaFree(ds);
        cudaFree(drs);
      }
      uint8_t* d_q = dev<uint8_t>(q.size());
      uint8_t* d_s = dev<uint8_t>(s.size());
      float* d_rs = dev<float>(rs.size());
      CK(cuda_copy(d_q, q.data(), q.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_s, s.data(), s.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice));
      out->n_experts = E;
      out->N = N;
      out->q = d_q;
      out->s = d_s;
      out->rs = d_rs;
    };
    ExpertMat w_gu{};
    Vec gu_f64, dn_f64;
    make_nvfp4_experts(gu_raw, 2 * I, H, &w_gu, &gu_f64);
    make_nvfp4_experts(dn_raw, H, I, &nvfp4_down, &dn_f64);
    for (bool vec : {false, true}) {
      set_moe_vec(vec);
      run_and_check(vec ? "nvfp4 moe_vec" : "nvfp4 mma", w_gu, nvfp4_down, gu_f64, dn_f64, !vec, false, false, 3e-5);
    }
    // moe_nvfp4_rounds=vec: a call's bits are moe_vec's where its pass has 16 rows or fewer or it is a round's
    // (Launch::round_rows, a wide round of 37 here), the tensor cores' where its pass is longer (Launch::pass_rows: a
    // call of 4 rows of a pass of 37 too), gate|up SiTU and the down GEMM both.  The default: the tensor cores' bits in
    // every one of those calls.
    {
      auto run = [&](const KernelOptions* o, int r0, int rows, int pass, bool round) {
        Launch l = TL;
        l.opt = o;
        l.pass_rows = pass;
        l.round_rows = round;
        const size_t pair = size_t(r0) * top_k;
        float* act = dev<float>(size_t(rows) * top_k * I);
        float* y = dev<float>(size_t(rows) * H);
        moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                    true, act, I, &msc, l);
        moe_down(act, I, nvfp4_down, d_eidx + pair, d_ew + pair, rows, top_k, H, I, y, H, false, &msc, l);
        Vec got = down(act, size_t(rows) * top_k * I);
        const Vec ys = down(y, size_t(rows) * H);
        got.insert(got.end(), ys.begin(), ys.end());
        cudaFree(act);
        cudaFree(y);
        return got;
      };
      struct Case {
        int r0, rows, pass;
        bool round, vec;
        const char* what;
      };
      for (const Case& c : {Case{19, 1, 0, false, true, "1 row"}, Case{16, 8, 0, false, true, "8 rows"},
                            Case{0, 16, 0, false, true, "16 rows"}, Case{0, R, 0, false, false, "a pass of 37"},
                            Case{R - 4, 4, R, false, false, "4 rows of a pass of 37"},
                            Case{0, R, 0, true, true, "a wide round of 37"}}) {
        KernelOptions vec_rounds = opts(TL), defaults = opts(TL);
        vec_rounds.moe_vec = defaults.moe_vec = false;
        vec_rounds.moe_nvfp4_rounds = kNvfp4RoundsVec;
        defaults.moe_nvfp4_rounds = KernelOptions{}.moe_nvfp4_rounds;
        expect_bits(std::string("nvfp4 moe_nvfp4_rounds=vec: ") + c.what + (c.vec ? " == moe_vec" : " == mma"),
                    run(&vec_rounds, c.r0, c.rows, c.pass, c.round),
                    run(c.vec ? &vec_opts : &mma_opts, c.r0, c.rows, c.pass, c.round));
        expect_bits(std::string("nvfp4 default: ") + c.what + " == mma", run(&defaults, c.r0, c.rows, c.pass, c.round),
                    run(&mma_opts, c.r0, c.rows, c.pass, c.round));
      }
      KernelOptions vec_rounds = opts(TL);
      vec_rounds.moe_vec = false;
      vec_rounds.moe_nvfp4_rounds = kNvfp4RoundsVec;
      Launch lv{};
      lv.opt = &vec_rounds;
      const bool rounds = moe_nvfp4_vec(lv, 16) && !moe_nvfp4_vec(lv, 17) &&
                          !moe_round_bf16_down(nvfp4_down, 4, top_k, I, &msc, lv);
      std::printf("  %-4s nvfp4 moe_nvfp4_rounds=vec: 16 rows or fewer on the vector kernels, float32 down inputs\n",
                  rounds ? "ok" : "FAIL");
      if (!rounds) ++g_fail;
      const bool mma = moe_nvfp4_rounds_kind(Launch{}, 1) == kNvfp4RoundsMma && !moe_nvfp4_vec(Launch{}, 16) &&
                       moe_round_bf16_down(nvfp4_down, 4, top_k, I, &msc, Launch{});
      std::printf("  %-4s nvfp4 default: the tensor cores at every width, bf16 down inputs\n", mma ? "ok" : "FAIL");
      if (!mma) ++g_fail;
    }
    // NVFP4 rounds in 8 bits (moe_nvfp4_rounds=q8: the GGML rounds' staged inputs on the dp4a tile over the planes),
    // against float64 on those inputs (the rows and the activations rounded to 8 bits a 32-value group, as the GGML
    // block experts' rounds take theirs): calls of 1, 8 and 16 rows and a wide round of 37, gate|up raw, SiTU and down;
    // fused == unfused (situ_rows); every row's bits those it has alone (class R), gate|up and down; and a pass of
    // more than 16 rows (37, and a call of 4 of its rows) the tensor cores' bits, as the other rounds' kinds keep.
    {
      KernelOptions q8_opts = opts(TL);
      q8_opts.moe_vec = false;
      q8_opts.moe_nvfp4_rounds = kNvfp4RoundsQ8;
      struct Got {
        Vec raw, act, unfused, out;
      };
      auto run = [&](const KernelOptions* o, int r0, int rows, int pass, bool round) {
        Launch l = TL;
        l.opt = o;
        l.pass_rows = pass;
        l.round_rows = round;
        const size_t pair = size_t(r0) * top_k, M = size_t(rows) * top_k;
        float* raw = dev<float>(M * 2 * I);
        float* act = dev<float>(M * I);
        float* unfused = dev<float>(M * I);
        float* y = dev<float>(size_t(rows) * H);
        moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                    false, raw, 2 * I, &msc, l);
        situ_rows(raw, 2 * I, I, beta, lb, unfused, I, int(M), 0);
        moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, rows, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                    true, act, I, &msc, l);
        moe_down(act, I, nvfp4_down, d_eidx + pair, d_ew + pair, rows, top_k, H, I, y, H, false, &msc, l);
        Got g{down(raw, M * 2 * I), down(act, M * I), down(unfused, M * I), down(y, size_t(rows) * H)};
        for (void* q : {(void*)raw, (void*)act, (void*)unfused, (void*)y}) cudaFree(q);
        return g;
      };
      // float64 on the 8-bit inputs, rows [r0, r0 + rows).
      auto want = [&](int r0, int rows) {
        Got w{Vec(size_t(rows) * top_k * 2 * I), Vec(size_t(rows) * top_k * I), {}, Vec(size_t(rows) * H, 0.0)};
        for (int r = r0; r < r0 + rows; ++r) {
          Vec xr(x.begin() + ptrdiff_t(r) * H, x.begin() + ptrdiff_t(r + 1) * H);
          round_q8_inplace(xr.data(), H);
          for (int k = 0; k < top_k; ++k) {
            const int e = eidx[size_t(r) * top_k + k];
            const size_t at = size_t(r - r0) * top_k + k;
            Vec gu(size_t(2 * I));
            ops::linear_expert_f64(xr.data(), H, gu_f64.data(), e, 2 * I, gu.data());
            std::copy(gu.begin(), gu.end(), w.raw.begin() + ptrdiff_t(at) * 2 * I);
            Vec a(static_cast<size_t>(I));
            for (int i = 0; i < I; ++i) a[size_t(i)] = ops::situ(gu[size_t(i)], gu[size_t(I + i)], beta, lb);
            std::copy(a.begin(), a.end(), w.act.begin() + ptrdiff_t(at) * I);
            round_q8_inplace(a.data(), I);
            Vec dn(static_cast<size_t>(H));
            ops::linear_expert_f64(a.data(), I, dn_f64.data(), e, H, dn.data());
            for (int c = 0; c < H; ++c) w.out[size_t(r - r0) * H + c] += ew[size_t(r) * top_k + k] * dn[size_t(c)];
          }
        }
        return w;
      };
      std::vector<Got> alone;  // each row by itself, a round of one row
      for (int r = 0; r < R; ++r) alone.push_back(run(&q8_opts, r, 1, 0, true));
      struct Case {
        int r0, rows;
        bool round;
        const char* what;
      };
      for (const Case& c : {Case{19, 1, false, "1 row"}, Case{16, 8, false, "8 rows"}, Case{0, 16, false, "16 rows"},
                            Case{0, R, true, "a wide round of 37"}}) {
        const Got g = run(&q8_opts, c.r0, c.rows, 0, c.round), w = want(c.r0, c.rows);
        const std::string at = std::string("nvfp4 q8 rounds ") + c.what;
        expect(at + " gate|up raw", g.raw, w.raw, 5e-5);
        expect(at + " gate|up SiTU", g.act, w.act, 1.5e-4);
        expect(at + " down", g.out, w.out, 5e-5);
        expect_bits(at + " fused == unfused", g.act, g.unfused);
        Got each;
        for (int r = c.r0; r < c.r0 + c.rows; ++r) {
          const Got& a = alone[size_t(r)];
          each.raw.insert(each.raw.end(), a.raw.begin(), a.raw.end());
          each.act.insert(each.act.end(), a.act.begin(), a.act.end());
          each.out.insert(each.out.end(), a.out.begin(), a.out.end());
        }
        expect_bits(at + " == each row alone (gate|up)", g.act, each.act);
        expect_bits(at + " == each row alone (down)", g.out, each.out);
      }
      // Prompt passes of more than 16 rows keep the tensor cores' bits, a call of 4 rows of one too.
      for (const auto& [r0, rows, pass, what] : {std::tuple{0, R, 0, "a pass of 37"},
                                                 std::tuple{R - 4, 4, R, "4 rows of a pass of 37"}}) {
        const Got g = run(&q8_opts, r0, rows, pass, false), m = run(&mma_opts, r0, rows, pass, false);
        expect_bits(std::string("nvfp4 q8 rounds: ") + what + " == mma (gate|up)", g.act, m.act);
        expect_bits(std::string("nvfp4 q8 rounds: ") + what + " == mma (down)", g.out, m.out);
      }
      Launch lq{};
      lq.opt = &q8_opts;
      const bool kinds = moe_nvfp4_rounds_kind(lq, 16) == kNvfp4RoundsQ8 &&
                         moe_nvfp4_rounds_kind(lq, 17) == kNvfp4RoundsMma && !moe_nvfp4_vec(lq, 1) &&
                         !moe_round_bf16_down(nvfp4_down, 4, top_k, I, &msc, lq) &&
                         moe_round_q8(w_gu, 4, top_k, H, &msc, lq) && !moe_round_q8(w_gu, 4, top_k, H, &msc, Launch{});
      std::printf("  %-4s nvfp4 q8 rounds: 16 rows or fewer staged in 8 bits, float32 down inputs\n",
                  kinds ? "ok" : "FAIL");
      if (!kinds) ++g_fail;
      {
        Launch lg = TL;
        lg.opt = &q8_opts;
        lg.round_rows = true;
        check_grouped_experts("nvfp4 q8", w_gu, nvfp4_down, lg);
        check_grouped_experts("nvfp4 q8", w_gu, nvfp4_down, lg, /*force_G=*/1);
        KernelOptions exact_q8 = q8_opts;
        exact_q8.moe_situ = kSituExact;
        lg.opt = &exact_q8;
        check_grouped_experts("nvfp4 q8 exact_situ", w_gu, nvfp4_down, lg);
        check_grouped_experts("nvfp4 q8 exact_situ", w_gu, nvfp4_down, lg, /*force_G=*/1);
      }
      {
        // Prefill (R=37): single-launch grouped NVFP4 (BF16-MMA moe_nvfp4=1, plus W4A4 moe_nvfp4=2 including down16 on
        // sm_120a; G=E/4 and G=1, fused & unfused) AND M2 per-group fallback loop + moe_sum_slots(fast=true/false)
        // must all be bit-identical to unified moe_gate_up / moe_down.
        const size_t M_all = size_t(R) * top_k;
        const size_t gu_q_s = size_t(w_gu.N) * H / 2, gu_s_s = size_t(w_gu.N) * H / 16;
        const size_t dn_q_s = size_t(nvfp4_down.N) * I / 2, dn_s_s = size_t(nvfp4_down.N) * I / 16;
        auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };

        auto check_grouped_prefill = [&](const char* kind_tag, int nvfp4_mode, bool use_down16) {
          KernelOptions ko = mma_opts;
          ko.moe_nvfp4 = nvfp4_mode;
          Launch lm = TL;
          lm.opt = &ko;
          MoeScratch sc_local = msc;
          uint8_t* a4_tmp = nullptr;
          if (nvfp4_mode == 2) {
            if (!moe_w4a4_supported() || (H % 128 != 0) || (I % 128 != 0)) return;
            const size_t need_a4 = std::max(moe_a4_fast_bytes(R, H, kMoeA4Terms),
                                              moe_a4_fast_bytes(int(M_all), I, kMoeA4Terms));
            if (!sc_local.a4 || sc_local.a4_bytes < need_a4) {
              a4_tmp = dev<uint8_t>(need_a4);
              sc_local.a4 = a4_tmp;
              sc_local.a4_bytes = need_a4;
            }
          }
          if (use_down16) sc_local.down16 = reinterpret_cast<__half*>(sc_local.down_buf);
          if (!moe_grouped_nvfp4_takes(w_gu, R, top_k, H, &sc_local, lm) ||
              !moe_grouped_nvfp4_takes(nvfp4_down, R, top_k, I, &sc_local, lm)) {
            if (a4_tmp) cudaFree(a4_tmp);
            return;
          }
          float* raw_u = dev<float>(M_all * 2 * I);
          float* act_u = dev<float>(M_all * I);
          float* y_u = dev<float>(size_t(R) * H);
          moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, raw_u, 2 * I,
                      &sc_local, lm);
          moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_u, I, &sc_local,
                      lm);
          moe_down(act_u, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y_u, H, false, &sc_local, lm);

          for (int G : {E / 4, 1}) {
            const int n_groups = E / G;
            const size_t gu_d_off = 0;
            const size_t gu_s_off = align256(size_t(G) * gu_q_s);
            const size_t gu_rs_off = align256(gu_s_off + size_t(G) * gu_s_s);
            const size_t dn_d_off = align256(gu_rs_off + (w_gu.rs ? size_t(G) * sizeof(float) : 0));
            const size_t dn_s_off = align256(dn_d_off + size_t(G) * dn_q_s);
            const size_t dn_rs_off = align256(dn_s_off + size_t(G) * dn_s_s);
            const size_t gbytes = align256(dn_rs_off + (nvfp4_down.rs ? size_t(G) * sizeof(float) : 0));
            std::vector<uint8_t*> d_grps(n_groups, nullptr);
            std::vector<const uint8_t*> h_bases(n_groups, nullptr);
            for (int g = 0; g < n_groups; ++g) {
              d_grps[g] = dev<uint8_t>(gbytes);
              h_bases[g] = d_grps[g];
              const size_t e0 = size_t(g) * G;
              CK(cuda_copy(d_grps[g] + gu_d_off, w_gu.q + e0 * gu_q_s, size_t(G) * gu_q_s, cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_grps[g] + gu_s_off, w_gu.s + e0 * gu_s_s, size_t(G) * gu_s_s, cudaMemcpyDeviceToDevice));
              if (w_gu.rs)
                CK(cuda_copy(d_grps[g] + gu_rs_off, w_gu.rs + e0, size_t(G) * sizeof(float),
                             cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_grps[g] + dn_d_off, nvfp4_down.q + e0 * dn_q_s, size_t(G) * dn_q_s,
                           cudaMemcpyDeviceToDevice));
              CK(cuda_copy(d_grps[g] + dn_s_off, nvfp4_down.s + e0 * dn_s_s, size_t(G) * dn_s_s,
                           cudaMemcpyDeviceToDevice));
              if (nvfp4_down.rs)
                CK(cuda_copy(d_grps[g] + dn_rs_off, nvfp4_down.rs + e0, size_t(G) * sizeof(float),
                             cudaMemcpyDeviceToDevice));
            }
            const uint8_t** d_bases = dev<const uint8_t*>(n_groups);
            CK(cuda_copy(d_bases, h_bases.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
            const ExpertGroupTable gu_gt{d_bases, gu_d_off, gu_s_off, gu_rs_off, G, w_gu.rs ? 1 : 0};
            const ExpertGroupTable dn_gt{d_bases, dn_d_off, dn_s_off, dn_rs_off, G, nvfp4_down.rs ? 1 : 0};
            float* raw_g = dev<float>(M_all * 2 * I);
            float* act_g = dev<float>(M_all * I);
            float* y_g = dev<float>(size_t(R) * H);
            moe_bank_gate_up_grouped_nvfp4(d_x, H, w_gu, gu_gt, d_eidx, R, top_k, I, H,
                                           MoeAct{FLYX_MOE_SITU, beta, lb}, false, raw_g, 2 * I, &sc_local, lm);
            const int gtok = moe_bank_gate_up_grouped_nvfp4(d_x, H, w_gu, gu_gt, d_eidx, R, top_k, I, H,
                                                            MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_g, I, &sc_local,
                                                            lm);
            moe_bank_down_grouped_nvfp4(act_g, I, nvfp4_down, dn_gt, d_eidx, d_ew, R, top_k, H, I, y_g, H, false,
                                        &sc_local, lm, gtok);
            const std::string gt_tag = std::string(kind_tag) + " R=37 G=" + std::to_string(G);
            expect_bits("grouped gate|up raw == unified " + gt_tag, down(raw_g, M_all * 2 * I),
                        down(raw_u, M_all * 2 * I));
            expect_bits("grouped gate|up SiTU == unified " + gt_tag, down(act_g, M_all * I), down(act_u, M_all * I));
            expect_bits("grouped down == unified " + gt_tag, down(y_g, size_t(R) * H), down(y_u, size_t(R) * H));
            if (use_down16) {
              // Fused binary16 prefill routed sum + scalar-gated shared expert add through actual
              // moe_bank_down_grouped_nvfp4 dispatch: in-place (x == input), out-of-place, internal multi-chunk
              // (reusing down16 at offset 0), and multi-slice (matching layers.cpp slice loop).
              const std::mt19937 saved_rng = rng;
              seed("grouped_nvfp4_down16_shared", R, H, G);
              const Vec s_in = randv(size_t(R) * H), s_rot = randv(H, 0.25), s_exp = randv(size_t(R) * H);
              rng = saved_rng;
              float* d_sin = up(s_in);
              float* d_srot = up(s_rot);
              float* d_sexp = up(s_exp);
              float* x_ref = up(s_in);
              shared_expert_add(x_ref, x_ref, d_srot, d_sexp, R, H, lm.st, y_g, &lm);
              const Vec want_sh = down(x_ref, size_t(R) * H);
              float* x_fused = up(s_in);
              moe_bank_down_grouped_nvfp4(act_g, I, nvfp4_down, dn_gt, d_eidx, d_ew, R, top_k, H, I, nullptr, H, false,
                                          &sc_local, lm, gtok, SharedExpertSum{x_fused, x_fused, d_srot, d_sexp});
              expect_bits("grouped down16 shared fused in-place == unfused " + gt_tag, down(x_fused, size_t(R) * H),
                          want_sh);
              float* x_oop = dev<float>(size_t(R) * H);
              moe_bank_down_grouped_nvfp4(act_g, I, nvfp4_down, dn_gt, d_eidx, d_ew, R, top_k, H, I, nullptr, H, false,
                                          &sc_local, lm, gtok, SharedExpertSum{x_oop, d_sin, d_srot, d_sexp});
              expect_bits("grouped down16 shared fused out-of-place == unfused " + gt_tag, down(x_oop, size_t(R) * H),
                          want_sh);
              MoeScratch sc_chunk = sc_local;
              sc_chunk.group_rows = 19;
              sc_chunk.chunk_rows = 19;
              float* x_chunk = up(s_in);
              moe_bank_down_grouped_nvfp4(act_g, I, nvfp4_down, dn_gt, d_eidx, d_ew, R, top_k, H, I, nullptr, H, false,
                                          &sc_chunk, lm, gtok, SharedExpertSum{x_chunk, x_chunk, d_srot, d_sexp});
              expect_bits("grouped down16 shared fused chunked == unfused " + gt_tag, down(x_chunk, size_t(R) * H),
                          want_sh);
              float* x_slice = up(s_in);
              Launch lm_slice = lm;
              lm_slice.pass_rows = R;
              for (const auto& [r0, rc] : {std::pair{0, 19}, std::pair{19, R - 19}}) {
                const size_t off = size_t(r0) * H;
                const size_t pair0 = size_t(r0) * top_k;
                moe_bank_down_grouped_nvfp4(act_g + pair0 * I, I, nvfp4_down, dn_gt, d_eidx + pair0, d_ew + pair0, rc,
                                            top_k, H, I, nullptr, H, false, &sc_local, lm_slice, 0,
                                            SharedExpertSum{x_slice + off, x_slice + off, d_srot, d_sexp + off});
              }
              expect_bits("grouped down16 shared fused sliced == unfused " + gt_tag, down(x_slice, size_t(R) * H),
                          want_sh);
              for (void* q : {(void*)d_sin, (void*)d_srot, (void*)d_sexp, (void*)x_ref, (void*)x_fused, (void*)x_oop,
                              (void*)x_chunk, (void*)x_slice})
                cudaFree(q);
            }
            for (void* q : {(void*)raw_g, (void*)act_g, (void*)y_g, (void*)d_bases}) cudaFree(q);
            for (uint8_t* p : d_grps) cudaFree(p);
          }

          if (nvfp4_mode == 1) {
            // M2: per-group fallback loop + moe_sum_slots(fast=true and fast=false) on NVFP4 BF16-MMA (non-uniform split).
            float* act_loop = dev<float>(M_all * I);
            float* y_fast = dev<float>(size_t(R) * H);
            float* y_slow = dev<float>(size_t(R) * H);
            const std::vector<std::pair<int, int>> splits = {{0, 3}, {3, 1}, {4, E - 4}};
            MoeStaged gu_st = MoeStaged::none, dn_st = MoeStaged::none;
            for (const auto& [first_e, cnt] : splits) {
              ExpertMat gg = w_gu;
              gg.n_experts = cnt;
              gg.q = w_gu.q + size_t(first_e) * gu_q_s;
              gg.s = w_gu.s + size_t(first_e) * gu_s_s;
              if (gg.rs) gg.rs = w_gu.rs + first_e;
              moe_bank_gate_up(d_x, H, gg, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_loop, I,
                               &sc_local, lm, false, nullptr, BankRange{first_e, cnt, &gu_st});
            }
            for (const auto& [first_e, cnt] : splits) {
              ExpertMat gd = nvfp4_down;
              gd.n_experts = cnt;
              gd.q = nvfp4_down.q + size_t(first_e) * dn_q_s;
              gd.s = nvfp4_down.s + size_t(first_e) * dn_s_s;
              if (gd.rs) gd.rs = nvfp4_down.rs + first_e;
              moe_bank_down(act_loop, I, gd, d_eidx, d_ew, R, top_k, H, I, y_fast, H, false, &sc_local, lm, nullptr, 0,
                            {BankRange{first_e, cnt, &dn_st}, true});
            }
            moe_sum_slots(sc_local.down_buf, d_ew, R, top_k, H, y_fast, false, lm.st, /*fast=*/true);
            moe_sum_slots(sc_local.down_buf, d_ew, R, top_k, H, y_slow, false, lm.st, /*fast=*/false);
            expect_bits("prefill fallback loop gate|up == unified nvfp4 mma R=37", down(act_loop, M_all * I),
                        down(act_u, M_all * I));
            expect_bits("prefill fallback loop down (fast sum) == unified nvfp4 mma R=37", down(y_fast, size_t(R) * H),
                        down(y_u, size_t(R) * H));
            expect_bits("prefill fallback loop down (slow sum) == unified nvfp4 mma R=37", down(y_slow, size_t(R) * H),
                        down(y_u, size_t(R) * H));
            for (void* q : {(void*)act_loop, (void*)y_fast, (void*)y_slow}) cudaFree(q);
          }

          for (void* q : {(void*)raw_u, (void*)act_u, (void*)y_u}) cudaFree(q);
          if (a4_tmp) cudaFree(a4_tmp);
        };

        check_grouped_prefill("nvfp4 mma", 1, false);
        check_grouped_prefill("nvfp4 w4a4", 2, false);
        check_grouped_prefill("nvfp4 w4a4 down16", 2, true);

        // Gate and up stored apart ([E, n, H] each, Qwen4's NVFP4 experts: ffn_gate_exps / ffn_up_exps with expert
        // scales of their own), grouped through gt_gu / gt_up as the paged layers read them: the fused call (moe_nvfp4=2:
        // one W4A4 launch reading both planes, the activation in registers; moe_nvfp4=1: the BF16-MMA kernel) == the
        // gate and up calls apart then moe_act_rows, bit for bit, at G = E/4 (gate and up planes in one object a group,
        // one base table) and G = 1 (a table each); SwiGLU, SiTU and the instances of their own (GELU (tanh), gpt-oss's
        // clamped SwiGLU); up's scales the gate's and their own.  With the same scales: == the stacked gate|up
        // (unified moe_gate_up), raw and fused.  n = I and n = 192 (a block's 128 columns past n), passes of 37 rows
        // (64-row tasks) and of 300 (128-row tasks), and the down GEMM after the fused call on its tasks == unified.
        auto check_separate_prefill = [&](const char* kind_tag, int nvfp4_mode) {
          KernelOptions ko = mma_opts;
          ko.moe_nvfp4 = nvfp4_mode;
          Launch lm = TL;
          lm.opt = &ko;
          if (nvfp4_mode == 2 && (!moe_w4a4_supported() || H % 128 != 0)) return;
          const size_t RB = size_t(H) / 2, KS = size_t(H) / 16;
          std::vector<float> rs_h(size_t(E), 1.f);
          if (w_gu.rs) CK(cuda_copy(rs_h.data(), w_gu.rs, size_t(E) * sizeof(float), cudaMemcpyDeviceToHost));
          // A pass's rows: the section's 37, or 300 of their own (more than 64 an expert: the W4A4 128-row tasks),
          // drawn without moving the section's sequence.
          struct Pass {
            int rows;
            const float* x;
            const int* eidx;
            const float* ew;
          };
          const int R_wide = 300;
          const std::mt19937 saved_rng = rng;
          seed("inkling2_moe_separate_wide", R_wide, E, top_k, H);
          const Vec x_w = randv(size_t(R_wide) * H, 1.0), logits_w = randv(size_t(R_wide) * E, 1.0);
          rng = saved_rng;
          std::vector<int> eidx_w(size_t(R_wide) * top_k);
          Vec ew_w(size_t(R_wide) * top_k);
          for (int r = 0; r < R_wide; ++r)
            ops::moe_route(&logits_w[size_t(r) * E], nullptr, E, top_k, true, true, 1e-20, 1.0,
                           &eidx_w[size_t(r) * top_k], &ew_w[size_t(r) * top_k]);
          float* d_x_w = up(x_w);
          int* d_eidx_w = dev<int>(eidx_w.size());
          CK(cuda_copy(d_eidx_w, eidx_w.data(), eidx_w.size() * 4, cudaMemcpyHostToDevice));
          float* d_ew_w = up(ew_w);
          std::vector<Pass> passes = {Pass{R, d_x, d_eidx, d_ew}};
          if (nvfp4_mode == 2) passes.push_back(Pass{R_wide, d_x_w, d_eidx_w, d_ew_w});
          const MoeAct acts[] = {MoeAct{FLYX_MOE_SWIGLU, 0.f, 0.f}, MoeAct{FLYX_MOE_SITU, beta, lb},
                                 MoeAct{FLYX_MOE_GELU_TANH, 0.f, 0.f}, MoeAct{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f}};
          const char* act_names[] = {"SwiGLU", "SiTU", "GELU", "OAI"};
          constexpr size_t kActs = 4;
          for (const Pass& ps : passes) {
            const size_t M = size_t(ps.rows) * top_k;
            // The pass's scratch: the section's for its 37 rows, one of its own for more.
            MoeScratch sc = msc;
            sc.down16 = nullptr;
            std::vector<void*> sc_own;
            if (ps.rows > msc.chunk_rows) {
              sc.pairs = dev<int>(M);
              sc.tasks = dev<MoeTask>(M + size_t(E));
              sc.n_tasks = dev<int>(1);
              sc.down_buf = dev<float>(M * size_t(std::max(H, 2 * I)));
              sc.bf16_a = nullptr;
              sc.stage_elems = 0;
              sc.q8_a = nullptr;
              sc.q8_d = sc.q8_s = nullptr;
              sc.chunk_rows = ps.rows;
              sc.group_rows = 0;
              sc_own = {sc.pairs, sc.tasks, sc.n_tasks, sc.down_buf};
            }
            if (nvfp4_mode == 2) {
              const size_t need_a4 = std::max(moe_a4_fast_bytes(ps.rows, H, kMoeA4Terms),
                                                moe_a4_fast_bytes(int(M), I, kMoeA4Terms));
              if (!sc.a4 || sc.a4_bytes < need_a4) {
                sc.a4 = dev<uint8_t>(need_a4);
                sc.a4_bytes = need_a4;
                sc_own.push_back(sc.a4);
              }
            }
            for (const int n : {I, 192}) {
              if (!moe_grouped_nvfp4_takes(w_gu, ps.rows, top_k, H, &sc, lm)) break;
              // Gate rows [0, n) and up rows [I, I + n) of each stacked expert: apart, and stacked again ([E, 2n, H]).
              uint8_t* gq = dev<uint8_t>(size_t(E) * n * RB);
              uint8_t* gs = dev<uint8_t>(size_t(E) * n * KS);
              uint8_t* uq = dev<uint8_t>(size_t(E) * n * RB);
              uint8_t* us = dev<uint8_t>(size_t(E) * n * KS);
              uint8_t* pq = dev<uint8_t>(size_t(E) * 2 * n * RB);
              uint8_t* ps_s = dev<uint8_t>(size_t(E) * 2 * n * KS);
              for (int e = 0; e < E; ++e) {
                const size_t src_g = size_t(e) * w_gu.N, src_u = src_g + size_t(I);
                CK(cuda_copy(gq + size_t(e) * n * RB, w_gu.q + src_g * RB, size_t(n) * RB, cudaMemcpyDeviceToDevice));
                CK(cuda_copy(gs + size_t(e) * n * KS, w_gu.s + src_g * KS, size_t(n) * KS, cudaMemcpyDeviceToDevice));
                CK(cuda_copy(uq + size_t(e) * n * RB, w_gu.q + src_u * RB, size_t(n) * RB, cudaMemcpyDeviceToDevice));
                CK(cuda_copy(us + size_t(e) * n * KS, w_gu.s + src_u * KS, size_t(n) * KS, cudaMemcpyDeviceToDevice));
                CK(cuda_copy(pq + size_t(e) * 2 * n * RB, gq + size_t(e) * n * RB, size_t(n) * RB,
                             cudaMemcpyDeviceToDevice));
                CK(cuda_copy(pq + (size_t(e) * 2 * n + n) * RB, uq + size_t(e) * n * RB, size_t(n) * RB,
                             cudaMemcpyDeviceToDevice));
                CK(cuda_copy(ps_s + size_t(e) * 2 * n * KS, gs + size_t(e) * n * KS, size_t(n) * KS,
                             cudaMemcpyDeviceToDevice));
                CK(cuda_copy(ps_s + (size_t(e) * 2 * n + n) * KS, us + size_t(e) * n * KS, size_t(n) * KS,
                             cudaMemcpyDeviceToDevice));
              }
              std::vector<float> rs_up_own(static_cast<size_t>(E));
              for (int e = 0; e < E; ++e) rs_up_own[size_t(e)] = rs_h[size_t(e)] * (1.375f + 0.25f * float(e));
              float* d_rs_g = dev<float>(size_t(E));
              CK(cuda_copy(d_rs_g, rs_h.data(), size_t(E) * sizeof(float), cudaMemcpyHostToDevice));
              for (const bool own_rs : {false, true}) {
                float* d_rs_u = dev<float>(size_t(E));
                CK(cuda_copy(d_rs_u, own_rs ? rs_up_own.data() : rs_h.data(), size_t(E) * sizeof(float),
                             cudaMemcpyHostToDevice));
                ExpertMat wg{}, wu{}, wp{};
                wg.n_experts = wu.n_experts = wp.n_experts = E;
                wg.N = wu.N = n;
                wp.N = 2 * n;
                wg.q = gq, wg.s = gs, wg.rs = d_rs_g;
                wu.q = uq, wu.s = us, wu.rs = d_rs_u;
                wp.q = pq, wp.s = ps_s, wp.rs = d_rs_g;
                // The stacked reference (same scales alone): raw and each activation fused.
                float* raw_p = nullptr;
                std::vector<float*> act_p;
                if (!own_rs) {
                  raw_p = dev<float>(M * 2 * n);
                  moe_gate_up(ps.x, H, wp, ps.eidx, ps.rows, top_k, n, H, acts[0], false, raw_p, 2 * n, &sc, lm);
                  for (const MoeAct& a : acts) {
                    act_p.push_back(dev<float>(M * n));
                    moe_gate_up(ps.x, H, wp, ps.eidx, ps.rows, top_k, n, H, a, true, act_p.back(), n, &sc, lm);
                  }
                }
                for (int G : {E / 4, 1}) {
                  const int n_groups = E / G;
                  const bool one_object = G != 1;  // gate and up planes in one group object, one base table
                  const size_t q_g = size_t(G) * n * RB, s_g = size_t(G) * n * KS;
                  const size_t g_d = 0, g_s = align256(q_g), g_rs = align256(g_s + s_g);
                  const size_t u_d = one_object ? align256(g_rs + size_t(G) * sizeof(float)) : 0;
                  const size_t u_s = align256(u_d + q_g), u_rs = align256(u_s + s_g);
                  const size_t obj_g = align256(g_rs + size_t(G) * sizeof(float));
                  const size_t obj_u = align256(u_rs + size_t(G) * sizeof(float));
                  std::vector<uint8_t*> objs;
                  std::vector<const uint8_t*> hb_g(n_groups), hb_u(n_groups);
                  for (int g = 0; g < n_groups; ++g) {
                    const size_t e0 = size_t(g) * G;
                    uint8_t* og = dev<uint8_t>(one_object ? obj_u : obj_g);
                    uint8_t* ou = one_object ? og : dev<uint8_t>(obj_u);
                    objs.push_back(og);
                    if (!one_object) objs.push_back(ou);
                    hb_g[size_t(g)] = og;
                    hb_u[size_t(g)] = ou;
                    CK(cuda_copy(og + g_d, gq + e0 * n * RB, q_g, cudaMemcpyDeviceToDevice));
                    CK(cuda_copy(og + g_s, gs + e0 * n * KS, s_g, cudaMemcpyDeviceToDevice));
                    CK(cuda_copy(og + g_rs, d_rs_g + e0, size_t(G) * sizeof(float), cudaMemcpyDeviceToDevice));
                    CK(cuda_copy(ou + u_d, uq + e0 * n * RB, q_g, cudaMemcpyDeviceToDevice));
                    CK(cuda_copy(ou + u_s, us + e0 * n * KS, s_g, cudaMemcpyDeviceToDevice));
                    CK(cuda_copy(ou + u_rs, d_rs_u + e0, size_t(G) * sizeof(float), cudaMemcpyDeviceToDevice));
                  }
                  const uint8_t** tb_g = dev<const uint8_t*>(size_t(n_groups));
                  CK(cuda_copy(tb_g, hb_g.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                  const uint8_t** tb_u = tb_g;
                  if (!one_object) {
                    tb_u = dev<const uint8_t*>(size_t(n_groups));
                    CK(cuda_copy(tb_u, hb_u.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                  }
                  const ExpertGroupTable gt_g{tb_g, g_d, g_s, g_rs, G, 1};
                  const ExpertGroupTable gt_u{tb_u, u_d, u_s, u_rs, G, 1};
                  const std::string tag = std::string(kind_tag) + " separate R=" + std::to_string(ps.rows) +
                                          " n=" + std::to_string(n) + " G=" + std::to_string(G) +
                                          (own_rs ? " own up scales" : "");
                  // Apart: gate and up raw into one [M, 2n] (shared staging and tasks, as layers.cpp runs them).
                  float* raw_s = dev<float>(M * 2 * n);
                  MoeStaged staged = MoeStaged::none;
                  const int g_gu = moe_bank_gate_up_grouped_nvfp4(ps.x, H, wg, gt_g, ps.eidx, ps.rows, top_k, n, H,
                                                                  acts[0], false, raw_s, 2 * n, &sc, lm, nullptr,
                                                                  &staged, 0);
                  moe_bank_gate_up_grouped_nvfp4(ps.x, H, wu, gt_u, ps.eidx, ps.rows, top_k, n, H, acts[0], false,
                                                 raw_s + n, 2 * n, &sc, lm, nullptr, &staged, g_gu);
                  const Vec raw_apart = down(raw_s, M * 2 * n);
                  if (!own_rs) expect_bits("raw apart == stacked " + tag, raw_apart, down(raw_p, M * 2 * n));
                  for (size_t ai = 0; ai < kActs; ++ai) {
                    const MoeAct& a = acts[ai];
                    float* act_apart = dev<float>(M * n);
                    float* act_fused = dev<float>(M * n);
                    moe_act_rows(raw_s, 2 * n, n, a, ps.eidx, act_apart, n, int(M), lm.st, false);
                    // The down GEMM's reference before the fused call, whose tasks the grouped down GEMM then reads.
                    const bool down_check = n == I && ai == 1;
                    float* y_u = down_check ? dev<float>(size_t(ps.rows) * H) : nullptr;
                    if (down_check)
                      moe_down(act_apart, I, nvfp4_down, ps.eidx, ps.ew, ps.rows, top_k, H, I, y_u, H, false, &sc,
                               lm);
                    const int gtok = moe_bank_gate_up_grouped_nvfp4(ps.x, H, wg, gt_g, ps.eidx, ps.rows, top_k, n, H,
                                                                    a, true, act_fused, n, &sc, lm, &gt_u);
                    const Vec fused = down(act_fused, M * n);
                    const std::string at = tag + " " + act_names[ai];
                    expect_bits("fused == apart + moe_act_rows " + at, fused, down(act_apart, M * n));
                    if (!own_rs) expect_bits("fused == stacked fused " + at, fused, down(act_p[ai], M * n));
                    // The down GEMM on the fused call's tasks (grouped_blocks, as layers.cpp passes them on).
                    if (down_check) {
                      float* y_f = dev<float>(size_t(ps.rows) * H);
                      // nvfp4_down as G = E groups of one expert (each its own object).
                      const size_t dq = size_t(H) * I / 2, ds = size_t(H) * I / 16;
                      const size_t d_s_off = align256(dq), d_rs_off = align256(d_s_off + ds);
                      std::vector<const uint8_t*> hb_d(static_cast<size_t>(E));
                      std::vector<uint8_t*> d_objs;
                      for (int e = 0; e < E; ++e) {
                        uint8_t* o = dev<uint8_t>(align256(d_rs_off + sizeof(float)));
                        d_objs.push_back(o);
                        hb_d[size_t(e)] = o;
                        CK(cuda_copy(o, nvfp4_down.q + size_t(e) * dq, dq, cudaMemcpyDeviceToDevice));
                        CK(cuda_copy(o + d_s_off, nvfp4_down.s + size_t(e) * ds, ds, cudaMemcpyDeviceToDevice));
                        if (nvfp4_down.rs)
                          CK(cuda_copy(o + d_rs_off, nvfp4_down.rs + e, sizeof(float), cudaMemcpyDeviceToDevice));
                      }
                      const uint8_t** tb_d = dev<const uint8_t*>(size_t(E));
                      CK(cuda_copy(tb_d, hb_d.data(), size_t(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                      const ExpertGroupTable gt_d{tb_d, 0, d_s_off, d_rs_off, 1, nvfp4_down.rs ? 1 : 0};
                      moe_bank_down_grouped_nvfp4(act_fused, I, nvfp4_down, gt_d, ps.eidx, ps.ew, ps.rows, top_k, H,
                                                  I, y_f, H, false, &sc, lm, gtok);
                      expect_bits("down after fused == unified " + at, down(y_f, size_t(ps.rows) * H),
                                  down(y_u, size_t(ps.rows) * H));
                      for (uint8_t* o : d_objs) cudaFree(o);
                      for (void* q : {(void*)y_f, (void*)y_u, (void*)tb_d}) cudaFree(q);
                    }
                    cudaFree(act_apart);
                    cudaFree(act_fused);
                  }
                  cudaFree(raw_s);
                  for (uint8_t* o : objs) cudaFree(o);
                  cudaFree(tb_g);
                  if (!one_object) cudaFree(tb_u);
                }
                if (raw_p) cudaFree(raw_p);
                for (float* p : act_p) cudaFree(p);
                cudaFree(d_rs_u);
              }
              for (void* q : {(void*)gq, (void*)gs, (void*)uq, (void*)us, (void*)pq, (void*)ps_s, (void*)d_rs_g})
                cudaFree(q);
            }
            for (void* q : sc_own) cudaFree(q);
          }
          for (void* q : {(void*)d_x_w, (void*)d_eidx_w, (void*)d_ew_w}) cudaFree(q);
        };
        check_separate_prefill("nvfp4 mma", 1);
        check_separate_prefill("nvfp4 w4a4", 2);
      }

      // The hybrid workers' split-plane dots (cold_q8.cpp) on the same rows: their quantizer gives the staged rows;
      // their dots over the planes times the gains are the raw gate|up and each pair's down rows bit for bit (the dp4a
      // kernels' order: 32 streams, a lane's units ascending, the xor tree) and within accumulation-order tolerance of
      // the float64 dot; with moe_situ=exact their activation is the fused kernel's and situ_rows' bit for bit.
      {
        KernelOptions exact_opts = q8_opts;
        exact_opts.moe_situ = kSituExact;
        Launch le = TL;
        le.opt = &exact_opts;
        le.round_rows = true;
        // GGUF NVFP4 blocks of an NVFP4 ExpertMat's rows: 4 scale bytes, then each group's values 0..7 in the low
        // nibbles of its 8 bytes and 8..15 in their high nibbles.
        auto file_rows = [&](const ExpertMat& w, int N, int K) {
          std::vector<uint8_t> q(size_t(E) * N * (K / 2)), s(size_t(E) * N * (K / 16)), file(size_t(E) * N * (K / 64) * 36);
          std::vector<float> rs(static_cast<size_t>(E));
          CK(cuda_copy(q.data(), w.q, q.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(s.data(), w.s, s.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(rs.data(), w.rs, rs.size() * 4, cudaMemcpyDeviceToHost));
          for (size_t b = 0; b < file.size() / 36; ++b) {
            uint8_t* out = file.data() + 36 * b;
            for (int g = 0; g < 4; ++g) {
              out[g] = s[4 * b + g];
              auto code = [&](int v) { return (q[32 * b + 8 * g + v / 2] >> (4 * (v & 1))) & 15; };
              for (int j = 0; j < 8; ++j) out[4 + 8 * g + j] = uint8_t(code(j) | code(j + 8) << 4);
            }
          }
          return std::pair{file, rs};
        };
        const auto [gu_file, gu_rs] = file_rows(w_gu, 2 * I, H);
        const auto [dn_file, dn_rs] = file_rows(nvfp4_down, H, I);
        (void)gu_file;
        (void)dn_file;
        const size_t M = size_t(R) * top_k;
        // The mapped planes on the host, as the pool's workers read them (split codes, then scales).
        std::vector<uint8_t> gu_q(size_t(E) * 2 * I * (H / 2)), gu_s(size_t(E) * 2 * I * (H / 16));
        std::vector<uint8_t> dn_q(size_t(E) * H * (I / 2)), dn_s(size_t(E) * H * (I / 16));
        CK(cuda_copy(gu_q.data(), w_gu.q, gu_q.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(gu_s.data(), w_gu.s, gu_s.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(dn_q.data(), nvfp4_down.q, dn_q.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(dn_s.data(), nvfp4_down.s, dn_s.size(), cudaMemcpyDeviceToHost));
        // The quantizer: the GPU's staged rows of x.
        moe_stage_q8(d_x, H, H, R, msc, false, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> staged(size_t(R) * H);
        std::vector<float> staged_d(size_t(R) * H / 32);
        CK(cuda_copy(staged.data(), msc.q8_a, staged.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(staged_d.data(), msc.q8_d, staged_d.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> xf(x.begin(), x.end());
        std::vector<ColdQ8> xq(xf.size() / 32);
        prepare_cold_q8(xf.data(), xq.data(), int(xf.size()));
        bool quant = true;
        for (size_t g = 0; g < xq.size(); ++g)
          quant = quant && std::memcmp(xq[g].q, staged.data() + 32 * g, 32) == 0 &&
                  std::memcmp(&xq[g].d, &staged_d[g], 4) == 0;
        std::printf("  %-4s nvfp4 q8 rounds: the CPU path's 8-bit rows the GPU's staged ones\n", quant ? "ok" : "FAIL");
        if (!quant) ++g_fail;
        // Gate|up raw and SiTU (exact), and the down GEMM's rows a pair, as a wide round of all 37 rows.
        float* raw = dev<float>(M * 2 * I);
        float* act = dev<float>(M * I);
        float* act_u = dev<float>(M * I);
        float* y = dev<float>(size_t(R) * H);
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, raw, 2 * I, &msc, le);
        situ_rows(raw, 2 * I, I, beta, lb, act_u, I, int(M), 0, moe_situ_exact(le, R, w_gu));
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &msc, le);
        moe_down(act, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y, H, false, &msc, le);
        CK(cudaDeviceSynchronize());
        const Vec g_raw = down(raw, M * 2 * I), g_act = down(act, M * I), g_act_u = down(act_u, M * I);
        std::vector<float> pair_rows(M * H);
        CK(cuda_copy(pair_rows.data(), msc.down_buf, pair_rows.size() * 4, cudaMemcpyDeviceToHost));
        bool same_gu = true, same_act = true, same_dn = true;
        std::vector<float> lo(I), hi(I), a_cpu(I);
        std::vector<ColdQ8> aq(I / 32);
        const double u = std::ldexp(1., -24);
        const double gu_bound = H * u / (1 - H * u), dn_bound = I * u / (1 - I * u);
        auto nvfp4_split_f64 = [](const uint8_t* codes, const uint8_t* sc, const ColdQ8* qx, int K) {
          double dot = 0.0, abs_sum = 0.0;
          for (int k = 0; k < K; ++k) {
            const uint8_t byte = codes[k / 2];
            const uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0xFu);
            const uint8_t sb = sc[k / 16];
            const double s = (sb & 0x7Fu) == 0x7Fu ? 0.0 : ops::e4m3_to_double(sb);
            const double w = ops::e2m1_to_double(code) * s;
            const double xv = double(qx[k / 32].q[k % 32]) * double(qx[k / 32].d);
            dot += w * xv;
            abs_sum += std::fabs(w * xv);
          }
          return std::pair{dot, abs_sum};
        };
        for (size_t p = 0; p < M; ++p) {
          const int e = eidx[p], r = int(p / top_k);
          for (int n = 0; n < 2 * I; ++n) {
            // Fast integer split-plane dot over the expert's split planes (codes, then scales) for output column n.
            const uint8_t* codes = gu_q.data() + (size_t(e) * 2 * I + n) * (H / 2);
            const uint8_t* sc = gu_s.data() + (size_t(e) * 2 * I + n) * (H / 16);
            const ColdQ8* xr = xq.data() + size_t(r) * (H / 32);
            const float fast = gu_rs[size_t(e)] * cold_split_q8_dot(FLYX_DT_GGML_NVFP4, codes, sc, xr, H);
            const float g = float(g_raw[p * 2 * I + n]);
            const auto [dot, raw_abs] = nvfp4_split_f64(codes, sc, xr, H);
            const double ref = double(gu_rs[size_t(e)]) * dot;
            const double abs_sum = std::fabs(double(gu_rs[size_t(e)])) * raw_abs;
            const double tol = 4.0 * gu_bound * abs_sum + 1e-6;
            same_gu = same_gu && fast == g && std::fabs(double(g) - ref) <= tol;
          }
          for (int i = 0; i < I; ++i) {
            lo[size_t(i)] = float(g_raw[p * 2 * I + i]);
            hi[size_t(i)] = float(g_raw[p * 2 * I + I + i]);
          }
          cold_situ_exact(lo.data(), hi.data(), I, beta, lb, a_cpu.data());
          for (int i = 0; i < I; ++i) same_act = same_act && float(g_act[p * I + i]) == a_cpu[i];
          // The down GEMM reads the GPU's activation staged in 8 bits, as the CPU path stages its own.
          std::vector<float> a_gpu(g_act.begin() + ptrdiff_t(p * I), g_act.begin() + ptrdiff_t((p + 1) * I));
          prepare_cold_q8(a_gpu.data(), aq.data(), I);
          for (int c = 0; c < H; ++c) {
            const uint8_t* codes = dn_q.data() + (size_t(e) * H + c) * (I / 2);
            const uint8_t* sc = dn_s.data() + (size_t(e) * H + c) * (I / 16);
            const float fast = dn_rs[size_t(e)] * cold_split_q8_dot(FLYX_DT_GGML_NVFP4, codes, sc, aq.data(), I);
            const float g = pair_rows[p * H + c];
            const auto [dot, raw_abs] = nvfp4_split_f64(codes, sc, aq.data(), I);
            const double ref = double(dn_rs[size_t(e)]) * dot;
            const double abs_sum = std::fabs(double(dn_rs[size_t(e)])) * raw_abs;
            const double tol = 4.0 * dn_bound * abs_sum + 1e-6;
            same_dn = same_dn && fast == g && std::fabs(double(g) - ref) <= tol;
          }
        }
        expect_bits("nvfp4 q8 rounds, exact SiTU: fused == situ_rows", g_act, g_act_u);
        std::printf("  %-4s nvfp4 q8 rounds: the CPU split-plane dot matches raw gate|up bit for bit (0 ULP)\n",
                    same_gu ? "ok" : "FAIL");
        std::printf("  %-4s nvfp4 q8 rounds: the CPU path's exact SiTU gives the kernel's activation bit for bit\n",
                    same_act ? "ok" : "FAIL");
        std::printf("  %-4s nvfp4 q8 rounds: the CPU split-plane dot matches each pair's down rows bit for bit (0 ULP)\n",
                    same_dn ? "ok" : "FAIL");
        g_fail += !same_gu + !same_act + !same_dn;
        for (void* q : {(void*)raw, (void*)act, (void*)act_u, (void*)y}) cudaFree(q);
      }
    }
    set_moe_vec(false);
    // DIRECT_R1 fused down combine (L.scratch->round_count) vs unfused k_moe_weighted_sum (L.scratch == nullptr):
    // bit-identical for both accumulate=false and accumulate=true, including partial trailing tiles (H % 32 != 0)
    // and top_k > 2, with all ceil_div(H, 32) split counters reset to zero.
    {
      const int H_odd = 139, I_odd = 128, top_k_odd = 6;
      const size_t tiles = size_t((H_odd + 31) / 32);
      Vec dn_odd_raw = randv(size_t(E) * H_odd * I_odd, 0.2);
      ExpertMat w_dn_odd{};
      Vec dn_odd_f64;
      make_nvfp4_experts(dn_odd_raw, H_odd, I_odd, &w_dn_odd, &dn_odd_f64);
      Vec act_odd = randv(size_t(top_k_odd) * I_odd, 0.5);
      Vec ew_odd = randv(size_t(top_k_odd), 0.5);
      Vec bias_odd = randv(size_t(H_odd), 0.5);
      std::vector<int> eidx_odd = {5, 1, 7, 2, 0, 4};
      float* d_act_odd = up(act_odd);
      float* d_ew_odd = up(ew_odd);
      int* d_eidx_odd = dev<int>(eidx_odd.size());
      CK(cuda_copy(d_eidx_odd, eidx_odd.data(), eidx_odd.size() * sizeof(int), cudaMemcpyHostToDevice));
      MoeScratch m_odd = msc;
      m_odd.pairs = dev<int>(size_t(top_k_odd));
      m_odd.tasks = dev<MoeTask>(size_t(top_k_odd));
      m_odd.down_buf = dev<float>(size_t(top_k_odd) * H_odd);
      m_odd.max_top_k = top_k_odd;
      Launch unfused = TL;
      unfused.scratch = nullptr;
      for (bool acc : {false, true}) {
        float* d_fused = up(bias_odd);
        float* d_unfused = up(bias_odd);
        moe_down(d_act_odd, I_odd, w_dn_odd, d_eidx_odd, d_ew_odd, 1, top_k_odd, H_odd, I_odd, d_fused, H_odd, acc,
                 &m_odd, TL);
        moe_down(d_act_odd, I_odd, w_dn_odd, d_eidx_odd, d_ew_odd, 1, top_k_odd, H_odd, I_odd, d_unfused, H_odd, acc,
                 &m_odd, unfused);
        const std::string tag =
            std::string("nvfp4 DIRECT_R1 fused == unfused (H=139, top_k=6, acc=") + (acc ? "true)" : "false)");
        expect_bits(tag, down(d_fused, size_t(H_odd)), down(d_unfused, size_t(H_odd)));
        const bool have_c = TL.scratch && TL.scratch->round_count && TL.scratch->round_count_cap >= tiles;
        bool zero = false;
        if (have_c) {
          const auto counts = down_i(TL.scratch->round_count, tiles);
          zero = std::all_of(counts.begin(), counts.end(), [](int v) { return v == 0; });
        }
        std::printf("  %-4s nvfp4 DIRECT_R1 releases all %zu counters (acc=%s)\n",
                    have_c && zero ? "ok" : "FAIL", tiles, acc ? "true" : "false");
        g_fail += !(have_c && zero);
        cudaFree(d_fused);
        cudaFree(d_unfused);
      }
      for (void* q : {(void*)w_dn_odd.q, (void*)w_dn_odd.s, (void*)w_dn_odd.rs, (void*)d_act_odd, (void*)d_ew_odd,
                      (void*)d_eidx_odd, (void*)m_odd.pairs, (void*)m_odd.tasks, (void*)m_odd.down_buf})
        cudaFree(q);
    }
    // NVFP4 inputs (option moe_nvfp4=2, sm_120a's FP4 tensor cores): moe_quant_a4 against the host's rounding
    // (ops::round_nvfp4_terms; its first term quantize_rows_nvfp4's bits), the expert GEMMs against float64 on the
    // inputs so rounded, and classes R and K: the same bits in passes of 17 and 20 rows, in calls
    // of 33 and 4 rows of one 37-row pass, again, in a pass of 300 rows and in groups of 256; a round's rows keep the
    // rounds' kernel.
    if (moe_w4a4_supported()) {
      KernelOptions a4_opts = opts(TL);
      a4_opts.moe_nvfp4 = 2;
      Launch L4 = TL;
      L4.opt = &a4_opts;
      auto with_a4 = [&](MoeScratch m, int rows) {
        m.a4_bytes = std::max(moe_a4_fast_bytes(rows, H, kMoeA4Terms), moe_a4_fast_bytes(rows * top_k, I, kMoeA4Terms));
        m.a4 = dev<uint8_t>(m.a4_bytes);
        return m;
      };
      // The planes of x's rows, decoded on the host, against the host's rounding; the first term against
      // quantize_rows_nvfp4.
      {
        MoeScratch m = with_a4(msc, R);
        moe_quant_a4(d_x, H, R, H, m.a4, L4);
        std::vector<uint8_t> planes(moe_a4_fast_bytes(R, H, kMoeA4Terms));
        CK(cudaDeviceSynchronize());
        CK(cuda_copy(planes.data(), m.a4, planes.size(), cudaMemcpyDeviceToHost));
        const size_t codes = size_t(kMoeA4Terms) * R * (H / 2), scales = size_t(kMoeA4Terms) * R * (H / 16);
        const uint8_t* ps = planes.data() + (codes + 255) / 256 * 256;
        const float* pinv = reinterpret_cast<const float*>(ps + (scales + 255) / 256 * 256);
        Vec got(size_t(R) * H), want(x.begin(), x.end());
        for (int r = 0; r < R; ++r) {
          ops::round_nvfp4_terms(want.data() + size_t(r) * H, H, kMoeA4Terms);
          for (int k = 0; k < H; ++k) {
            double v = 0;
            for (int t = 0; t < kMoeA4Terms; ++t) {
              const uint8_t byte = planes[(size_t(t) * R + r) * (H / 2) + k / 2];
              const uint8_t code = (k & 1) ? byte >> 4 : byte & 15;
              v += ops::e2m1_to_double(code) * ops::e4m3_to_double(ps[(size_t(t) * R + r) * (H / 16) + k / 16]);
            }
            got[size_t(r) * H + k] = v * double(pinv[r]);
          }
        }
        expect_bits("moe_quant_a4 == round_nvfp4_terms", got, want);
        if (gemm_w4a4_supported()) {
          uint8_t* q1 = dev<uint8_t>(size_t(R) * (H / 2));
          uint8_t* s1 = dev<uint8_t>(size_t(R) * (H / 16));
          float* inv1 = dev<float>(R);
          quantize_rows_nvfp4(d_x, H, R, H, q1, s1, inv1, TL.st);
          std::vector<uint8_t> hq(size_t(R) * (H / 2)), hs(size_t(R) * (H / 16));
          std::vector<float> hinv(R);
          CK(cuda_copy(hq.data(), q1, hq.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(hs.data(), s1, hs.size(), cudaMemcpyDeviceToHost));
          CK(cuda_copy(hinv.data(), inv1, hinv.size() * 4, cudaMemcpyDeviceToHost));
          const bool same = std::memcmp(hq.data(), planes.data(), hq.size()) == 0 &&
                            std::memcmp(hs.data(), ps, hs.size()) == 0 &&
                            std::memcmp(hinv.data(), pinv, hinv.size() * 4) == 0;
          std::printf("  %-4s moe_quant_a4 first term == quantize_rows_nvfp4\n", same ? "ok" : "FAIL");
          if (!same) ++g_fail;
          for (void* p : {(void*)q1, (void*)s1, (void*)inv1}) cudaFree(p);
        }
        cudaFree(m.a4);
      }
      // The reference: x's rows as moe_quant_a4 rounds them, gate|up, SiTU; down on that SiTU in float32 (the input
      // the kernel is given below), rounded the same way.
      Vec want_gu(size_t(R) * top_k * 2 * I), want_act(size_t(R) * top_k * I), want_out(size_t(R) * H, 0.0);
      for (int r = 0; r < R; ++r) {
        Vec xr(x.begin() + ptrdiff_t(r) * H, x.begin() + ptrdiff_t(r + 1) * H);
        ops::round_nvfp4_terms(xr.data(), H, kMoeA4Terms);
        for (int k = 0; k < top_k; ++k) {
          const int e = eidx[size_t(r) * top_k + k];
          const size_t slot = size_t(r) * top_k + k;
          ops::linear_expert_f64(xr.data(), H, gu_f64.data(), e, 2 * I, want_gu.data() + slot * 2 * I);
          Vec a_in(static_cast<size_t>(I));
          for (int i = 0; i < I; ++i) {
            want_act[slot * I + i] = ops::situ(want_gu[slot * 2 * I + i], want_gu[slot * 2 * I + I + i], beta, lb);
            a_in[i] = double(float(want_act[slot * I + i]));
          }
          ops::round_nvfp4_terms(a_in.data(), I, kMoeA4Terms);
          Vec dn(static_cast<size_t>(H));
          ops::linear_expert_f64(a_in.data(), I, dn_f64.data(), e, H, dn.data());
          for (int c = 0; c < H; ++c) want_out[size_t(r) * H + c] += ew[slot] * dn[c];
        }
      }
      MoeScratch m = with_a4(msc, R);
      float* act = dev<float>(size_t(R) * top_k * I);
      float* act_u = dev<float>(size_t(R) * top_k * I);
      float* raw = dev<float>(size_t(R) * top_k * 2 * I);
      float* y = dev<float>(size_t(R) * H);
      float* d_want_in = up(want_act);
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &m, L4);
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, false, raw, 2 * I, &m, L4);
      situ_rows(raw, 2 * I, I, beta, lb, act_u, I, R * top_k, TL.st);
      const Vec got_act = down(act, size_t(R) * top_k * I);
      expect("moe_nvfp4=2 gate|up raw vs float64", down(raw, size_t(R) * top_k * 2 * I), want_gu, 3e-5);
      expect("moe_nvfp4=2 gate|up SiTU vs float64", got_act, want_act, 1.5e-4);
      expect_bits("moe_nvfp4=2 gate|up fused == unfused", got_act, down(act_u, size_t(R) * top_k * I));
      moe_down(d_want_in, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y, H, false, &m, L4);
      expect("moe_nvfp4=2 down vs float64", down(y, size_t(R) * H), want_out, 3e-5);
      moe_down(act, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y, H, false, &m, L4);
      const Vec y37 = down(y, size_t(R) * H);
      // Class K: the same rows' bits in other passes and calls.
      float* act_s = dev<float>(size_t(R) * top_k * I);
      float* y_s = dev<float>(size_t(R) * H);
      auto calls = [&](std::initializer_list<std::pair<int, int>> parts, const Launch& L) {
        for (const auto& [r0, n] : parts) {
          const size_t pair = size_t(r0) * top_k;
          moe_gate_up(d_x + size_t(r0) * H, H, w_gu, d_eidx + pair, n, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                      true, act_s + pair * I,
                      I, &m, L);
          moe_down(act + pair * I, I, nvfp4_down, d_eidx + pair, d_ew + pair, n, top_k, H, I, y_s + size_t(r0) * H,
                   H, false, &m, L);
        }
        return down(act_s, size_t(R) * top_k * I) == got_act && down(y_s, size_t(R) * H) == y37;
      };
      Launch split = L4;
      split.pass_rows = R;
      const bool k17 = calls({{0, 17}, {17, R - 17}}, L4), k33 = calls({{0, R - 4}, {R - 4, 4}}, split),
                 again = calls({{0, R}}, L4);
      std::printf("  %-4s moe_nvfp4=2 passes of 17 + 20 rows == 37\n", k17 ? "ok" : "FAIL");
      std::printf("  %-4s moe_nvfp4=2 calls of 33 + 4 rows of a 37-row pass == 37\n", k33 ? "ok" : "FAIL");
      std::printf("  %-4s moe_nvfp4=2 the 37-row pass again\n", again ? "ok" : "FAIL");
      g_fail += !k17 + !k33 + !again;
      // Stage records (BankRange::staged): banks of 3 experts over the 37-row pass (streamed_prefill's order), the FP4
      // planes of each projection quantized once (the inputs poisoned after the first call): the 37-row pass's bits.
      {
        Launch LB = L4;
        LB.pass_rows = R;
        auto slice = [](ExpertMat w, int at, int count, int K) {
          const size_t values = size_t(at) * w.N * K;
          w.q += values / 2;
          w.s += values / 16;
          if (w.rs) w.rs += at;
          w.n_experts = count;
          return w;
        };
        MoeScratch banks = m;
        banks.group_rows = R;
        float* x_in = dev<float>(size_t(R) * H);
        float* act_in = dev<float>(size_t(R) * top_k * I);
        CK(cuda_copy(x_in, d_x, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(act_in, act, size_t(R) * top_k * I * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaMemset(banks.down_buf, 0, size_t(R) * top_k * H * sizeof(float)));
        MoeStaged gu_staged = MoeStaged::none, dn_staged = MoeStaged::none;
        for (int at = 0; at < E; at += 3) {
          const int count = std::min(3, E - at);
          moe_bank_gate_up(x_in, H, slice(w_gu, at, count, H), d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb},
                           true, act_s, I, &banks, LB, false, nullptr, {at, count, &gu_staged});
          if (at == 0) CK(cudaMemset(x_in, 0xFF, size_t(R) * H * sizeof(float)));
        }
        for (int at = 0; at < E; at += 3) {
          const int count = std::min(3, E - at);
          moe_bank_down(act_in, I, slice(nvfp4_down, at, count, I), d_eidx, d_ew, R, top_k, H, I, y_s, H, false,
                        &banks, LB, nullptr, 0, {{at, count, &dn_staged}, true});
          if (at == 0) CK(cudaMemset(act_in, 0xFF, size_t(R) * top_k * I * sizeof(float)));
        }
        moe_sum_slots(banks.down_buf, d_ew, R, top_k, H, y_s, false, TL.st);
        expect_bits("moe_nvfp4=2 banks, inputs staged once: gate|up", down(act_s, size_t(R) * top_k * I), got_act);
        expect_bits("moe_nvfp4=2 banks, inputs staged once: down", down(y_s, size_t(R) * H), y37);
        if (gu_staged != MoeStaged::a4 || dn_staged != MoeStaged::a4) {
          std::printf("  FAIL moe_nvfp4=2 banks: FP4 planes not recorded whole\n");
          ++g_fail;
        }
        cudaFree(x_in);
        cudaFree(act_in);
      }
      {  // option moe_pairs_f16 on the W4A4 kernel
        KernelOptions o16 = a4_opts;
        o16.moe_pairs_f16 = true;
        Launch L16 = L4;
        L16.opt = &o16;
        L16.pass_rows = R;
        MoeScratch m16 = m;
        m16.group_rows = R;
        check_pairs16("moe_nvfp4=2 W4A4", nvfp4_down, true, -1, false, act, I, d_eidx, d_ew, R, top_k, H, m16, L16,
                      y_s);
      }
      // A round's 37 rows (Launch::round_rows): the 16-row kernel's bits, option moe_nvfp4=0's on the same pass.
      {
        Launch round = L4;
        round.round_rows = true;
        KernelOptions legacy = a4_opts;
        legacy.moe_nvfp4 = 0;
        Launch L0 = TL;
        L0.opt = &legacy;
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_s, I, &m, round);
        const Vec round_act = down(act_s, size_t(R) * top_k * I);
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_s, I, &m, L0);
        expect_bits("moe_nvfp4=2 a round's 37 rows == moe_nvfp4=0", round_act, down(act_s, size_t(R) * top_k * I));
      }
      // moe_vec=1 + moe_nvfp4=2 decoupling: prompt passes (> 16 rows) keep W4A4 bits; rounds keep F32 vector bits.
      {
        KernelOptions vec_a4_opts = a4_opts;
        vec_a4_opts.moe_vec = true;
        Launch Lv4 = TL;
        Lv4.opt = &vec_a4_opts;
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_s, I, &m, Lv4);
        moe_down(act_s, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y_s, H, false, &m, Lv4);
        expect_bits("moe_vec=1 + moe_nvfp4=2 prompt gate|up == moe_nvfp4=2", down(act_s, size_t(R) * top_k * I),
                    got_act);
        expect_bits("moe_vec=1 + moe_nvfp4=2 prompt down == moe_nvfp4=2", down(y_s, size_t(R) * H), y37);

        Launch Lv4_round = Lv4;
        Lv4_round.round_rows = true;
        KernelOptions vec_only_opts = a4_opts;
        vec_only_opts.moe_nvfp4 = 1;
        vec_only_opts.moe_vec = true;
        Launch Lv1_round = TL;
        Lv1_round.opt = &vec_only_opts;
        Lv1_round.round_rows = true;
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_s, I, &m,
                    Lv4_round);
        moe_down(act_s, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y_s, H, false, &m, Lv4_round);
        const Vec got_vr_act = down(act_s, size_t(R) * top_k * I), got_vr_y = down(y_s, size_t(R) * H);
        moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act_s, I, &m,
                    Lv1_round);
        moe_down(act_s, I, nvfp4_down, d_eidx, d_ew, R, top_k, H, I, y_s, H, false, &m, Lv1_round);
        expect_bits("moe_vec=1 + moe_nvfp4=2 round gate|up == moe_vec=1", got_vr_act,
                    down(act_s, size_t(R) * top_k * I));
        expect_bits("moe_vec=1 + moe_nvfp4=2 round down == moe_vec=1", got_vr_y, down(y_s, size_t(R) * H));
      }
      // The 37 rows over and over in a pass of 300, and in passes of 260 and 257 grouped 256 rows at a time.
      for (const auto& [RR, group] : {std::pair{300, 300}, std::pair{260, 256}, std::pair{257, 256}}) {
        Vec xs(size_t(RR) * H), ws(size_t(RR) * top_k);
        std::vector<int> ids(size_t(RR) * top_k);
        for (int r = 0; r < RR; ++r) {
          std::copy_n(x.data() + size_t(r % R) * H, H, xs.data() + size_t(r) * H);
          std::copy_n(eidx.data() + size_t(r % R) * top_k, top_k, ids.data() + size_t(r) * top_k);
          std::copy_n(ew.data() + size_t(r % R) * top_k, top_k, ws.data() + size_t(r) * top_k);
        }
        float* d_xs = up(xs);
        float* d_ws = up(ws);
        int* d_ids = dev<int>(ids.size());
        CK(cuda_copy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        MoeScratch big = msc;
        big.pairs = dev<int>(size_t(RR) * top_k);
        big.tasks = dev<MoeTask>(size_t(RR) * top_k);
        big.down_buf = dev<float>(size_t(RR) * top_k * H);
        big.chunk_rows = std::min(RR, 256);
        big.group_rows = group;
        big.q8_a = nullptr, big.q8_d = nullptr, big.q8_s = nullptr, big.bf16_a = nullptr, big.stage_elems = 0;
        big = with_a4(big, group);
        float* acts = dev<float>(size_t(RR) * top_k * I);
        float* ys = dev<float>(size_t(RR) * H);
        moe_gate_up(d_xs, H, w_gu, d_ids, RR, top_k, I, H, MoeAct{FLYX_MOE_SITU, beta, lb}, true, acts, I, &big, L4);
        moe_down(acts, I, nvfp4_down, d_ids, d_ws, RR, top_k, H, I, ys, H, false, &big, L4);
        const Vec got_acts = down(acts, size_t(RR) * top_k * I), got_ys = down(ys, size_t(RR) * H);
        bool same = true;
        for (int r = 0; r < RR && same; ++r) {
          const int s = r % R;
          same = std::memcmp(got_acts.data() + size_t(r) * top_k * I, got_act.data() + size_t(s) * top_k * I,
                             size_t(top_k) * I * sizeof(double)) == 0 &&
                 std::memcmp(got_ys.data() + size_t(r) * H, y37.data() + size_t(s) * H, size_t(H) * sizeof(double)) == 0;
        }
        std::printf("  %-4s moe_nvfp4=2 %d rows of the 37 in groups of %d == their 37-row pass\n", same ? "ok" : "FAIL",
                    RR, group);
        if (!same) ++g_fail;
        for (void* q : {(void*)d_xs, (void*)d_ws, (void*)d_ids, (void*)big.pairs, (void*)big.tasks,
                        (void*)big.down_buf, (void*)big.a4, (void*)acts, (void*)ys})
          cudaFree(q);
      }
      for (void* q : {(void*)m.a4, (void*)act, (void*)act_u, (void*)raw, (void*)y, (void*)d_want_in, (void*)act_s,
                      (void*)y_s})
        cudaFree(q);
    } else {
      std::printf("  skip NVFP4 inputs (moe_nvfp4=2): this device or build has no sm_120a kernels\n");
    }
    // A short prompt pass's pairs as rows (the CPU cold-expert path's down GEMM: 24 pairs of a 12-row pass, top_k 1,
    // Launch::pass_rows 12): the 16-row kernel and its bits, as option moe_nvfp4=0 gives them, whichever moe_nvfp4.
    {
      const int pass = 12, n = pass * top_k;
      float* d_in = up(randv(size_t(n) * I, 1.0));
      float* ones = up(Vec(size_t(n), 1.0));
      float* y = dev<float>(size_t(n) * H);
      MoeScratch m = msc;
      if (moe_w4a4_supported()) {
        m.a4_bytes = std::max(moe_a4_fast_bytes(n, I, kMoeA4Terms), moe_a4_fast_bytes(n, H, kMoeA4Terms));
        m.a4 = dev<uint8_t>(m.a4_bytes);
      }
      Vec want;
      for (int mode : {0, 1, 2}) {
        KernelOptions o = opts(TL);
        o.moe_nvfp4 = mode;
        Launch L = TL;
        L.opt = &o;
        L.pass_rows = pass;
        moe_down(d_in, I, nvfp4_down, d_eidx, ones, n, 1, H, I, y, H, false, &m, L);
        const Vec got = down(y, size_t(n) * H);
        if (mode == 0) want = got;
        else
          expect_bits("NVFP4 down, a 12-row pass's 24 pairs as rows, moe_nvfp4=" + std::to_string(mode) +
                          " == moe_nvfp4=0",
                      got, want);
      }
      for (void* q : {(void*)d_in, (void*)ones, (void*)y, (void*)m.a4}) cudaFree(q);
    }
    cudaFree(const_cast<uint8_t*>(w_gu.q));
    cudaFree(const_cast<uint8_t*>(w_gu.s));
    cudaFree(const_cast<float*>(w_gu.rs));
  }

  // (c) Packed GGML block experts: MXFP4, Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S,
  // IQ4_NL, IQ4_XS (Q8 and a16h).
  const int ggml_types[] = {FLYX_DT_GGML_MXFP4,   FLYX_DT_GGML_Q2_0,  FLYX_DT_GGML_Q3_K,    FLYX_DT_GGML_Q4_K,
                            FLYX_DT_GGML_Q5_K,    FLYX_DT_GGML_Q6_K,  FLYX_DT_GGML_Q8_0,    FLYX_DT_GGML_IQ2_XXS,
                            FLYX_DT_GGML_IQ2_S,   FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S,
                            FLYX_DT_GGML_IQ4_NL,  FLYX_DT_GGML_IQ4_XS};
  for (int dt : ggml_types) {
    const BlockType& bt = block_type(dt);
    const int k_blk = flyx_block_values(dt);
    if (I % k_blk != 0 || H % k_blk != 0) continue;
    auto make_blk_experts = [&](int N, int K, bool use_q8, ExpertMat* out, Vec* f64_out) {
      const size_t n_blocks = size_t(E) * N * (K / k_blk);
      std::vector<uint8_t> raw = random_blocks(bt, n_blocks);
      f64_out->resize(size_t(E) * N * K);
      for (size_t idx = 0; idx < f64_out->size(); ++idx) (*f64_out)[idx] = ops::ggml::value(dt, raw.data(), idx);
      out->n_experts = E;
      out->N = N;
      out->blk = up_blocks(dt, raw, E * N);
      out->blk.q8 = use_q8;
    };
    for (int use_q8 : {1, 0}) {
      ExpertMat w_gu{}, w_dn{};
      Vec gu_f64, dn_f64;
      make_blk_experts(2 * I, H, use_q8 != 0, &w_gu, &gu_f64);
      make_blk_experts(H, I, use_q8 != 0, &w_dn, &dn_f64);
      run_and_check(std::string(bt.name) + (use_q8 ? "_q8" : "_a16h"), w_gu, w_dn, gu_f64, dn_f64, false,
                    use_q8 != 0, use_q8 == 0, 5e-5);
      if (dt == FLYX_DT_GGML_Q4_K && use_q8) {  // the mixed MoE's float32 SiTU into the vector NVFP4 down GEMM
        set_moe_vec(true);
        run_and_check(std::string(bt.name) + "_q8 moe_vec", w_gu, w_dn, gu_f64, dn_f64, false, true, false, 5e-5);
        set_moe_vec(false);
      }
      cudaFree(const_cast<uint8_t*>(w_gu.blk.data));
      cudaFree(const_cast<uint16_t*>(w_gu.blk.scales));
      cudaFree(const_cast<uint8_t*>(w_dn.blk.data));
      cudaFree(const_cast<uint16_t*>(w_dn.blk.scales));
    }
  }

  cudaFree(const_cast<uint8_t*>(nvfp4_down.q));
  cudaFree(const_cast<uint8_t*>(nvfp4_down.s));
  cudaFree(const_cast<float*>(nvfp4_down.rs));
  TL.opt = default_opts;  // set_moe_vec's options live in this function: the tests after it take the defaults again

  // (d) Multi-span non-power-of-2 K (Inkling-2 dimensions: H = 2304 -> 3 spans tail 8; I = 1152 -> 2 spans tail 4), in
  // passes of 19 and of 70 rows (4 experts, 2 a row: 9.5 and 35 rows an expert on average).  Under the tests' options
  // (moe_mmq on, moe_q8_fast off) both passes take the 64-row prompt kernel (k_moe_blocks_q8_mmq) on every type here,
  // each one it is compiled for (moe_mmq_type).  Under moe_mmq=0 they take the tensor-core kernels with the rounds'
  // bits, "the 16-row kernel" of the comments below (moe.cu moe_mma_rows; moe_blocks_impl.cuh moe_wide_rows and
  // launch_mma_q8):
  //   gate|up, K = 2304: the 256-value types (all but Q8_0) the wide kernel on tasks of 16 rows, at 19 and at 70 rows;
  //     Q8_0 the 16-row MMA kernel at both (it decodes cheaply, K is past one span, and max_tiles, 6 and 12, is
  //     under 4 n_experts);
  //   down, K = 1152 (IQ4_NL; Q8_0 under a Q8_0 gate|up), cheap types both: the 16-row MMA kernel at 19 rows, the
  //     wide kernel on tasks of 32 rows at 70 (32 rows or more an expert, K up to 1536);
  //   down, K = 2304 (Q5_K, Q6_K): the wide kernel on tasks of 16 rows at both (K past 1536).
  // A round of one row or of 8 takes the dp4a kernels, moe_mmq on or off.
  for (const int RM : {19, 70}) {
    const int EM = 4, KM = 2, HM = 2304, IM = 1152;
    seed("inkling2_moe_multispan", RM, EM, KM, HM, IM);
    Vec xm = randv(size_t(RM) * HM, 0.5);
    Vec rlm = randv(size_t(RM) * EM, 1.0);
    std::vector<int> eim(size_t(RM) * KM);
    Vec ewm(size_t(RM) * KM);
    for (int r = 0; r < RM; ++r)
      ops::moe_route(&rlm[size_t(r) * EM], nullptr, EM, KM, true, true, 1e-20, 1.0, &eim[size_t(r) * KM],
                     &ewm[size_t(r) * KM]);
    float* dxm = up(xm);
    int* deim = dev<int>(eim.size());
    CK(cuda_copy(deim, eim.data(), eim.size() * 4, cudaMemcpyHostToDevice));
    float* dewm = up(ewm);
    MoeScratch sm{};
    sm.pairs = dev<int>(size_t(RM) * KM);
    sm.tasks = dev<MoeTask>(size_t(RM) * KM);
    sm.n_tasks = dev<int>(1);
    sm.down_buf = dev<float>(size_t(RM) * KM * std::max(HM, 2 * IM));
    sm.stage_elems = std::max(size_t(RM) * HM, size_t(RM) * KM * IM);
    const size_t qa = (sm.stage_elems + 255) / 256 * 256;
    const size_t qd = (((sm.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
    const size_t qs = (((sm.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
    uint8_t* sbuf = dev<uint8_t>(std::max(sm.stage_elems * sizeof(bf16), qa + qd + qs));
    sm.q8_a = reinterpret_cast<int8_t*>(sbuf);
    sm.q8_d = reinterpret_cast<float*>(sbuf + qa);
    sm.q8_s = reinterpret_cast<float*>(sbuf + qa + qd);
    sm.bf16_a = reinterpret_cast<bf16*>(sbuf);
    sm.chunk_rows = RM;
    sm.max_experts = EM;
    sm.max_top_k = KM;
    float* d_act_m = dev<float>(size_t(RM) * KM * IM);
    float* d_y_m = dev<float>(size_t(RM) * HM);
    float* d_act_1 = dev<float>(size_t(KM) * IM);
    float* d_y_1 = dev<float>(size_t(HM));
    float* d_act_8 = dev<float>(size_t(8) * KM * IM);
    float* d_y_8 = dev<float>(size_t(8) * HM);
    // IQ4_XS, Q5_K, Q6_K, IQ3_S and Q3_K: the 256-value blocks of the Qwen4-35B-A3B GGUFs' experts and those next to
    // them, nine whole spans of K (no half span: their blocks fill a span each).
    for (int gu_dt : {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_Q5_K,
                      FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_Q3_K}) {
      const BlockType& gbt = block_type(gu_dt);
      const int down_dt = gu_dt == FLYX_DT_GGML_Q8_0 ? gu_dt : FLYX_DT_GGML_IQ4_NL;
      const BlockType& dbt = block_type(down_dt);
      std::vector<uint8_t> graw = random_blocks(gbt, size_t(EM) * 2 * IM * (HM / flyx_block_values(gu_dt)));
      std::vector<uint8_t> draw = random_blocks(dbt, size_t(EM) * HM * (IM / flyx_block_values(down_dt)));
      ExpertMat wgu{}, wdn{};
      wgu.n_experts = EM;
      wgu.N = 2 * IM;
      wgu.blk = up_blocks(gu_dt, graw, EM * 2 * IM);
      wgu.blk.q8 = true;
      wdn.n_experts = EM;
      wdn.N = HM;
      wdn.blk = up_blocks(down_dt, draw, EM * HM);
      wdn.blk.q8 = true;
      // A pass of RM rows takes the prompt kernel (moe_mmq; K = 1152 ends in half a span): within tolerance of the
      // 16-row kernel with the rounds' bits (moe_mmq=0) and the same bits twice; the rounds are held to the latter.
      Vec ymq;
      for (int again = 0; again < 2; ++again) {
        moe_gate_up(dxm, HM, wgu, deim, RM, KM, IM, HM, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_m, IM, &sm, TL);
        moe_down(d_act_m, IM, wdn, deim, dewm, RM, KM, HM, IM, d_y_m, HM, false, &sm, TL);
        if (again)
          expect_bits(std::string("moe multispan moe_mmq again ") + gbt.name, down(d_y_m, size_t(RM) * HM), ymq);
        else
          ymq = down(d_y_m, size_t(RM) * HM);
      }
      const KernelOptions* entry_opts = TL.opt;
      KernelOptions legacy_opts = opts(TL);
      legacy_opts.moe_mmq = false;
      const Vec act_mmq = down(d_act_m, size_t(RM) * KM * IM);
      TL.opt = &legacy_opts;
      moe_gate_up(dxm, HM, wgu, deim, RM, KM, IM, HM, MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_m, IM, &sm, TL);
      const Vec act_rounds = down(d_act_m, size_t(RM) * KM * IM);
      // Each against float64 on the same 8-bit rows (the reference rounds them first), within the GGML block SiTU's
      // tolerance (numerics.md: 1.5e-4 for high-scale random Q6_K).  On Q6_K the 64-row kernel's one float32 sum
      // over K's 72 groups (a group's two 16-value sums times their int8 sub-scales added in int32 first) meets terms
      // of random sub-scales that cancel: 6.1e-5 to 1.5e-4 of the largest activation over FLYX_OPS_SEED 0-7 (5.6e-5
      // to 1.7e-4 with a float32 step a sub-group; the down case below gains more), against 3.4e-5 to 5.8e-5 for the
      // 32 streams' tree, so it gets 3e-4 (numerics.md).
      {
        Vec gu_f64(size_t(EM) * 2 * IM * HM), gu(size_t(2) * IM), want(size_t(RM) * KM * IM);
        for (size_t idx = 0; idx < gu_f64.size(); ++idx) gu_f64[idx] = ops::ggml::value(gu_dt, graw.data(), idx);
        for (int r = 0; r < RM; ++r) {
          Vec xr(xm.begin() + ptrdiff_t(r) * HM, xm.begin() + ptrdiff_t(r + 1) * HM);
          round_q8_inplace(xr.data(), HM);
          for (int k = 0; k < KM; ++k) {
            ops::linear_expert_f64(xr.data(), HM, gu_f64.data(), eim[size_t(r) * KM + k], 2 * IM, gu.data());
            for (int i = 0; i < IM; ++i)
              want[(size_t(r) * KM + k) * IM + i] = ops::situ(gu[size_t(i)], gu[size_t(IM + i)], beta, lb);
          }
        }
        expect(std::string("moe multispan 2304x1152 gate|up moe_mmq against float64 ") + gbt.name, act_mmq, want,
               gu_dt == FLYX_DT_GGML_Q6_K ? 3e-4 : 1.5e-4);
        expect(std::string("moe multispan 2304x1152 gate|up moe_mmq=0 against float64 ") + gbt.name, act_rounds, want,
               1.5e-4);
      }
      // The activations, not the down GEMM's sums, which cancel: a sequential sum over K's 72 groups and the 32
      // streams' tree differ by a few float32 steps on each (measured against float64: 2.1e-5 and 7.1e-6 of the
      // largest activation on IQ3_XXS, 2.8e-5 and 1.3e-5 on Q4_K); on Q6_K they are up to 1.3e-4 apart over
      // FLYX_OPS_SEED 0-7, so it gets the 64-row kernel's float64 tolerance above.
      // Each is held to float64 above on the same 8-bit rows, 1.5e-4 apiece, so the two (the same products, a float32
      // sum in another order) may differ by the two tolerances added: 3e-4, what Q6_K's pair had already (its bound,
      // 4.5e-4 with the 64-row kernel's 3e-4, is past the 1.3e-4 it reaches).  The pair's own tolerance had been the
      // largest difference over the seeds measured then (1e-4 at 19 rows, 1.5e-4 at 70: IQ4_XS 1.04e-4), and
      // FLYX_OPS_SEED=7 gave IQ4_XS 1.67e-4 at 19 rows: the two kernels' 1.08e-4 and 5.9e-5 against float64 added,
      // each within its tolerance, on either side of it.
      expect(std::string("moe multispan 2304x1152 gate|up moe_mmq vs moe_mmq=0 ") + gbt.name, act_mmq, act_rounds,
             3e-4);
      moe_down(d_act_m, IM, wdn, deim, dewm, RM, KM, HM, IM, d_y_m, HM, false, &sm, TL);
      TL.opt = entry_opts;
      Vec ym = down(d_y_m, size_t(RM) * HM);
      const int rr = 11;
      Vec yref(ym.begin() + ptrdiff_t(rr) * HM, ym.begin() + ptrdiff_t(rr + 1) * HM);
      moe_gate_up(dxm + size_t(rr) * HM, HM, wgu, deim + size_t(rr) * KM, 1, KM, IM, HM, MoeAct{FLYX_MOE_SITU, beta,
                  lb}, true, d_act_1, IM,
                  &sm, TL);
      moe_down(d_act_1, IM, wdn, deim + size_t(rr) * KM, dewm + size_t(rr) * KM, 1, KM, HM, IM, d_y_1, HM, false, &sm,
               TL);
      const std::string pass = "R=" + std::to_string(RM) + " ";
      expect_bits("moe multispan 2304x1152 R=1==" + pass + gbt.name, down(d_y_1, size_t(HM)), yref);
      moe_gate_up(dxm + size_t(8) * HM, HM, wgu, deim + size_t(8) * KM, 8, KM, IM, HM, MoeAct{FLYX_MOE_SITU, beta,
                  lb}, true, d_act_8, IM, &sm,
                  TL);
      moe_down(d_act_8, IM, wdn, deim + size_t(8) * KM, dewm + size_t(8) * KM, 8, KM, HM, IM, d_y_8, HM, false, &sm, TL);
      Vec y8 = down(d_y_8, size_t(8) * HM);
      expect_bits("moe multispan 2304x1152 R=8==" + pass + gbt.name,
                  Vec(y8.begin() + ptrdiff_t(rr - 8) * HM, y8.begin() + ptrdiff_t(rr - 7) * HM), yref);
      cudaFree(const_cast<uint8_t*>(wgu.blk.data));
      cudaFree(const_cast<uint16_t*>(wgu.blk.scales));
      cudaFree(const_cast<uint8_t*>(wdn.blk.data));
      cudaFree(const_cast<uint16_t*>(wdn.blk.scales));
    }
    // Down projections of 256-value blocks over many spans, as Qwen4-35B-A3B UD-Q4_K_XL's (Q5_K and Q6_K, I = 512):
    // K = I = 2304, nine whole spans (the gate|up cases above keep an IQ4_NL down: their I = 1152 ends in half a
    // span).  A pass of RM rows against float64 on the pairs' 8-bit inputs and against the 16-row kernel (moe_mmq=0),
    // the same bits again; a round of one row and of 8 keeps the rounds' bits, moe_mmq on or off.  Measured over
    // FLYX_OPS_SEED 0-7: the 64-row kernel within 2.8e-7 of the largest output on Q6_K (3.8e-7 with a float32 step a
    // sub-group) and 5.1e-7 on Q5_K, the 16-row kernel within 1.8e-7; the bound is the GGML block down's 5e-5.
    {
      constexpr int ID = 2304, HD = 512;
      Vec ad = randv(size_t(RM) * KM * ID, 0.5);
      float* d_ad = up(ad);
      MoeScratch sd = sm;
      sd.down_buf = dev<float>(size_t(RM) * KM * HD);
      sd.stage_elems = size_t(RM) * KM * ID;
      const size_t da = (sd.stage_elems + 255) / 256 * 256;
      const size_t dd = (((sd.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
      const size_t ds = (((sd.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
      uint8_t* dbuf = dev<uint8_t>(std::max(sd.stage_elems * sizeof(bf16), da + dd + ds));
      sd.q8_a = reinterpret_cast<int8_t*>(dbuf);
      sd.q8_d = reinterpret_cast<float*>(dbuf + da);
      sd.q8_s = reinterpret_cast<float*>(dbuf + da + dd);
      sd.bf16_a = reinterpret_cast<bf16*>(dbuf);
      float* d_yd = dev<float>(size_t(RM) * HD);
      for (int down_dt : {FLYX_DT_GGML_Q5_K, FLYX_DT_GGML_Q6_K}) {
        const BlockType& dbt = block_type(down_dt);
        std::vector<uint8_t> draw = random_blocks(dbt, size_t(EM) * HD * (ID / flyx_block_values(down_dt)));
        ExpertMat wdn{};
        wdn.n_experts = EM;
        wdn.N = HD;
        wdn.blk = up_blocks(down_dt, draw, EM * HD);
        wdn.blk.q8 = true;
        const std::string at = std::string("moe multispan down 2304x512 ") + dbt.name;
        const std::string of_pass = "R=" + std::to_string(RM) + "'s rounds";
        auto run_down = [&](int r0, int rows) {
          moe_down(d_ad + size_t(r0) * KM * ID, ID, wdn, deim + size_t(r0) * KM, dewm + size_t(r0) * KM, rows, KM, HD,
                   ID, d_yd, HD, false, &sd, TL);
          return down(d_yd, size_t(rows) * HD);
        };
        const Vec y_mmq = run_down(0, RM);
        expect_bits(at + " moe_mmq again", run_down(0, RM), y_mmq);
        const KernelOptions* entry_opts = TL.opt;
        KernelOptions legacy_opts = opts(TL);
        legacy_opts.moe_mmq = false;
        TL.opt = &legacy_opts;
        const Vec y_rounds = run_down(0, RM);
        TL.opt = entry_opts;
        Vec dn_f64(size_t(EM) * HD * ID), dn(static_cast<size_t>(HD)), want(size_t(RM) * HD, 0.0);
        for (size_t idx = 0; idx < dn_f64.size(); ++idx) dn_f64[idx] = ops::ggml::value(down_dt, draw.data(), idx);
        for (int r = 0; r < RM; ++r)
          for (int k = 0; k < KM; ++k) {
            const size_t pair = size_t(r) * KM + k;
            Vec a(ad.begin() + ptrdiff_t(pair) * ID, ad.begin() + ptrdiff_t(pair + 1) * ID);
            round_q8_inplace(a.data(), ID);
            ops::linear_expert_f64(a.data(), ID, dn_f64.data(), eim[pair], HD, dn.data());
            for (int c = 0; c < HD; ++c) want[size_t(r) * HD + c] += ewm[pair] * dn[size_t(c)];
          }
        expect(at + " moe_mmq against float64", y_mmq, want, 5e-5);
        expect(at + " moe_mmq=0 against float64", y_rounds, want, 5e-5);
        expect(at + " moe_mmq vs moe_mmq=0", y_mmq, y_rounds, 5e-5);
        for (const KernelOptions* o : {entry_opts, static_cast<const KernelOptions*>(&legacy_opts)}) {
          TL.opt = o;
          const std::string which = o == entry_opts ? " (moe_mmq)" : " (moe_mmq=0)";
          const int rr = 11;
          expect_bits(at + " R=1 == " + of_pass + which, run_down(rr, 1),
                      Vec(y_rounds.begin() + ptrdiff_t(rr) * HD, y_rounds.begin() + ptrdiff_t(rr + 1) * HD));
          const Vec y8 = run_down(8, 8);
          expect_bits(at + " R=8 == " + of_pass + which, y8,
                      Vec(y_rounds.begin() + ptrdiff_t(8) * HD, y_rounds.begin() + ptrdiff_t(16) * HD));
        }
        TL.opt = entry_opts;
        cudaFree(const_cast<uint8_t*>(wdn.blk.data));
        cudaFree(const_cast<uint16_t*>(wdn.blk.scales));
      }
      cudaFree(d_ad);
      cudaFree(d_yd);
      cudaFree(dbuf);
      cudaFree(sd.down_buf);
    }
    // bf16 experts at these widths, against float64: a round's lanes over several 256-value steps and 1024-value
    // tiles (1 and 8 rows, float32 inputs; the rows each row's alone) and a prefill pass of RM rows on tensor cores
    // (moe_bf16_pass, bf16 inputs)
    {
      Vec gu = randv(size_t(EM) * 2 * IM * HM, 0.05), dn = randv(size_t(EM) * HM * IM, 0.05);
      round_bf16(gu);
      round_bf16(dn);
      ExpertMat wgu{}, wdn{};
      wgu.n_experts = wdn.n_experts = EM;
      wgu.N = 2 * IM;
      wdn.N = HM;
      wgu.w = up_bf16(gu);
      wdn.w = up_bf16(dn);
      // float64 of rows [r0, r0 + n): the activations of their pairs (inputs rounded to bf16 where a16), and the down
      // GEMM's weighted sum of activations `act` of those pairs (rounded likewise)
      auto act_ref = [&](int r0, int n, bool a16) {
        Vec act(size_t(n) * KM * IM), g(size_t(2) * IM);
        for (int p = 0; p < n * KM; ++p) {
          const int r = r0 + p / KM;
          Vec xr(xm.begin() + ptrdiff_t(r) * HM, xm.begin() + ptrdiff_t(r + 1) * HM);
          if (a16) round_bf16(xr);
          ops::linear_expert_f64(xr.data(), HM, gu.data(), eim[size_t(r) * KM + p % KM], 2 * IM, g.data());
          for (int i = 0; i < IM; ++i) act[size_t(p) * IM + i] = ops::situ(g[i], g[IM + i], beta, lb);
        }
        return act;
      };
      auto out_ref = [&](int r0, int n, bool a16, Vec act) {
        if (a16) round_bf16(act);
        Vec out(size_t(n) * HM, 0.0), y(static_cast<size_t>(HM));
        for (int p = 0; p < n * KM; ++p) {
          const int slot = r0 * KM + p;
          ops::linear_expert_f64(act.data() + size_t(p) * IM, IM, dn.data(), eim[size_t(slot)], HM, y.data());
          for (int c = 0; c < HM; ++c) out[size_t(p / KM) * HM + c] += ewm[size_t(slot)] * y[c];
        }
        return out;
      };
      const MoeAct act{FLYX_MOE_SITU, beta, lb};
      const std::string pass = "moe multispan 2304x1152 bf16, a pass of " + std::to_string(RM) + " rows: ";
      moe_gate_up(dxm, HM, wgu, deim, RM, KM, IM, HM, act, true, d_act_m, IM, &sm, TL);
      moe_down(d_act_m, IM, wdn, deim, dewm, RM, KM, HM, IM, d_y_m, HM, false, &sm, TL);
      const Vec act_m = down(d_act_m, size_t(RM) * KM * IM);
      expect(pass + "SiTU", act_m, act_ref(0, RM, true), 3e-5);
      // the down GEMM on its own inputs: float64's activations may round to another bf16 than the kernels' do
      expect(pass + "down", down(d_y_m, size_t(RM) * HM), out_ref(0, RM, true, act_m), 3e-5);
      const int rr = 11, r8 = 8;
      moe_gate_up(dxm + size_t(rr) * HM, HM, wgu, deim + size_t(rr) * KM, 1, KM, IM, HM, act, true, d_act_1, IM, &sm,
                  TL);
      moe_down(d_act_1, IM, wdn, deim + size_t(rr) * KM, dewm + size_t(rr) * KM, 1, KM, HM, IM, d_y_1, HM, false, &sm,
               TL);
      moe_gate_up(dxm + size_t(r8) * HM, HM, wgu, deim + size_t(r8) * KM, 8, KM, IM, HM, act, true, d_act_8, IM, &sm,
                  TL);
      moe_down(d_act_8, IM, wdn, deim + size_t(r8) * KM, dewm + size_t(r8) * KM, 8, KM, HM, IM, d_y_8, HM, false, &sm,
               TL);
      const Vec y1 = down(d_y_1, size_t(HM)), y8 = down(d_y_8, size_t(8) * HM);
      expect("moe multispan 2304x1152 bf16 R=1 vs float64 on float32 inputs", y1,
             out_ref(rr, 1, false, act_ref(rr, 1, false)), 3e-5);
      expect("moe multispan 2304x1152 bf16 R=8 vs float64 on float32 inputs", y8,
             out_ref(r8, 8, false, act_ref(r8, 8, false)), 3e-5);
      expect_bits("moe multispan 2304x1152 bf16 R=8 == R=1",
                  Vec(y8.begin() + ptrdiff_t(rr - r8) * HM, y8.begin() + ptrdiff_t(rr - r8 + 1) * HM), y1);
      cudaFree(const_cast<bf16*>(wgu.w));
      cudaFree(const_cast<bf16*>(wdn.w));
    }
    cudaFree(dxm);
    cudaFree(deim);
    cudaFree(dewm);
    cudaFree(sm.pairs);
    cudaFree(sm.tasks);
    cudaFree(sm.n_tasks);
    cudaFree(sm.down_buf);
    cudaFree(sbuf);
    cudaFree(d_act_m);
    cudaFree(d_y_m);
    cudaFree(d_act_1);
    cudaFree(d_y_1);
    cudaFree(d_act_8);
    cudaFree(d_y_8);
  }

  // (e) The grouping by expert with more experts and more (row, expert) pairs than k_moe_group_tasks has threads
  // (each thread scans a run of experts; pairs go round in several passes), and experts with more pairs than a tile
  // holds: every row of a 70-row launch equals the row alone, through gate|up and down.
  {
    const int RG = 70, EG = 300, KG = 4, HG = 128, IG = 64;
    seed("inkling2_moe_grouping", RG, EG, KG, HG, IG);
    Vec xg = randv(size_t(RG) * HG, 0.5);
    Vec rlg = randv(size_t(RG) * EG, 1.0);
    for (int r = 0; r < RG; ++r)  // a few hot experts, so some hold more pairs than a tile of 4 or 8
      for (int e = 0; e < 3; ++e) rlg[size_t(r) * EG + e] += 3.0;
    std::vector<int> eig(size_t(RG) * KG);
    Vec ewg(size_t(RG) * KG);
    for (int r = 0; r < RG; ++r)
      ops::moe_route(&rlg[size_t(r) * EG], nullptr, EG, KG, true, true, 1e-20, 1.0, &eig[size_t(r) * KG],
                     &ewg[size_t(r) * KG]);
    float* dxg = up(xg);
    int* deig = dev<int>(eig.size());
    CK(cuda_copy(deig, eig.data(), eig.size() * 4, cudaMemcpyHostToDevice));
    float* dewg = up(ewg);
    MoeScratch sg{};
    sg.pairs = dev<int>(size_t(RG) * KG);
    sg.tasks = dev<MoeTask>(size_t(RG) * KG);
    sg.n_tasks = dev<int>(1);
    sg.down_buf = dev<float>(size_t(RG) * KG * HG);
    sg.stage_elems = std::max(size_t(RG) * HG, size_t(RG) * KG * IG);
    const size_t qa = (sg.stage_elems + 255) / 256 * 256;
    const size_t qd = (((sg.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
    const size_t qs = (((sg.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
    uint8_t* sbuf = dev<uint8_t>(std::max(sg.stage_elems * sizeof(bf16), qa + qd + qs));
    sg.q8_a = reinterpret_cast<int8_t*>(sbuf);
    sg.q8_d = reinterpret_cast<float*>(sbuf + qa);
    sg.q8_s = reinterpret_cast<float*>(sbuf + qa + qd);
    sg.bf16_a = reinterpret_cast<bf16*>(sbuf);
    sg.chunk_rows = RG;
    sg.max_experts = EG;
    sg.max_top_k = KG;
    float* d_act_g = dev<float>(size_t(RG) * KG * IG);
    float* d_y_g = dev<float>(size_t(RG) * HG);
    float* d_act_1 = dev<float>(size_t(KG) * IG);
    float* d_y_1 = dev<float>(size_t(HG));
    const BlockType& qbt = block_type(FLYX_DT_GGML_Q8_0);
    for (int packed : {1, 0}) {
      ExpertMat wgu{}, wdn{};
      wgu.n_experts = wdn.n_experts = EG;
      wgu.N = 2 * IG;
      wdn.N = HG;
      if (packed) {
        wgu.blk = up_blocks(FLYX_DT_GGML_Q8_0, random_blocks(qbt, size_t(EG) * 2 * IG * (HG / 32)), EG * 2 * IG);
        wdn.blk = up_blocks(FLYX_DT_GGML_Q8_0, random_blocks(qbt, size_t(EG) * HG * (IG / 32)), EG * HG);
        wgu.blk.q8 = wdn.blk.q8 = true;
      } else {
        Vec gu = randv(size_t(EG) * 2 * IG * HG, 0.1), dn = randv(size_t(EG) * HG * IG, 0.1);
        round_bf16(gu);
        round_bf16(dn);
        wgu.w = up_bf16(gu);
        wdn.w = up_bf16(dn);
      }
      const char* name = packed ? "Q8_0" : "bf16";
      // The pass of 70 rows on GGML blocks: the prompt kernel (moe_mmq) within tolerance of the 16-row kernel with the
      // rounds' bits (moe_mmq=0), which the rows alone are held to.
      const int mmq_grouped = moe_gate_up(dxg, HG, wgu, deig, RG, KG, IG, HG, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                                          d_act_g, IG, &sg, TL);
      moe_down(d_act_g, IG, wdn, deig, dewg, RG, KG, HG, IG, d_y_g, HG, false, &sg, TL, nullptr, mmq_grouped);
      const Vec yg_mmq = down(d_y_g, size_t(RG) * HG);
      const KernelOptions* entry_opts = TL.opt;
      KernelOptions legacy_opts = opts(TL);
      legacy_opts.moe_mmq = false;
      TL.opt = &legacy_opts;
      const int grouped = moe_gate_up(dxg, HG, wgu, deig, RG, KG, IG, HG, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                                      d_act_g, IG, &sg, TL);
      moe_down(d_act_g, IG, wdn, deig, dewg, RG, KG, HG, IG, d_y_g, HG, false, &sg, TL, nullptr, grouped);
      TL.opt = entry_opts;
      const Vec yg = down(d_y_g, size_t(RG) * HG);
      expect(std::string("moe grouping of 300 experts moe_mmq vs moe_mmq=0 ") + name, yg_mmq, yg, 5e-5);
      bool same = true;
      if (packed) {  // Q8_0: each row alone
        for (int rr : {0, 1, 33, 68, 69}) {
          moe_gate_up(dxg + size_t(rr) * HG, HG, wgu, deig + size_t(rr) * KG, 1, KG, IG, HG,
                      MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_1, IG, &sg, TL);
          moe_down(d_act_1, IG, wdn, deig + size_t(rr) * KG, dewg + size_t(rr) * KG, 1, KG, HG, IG, d_y_1, HG, false,
                   &sg, TL);
          const Vec y1 = down(d_y_1, size_t(HG));
          same &= std::memcmp(y1.data(), yg.data() + size_t(rr) * HG, size_t(HG) * sizeof(double)) == 0;
        }
      } else {  // bf16 experts: a prefill pass's rows (bf16 tensor cores) the same in two passes of 35
        for (int p0 : {0, 35}) {
          const int gp = moe_gate_up(dxg + size_t(p0) * HG, HG, wgu, deig + size_t(p0) * KG, 35, KG, IG, HG,
                                     MoeAct{FLYX_MOE_SITU, beta, lb}, true, d_act_g, IG, &sg, TL);
          moe_down(d_act_g, IG, wdn, deig + size_t(p0) * KG, dewg + size_t(p0) * KG, 35, KG, HG, IG, d_y_g, HG, false,
                   &sg, TL, nullptr, gp);
          const Vec yp = down(d_y_g, size_t(35) * HG);
          same &= std::memcmp(yp.data(), yg.data() + size_t(p0) * HG, size_t(35) * HG * sizeof(double)) == 0;
        }
      }
      std::printf("  %-4s moe grouping of %d experts, %d pairs: rows %s == R=%d (%s)\n", same ? "ok" : "FAIL", EG,
                  RG * KG, packed ? "alone" : "in passes of 35", RG, name);
      if (!same) ++g_fail;
      if (packed) {
        cudaFree(const_cast<uint8_t*>(wgu.blk.data));
        cudaFree(const_cast<uint16_t*>(wgu.blk.scales));
        cudaFree(const_cast<uint8_t*>(wdn.blk.data));
        cudaFree(const_cast<uint16_t*>(wdn.blk.scales));
      } else {
        cudaFree(const_cast<bf16*>(wgu.w));
        cudaFree(const_cast<bf16*>(wdn.w));
      }
    }
    cudaFree(dxg);
    cudaFree(deig);
    cudaFree(dewg);
    cudaFree(sg.pairs);
    cudaFree(sg.tasks);
    cudaFree(sg.n_tasks);
    cudaFree(sg.down_buf);
    cudaFree(sbuf);
    cudaFree(d_act_g);
    cudaFree(d_y_g);
    cudaFree(d_act_1);
    cudaFree(d_y_1);
  }

  cudaFree(d_x);
  cudaFree(d_eidx);
  cudaFree(d_ew);
  cudaFree(msc.pairs);
  cudaFree(msc.tasks);
  cudaFree(msc.n_tasks);
  cudaFree(msc.down_buf);
  cudaFree(msc_stage);
}

// The FP4 input quantizers of NVFP4 experts (moe_quant_a4, moe_quant_a4_bf16, moe_quant_a4_4over6) against the host's
// rounding on every block they launch, round-to-nearest-even ties and negative zeros among the values; and option
// moe_q8_fast (the Q8_0 prompt MMQ tile and the float4 weighted sum: the default kernels' bits) on shapes whose columns
// end inside a tile, experts with more than one 64-row task, gate|up fused and raw, down assigning and accumulating.
namespace {

// The values of rows in planes of `terms` FP4 terms (moe_a4_fast_bytes).
Vec a4_values(const std::vector<uint8_t>& planes, int rows, int K, int terms) {
  const size_t codes = size_t(terms) * rows * (K / 2), scales = size_t(terms) * rows * (K / 16);
  const size_t s_at = (codes + 255) / 256 * 256, inv_at = s_at + (scales + 255) / 256 * 256;
  Vec out(size_t(rows) * K);
  for (int r = 0; r < rows; ++r) {
    float inv = 0.f;
    std::memcpy(&inv, planes.data() + inv_at + size_t(r) * sizeof(float), sizeof(float));
    for (int k = 0; k < K; ++k) {
      double v[2] = {0.0, 0.0};
      for (int t = 0; t < terms; ++t) {
        const size_t row = size_t(t) * rows + r;
        const uint8_t byte = planes[row * (K / 2) + k / 2];
        v[t] = ops::e2m1_to_double((k & 1) ? (byte >> 4) : (byte & 0xFu)) *
               ops::e4m3_to_double(planes[s_at + row * (K / 16) + k / 16]);
      }
      out[size_t(r) * K + k] = (terms == 1 ? v[0] : v[0] + v[1]) * double(inv);
    }
  }
  return out;
}

// The planes a quantizer leaves for float32 or bf16 rows: two terms (moe_quant_a4, moe_quant_a4_bf16) or 4over6's one.
template <typename T>
std::vector<uint8_t> a4_planes(const T* x, int ldx, int rows, int K, int terms, const Launch& L) {
  std::vector<uint8_t> out(moe_a4_fast_bytes(rows, K, terms));
  uint8_t* planes = dev<uint8_t>(out.size());
  CK(cudaMemset(planes, 0xFF, out.size()));
  if (terms == 1) moe_quant_a4_4over6(x, ldx, rows, K, planes, L);
  else if constexpr (std::is_same_v<T, float>) moe_quant_a4(x, ldx, rows, K, planes, L);
  else moe_quant_a4_bf16(x, ldx, rows, K, planes, L);
  CK(cuda_copy(out.data(), planes, out.size(), cudaMemcpyDeviceToHost));
  cudaFree(planes);
  return out;
}

// Both roundings of one shape: the host's values, no zero coded as -0, a bf16 row's planes its float32 values'.
void a4_quantizers_case(int K, int rows, int pad, const Launch& L) {
  seed("moe_quant_a4", K, rows, pad);
  const int ldx = K + pad;
  Vec x = randv(size_t(rows) * ldx, 1.0);
  // Row 0: a block of exact e2m1 ties under a unit scale (the row's amax 6 * 448 gives g = 1, the block's amax 6 its
  // scale 1), tiny negatives that round to -0, and a zero block; row 2: all zeros.
  const double ties[16] = {0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75,
                           2.5,  -2.5,  3.5,  -3.5,  5.0,  -5.0,  6.0,  -1e-3};
  std::copy(ties, ties + 16, x.begin());
  for (int k = 16; k < 32; ++k) x[size_t(k)] = -1e-6 * (k - 15);
  std::fill(x.begin() + 32, x.begin() + 48, 0.0);
  x[48] = 6.0 * 448.0;
  if (rows > 2) std::fill_n(x.begin() + 2 * ptrdiff_t(ldx), K, 0.0);
  Vec x16 = x;
  round_bf16(x16);
  float *dx = up(x), *dx16f = up(x16);
  bf16* dx16 = up_bf16(x16);
  for (int terms : {1, 2}) {
    const std::string tag = "moe_quant_a4" + std::string(terms == 1 ? "_4over6" : "") + " K=" + std::to_string(K) +
                            " rows=" + std::to_string(rows) + " pad=" + std::to_string(pad);
    Vec want(size_t(rows) * K);
    for (int r = 0; r < rows; ++r) {
      double* row = want.data() + size_t(r) * K;
      std::copy_n(x.begin() + ptrdiff_t(r) * ldx, K, row);
      if (terms == 1) ops::round_nvfp4_4over6(row, K);
      else ops::round_nvfp4_terms(row, K, terms);
    }
    const std::vector<uint8_t> planes = a4_planes(dx, ldx, rows, K, terms, L);
    const bool host = a4_values(planes, rows, K, terms) == want;
    const bool plus0 = std::none_of(planes.begin(), planes.begin() + ptrdiff_t(terms) * rows * (K / 2),
                                    [](uint8_t c) { return (c & 15) == 8 || (c >> 4) == 8; });
    const bool same16 = a4_planes(dx16, ldx, rows, K, terms, L) == a4_planes(dx16f, ldx, rows, K, terms, L);
    if (!host || !plus0 || !same16)
      std::printf("  FAIL %s:%s%s%s\n", tag.c_str(), host ? "" : " not the host's rounding", plus0 ? "" : " a -0 code",
                  same16 ? "" : " bf16 rows' planes not their float32 values'");
    g_fail += !host + !plus0 + !same16;
  }
  for (void* p : {(void*)dx, (void*)dx16f, (void*)dx16}) cudaFree(p);
}

// A shared expert's gate and up GEMM on the rows stage_x_both stages: moe_quant_a4_4over6_i8's per-row INT8 rows in
// L.scratch, then gemm_blocks_i8_row_staged, give gemm_blocks' bits on the same float32 rows (its float32 -> per-row
// INT8 path), added to y or not.  Against float64: those 8-bit rows times the Q8_0 weights' per-row INT8 form, as
// i8_row_repack_w_q8_0 rounds it (d = max |s_b|, each code rn(q * rn(s_b * rn(1 / d))), float32 steps).
void i8_staged_case(int rows, int N, int K, const Launch& base) {
  const std::string tag = "rows=" + std::to_string(rows) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
  seed("gemm_blocks_i8_row_staged", rows, N, K);
  Vec x = randv(size_t(rows) * K, 1.0);
  std::fill_n(x.begin() + ptrdiff_t(rows / 2) * K, K, 0.0);  // a zero row: its scale 0, every code 0
  const Vec y0 = randv(size_t(rows) * N, 1.0);
  const std::vector<float> y0f(y0.begin(), y0.end());
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  const BlockLayout bl = blocks_layout(bt.dtype);
  const size_t nb = size_t(N) * (K / 32);
  const std::vector<uint8_t> raw = random_blocks(bt, nb);
  std::vector<uint8_t> codes(nb * bl.stride);
  std::vector<uint16_t> scales(nb * bl.scales);
  blocks_pack(bt.dtype, raw.data(), nb, codes.data(), scales.data());
  std::vector<int8_t> wq(size_t(N) * K);
  Vec wd(static_cast<size_t>(N));
  for (int n = 0; n < N; ++n) {
    const uint16_t* s = scales.data() + size_t(n) * (K / 32);
    float d = 0.f;
    for (int b = 0; b < K / 32; ++b) d = std::max(d, std::fabs(float(from_f16(s[b]))));
    const float inv = d > 0.f ? 1.f / d : 0.f;
    wd[size_t(n)] = d;
    for (int k = 0; k < K; ++k) {
      const float r = float(from_f16(s[k / 32])) * inv;
      const float v = float(int8_t(codes[size_t(n) * K + k])) * r;
      wq[size_t(n) * K + k] = int8_t(std::clamp(int(std::nearbyint(v)), -128, 127));
    }
  }
  float* dx = up(x);
  uint8_t* dw = dev<uint8_t>(codes.size());
  uint16_t* dws = dev<uint16_t>(scales.size());
  CK(cuda_copy(dw, codes.data(), codes.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dws, scales.data(), scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  BlockMat W{};
  W.data = dw;
  W.scales = dws;
  W.rows = N;
  W.dtype = FLYX_DT_GGML_Q8_0;
  W.q8 = true;
  const size_t sc_bytes = scratch_bytes(rows, K);
  void* sc_mem = dev<uint8_t>(sc_bytes);
  Scratch sc = scratch_in(sc_mem, sc_bytes, rows, K);
  KernelOptions ko = opts(base);
  ko.q8_tma = true;
  ko.i8_row = 2;  // the default leaves layers under 2,048 columns or K to the Q8_0 kernels
  Launch L = base;
  L.opt = &ko;
  L.scratch = &sc;
  uint8_t* planes = dev<uint8_t>(moe_a4_fast_bytes(rows, K, 1));
  float *y_ref = dev<float>(y0f.size()), *y = dev<float>(y0f.size());
  const auto flag = [](bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    g_fail += !ok;
  };
  flag(gemm_blocks_i8_row_f32_takes(W, K, rows, L), "gemm_blocks takes its per-row INT8 path " + tag);
  // float64's sums over K of the rows' codes times the weights' (one quantization: the same bytes every time)
  moe_quant_a4_4over6_i8(dx, K, rows, K, planes, sc.q8, sc.row_scale, L);
  CK(cudaDeviceSynchronize());
  std::vector<int8_t> xq(size_t(rows) * K);
  std::vector<float> xs(static_cast<size_t>(rows));
  CK(cuda_copy(xq.data(), sc.q8, xq.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(xs.data(), sc.row_scale, xs.size() * sizeof(float), cudaMemcpyDeviceToHost));
  Vec dots(y0f.size());
  for (int r = 0; r < rows; ++r)
    for (int n = 0; n < N; ++n) {
      const int8_t *a = xq.data() + size_t(r) * K, *w = wq.data() + size_t(n) * K;
      int64_t sum = 0;
      for (int k = 0; k < K; ++k) sum += int32_t(a[k]) * int32_t(w[k]);
      dots[size_t(r) * N + n] = double(sum) * double(xs[size_t(r)]) * wd[size_t(n)];
    }
  for (bool acc : {false, true}) {
    for (float* p : {y_ref, y}) CK(cuda_copy(p, y0f.data(), y0f.size() * sizeof(float), cudaMemcpyHostToDevice));
    gemm_blocks(dx, K, W, K, y_ref, N, rows, acc, L);
    // the rows gemm_blocks left in L.scratch overwritten: the staged GEMM reads the quantizer's alone
    CK(cudaMemset(sc.q8, 0x5a, xq.size()));
    CK(cudaMemset(sc.row_scale, 0x5a, xs.size() * sizeof(float)));
    moe_quant_a4_4over6_i8(dx, K, rows, K, planes, sc.q8, sc.row_scale, L);
    gemm_blocks_i8_row_staged(W, K, y, N, rows, acc, L);
    const Vec got = down(y, y0f.size());
    Vec want = dots;
    if (acc)
      for (size_t i = 0; i < want.size(); ++i) want[i] += double(y0f[i]);
    const std::string how = (acc ? " added to y " : " ") + tag;
    expect_bits("on moe_quant_a4_4over6_i8's rows == gemm_blocks" + how, got, down(y_ref, y0f.size()));
    expect("gemm_blocks_i8_row_staged vs float64" + how, got, want, 1e-5);
  }
  for (void* p : {(void*)dx, (void*)dw, (void*)dws, sc_mem, (void*)planes, (void*)y_ref, (void*)y}) cudaFree(p);
}

// gemm_blocks' per-row INT8 GEMM from 512 rows on W's per-row form whole, a slice of 512 or of 256 of W's rows at a
// time (the last one short) and, where the room holds fewer, on W's codes converted in the GEMM's registers: the same
// bits, onto y or not (the room capped as a target's bounds cap it, Scratch::pass_f32_tail_bytes).
void i8_slice_case(int rows, int N, int K, const Launch& base) {
  const std::string tag = "rows=" + std::to_string(rows) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
  seed("gemm_blocks_i8_row_slices", rows, N, K);
  float* dx = up(randv(size_t(rows) * K, 1.0));
  const std::vector<float> y0 = [&] {
    const Vec v = randv(size_t(rows) * N, 1.0);
    return std::vector<float>(v.begin(), v.end());
  }();
  const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
  const BlockLayout bl = blocks_layout(bt.dtype);
  const size_t nb = size_t(N) * (K / 32);
  const std::vector<uint8_t> raw = random_blocks(bt, nb);
  std::vector<uint8_t> codes(nb * bl.stride);
  std::vector<uint16_t> scales(nb * bl.scales);
  blocks_pack(bt.dtype, raw.data(), nb, codes.data(), scales.data());
  uint8_t* dw = dev<uint8_t>(codes.size());
  uint16_t* dws = dev<uint16_t>(scales.size());
  CK(cuda_copy(dw, codes.data(), codes.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dws, scales.data(), scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  BlockMat W{};
  W.data = dw;
  W.scales = dws;
  W.rows = N;
  W.dtype = FLYX_DT_GGML_Q8_0;
  W.q8 = true;
  const int k_room = 8 * K;  // a scratch laid out for 8 K: its room holds W's per-row form whole
  const size_t sc_bytes = scratch_bytes(rows, k_room);
  void* sc_mem = dev<uint8_t>(sc_bytes);
  Scratch sc = scratch_in(sc_mem, sc_bytes, rows, k_room);
  KernelOptions ko = opts(base);
  ko.q8_tma = true;
  ko.i8_row = 2;  // the default leaves layers under 2,048 columns or K to the Q8_0 kernels
  Launch L = base;
  L.opt = &ko;
  L.scratch = &sc;
  float* y = dev<float>(y0.size());
  const auto room = [&](size_t n) { return (n * size_t(K) + 255) / 256 * 256 + (n * sizeof(float) + 255) / 256 * 256; };
  for (bool acc : {false, true}) {
    Vec whole;
    for (const size_t cap : {room(size_t(N)), room(512), room(256), room(256) - 1}) {
      sc.pass_f32_tail_bytes = cap;
      const std::string how = (acc ? " added to y, room " : " room ") + std::to_string(cap) + " " + tag;
      if (!gemm_blocks_i8_row_f32_takes(W, K, rows, L)) {
        std::printf("  FAIL gemm_blocks does not take its per-row INT8 path%s\n", how.c_str());
        ++g_fail;
        continue;
      }
      CK(cuda_copy(y, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice));
      gemm_blocks(dx, K, W, K, y, N, rows, acc, L);
      const Vec got = down(y, y0.size());
      if (whole.empty())
        whole = got;
      else
        expect_bits("gemm_blocks' per-row INT8 GEMM == on W's per-row form whole," + how, got, whole);
    }
  }
  for (void* p : {(void*)dx, (void*)dw, (void*)dws, sc_mem, (void*)y}) cudaFree(p);
}

// moe_quant_a4_4over6_i8, both roundings of x from one read: its planes moe_quant_a4_4over6's and its per-row INT8 rows
// and scales i8_row_quant_f32's, byte for byte, with ties, a negative zero, a zero row, an infinity and NaNs (among
// finite values, and a row of them alone) in the rows.
void a4_i8_case(int K, int rows, int pad, const Launch& L) {
  seed("moe_quant_a4_4over6_i8", K, rows, pad);
  const int ldx = K + pad;
  Vec x = randv(size_t(rows) * ldx, 1.0);
  const double ties[8] = {0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 6.0 * 448.0, -0.0};
  std::copy(ties, ties + 8, x.begin());
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  if (rows > 1) x[size_t(ldx) + 3] = nan;
  if (rows > 2) std::fill_n(x.begin() + 2 * ptrdiff_t(ldx), K, 0.0);
  if (rows > 3) x[3 * size_t(ldx) + size_t(K / 2)] = -inf;
  if (rows > 4) std::fill_n(x.begin() + 4 * ptrdiff_t(ldx), K, nan);
  float* dx = up(x);
  const size_t bytes = moe_a4_fast_bytes(rows, K, 1), codes = size_t(rows) * K;
  uint8_t *planes = dev<uint8_t>(bytes), *planes_ref = dev<uint8_t>(bytes);
  int8_t *q8 = dev<int8_t>(codes), *q8_ref = dev<int8_t>(codes);
  float *scale = dev<float>(size_t(rows)), *scale_ref = dev<float>(size_t(rows));
  moe_quant_a4_4over6(dx, ldx, rows, K, planes_ref, L);
  for (int r = 0; r < rows; ++r)
    i8_row_quant_f32(dx + size_t(r) * ldx, 1, K, q8_ref + size_t(r) * K, scale_ref + r, L.st);
  moe_quant_a4_4over6_i8(dx, ldx, rows, K, planes, q8, scale, L);
  CK(cudaDeviceSynchronize());
  const auto same = [](const void* a, const void* b, size_t n) {
    std::vector<uint8_t> ha(n), hb(n);
    CK(cuda_copy(ha.data(), a, n, cudaMemcpyDeviceToHost));
    CK(cuda_copy(hb.data(), b, n, cudaMemcpyDeviceToHost));
    return ha == hb;
  };
  const bool p_ok = same(planes, planes_ref, bytes), q_ok = same(q8, q8_ref, codes),
             s_ok = same(scale, scale_ref, size_t(rows) * sizeof(float));
  if (!p_ok || !q_ok || !s_ok)
    std::printf("  FAIL moe_quant_a4_4over6_i8 K=%d rows=%d pad=%d:%s%s%s\n", K, rows, pad,
                p_ok ? "" : " planes not moe_quant_a4_4over6's", q_ok ? "" : " codes not i8_row_quant_f32's",
                s_ok ? "" : " row scales not i8_row_quant_f32's");
  g_fail += !p_ok + !q_ok + !s_ok;
  for (void* p : {(void*)dx, (void*)planes, (void*)planes_ref, (void*)q8, (void*)q8_ref, (void*)scale, (void*)scale_ref})
    cudaFree(p);
}

// moe_group_pairs, a prompt pass's routed pairs grouped into tasks of bm pairs by one block and (where
// moe_group_cluster_takes E) by a cluster of blocks: from both, the host's tasks (each expert's tiles in ascending
// expert order) and each expert's range holding exactly the pairs routed to it (first >= 0: a bank's experts
// [first, first + E) of E_all); a cluster moe_group_cluster_takes refuses, refused.  A quarter of the pairs on three
// hot experts, as a prompt's skew gives them.
bool group_pairs_case(int M, int E, int bm, int first, int E_all) {
  seed("moe_group_pairs", M, E, bm, first, E_all);
  std::vector<int> ids(static_cast<size_t>(M));
  for (int& e : ids) e = rng() % 4 == 0 ? int(rng() % 3) : int(rng() % unsigned(E_all));
  const int lo = std::max(first, 0);
  std::vector<std::vector<int>> of(static_cast<size_t>(E));
  for (int i = 0; i < M; ++i)
    if (unsigned(ids[size_t(i)] - lo) < unsigned(E)) of[size_t(ids[size_t(i)] - lo)].push_back(i);
  std::vector<MoeTask> want;
  std::vector<int> base(static_cast<size_t>(E));
  for (int e = 0, p = 0; e < E; p += int(of[size_t(e)].size()), ++e) {
    base[size_t(e)] = p;
    const int c = int(of[size_t(e)].size());
    for (int off = 0; off < c; off += bm) want.push_back(MoeTask{e, p + off, std::min(bm, c - off)});
  }
  int* d_ids = dev<int>(size_t(M));
  CK(cuda_copy(d_ids, ids.data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice));
  MoeScratch sc{};
  sc.pairs = dev<int>(size_t(M));
  sc.tasks = dev<MoeTask>(want.size() + 1);
  sc.n_tasks = dev<int>(1);
  bool ok = true;
  for (bool cluster : {false, true}) {
    if (cluster && !moe_group_cluster_takes(E)) {
      bool refused = false;
      try {
        moe_group_pairs(d_ids, M, E, bm, first, &sc, 0, true);
      } catch (const std::logic_error&) {
        refused = true;
      }
      if (!refused)
        std::printf("  FAIL moe_group_pairs (cluster) E=%d: launched where moe_group_cluster_takes refuses it\n", E);
      ok = ok && refused;
      continue;
    }
    CK(cudaMemset(sc.pairs, 0xff, size_t(M) * sizeof(int)));
    CK(cudaMemset(sc.tasks, 0xff, (want.size() + 1) * sizeof(MoeTask)));
    CK(cudaMemset(sc.n_tasks, 0xff, sizeof(int)));
    moe_group_pairs(d_ids, M, E, bm, first, &sc, 0, cluster);
    CK(cudaDeviceSynchronize());
    int n = -1;
    std::vector<MoeTask> got(want.size());
    std::vector<int> pairs(static_cast<size_t>(M));
    CK(cuda_copy(&n, sc.n_tasks, sizeof(int), cudaMemcpyDeviceToHost));
    CK(cuda_copy(got.data(), sc.tasks, got.size() * sizeof(MoeTask), cudaMemcpyDeviceToHost));
    CK(cuda_copy(pairs.data(), sc.pairs, size_t(M) * sizeof(int), cudaMemcpyDeviceToHost));
    bool same = n == int(want.size());
    for (size_t t = 0; same && t < want.size(); ++t)
      same = got[t].expert == want[t].expert && got[t].p0 == want[t].p0 && got[t].nb == want[t].nb;
    for (int e = 0; same && e < E; ++e) {
      const std::vector<int>& mine = of[size_t(e)];
      std::vector<int> range(pairs.begin() + base[size_t(e)], pairs.begin() + base[size_t(e)] + ptrdiff_t(mine.size()));
      std::sort(range.begin(), range.end());
      same = range == mine;
    }
    if (!same)
      std::printf("  FAIL moe_group_pairs (%s) M=%d E=%d bm=%d first=%d: not the host's tasks and pairs\n",
                  cluster ? "cluster" : "one block", M, E, bm, first);
    ok = ok && same;
  }
  for (void* p : {(void*)d_ids, (void*)sc.pairs, (void*)sc.tasks, (void*)sc.n_tasks}) cudaFree(p);
  return ok;
}

// GGML block experts over K past 4,096 (gate|up on rows of 6,144 values), in a pass of 40 rows under moe_mmq=0: the
// wide kernel where the device's shared memory holds a task's 16 rows of all of K (moe_blocks_impl.cuh moe_wide_room:
// H100's and B200's, not a 99 KB GPU's), the 16-row MMA kernel elsewhere, the rounds' bits either way.  The pass's
// activations against float64 on the same 8-bit rows, and bit for bit against each row alone (a round's kernels).
void moe_wide_long_k_case(int dt) {
  constexpr int R = 40, E = 4, top_k = 2, H = 6144, I = 256;
  const float beta = 6.f, lb = 8.f;
  const BlockType& bt = block_type(dt);
  const std::string tag = std::string(bt.name) + " K=" + std::to_string(H) + " R=" + std::to_string(R);
  seed("moe_wide_long_k", dt, R, E, top_k, H, I);
  const Vec x = randv(size_t(R) * H, 0.5), logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, true, true, 1e-20, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  const std::vector<uint8_t> raw = random_blocks(bt, size_t(E) * 2 * I * (H / flyx_block_values(dt)));
  ExpertMat w{};
  w.n_experts = E;
  w.N = 2 * I;
  w.blk = up_blocks(dt, raw, E * 2 * I);
  w.blk.q8 = true;
  float* dx = up(x);
  int* deidx = dev<int>(eidx.size());
  CK(cuda_copy(deidx, eidx.data(), eidx.size() * 4, cudaMemcpyHostToDevice));
  MoeScratch sm{};
  sm.pairs = dev<int>(size_t(R) * top_k);
  sm.tasks = dev<MoeTask>(size_t(R) * top_k);
  sm.n_tasks = dev<int>(1);
  sm.down_buf = dev<float>(size_t(R) * top_k * std::max(H, 2 * I));
  sm.stage_elems = std::max(size_t(R) * H, size_t(R) * top_k * I);
  const size_t qa = (sm.stage_elems + 255) / 256 * 256;
  const size_t qd = (((sm.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
  const size_t qs = (((sm.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
  uint8_t* sbuf = dev<uint8_t>(std::max(sm.stage_elems * sizeof(bf16), qa + qd + qs));
  sm.q8_a = reinterpret_cast<int8_t*>(sbuf);
  sm.q8_d = reinterpret_cast<float*>(sbuf + qa);
  sm.q8_s = reinterpret_cast<float*>(sbuf + qa + qd);
  sm.bf16_a = reinterpret_cast<bf16*>(sbuf);
  sm.chunk_rows = R;
  sm.max_experts = E;
  sm.max_top_k = top_k;
  float* d_act = dev<float>(size_t(R) * top_k * I);
  float* d_act1 = dev<float>(size_t(top_k) * I);
  const MoeAct act{FLYX_MOE_SITU, beta, lb};
  const KernelOptions* entry_opts = TL.opt;
  KernelOptions rounds_bits = opts(TL);
  rounds_bits.moe_mmq = false;
  TL.opt = &rounds_bits;
  moe_gate_up(dx, H, w, deidx, R, top_k, I, H, act, true, d_act, I, &sm, TL);
  const Vec got = down(d_act, size_t(R) * top_k * I);
  Vec alone(got.size());
  for (int r = 0; r < R; ++r) {
    moe_gate_up(dx + size_t(r) * H, H, w, deidx + size_t(r) * top_k, 1, top_k, I, H, act, true, d_act1, I, &sm, TL);
    const Vec a1 = down(d_act1, size_t(top_k) * I);
    std::copy(a1.begin(), a1.end(), alone.begin() + ptrdiff_t(r) * top_k * I);
  }
  TL.opt = entry_opts;
  // float64 on the pairs' 8-bit rows, an expert's weights decoded once for the pairs routed to it
  Vec want(got.size()), slab(size_t(2) * I * H), gu(size_t(2) * I);
  for (int e = 0; e < E; ++e) {
    for (size_t i = 0; i < slab.size(); ++i) slab[i] = ops::ggml::value(dt, raw.data(), size_t(e) * slab.size() + i);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < top_k; ++k) {
        if (eidx[size_t(r) * top_k + k] != e) continue;
        Vec xr(x.begin() + ptrdiff_t(r) * H, x.begin() + ptrdiff_t(r + 1) * H);
        round_q8_inplace(xr.data(), H);
        ops::linear_expert_f64(xr.data(), H, slab.data(), 0, 2 * I, gu.data());
        for (int i = 0; i < I; ++i)
          want[(size_t(r) * top_k + k) * I + i] = ops::situ(gu[size_t(i)], gu[size_t(I + i)], beta, lb);
      }
  }
  // the 32 streams' tree over K of 6,144 (the multispan cases' 1.5e-4 at 2,304, a few float32 steps more here)
  expect("moe gate|up moe_mmq=0 against float64 " + tag, got, want, 3e-4);
  expect_bits("moe gate|up moe_mmq=0 pass == each row alone " + tag, got, alone);
  for (void* p : {(void*)dx, (void*)deidx, (void*)sm.pairs, (void*)sm.tasks, (void*)sm.n_tasks, (void*)sm.down_buf,
                  (void*)sbuf, (void*)d_act, (void*)d_act1, (void*)w.blk.data, (void*)w.blk.scales})
    cudaFree(p);
}

}  // namespace

void test_moe_prompt_fast() {
  std::printf("moe prompt-pass fast kernels (same bits as the defaults)\n");
  Launch TL;
  TL.st = 0;
  {
    bool ok = true;
    for (const auto& [M, E, bm, first, E_all] :
         {std::array{131072, 256, 128, -1, 256}, std::array{200000, 256, 128, -1, 256},
          std::array{16800, 300, 64, -1, 300}, std::array{20000, 1100, 128, -1, 1100},
          std::array{4100, 4, 64, 8, 32}, std::array{1100, 128, 64, -1, 128}, std::array{20000, 4090, 128, -1, 4090}})
      ok = group_pairs_case(M, E, bm, first, E_all) && ok;
    std::printf("  %-4s moe_group_pairs: one block's tasks%s the host's, each expert's range its pairs\n",
                ok ? "ok" : "FAIL", moe_group_cluster_takes(4090) ? " and a cluster's" : "");
    g_fail += !ok;
    // 20,000 experts: the cluster's 60,000 counts a block are past any GPU's shared memory (no pass groups that many:
    // a plan takes at most 4,096 experts)
    const bool refused = !moe_group_cluster_takes(20000);
    std::printf("  %-4s moe_group_cluster_takes: no cluster for 20,000 experts\n", refused ? "ok" : "FAIL");
    g_fail += !refused;
  }
  if (moe_w4a4_supported()) {
    KernelOptions fp4 = opts(TL);
    fp4.moe_nvfp4 = 2;
    Launch LF = TL;
    LF.opt = &fp4;
    for (int K : {64,   128,  192,  320,  512,  576,  1024, 1152, 1216, 1536, 1856,
                  2048, 2560, 2624, 3072, 4096, 4160, 4224, 8192, kMoeA4MaxK - 64, kMoeA4MaxK})
      for (int rows : {1, 5, 37})
        for (int pad : {0, 4}) a4_quantizers_case(K, rows, pad, LF);
    std::printf("  moe_quant_a4, moe_quant_a4_4over6 against the host's rounding, float32 and bf16 rows: K 64 to %d\n",
                kMoeA4MaxK);
    for (int K : {64, 512, 1152, 1536, 2048, 2560, 4096, 8192, kMoeA4MaxK})
      for (int rows : {1, 5, 37})
        for (int pad : {0, 4}) a4_i8_case(K, rows, pad, LF);
    std::printf("  moe_quant_a4_4over6_i8: moe_quant_a4_4over6's planes and i8_row_quant_f32's rows, K 64 to %d\n",
                kMoeA4MaxK);
    // a Qwen4-35B-A3B shared expert's gate and up at the fewest rows the path takes (W's codes converted in the GEMM's
    // registers) and at 512 (W repacked); tiles cut in rows, columns and K
    if (gemm_i8_row_tma_supported())
      for (const auto& [rows, N, K] :
           {std::array{17, 1024, 2048}, std::array{512, 1024, 2048}, std::array{777, 1088, 1088}})
        i8_staged_case(rows, N, K, LF);
    if (gemm_i8_row_tma_supported())
      for (const int rows : {512, 777}) i8_slice_case(rows, 1088, 1088, LF);
    {  // outside their contract they throw: no other form takes such rows
      const int K = 512;
      float* d_x = dev<float>(size_t(2) * K);
      uint8_t* planes = dev<uint8_t>(moe_a4_fast_bytes(1, K, kMoeA4Terms));
      int thrown = 0;
      for (const auto& [at, ldx, k] :
           {std::array{0, K, K - 16}, std::array{0, K, 0}, std::array{0, K, -64}, std::array{0, K + 3, K},
            std::array{3, K, K}, std::array{0, kMoeA4MaxK + 64, kMoeA4MaxK + 64}}) {
        try {
          moe_quant_a4(d_x + at, ldx, 1, k, planes, LF);
        } catch (const std::logic_error&) {
          ++thrown;
        }
      }
      std::printf("  %-4s moe_quant_a4 refuses K <= 0, K %% 64, unaligned rows and a K past %d\n",
                  thrown == 6 ? "ok" : "FAIL", kMoeA4MaxK);
      g_fail += thrown != 6;
      cudaFree(d_x);
      cudaFree(planes);
    }

    // Direct W4A4 out16 (SMEM-staged 128-bit streaming epilogue) edge-case bit-exactness: partial last tile
    // (N = 260, 264, 272), non-16B-aligned output base and ld_out % 8 != 0 scalar fallback, both tile_rows 64 and
    // 128 (with nb < 64 early-exit consumer warps participating in both epilogue barriers), flat and grouped (G = 2),
    // and finite FP16 overflow clamping (+/-65504), bit-identical to out16=false rounded once to binary16.  K of whole
    // 128-value stages and one that ends inside a stage (K % 128 == 64), whose grouped rows are also the flat ones'.
    for (const int K4 : {256, 320}) {
      const int E4 = 4, G4 = 2;
      // Same (expert, pair) assignment in tile_rows 64 and 128 so Gate 4 row-count invariance holds bit-for-bit across
      // tile shapes as well as flat vs grouped.
      const std::vector<std::pair<int, int>> tasks128 = {{0, 19}, {1, 64}, {2, 70}, {3, 128}};
      const std::vector<std::pair<int, int>> tasks64 = {{0, 19}, {1, 64}, {2, 37}, {2, 33}, {3, 64}, {3, 64}};
      const int M4 = 281;
      auto align256 = [](size_t v) { return (v + 255) / 256 * 256; };
      auto clamp_f16 = [](float v) { return std::isfinite(v) ? std::fmin(std::fmax(v, -65504.f), 65504.f) : v; };
      seed("moe_w4a4_out16_edges", E4, K4, M4);
      Vec xin = randv(size_t(M4) * K4, 0.8);
      for (int k = 0; k < K4; ++k) xin[size_t(k)] *= 1e5;  // finite FP16 overflow clamp on pair 0
      float* d_xin = up(xin);
      uint8_t* d_a4 = dev<uint8_t>(moe_a4_fast_bytes(M4, K4, kMoeA4Terms));
      moe_quant_a4(d_xin, K4, M4, K4, d_a4, LF);
      // Deterministic non-identity pair permutation across [0, M4).
      std::vector<int> h_pairs(static_cast<size_t>(M4));
      for (int i = 0; i < M4; ++i) h_pairs[size_t(i)] = (i * 53 + 11) % M4;
      int* d_pairs = dev<int>(size_t(M4));
      CK(cuda_copy(d_pairs, h_pairs.data(), size_t(M4) * sizeof(int), cudaMemcpyHostToDevice));
      struct Out16Case {
        int N, ld_out, half_off;
      };
      const Out16Case cases[] = {{260, 260, 0}, {264, 264, 2}, {272, 272, 0}};
      bool all_ok = true;
      for (const Out16Case& cs : cases) {
        const size_t q_e = size_t(cs.N) * (K4 / 2), s_e = size_t(cs.N) * (K4 / 16);
        std::vector<uint8_t> hq(size_t(E4) * q_e), hs(size_t(E4) * s_e);
        std::vector<float> hrs(static_cast<size_t>(E4));
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = uint8_t(rng() & 0xFFu);
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = uint8_t(1u + (rng() % 112u));  // positive finite E4M3
        for (int e = 0; e < E4; ++e) hrs[size_t(e)] = 0.75f + 0.25f * float(e);
        uint8_t* d_q = dev<uint8_t>(hq.size());
        uint8_t* d_s = dev<uint8_t>(hs.size());
        float* d_rs = dev<float>(size_t(E4));
        CK(cuda_copy(d_q, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_rs, hrs.data(), size_t(E4) * sizeof(float), cudaMemcpyHostToDevice));
        ExpertMat w{};
        w.n_experts = E4;
        w.N = cs.N;
        w.q = d_q;
        w.s = d_s;
        w.rs = d_rs;
        const int ng = E4 / G4;
        const size_t g_s_off = align256(size_t(G4) * q_e);
        const size_t g_rs_off = align256(g_s_off + size_t(G4) * s_e);
        const size_t g_bytes = align256(g_rs_off + size_t(G4) * sizeof(float));
        std::vector<uint8_t*> grp_objs(static_cast<size_t>(ng));
        std::vector<const uint8_t*> h_gb(static_cast<size_t>(ng));
        for (int g = 0; g < ng; ++g) {
          grp_objs[size_t(g)] = dev<uint8_t>(g_bytes);
          h_gb[size_t(g)] = grp_objs[size_t(g)];
          const size_t e0 = size_t(g) * G4;
          CK(cuda_copy(grp_objs[size_t(g)], d_q + e0 * q_e, size_t(G4) * q_e, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(grp_objs[size_t(g)] + g_s_off, d_s + e0 * s_e, size_t(G4) * s_e, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(grp_objs[size_t(g)] + g_rs_off, d_rs + e0, size_t(G4) * sizeof(float),
                       cudaMemcpyDeviceToDevice));
        }
        const uint8_t** d_gb = dev<const uint8_t*>(size_t(ng));
        CK(cuda_copy(d_gb, h_gb.data(), size_t(ng) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        const ExpertGroupTable gt{d_gb, 0, g_s_off, g_rs_off, G4, 1};
        float* d_ref = dev<float>(size_t(M4) * cs.ld_out);
        const size_t h16_elems = size_t(cs.half_off) + size_t(M4) * cs.ld_out + 8;
        uint16_t* d_o16 = dev<uint16_t>(h16_elems);
        std::vector<float> ref64;
        for (int tile_rows : {kMoeA4Rows, kMoeA4RowsWide}) {
          const auto& specs = tile_rows == kMoeA4RowsWide ? tasks128 : tasks64;
          std::vector<MoeTask> h_tasks;
          int p0 = 0;
          for (const auto& [exp, nb] : specs) {
            h_tasks.push_back(MoeTask{exp, p0, nb});
            p0 += nb;
          }
          const int nt = int(h_tasks.size());
          MoeTask* d_tasks = dev<MoeTask>(size_t(nt));
          int* d_nt = dev<int>(1);
          CK(cuda_copy(d_tasks, h_tasks.data(), size_t(nt) * sizeof(MoeTask), cudaMemcpyHostToDevice));
          CK(cuda_copy(d_nt, &nt, sizeof(int), cudaMemcpyHostToDevice));
          MoeScratch sc4{};
          sc4.pairs = d_pairs;
          sc4.tasks = d_tasks;
          sc4.n_tasks = d_nt;
          std::vector<float> flat;
          for (bool grouped : {false, true}) {
            CK(cudaMemset(d_ref, 0x55, size_t(M4) * cs.ld_out * sizeof(float)));
            CK(cudaMemset(d_o16, 0xAA, h16_elems * sizeof(uint16_t)));
            float* o16_ptr = reinterpret_cast<float*>(d_o16 + cs.half_off);
            if (grouped) {
              moe_w4a4_fast_grouped(false, true, d_a4, M4, w, gt, cs.N, K4, 1, MoeAct{}, false, d_ref, cs.ld_out, &sc4,
                                    nt, LF, kMoeA4Terms, false, false, tile_rows);
              moe_w4a4_fast_grouped(false, true, d_a4, M4, w, gt, cs.N, K4, 1, MoeAct{}, false, o16_ptr, cs.ld_out,
                                    &sc4, nt, LF, kMoeA4Terms, false, true, tile_rows);
            } else {
              moe_w4a4(false, true, d_a4, M4, w, cs.N, K4, 1, MoeAct{}, false, d_ref, cs.ld_out, &sc4, nt, LF, false,
                       tile_rows);
              moe_w4a4(false, true, d_a4, M4, w, cs.N, K4, 1, MoeAct{}, false, o16_ptr, cs.ld_out, &sc4, nt, LF, true,
                       tile_rows);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> href(size_t(M4) * cs.ld_out);
            std::vector<uint16_t> ho16(h16_elems);
            CK(cuda_copy(href.data(), d_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cuda_copy(ho16.data(), d_o16, ho16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (!grouped) flat = href;
            bool ok = std::memcmp(flat.data(), href.data(), href.size() * sizeof(float)) == 0;
            if (tile_rows == kMoeA4Rows && !grouped) ref64 = href;
            else ok = ok && std::memcmp(ref64.data(), href.data(), href.size() * sizeof(float)) == 0;
            for (int j = 0; j < cs.half_off; ++j) ok = ok && ho16[size_t(j)] == 0xAAAAu;
            for (int r = 0; r < M4 && ok; ++r)
              for (int c = 0; c < cs.N; ++c) {
                const uint16_t want_bits = to_f16(clamp_f16(href[size_t(r) * cs.ld_out + c]));
                if (ho16[size_t(cs.half_off) + size_t(r) * cs.ld_out + c] != want_bits) {
                  ok = false;
                  break;
                }
              }
            if (!ok) {
              std::printf("  FAIL moe_w4a4 out16 edge K=%d N=%d ld=%d off=%d tile=%d grouped=%d\n", K4, cs.N,
                          cs.ld_out, cs.half_off, tile_rows, int(grouped));
              ++g_fail;
              all_ok = false;
            }
          }
          cudaFree(d_tasks);
          cudaFree(d_nt);
        }
        for (uint8_t* o : grp_objs) cudaFree(o);
        for (void* q : {(void*)d_q, (void*)d_s, (void*)d_rs, (void*)d_gb, (void*)d_ref, (void*)d_o16}) cudaFree(q);
      }
      if (all_ok)
        std::printf("  ok   moe_w4a4 out16 SMEM streaming epilogue == f32->f16 (K %d, N 260/264/272, unaligned, tile "
                    "64==128, flat==grouped)\n", K4);
      for (void* q : {(void*)d_xin, (void*)d_a4, (void*)d_pairs}) cudaFree(q);
    }
  } else {
    std::printf("  skip moe_quant_a4: this device or build has no sm_120a kernels\n");
  }

  // moe_q8_fast: 150 rows, 9 experts, top 3 (three hot experts hold more than 64 pairs); gate|up K = H = 320 and
  // N 2 x 192 (fused columns end mid-tile of 64), down K = I = 192 and N = H = 320 (mid-tile of 128).
  const int R = 150, E = 9, top_k = 3, H = 320, I = 192;
  seed("moe_q8_fast", R, E, top_k, H, I);
  Vec x = randv(size_t(R) * H, 0.5), logits = randv(size_t(R) * E, 1.0);
  for (int r = 0; r < R; ++r)
    for (int e = 0; e < 3; ++e) logits[size_t(r) * E + e] += 2.0;
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, true, true, 1e-20, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  float* d_x = up(x);
  float* d_ew = up(ew);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const BlockType& qbt = block_type(FLYX_DT_GGML_Q8_0);
  Vec gains(E);
  for (int e = 0; e < E; ++e) gains[size_t(e)] = 0.75 + e / 8.0;
  float* d_gains = up(gains);  // the per-expert gain the epilogue applies
  ExpertMat w_gu{}, w_dn{}, w5_gu{}, w5_dn{};
  auto experts = [&](int dtype, ExpertMat& gu, ExpertMat& dn) {
    const BlockType& bt = block_type(dtype);
    gu.n_experts = dn.n_experts = E;
    gu.N = 2 * I;
    dn.N = H;
    gu.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * 2 * I * (H / 32)), E * 2 * I);
    dn.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * H * (I / 32)), E * H);
    gu.blk.q8 = dn.blk.q8 = true;
    gu.rs = d_gains;
  };
  experts(FLYX_DT_GGML_Q8_0, w_gu, w_dn);
  experts(FLYX_DT_GGML_Q5_0, w5_gu, w5_dn);
  MoeScratch sc{};
  sc.pairs = dev<int>(size_t(R) * top_k);
  sc.tasks = dev<MoeTask>(size_t(R) * top_k);
  sc.n_tasks = dev<int>(1);
  sc.down_buf = dev<float>(size_t(R) * top_k * H);
  sc.stage_elems = std::max(size_t(R) * H, size_t(R) * top_k * I);
  const size_t qa = (sc.stage_elems + 255) / 256 * 256;
  const size_t qd = (((sc.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
  const size_t qs = (((sc.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
  uint8_t* stage = dev<uint8_t>(std::max(sc.stage_elems * sizeof(bf16), qa + qd + qs));
  sc.q8_a = reinterpret_cast<int8_t*>(stage);
  sc.q8_d = reinterpret_cast<float*>(stage + qa);
  sc.q8_s = reinterpret_cast<float*>(stage + qa + qd);
  sc.bf16_a = reinterpret_cast<bf16*>(stage);
  sc.chunk_rows = R;
  sc.group_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  float* act = dev<float>(size_t(R) * top_k * I);
  float* raw = dev<float>(size_t(R) * top_k * 2 * I);
  float* y = dev<float>(size_t(R) * H);
  const Vec y0 = randv(size_t(R) * H, 0.25);
  auto run = [&](const ExpertMat& gu, const ExpertMat& dn, bool fast) {
    KernelOptions o = opts(TL);
    o.moe_mmq = true;
    o.moe_q8_fast = fast;
    Launch L = TL;
    L.opt = &o;
    std::vector<Vec> got;
    moe_gate_up(d_x, H, gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, true, act, I, &sc, L);
    got.push_back(down(act, size_t(R) * top_k * I));
    moe_gate_up(d_x, H, gu, d_eidx, R, top_k, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, false, raw, 2 * I, &sc, L);
    got.push_back(down(raw, size_t(R) * top_k * 2 * I));
    moe_down(act, I, dn, d_eidx, d_ew, R, top_k, H, I, y, H, false, &sc, L);
    got.push_back(down(y, size_t(R) * H));
    float* y_acc = up(y0);
    moe_down(act, I, dn, d_eidx, d_ew, R, top_k, H, I, y_acc, H, true, &sc, L);
    got.push_back(down(y_acc, size_t(R) * H));
    cudaFree(y_acc);
    return got;
  };
  for (const bool q5 : {false, true}) {
    const ExpertMat &gu = q5 ? w5_gu : w_gu, &dn = q5 ? w5_dn : w_dn;
    const std::vector<Vec> want = run(gu, dn, false), got = run(gu, dn, true);
    const std::string name = std::string("moe_q8_fast ") + (q5 ? "Q5_0" : "Q8_0");
    expect_bits((name + " gate|up fused SiTU").c_str(), got[0], want[0]);
    expect_bits((name + " gate|up raw columns").c_str(), got[1], want[1]);
    expect_bits((name + " down, float4 weighted sum").c_str(), got[2], want[2]);
    expect_bits((name + " down, accumulating").c_str(), got[3], want[3]);
  }
  {  // option moe_pairs_f16 on the Q8_0 prompt kernel
    KernelOptions o = opts(TL);
    o.moe_mmq = true;
    o.moe_q8_fast = o.moe_pairs_f16 = true;
    Launch L = TL;
    L.opt = &o;
    L.pass_rows = R;
    check_pairs16("Q8_0 moe_q8_fast", w_dn, false, FLYX_DT_GGML_Q8_0, true, act, I, d_eidx, d_ew, R, top_k, H, sc, L,
                  y);
  }
  {  // option moe_group_wide: a 2,100-row pass of top 8 (16,800 pairs, past the 16 a thread keeps in registers), whole
     // and in banks of 4 experts (each bank's pairs filtered from all of them, streamed_prefill's order): the bits of
     // the 256-thread grouping
    const int R2 = 2100, k2 = 8, M2 = R2 * k2;
    seed("moe_group_wide", R2, E, k2, H, I);
    Vec x2 = randv(size_t(R2) * H, 0.5), lg = randv(size_t(R2) * E, 1.0);
    for (int r = 0; r < R2; ++r) lg[size_t(r) * E + r % 3] += 2.0;
    std::vector<int> e2(static_cast<size_t>(M2));
    Vec w2(static_cast<size_t>(M2));
    for (int r = 0; r < R2; ++r)
      ops::moe_route(&lg[size_t(r) * E], nullptr, E, k2, true, true, 1e-20, 1.0, &e2[size_t(r) * k2],
                     &w2[size_t(r) * k2]);
    float* d_x2 = up(x2);
    float* d_w2 = up(w2);
    int* d_e2 = dev<int>(e2.size());
    CK(cuda_copy(d_e2, e2.data(), e2.size() * sizeof(int), cudaMemcpyHostToDevice));
    const std::vector<uint8_t> gu_file = random_blocks(qbt, size_t(E) * 2 * I * (H / 32)),
                               dn_file = random_blocks(qbt, size_t(E) * H * (I / 32));
    auto experts = [&](const std::vector<uint8_t>& file, int N, int at, int count) {  // experts [at, at + count)
      const size_t per = file.size() / E;
      ExpertMat w{};
      w.n_experts = count;
      w.N = N;
      w.blk = up_blocks(FLYX_DT_GGML_Q8_0,
                        std::vector<uint8_t>(file.begin() + at * per, file.begin() + (at + count) * per), count * N);
      w.blk.q8 = true;
      w.rs = w_gu.rs + at;
      return w;
    };
    MoeScratch s2 = sc;
    s2.pairs = dev<int>(size_t(M2));
    s2.tasks = dev<MoeTask>(size_t(M2));
    s2.down_buf = dev<float>(size_t(M2) * H);
    s2.stage_elems = std::max(size_t(R2) * H, size_t(M2) * I);
    const size_t qa2 = (s2.stage_elems + 255) / 256 * 256;
    const size_t qd2 = (((s2.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
    const size_t qs2 = (((s2.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
    uint8_t* stage2 = dev<uint8_t>(std::max(s2.stage_elems * sizeof(bf16), qa2 + qd2 + qs2));
    s2.q8_a = reinterpret_cast<int8_t*>(stage2);
    s2.q8_d = reinterpret_cast<float*>(stage2 + qa2);
    s2.q8_s = reinterpret_cast<float*>(stage2 + qa2 + qd2);
    s2.bf16_a = reinterpret_cast<bf16*>(stage2);
    s2.chunk_rows = s2.group_rows = R2;
    s2.max_top_k = k2;
    float* act2 = dev<float>(size_t(M2) * I);
    float* y2 = dev<float>(size_t(R2) * H);
    const ExpertMat gu_all = experts(gu_file, 2 * I, 0, E), dn_all = experts(dn_file, H, 0, E);
    std::vector<ExpertMat> gu_banks, dn_banks;
    for (int at = 0; at < E; at += 4) {
      gu_banks.push_back(experts(gu_file, 2 * I, at, std::min(4, E - at)));
      dn_banks.push_back(experts(dn_file, H, at, std::min(4, E - at)));
    }
    auto run2 = [&](bool wide) {
      KernelOptions o = opts(TL);
      o.moe_mmq = o.moe_q8_fast = true;
      o.moe_group_wide = wide;
      Launch L = TL;
      L.opt = &o;
      L.pass_rows = R2;
      std::vector<Vec> got;
      moe_gate_up(d_x2, H, gu_all, d_e2, R2, k2, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, true, act2, I, &s2, L);
      got.push_back(down(act2, size_t(M2) * I));
      moe_down(act2, I, dn_all, d_e2, d_w2, R2, k2, H, I, y2, H, false, &s2, L);
      got.push_back(down(y2, size_t(R2) * H));
      CK(cudaMemset(act2, 0, size_t(M2) * I * sizeof(float)));
      for (size_t b = 0; b < gu_banks.size(); ++b)
        moe_bank_gate_up(d_x2, H, gu_banks[b], d_e2, R2, k2, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, true, act2, I,
                         &s2, L, false, nullptr, {int(b) * 4, gu_banks[b].n_experts, nullptr});
      got.push_back(down(act2, size_t(M2) * I));
      for (size_t b = 0; b < dn_banks.size(); ++b)
        moe_bank_down(act2, I, dn_banks[b], d_e2, d_w2, R2, k2, H, I, y2, H, false, &s2, L, nullptr, 0,
                      {{int(b) * 4, dn_banks[b].n_experts, nullptr}, true});
      moe_sum_slots(s2.down_buf, d_w2, R2, k2, H, y2, false, TL.st);
      got.push_back(down(y2, size_t(R2) * H));
      return got;
    };
    const std::vector<Vec> want2 = run2(false), got2 = run2(true);
    expect_bits("moe_group_wide Q8_0 gate|up, 2100 rows top 8", got2[0], want2[0]);
    expect_bits("moe_group_wide Q8_0 down, 2100 rows top 8", got2[1], want2[1]);
    expect_bits("moe_group_wide Q8_0 gate|up banks of 4", got2[2], want2[2]);
    expect_bits("moe_group_wide Q8_0 down banks of 4", got2[3], want2[3]);
    std::vector<const void*> frees = {d_x2, d_w2, d_e2, s2.pairs, s2.tasks, s2.down_buf, stage2, act2, y2,
                                      gu_all.blk.data, gu_all.blk.scales, dn_all.blk.data, dn_all.blk.scales};
    for (size_t b = 0; b < gu_banks.size(); ++b)
      for (const ExpertMat* w : {&gu_banks[b], &dn_banks[b]}) {
        frees.push_back(w->blk.data);
        frees.push_back(w->blk.scales);
      }
    for (const void* p : frees) cudaFree(const_cast<void*>(p));
  }
  {  // The wide kernel's four column sets a warp (launch_mma_q8: 1,024 tiles or more), which no shorter pass takes: a
     // 4,096-row pass of top 8 under moe_mmq=0 whole (tasks of 32 rows, 1,032 tiles: a block of 256 columns, which
     // the fused gate|up's 192 end inside, the raw 384 and down's 320 in a second block) has the bits of the same
     // rows in chunks of 256 (72 tiles: one set)
    const int R3 = 4096, k3 = 8, M3 = R3 * k3;
    seed("moe_wide_sets", R3, E, k3, H, I);
    Vec x3 = randv(size_t(R3) * H, 0.5), lg3 = randv(size_t(R3) * E, 1.0);
    std::vector<int> e3(static_cast<size_t>(M3));
    Vec w3(static_cast<size_t>(M3));
    for (int r = 0; r < R3; ++r)
      ops::moe_route(&lg3[size_t(r) * E], nullptr, E, k3, true, true, 1e-20, 1.0, &e3[size_t(r) * k3],
                     &w3[size_t(r) * k3]);
    float* d_x3 = up(x3);
    float* d_w3 = up(w3);
    int* d_e3 = dev<int>(e3.size());
    CK(cuda_copy(d_e3, e3.data(), e3.size() * sizeof(int), cudaMemcpyHostToDevice));
    MoeScratch s3 = sc;
    s3.pairs = dev<int>(size_t(M3));
    s3.tasks = dev<MoeTask>(size_t(M3));
    s3.down_buf = dev<float>(size_t(M3) * H);
    s3.stage_elems = std::max(size_t(R3) * H, size_t(M3) * I);
    const size_t qa3 = (s3.stage_elems + 255) / 256 * 256;
    const size_t qd3 = (((s3.stage_elems + 31) / 32) * sizeof(float) + 255) / 256 * 256;
    const size_t qs3 = (((s3.stage_elems + 15) / 16) * sizeof(float) + 255) / 256 * 256;
    uint8_t* stage3 = dev<uint8_t>(std::max(s3.stage_elems * sizeof(bf16), qa3 + qd3 + qs3));
    s3.q8_a = reinterpret_cast<int8_t*>(stage3);
    s3.q8_d = reinterpret_cast<float*>(stage3 + qa3);
    s3.q8_s = reinterpret_cast<float*>(stage3 + qa3 + qd3);
    s3.bf16_a = reinterpret_cast<bf16*>(stage3);
    s3.max_top_k = k3;
    float* act3 = dev<float>(size_t(M3) * I);
    float* raw3 = dev<float>(size_t(M3) * 2 * I);
    float* y3 = dev<float>(size_t(R3) * H);
    auto run3 = [&](int chunk) {
      KernelOptions o = opts(TL);
      o.moe_mmq = false;
      Launch L = TL;
      L.opt = &o;
      L.pass_rows = R3;
      s3.chunk_rows = s3.group_rows = chunk;
      std::vector<Vec> got;
      moe_gate_up(d_x3, H, w_gu, d_e3, R3, k3, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, true, act3, I, &s3, L);
      got.push_back(down(act3, size_t(M3) * I));
      moe_gate_up(d_x3, H, w_gu, d_e3, R3, k3, I, H, MoeAct{FLYX_MOE_SITU, 0.6f, 0.1f}, false, raw3, 2 * I, &s3, L);
      got.push_back(down(raw3, size_t(M3) * 2 * I));
      moe_down(act3, I, w_dn, d_e3, d_w3, R3, k3, H, I, y3, H, false, &s3, L);
      got.push_back(down(y3, size_t(R3) * H));
      return got;
    };
    const std::vector<Vec> want3 = run3(256), got3 = run3(R3);
    expect_bits("moe wide kernel, 4 column sets == 1: Q8_0 gate|up fused, 4096 rows top 8", got3[0], want3[0]);
    expect_bits("moe wide kernel, 4 column sets == 1: Q8_0 gate|up raw, 4096 rows top 8", got3[1], want3[1]);
    expect_bits("moe wide kernel, 4 column sets == 1: Q8_0 down, 4096 rows top 8", got3[2], want3[2]);
    for (const void* p : std::vector<const void*>{d_x3, d_w3, d_e3, s3.pairs, s3.tasks, s3.down_buf, stage3, act3,
                                                  raw3, y3})
      cudaFree(const_cast<void*>(p));
  }
  // Grouped act16 gate|up + down W4A4 prefill (terms = 1 and 2, packed and separate gate/up) against float64 on
  // quantized planes.
  if (moe_w4a4_supported()) {
    // Grouped NVFP4 prefill act16 (terms = 1 and 2, packed and separate gate/up) vs float64 on quantized planes; and
    // gateless experts (FLYX_MOE_RELU2: up alone, its relu^2 fused) whose down's K ends inside a 128-value stage, as
    // Nemotron-3-Nano's 1,856 does, on 64- and 128-row tasks.
    struct Act16Case {
      int I, R;
      bool gateless;
    };
    for (const Act16Case& ac : {Act16Case{256, 37, false}, Act16Case{320, 37, true}, Act16Case{320, 300, true}}) {
      const int E4 = 4, G4 = 2, H4 = 256, I4 = ac.I, R4 = ac.R, tk4 = 2, M4 = R4 * tk4;
      const std::string kind = (ac.gateless ? "gateless up" : "sep gate|up") + std::string(" I=") + std::to_string(I4) +
                               " R=" + std::to_string(R4);
      seed("moe_w4a4_act16_4over6", E4, H4, I4, R4, tk4);
      auto align256 = [](size_t v) { return (v + 255) / 256 * 256; };
      auto make_nvfp4_mat = [&](int N, int K, Vec& w64_out, std::vector<uint8_t*>& grp_ptrs,
                                const uint8_t**& d_gb_out, ExpertGroupTable& gt_out) {
        Vec w = randv(size_t(E4) * N * K, 0.3);
        round_bf16(w);
        bf16* dw = up_bf16(w);
        const size_t q_e = size_t(N) * (K / 2), s_e = size_t(N) * (K / 16);
        uint8_t *dq = dev<uint8_t>(size_t(E4) * q_e), *ds = dev<uint8_t>(size_t(E4) * s_e);
        // quantize_nvfp4 writes a scale a row: an expert's is its first row's, and the last expert's N go past E4.
        float* drs = dev<float>(size_t(E4) + N);
        for (int e = 0; e < E4; ++e)
          quantize_nvfp4(dw + size_t(e) * N * K, N, K, dq + size_t(e) * q_e, ds + size_t(e) * s_e, drs + e, 0);
        cudaFree(dw);
        std::vector<uint8_t> hq(size_t(E4) * q_e), hs(size_t(E4) * s_e);
        std::vector<float> hrs(static_cast<size_t>(E4));
        CK(cuda_copy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(hs.data(), ds, hs.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(hrs.data(), drs, hrs.size() * 4, cudaMemcpyDeviceToHost));
        w64_out.resize(size_t(E4) * N * K);
        for (int e = 0; e < E4; ++e)
          for (int n = 0; n < N; ++n)
            for (int b = 0; b < K / 16; ++b) {
              const double scw = ops::e4m3_to_double(hs[size_t(e) * s_e + size_t(n) * (K / 16) + b]) * hrs[size_t(e)];
              for (int i = 0; i < 16; ++i) {
                const int k = b * 16 + i;
                const uint8_t byte = hq[size_t(e) * q_e + size_t(n) * (K / 2) + k / 2];
                w64_out[(size_t(e) * N + n) * K + k] = ops::e2m1_to_double((k & 1) ? (byte >> 4) : (byte & 0xFu)) * scw;
              }
            }
        const int ng = E4 / G4;
        const size_t g_s = align256(size_t(G4) * q_e), g_rs = align256(g_s + size_t(G4) * s_e),
                     g_sz = align256(g_rs + size_t(G4) * sizeof(float));
        std::vector<const uint8_t*> h_gb(static_cast<size_t>(ng));
        for (int g = 0; g < ng; ++g) {
          uint8_t* mem = dev<uint8_t>(g_sz);
          grp_ptrs.push_back(mem);
          h_gb[size_t(g)] = mem;
          const size_t e0 = size_t(g) * G4;
          CK(cuda_copy(mem, dq + e0 * q_e, size_t(G4) * q_e, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(mem + g_s, ds + e0 * s_e, size_t(G4) * s_e, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(mem + g_rs, drs + e0, size_t(G4) * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        d_gb_out = dev<const uint8_t*>(size_t(ng));
        CK(cuda_copy(d_gb_out, h_gb.data(), size_t(ng) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        gt_out = ExpertGroupTable{d_gb_out, 0, g_s, g_rs, G4, 1};
        ExpertMat m{};
        m.n_experts = E4;
        m.N = N;
        m.q = dq;
        m.s = ds;
        m.rs = drs;
        return m;
      };
      Vec wg64, wu64, wd64;
      std::vector<uint8_t*> g_ptrs;
      const uint8_t **dgb_g = nullptr, **dgb_u = nullptr, **dgb_d = nullptr;
      ExpertGroupTable gt_g{}, gt_u{}, gt_d{};
      ExpertMat mg = make_nvfp4_mat(I4, H4, wg64, g_ptrs, dgb_g, gt_g);
      ExpertMat mu = make_nvfp4_mat(I4, H4, wu64, g_ptrs, dgb_u, gt_u);
      ExpertMat md = make_nvfp4_mat(H4, I4, wd64, g_ptrs, dgb_d, gt_d);
      Vec x4 = randv(size_t(R4) * H4, 0.5), ew4(size_t(M4), 0.5);
      std::vector<int> e4(static_cast<size_t>(M4));
      for (int r = 0; r < R4; ++r) {
        e4[size_t(r) * tk4 + 0] = (r * 3) % E4;
        e4[size_t(r) * tk4 + 1] = (r * 3 + 1) % E4;
        ew4[size_t(r) * tk4 + 0] = 0.6;
        ew4[size_t(r) * tk4 + 1] = 0.4;
      }
      float *dx4 = up(x4), *dew4 = up(ew4), *dy4 = dev<float>(size_t(R4) * H4);
      int* de4 = dev<int>(size_t(M4));
      CK(cuda_copy(de4, e4.data(), size_t(M4) * sizeof(int), cudaMemcpyHostToDevice));
      bf16* d_act16 = dev<bf16>(size_t(M4) * I4);
      MoeScratch s4{};
      s4.pairs = dev<int>(size_t(M4));
      s4.tasks = dev<MoeTask>(size_t(M4));
      s4.n_tasks = dev<int>(1);
      s4.down_buf = dev<float>(size_t(M4) * H4);
      s4.a4_bytes = std::max(moe_a4_fast_bytes(R4, H4, kMoeA4Terms), moe_a4_fast_bytes(M4, I4, kMoeA4Terms));
      s4.a4 = dev<uint8_t>(s4.a4_bytes);
      s4.chunk_rows = s4.group_rows = R4;
      s4.max_experts = E4;
      s4.max_top_k = tk4;
      KernelOptions o4 = opts(TL);
      o4.moe_nvfp4 = 2;
      o4.moe_a4_half = I4 % 128 != 0;
      Launch L4 = TL;
      L4.opt = &o4;
      L4.pass_rows = R4;
      const bool takes = moe_nvfp4_act16_takes(L4, R4, E4, tk4, H4, I4, &s4, 1, 1);
      if (!takes) {
        std::printf("  FAIL moe_nvfp4_act16_takes refused valid shape\n");
        ++g_fail;
      }
      const int grp = moe_bank_gate_up_grouped_nvfp4_act16(
          dx4, H4, mg, gt_g, de4, R4, tk4, I4, H4, MoeAct{ac.gateless ? FLYX_MOE_RELU2 : FLYX_MOE_SWIGLU}, d_act16, I4,
          &s4, L4, ac.gateless ? nullptr : &gt_u, nullptr, 0, 1);
      // Gate 1 float64 reference on exact 1-term 4over6 quantized inputs for gate|up.
      std::vector<uint8_t> h_a4_gu(moe_a4_fast_bytes(R4, H4, 1));
      CK(cuda_copy(h_a4_gu.data(), s4.a4, h_a4_gu.size(), cudaMemcpyDeviceToHost));
      const Vec aq_gu = a4_values(h_a4_gu, R4, H4, 1);
      const Vec got_act16 = down_bf16(d_act16, size_t(M4) * I4);
      Vec want_act(size_t(M4) * I4);
      for (int r = 0; r < R4; ++r)
        for (int j = 0; j < tk4; ++j) {
          const int p = r * tk4 + j, e = e4[size_t(p)];
          for (int n = 0; n < I4; ++n) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < H4; ++k) {
              const double xv = aq_gu[size_t(r) * H4 + k];
              g += xv * wg64[(size_t(e) * I4 + n) * H4 + k];
              u += xv * wu64[(size_t(e) * I4 + n) * H4 + k];
            }
            want_act[size_t(p) * I4 + n] = ac.gateless ? ops::relu2(g) : ops::silu(g) * u;
          }
        }
      expect("moe_w4a4_fast_grouped " + kind + " 4over6 act16 vs float64", got_act16, want_act, 1e-2);

      moe_bank_down_grouped_nvfp4_act16(d_act16, I4, md, gt_d, de4, dew4, R4, tk4, H4, I4, dy4, H4, false, &s4, L4, grp,
                                        {}, 1);
      std::vector<uint8_t> h_a4_dn(moe_a4_fast_bytes(M4, I4, 1));
      CK(cuda_copy(h_a4_dn.data(), s4.a4, h_a4_dn.size(), cudaMemcpyDeviceToHost));
      const Vec aq_dn = a4_values(h_a4_dn, M4, I4, 1);
      Vec want_y(size_t(R4) * H4, 0.0);
      for (int r = 0; r < R4; ++r)
        for (int j = 0; j < tk4; ++j) {
          const int p = r * tk4 + j, e = e4[size_t(p)];
          const double w_e = ew4[size_t(p)];
          for (int n = 0; n < H4; ++n) {
            double acc = 0.0;
            for (int k = 0; k < I4; ++k) acc += aq_dn[size_t(p) * I4 + k] * wd64[(size_t(e) * H4 + n) * I4 + k];
            want_y[size_t(r) * H4 + n] += w_e * acc;
          }
        }
      expect("moe_w4a4_fast_grouped down after " + kind + " 4over6 act16 vs float64", down(dy4, size_t(R4) * H4),
             want_y, 2e-4);
      if (ac.gateless) {
        // fusion=0 where moe_act16 applies (regions/layers.cpp): the raw up rows, relu^2 by moe_act_rows,
        // round_rows_bf16, then the down on those float32 rows, all on the same one-term inputs: act16's bits (Gate 2).
        float *d_raw = dev<float>(size_t(M4) * 2 * I4), *d_actf = dev<float>(size_t(M4) * I4),
              *dyu = dev<float>(size_t(R4) * H4);
        const MoeAct relu2_act{FLYX_MOE_RELU2};
        const int grp_u = moe_bank_gate_up_grouped_nvfp4(dx4, H4, mg, gt_g, de4, R4, tk4, I4, H4, relu2_act, false,
                                                         d_raw, 2 * I4, &s4, L4, nullptr, nullptr, 0, 1);
        moe_act_rows(d_raw, 2 * I4, I4, relu2_act, de4, d_actf, I4, M4, L4.st, false);
        round_rows_bf16(d_actf, I4, I4, M4, L4.st);
        moe_bank_down_grouped_nvfp4(d_actf, I4, md, gt_d, de4, dew4, R4, tk4, H4, I4, dyu, H4, false, &s4, L4, grp_u,
                                    {}, 1);
        CK(cudaDeviceSynchronize());
        const bool same_act = down(d_actf, size_t(M4) * I4) == got_act16;
        const bool same_y = down(dyu, size_t(R4) * H4) == down(dy4, size_t(R4) * H4);
        std::printf("  %-4s %s: fusion=0's relu^2 rounded to bf16 == act16's\n", same_act ? "ok" : "FAIL",
                    kind.c_str());
        std::printf("  %-4s %s: the down after it, fusion=0 == act16\n", same_y ? "ok" : "FAIL", kind.c_str());
        g_fail += !same_act + !same_y;
        for (float* p : {d_raw, d_actf, dyu}) cudaFree(p);
      }

      for (uint8_t* p : g_ptrs) cudaFree(p);
      for (const void* p : std::vector<const void*>{dgb_g, dgb_u, dgb_d, mg.q, mg.s, mg.rs, mu.q, mu.s, mu.rs, md.q,
                                                    md.s, md.rs, dx4, dew4, dy4, de4, d_act16, s4.pairs, s4.tasks,
                                                    s4.n_tasks, s4.down_buf, s4.a4})
        cudaFree(const_cast<void*>(p));
    }
  }

  // The fused tensor-core router of 129 to 512 experts (the 32-row k_moe_route_pass<256> at R=257 and the
  // 64-row k_moe_route_pass256_x64 at R=520; k_moe_route_pass<512> at 384 and 512 experts) against the bf16 GEMM then
  // moe_route (k_moe_route_512), their bits, a pass of 520 rows also against two of 260 (on the 32-row block), and
  // against float64: the GEMM's logits against float64 sums of the same bf16 values, and the routing of those float32
  // logits against ops::moe_route on them.
  for (const auto [RR, ER] : {std::pair{257, 256}, std::pair{520, 256}, std::pair{520, 200}, std::pair{257, 384},
                              std::pair{520, 512}}) {
    const int KR = 2048, topkR = 8;
    seed("moe_route_pass256", RR, ER, KR, topkR);
    Vec xr = randv(size_t(RR) * KR, 0.4), wr = randv(size_t(ER) * KR, 0.2);
    round_bf16(wr);
    float* dxr = up(xr);
    bf16* dwr = up_bf16(wr);
    RoundWeight rw{};
    rw.b16 = dwr;
    const std::string rtag = "R=" + std::to_string(RR) + " E=" + std::to_string(ER);
    const bool takes = moe_route_pass256_takes(dxr, KR, rw, RR, ER, KR, topkR, TL);
    if (!takes) {
      std::printf("  FAIL moe_route_pass256_takes refused R=%d E=%d K=%d\n", RR, ER, KR);
      ++g_fail;
    }
    int *d_idx_f = dev<int>(size_t(RR) * topkR), *d_idx_r = dev<int>(size_t(RR) * topkR);
    float *d_w_f = dev<float>(size_t(RR) * topkR), *d_w_r = dev<float>(size_t(RR) * topkR);
    float* d_log = dev<float>(size_t(RR) * ER);
    const size_t sc_bytes = scratch_bytes(RR, KR, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc_r = scratch_in(sc_mem, sc_bytes, RR, KR, false);
    Launch LR = TL;
    LR.scratch = &sc_r;
    // Reference: bf16 TC GEMM into logits + moe_route.
    gemm(dxr, KR, dwr, ER, KR, d_log, ER, RR, false, LR);
    const Vec logits = down(d_log, size_t(RR) * ER);
    {  // the GEMM's logits: sums of x rounded to bf16 times the bf16 weights
      Vec xb = xr;
      round_bf16(xb);
      Vec want_log(logits.size());
      for (int r = 0; r < RR; ++r)
        for (int e = 0; e < ER; ++e) {
          double acc = 0.0;
          for (int k = 0; k < KR; ++k) acc += xb[size_t(r) * KR + k] * wr[size_t(e) * KR + k];
          want_log[size_t(r) * ER + e] = acc;
        }
      expect("router logits (bf16 GEMM) vs float64 " + rtag, logits, want_log, 1e-5);
    }
    for (const bool sig : {false, true}) {
      const bool ran = moe_route_pass256(dxr, KR, rw, RR, ER, KR, topkR, nullptr, sig, true, 1e-20f, 1.f, d_idx_f,
                                         d_w_f, LR);
      moe_route(d_log, nullptr, RR, ER, topkR, sig, true, 1e-20f, 1.f, d_idx_r, d_w_r, LR);
      const std::vector<int> idx_f = down_i(d_idx_f, size_t(RR) * topkR);
      const std::vector<int> idx_r = down_i(d_idx_r, size_t(RR) * topkR);
      const Vec wf = down(d_w_f, size_t(RR) * topkR), wr_ref = down(d_w_r, size_t(RR) * topkR);
      const bool same_idx = ran && idx_f == idx_r;
      if (!same_idx) {
        std::printf("  FAIL moe_route_pass256 %s %s expert indices differ from gemm+moe_route\n", rtag.c_str(),
                    sig ? "sigmoid" : "softmax");
        ++g_fail;
      }
      expect_bits("moe_route_pass256 " + rtag + (sig ? " sigmoid" : " softmax") + " weights vs gemm+route", wf,
                  wr_ref);
      if (RR == 520) {
        constexpr int kCut = 260;
        bool cut_ran = true;
        for (int r0 = 0; r0 < RR; r0 += kCut)
          cut_ran &= moe_route_pass256(dxr + size_t(r0) * KR, KR, rw, kCut, ER, KR, topkR, nullptr, sig, true, 1e-20f,
                                       1.f, d_idx_r + size_t(r0) * topkR, d_w_r + size_t(r0) * topkR, LR);
        const bool same = cut_ran && down_i(d_idx_r, size_t(RR) * topkR) == idx_f &&
                          bits_equal(down(d_w_r, size_t(RR) * topkR), wf);
        std::printf("  %-4s moe_route_pass256 %s %s: one pass = two of %d rows\n", same ? "ok" : "FAIL", rtag.c_str(),
                    sig ? "sigmoid" : "softmax", kCut);
        g_fail += !same;
      }
      // float64 routing of the same float32 logits (ops::moe_route's probabilities): the experts chosen best first, up
      // to ties within float32's rounding of the probabilities (a sigmoid's near 1 hold few bits), and their weights:
      // the chosen experts' float64 probabilities normalized
      constexpr double kTie = 1e-6;
      int misranked = 0;
      Vec w64(size_t(RR) * topkR), prob(static_cast<size_t>(ER), 0.0);
      for (int r = 0; r < RR; ++r) {
        const double* lr = &logits[size_t(r) * ER];
        double mx = -INFINITY, z = 0.0;
        for (int e = 0; e < ER; ++e) mx = std::max(mx, lr[e]);
        for (int e = 0; e < ER; ++e) z += (prob[size_t(e)] = sig ? ops::sigmoid(lr[e]) : std::exp(lr[e] - mx));
        if (!sig)
          for (double& v : prob) v /= z;
        const int* ch = &idx_f[size_t(r) * topkR];
        std::vector<bool> chosen(size_t(ER), false);
        double sum = 0.0, worst = INFINITY;  // worst: the last rank's (each no better than the one before it)
        for (int k = 0; k < topkR; ++k) {
          if (ch[k] < 0 || ch[k] >= ER || chosen[size_t(ch[k])]) {
            ++misranked;
            continue;
          }
          chosen[size_t(ch[k])] = true;
          const double pk = prob[size_t(ch[k])];
          if (pk > worst + kTie) ++misranked;
          worst = std::min(worst, pk);
          sum += pk;
        }
        for (int e = 0; e < ER; ++e)
          if (!chosen[size_t(e)] && prob[size_t(e)] > worst + kTie) ++misranked;
        for (int k = 0; k < topkR; ++k)
          w64[size_t(r) * topkR + k] = ch[k] >= 0 && ch[k] < ER ? prob[size_t(ch[k])] / (sum + 1e-20) : 0.0;
      }
      if (misranked) {
        std::printf("  FAIL moe_route_pass256 %s %s: %d experts chosen out of float64's order\n", rtag.c_str(),
                    sig ? "sigmoid" : "softmax", misranked);
        ++g_fail;
      }
      expect("moe_route_pass256 " + rtag + (sig ? " sigmoid" : " softmax") + " weights vs float64", wf, w64, 1e-5);
    }
    for (void* p : {(void*)dxr, (void*)dwr, (void*)d_idx_f, (void*)d_idx_r, (void*)d_w_f, (void*)d_w_r, (void*)d_log,
                    (void*)sc_mem})
      cudaFree(p);
  }
  for (void* p : {(void*)d_x, (void*)d_ew, (void*)d_eidx, (void*)w_gu.blk.data, (void*)w_gu.blk.scales,
                  (void*)w_dn.blk.data, (void*)w_dn.blk.scales, (void*)w_gu.rs, (void*)sc.pairs, (void*)sc.tasks,
                  (void*)sc.n_tasks, (void*)sc.down_buf, (void*)stage, (void*)act, (void*)raw, (void*)y})
    cudaFree(p);
  for (int dt : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_IQ4_XS}) moe_wide_long_k_case(dt);
}

void test_dspark() {
  std::printf("dspark drafter kernels\n");
  // 1. dspark_ctx_mix_norm.
  {
    const int R = 11, H = 512, nt = 6;
    seed("dspark_ctx_mix_norm", R, H, nt);
    Vec feats = randv(size_t(R) * nt * H, 1.0);
    Vec mix = randv(size_t(nt), 0.5);
    Vec nw = randv(size_t(H), 1.0);
    const float eps = 1e-6f;
    float* df = up(feats);
    float* dm = up(mix);
    float* dnw = up(nw);
    float* dout = dev<float>(size_t(R) * H);
    dspark_ctx_mix_norm(df, nt * H, dm, dnw, eps, nt, R, H, dout, 0);
    Vec got = down(dout, size_t(R) * H);
    Vec want(size_t(R) * H);
    Vec mixed(H);
    for (int r = 0; r < R; ++r) {
      std::fill(mixed.begin(), mixed.end(), 0.0);
      for (int t = 0; t < nt; ++t)
        for (int i = 0; i < H; ++i) mixed[i] += mix[t] * feats[(size_t(r) * nt + t) * H + i];
      ops::rmsnorm(mixed.data(), nw.data(), H, eps, 0.0, &want[size_t(r) * H]);
    }
    expect("dspark_ctx_mix_norm", got, want, 1e-5);
    // Paged feature_tap variant must be bit-identical to interleaved dspark_ctx_mix_norm.
    std::vector<float*> d_taps(size_t(nt), nullptr);
    std::vector<const float*> tap_ptrs(size_t(nt), nullptr);
    for (int t = 0; t < nt; ++t) {
      Vec plane(size_t(R) * H);
      for (int r = 0; r < R; ++r)
        for (int i = 0; i < H; ++i) plane[size_t(r) * H + i] = feats[(size_t(r) * nt + t) * H + i];
      d_taps[size_t(t)] = up(plane);
      tap_ptrs[size_t(t)] = d_taps[size_t(t)];
    }
    float* dout_taps = dev<float>(size_t(R) * H);
    dspark_ctx_mix_norm_taps(tap_ptrs.data(), dm, dnw, eps, nt, R, H, dout_taps, 0);
    Vec got_taps = down(dout_taps, size_t(R) * H);
    expect("dspark_ctx_mix_norm_taps", got_taps, got, 0.0);
    float* d_packed = dev<float>(size_t(4) * nt * H);
    tap_pack_rows(tap_ptrs.data(), nt, 3, 4, H, d_packed, nt * H, 0);
    Vec got_packed = down(d_packed, size_t(4) * nt * H);
    Vec want_packed(feats.begin() + size_t(3) * nt * H, feats.begin() + size_t(7) * nt * H);
    for (double& x : want_packed) x = double(float(x));
    expect("tap_pack_rows", got_packed, want_packed, 0.0);
    cudaFree(d_packed);
    cudaFree(dout_taps);
    for (float* p : d_taps) cudaFree(p);
    cudaFree(df);
    cudaFree(dm);
    cudaFree(dnw);
    cudaFree(dout);
  }

  // 2. dspark_prep_block.
  {
    const int B = 8, H = 256, Rk = 64;
    seed("dspark_prep_block", B, H, Rk);
    Vec anc = randv(size_t(H), 1.0);
    Vec tn = randv(size_t(H), 1.0);
    Vec masks = randv(size_t(B - 1) * H, 0.5);
    DevParams hP{};
    hP.position = 42;
    hP.anchor = 1234;
    DevParams* P = dev<DevParams>(1);
    CK(cuda_copy(P, &hP, sizeof(hP), cudaMemcpyHostToDevice));
    float* d_anc = up(anc);
    float* d_tn = up(tn);
    float* d_m = up(masks);
    float* d_dx = dev<float>(size_t(B) * H);
    int* d_prev = dev<int>(1);
    Vec init_st(Rk, 7.0);
    float* d_st = up(init_st);
    dspark_prep_block(P, d_anc, d_tn, 1e-6f, d_m, B, H, d_dx, d_prev, d_st, Rk, 0);
    Vec got_dx = down(d_dx, size_t(B) * H);
    Vec want_dx(size_t(B) * H);
    ops::rmsnorm(anc.data(), tn.data(), H, 1e-6, 0.0, want_dx.data());
    std::copy(masks.begin(), masks.end(), want_dx.begin() + H);
    expect("dspark_prep_block dx", got_dx, want_dx, 1e-5);
    auto got_prev = down_i(d_prev, 1);
    Vec got_st = down(d_st, Rk);
    bool st_ok = got_prev[0] == 1234 && std::all_of(got_st.begin(), got_st.end(), [](double v) { return v == 0.0; });
    std::printf("  %-4s %-48s\n", st_ok ? "ok" : "FAIL", "dspark_prep_block prev & zero state");
    if (!st_ok) ++g_fail;
    cudaFree(P);
    cudaFree(d_anc);
    cudaFree(d_tn);
    cudaFree(d_m);
    cudaFree(d_dx);
    cudaFree(d_prev);
    cudaFree(d_st);
  }

  // 3. dspark_block_attention (both SWA window and Full window=0).
  for (int window : {16, 0}) {
    const int nh = 8, nkv = 2, hd = 64, B = 8, ctx = 45;
    seed("dspark_block_attention", window, hd, ctx);
    Vec q = randv(size_t(B) * nh * hd, 0.5);
    Vec K = randv(size_t(ctx + B) * nkv * hd, 0.5);
    Vec V = randv(size_t(ctx + B) * nkv * hd, 0.5);
    round_f16(K);
    round_f16(V);
    DevParams* P = params(ctx, 0);
    float* dq = up(q);
    kv16* dK = up_f16(K);
    kv16* dV = up_f16(V);
    float* dout = dev<float>(size_t(B) * nh * hd);
    const int splits = 16;
    float* dpart = dev<float>(attention_partial_floats(B, nh, hd, splits));
    const float scale = 1.f / std::sqrt(float(hd));
    dspark_block_attention(dq, dK, dV, nh, nkv, hd, B, window, scale, P, dout, nh * hd, dpart, splits, TL);
    Vec got = down(dout, size_t(B) * nh * hd);

    const int lo = window > 0 ? std::max(0, ctx - window + 1) : 0;
    const int nk = ctx + B - lo;
    Vec want(size_t(B) * nh * hd, 0.0);
    for (int r = 0; r < B; ++r)
      for (int hh = 0; hh < nh; ++hh)
        ops::attend(&q[(size_t(r) * nh + hh) * hd], &K[size_t(lo) * nkv * hd], &V[size_t(lo) * nkv * hd], nk, nkv, hd,
                    hh / (nh / nkv), double(scale), &want[(size_t(r) * nh + hh) * hd]);
    expect(window > 0 ? "dspark_block_attention SWA" : "dspark_block_attention Full", got, want, 3e-5);
    if (window > 0) {
      // Ring wraparound: ctx = 45 > ring = 32, verify bit-identical to linear KV.
      const int ring = 32;
      Vec Kr(size_t(ring) * nkv * hd, 0.0), Vr(size_t(ring) * nkv * hd, 0.0);
      for (int p = 0; p < ctx + B; ++p) {
        const int cell = p % ring;
        std::copy_n(&K[size_t(p) * nkv * hd], nkv * hd, &Kr[size_t(cell) * nkv * hd]);
        std::copy_n(&V[size_t(p) * nkv * hd], nkv * hd, &Vr[size_t(cell) * nkv * hd]);
      }
      kv16* dKr = up_f16(Kr);
      kv16* dVr = up_f16(Vr);
      float* doutr = dev<float>(size_t(B) * nh * hd);
      dspark_block_attention(dq, dKr, dVr, nh, nkv, hd, B, window, scale, P, doutr, nh * hd, dpart, splits, TL, ring);
      expect_bits("dspark_block_attention SWA ring==linear", down(doutr, size_t(B) * nh * hd), got);
      cudaFree(dKr);
      cudaFree(dVr);
      cudaFree(doutr);
    }
    cudaFree(P);
    cudaFree(dq);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dout);
    cudaFree(dpart);
  }

  // 4. dspark_markov_pack, dspark_markov_gate, dspark_combine_logits, dspark_pick_step: three sequences' rows in a
  // launch, each row against float64 and the bits of a launch of its sequence alone.
  {
    const int Rk = 64, H = 256, V = 1024, S = 3, J = 2 * Rk + 2 * H;
    seed("dspark_markov", Rk, H, V);
    Vec st = randv(size_t(S) * Rk, 0.5);
    Vec w1 = randv(size_t(S) * Rk, 0.5);
    Vec hid = randv(size_t(S) * H, 0.5);
    const int ctx[S] = {75, 0, 130};  // the second has no position before it: its ring's row reads as zeros
    float* d_st = up(st);
    float* d_w1 = up(w1);
    float* d_hid = up(hid);
    float* d_joint = dev<float>(size_t(S) * J);
    DSparkSeqs seqs{};
    Vec hring[S];
    DevParams* P[S];
    float* d_hr[S];
    for (int r = 0; r < S; ++r) {
      hring[r] = randv(size_t(kHring) * H, 0.5);
      d_hr[r] = up(hring[r]);
      P[r] = params(ctx[r], 0);
      seqs.e[r].P = P[r];
      seqs.e[r].hring = d_hr[r];
    }
    dspark_markov_pack(seqs, S, d_st, d_w1, d_hid, Rk, H, d_joint, 0);
    Vec got_j = down(d_joint, size_t(S) * J);
    Vec want_j(size_t(S) * J, 0.0);
    for (int r = 0; r < S; ++r) {
      double* row = &want_j[size_t(r) * J];
      std::copy_n(&st[size_t(r) * Rk], Rk, row);
      std::copy_n(&w1[size_t(r) * Rk], Rk, row + Rk);
      std::copy_n(&hid[size_t(r) * H], H, row + 2 * Rk);
      if (ctx[r] > 0) std::copy_n(&hring[r][size_t((ctx[r] - 1) % kHring) * H], H, row + 2 * Rk + H);
    }
    expect("dspark_markov_pack (3 sequences)", got_j, want_j, 1e-6);
    {  // a sequence alone, its embedding's row already in its joint row (w1_rows null: left as it is)
      bool alone = true;
      for (int r = 0; r < S; ++r) {
        Vec init(J, 3.0);
        float* d_j1 = up(init);
        DSparkSeqs one{};
        one.e[0] = seqs.e[r];
        dspark_markov_pack(one, 1, d_st + size_t(r) * Rk, nullptr, d_hid + size_t(r) * H, Rk, H, d_j1, 0);
        const Vec j1 = down(d_j1, J);
        for (int i = 0; i < J; ++i)
          alone = alone && (i >= Rk && i < 2 * Rk ? j1[i] == 3.0 : j1[i] == got_j[size_t(r) * J + i]);
        cudaFree(d_j1);
      }
      std::printf("  %-4s %-48s\n", alone ? "ok" : "FAIL", "dspark_markov_pack: a row == its sequence alone");
      if (!alone) ++g_fail;
    }

    Vec jout = randv(size_t(S) * 3 * Rk, 1.0);
    Vec jbias = randv(3 * Rk, 0.3);
    float* d_jo = up(jout);
    float* d_jb = up(jbias);
    float* d_mk = dev<float>(size_t(S) * Rk);
    float* d_st1 = up(st);
    float* d_mk1 = dev<float>(size_t(S) * Rk);
    dspark_markov_gate(d_jo, d_jb, Rk, d_st, d_mk, S, 0);
    for (int r = 0; r < S; ++r)
      dspark_markov_gate(d_jo + size_t(r) * 3 * Rk, d_jb, Rk, d_st1 + size_t(r) * Rk, d_mk1 + size_t(r) * Rk, 1, 0);
    Vec got_st = down(d_st, size_t(S) * Rk);
    Vec got_mk = down(d_mk, size_t(S) * Rk);
    Vec want_st = st, want_mk(size_t(S) * Rk), jo_b(3 * Rk);
    for (int r = 0; r < S; ++r) {
      for (int i = 0; i < 3 * Rk; ++i) jo_b[i] = jout[size_t(r) * 3 * Rk + i] + jbias[i];
      ops::dspark_markov_gate(jo_b.data(), Rk, &want_st[size_t(r) * Rk], &want_mk[size_t(r) * Rk]);
    }
    expect("dspark_markov_gate state (3 rows)", got_st, want_st, 1e-5);
    expect("dspark_markov_gate markov (3 rows)", got_mk, want_mk, 1e-5);
    expect_bits("dspark_markov_gate state: a row == the row alone", got_st, down(d_st1, size_t(S) * Rk));
    expect_bits("dspark_markov_gate markov: a row == the row alone", got_mk, down(d_mk1, size_t(S) * Rk));

    Vec base = randv(V, 15.0);
    Vec bias = randv(V, 5.0);
    Vec w2b = randv(V, 1.0);
    const float cap = 30.f;
    float* d_base = up(base);
    float* d_bias = up(bias);
    float* d_w2b = up(w2b);
    dspark_combine_logits(d_base, d_bias, d_w2b, V, cap, d_base, 0);
    Vec got_l = down(d_base, V);
    Vec want_l(V);
    for (int i = 0; i < V; ++i) want_l[i] = ops::softcap(base[i] + bias[i] + w2b[i], cap);
    expect("dspark_combine_logits", got_l, want_l, 2e-6);

    // dspark_pick_step: the first sequence commits its pick, the second and third their oracles' tokens.
    int* d_prev = dev<int>(S);
    int* d_drafts[S];
    int* d_or[S];
    const int picked[S] = {77, 78, 79};
    CK(cuda_copy(d_prev, picked, sizeof(picked), cudaMemcpyHostToDevice));
    const int olen[S] = {0, 20, 140}, opos[S] = {75, 10, 130};
    for (int r = 0; r < S; ++r) {
      d_drafts[r] = dev<int>(4);
      DevParams hP{};
      hP.position = opos[r];
      hP.oracle_len = olen[r];
      CK(cuda_copy(P[r], &hP, sizeof(hP), cudaMemcpyHostToDevice));
      std::vector<int> oracle(size_t(std::max(1, olen[r])));
      for (int i = 0; i < olen[r]; ++i) oracle[size_t(i)] = 100 * (r + 1) + i;
      d_or[r] = dev<int>(oracle.size());
      CK(cuda_copy(d_or[r], oracle.data(), oracle.size() * 4, cudaMemcpyHostToDevice));
      seqs.e[r].oracle = olen[r] ? d_or[r] : nullptr;
      seqs.e[r].drafts = d_drafts[r];
    }
    dspark_pick_step(seqs, S, 2, d_prev, 0);
    const auto pr = down_i(d_prev, S);
    const auto dr0 = down_i(d_drafts[0], 4), dr1 = down_i(d_drafts[1], 4), dr2 = down_i(d_drafts[2], 4);
    // (position + 1 + step: 13 of the second's oracle, 133 of the third's)
    const bool pick_ok = dr0[2] == 77 && pr[0] == 77 && dr1[2] == 213 && pr[1] == 213 && dr2[2] == 433 &&
                         pr[2] == 433 && dr0[1] == 0 && dr1[1] == 0 && dr2[3] == 0;
    std::printf("  %-4s %-48s\n", pick_ok ? "ok" : "FAIL", "dspark_pick_step (3 sequences: a pick, two oracles)");
    if (!pick_ok) ++g_fail;

    for (int r = 0; r < S; ++r) {
      cudaFree(P[r]);
      cudaFree(d_hr[r]);
      cudaFree(d_drafts[r]);
      cudaFree(d_or[r]);
    }
    cudaFree(d_st);
    cudaFree(d_w1);
    cudaFree(d_hid);
    cudaFree(d_joint);
    cudaFree(d_jo);
    cudaFree(d_jb);
    cudaFree(d_mk);
    cudaFree(d_st1);
    cudaFree(d_mk1);
    cudaFree(d_base);
    cudaFree(d_bias);
    cudaFree(d_w2b);
    cudaFree(d_prev);
  }

  // 5. The blocks of several sequences in one launch of each kernel (dspark_anchors, dspark_prep_block_seqs,
  // dspark_attn_prep_seqs, dspark_block_attention_seqs): three sequences of 2, 5 and 3 rows at their own positions,
  // the third's cache a ring; each sequence's rows against float64 and the bits of that sequence's own launches
  // (dspark_prep_block, attn_prep, dspark_block_attention).
  for (int hd : {64, 128}) {
    const int S = 3, nh = 6, nkv = 2, H = 256, Rk = 64, R = 10, ring = 32, cap = 400;
    const int rows[S] = {2, 5, 3}, first[S] = {0, 2, 7}, ctx[S] = {45, 0, 300}, anchor[S] = {1234, 7, 99};
    const int window[S] = {16, 0, 24}, rings[S] = {0, 0, ring};
    const int q_dim = nh * hd, kv_dim = nkv * hd, ld = q_dim + 2 * kv_dim + 16, ld_emb = H + 8;
    seed("dspark_block_seqs", hd);
    DSparkBlockSeqs seqs{};
    seqs.n = S;
    DevParams* P[S];
    kv16 *dK[S], *dV[S], *dK1[S], *dV1[S];
    Vec Kc[S], Vc[S];
    for (int i = 0; i < S; ++i) {
      DevParams hP{};
      hP.position = ctx[i];
      hP.anchor = anchor[i];
      P[i] = dev<DevParams>(1);
      CK(cuda_copy(P[i], &hP, sizeof(hP), cudaMemcpyHostToDevice));
      const size_t cells = size_t(rings[i] ? ring : cap) * kv_dim;
      Kc[i] = randv(cells, 0.5), Vc[i] = randv(cells, 0.5);
      round_f16(Kc[i]);
      round_f16(Vc[i]);
      dK[i] = up_f16(Kc[i]), dV[i] = up_f16(Vc[i]), dK1[i] = up_f16(Kc[i]), dV1[i] = up_f16(Vc[i]);
      seqs.e[i] = DSparkBlockSeq{P[i], dK[i], dV[i], first[i], rows[i], window[i], rings[i], 0};
    }
    // the anchors and the blocks' first rows
    Vec emb = randv(size_t(S) * ld_emb, 1.0), tn = randv(H, 1.0), masks = randv(size_t(7) * H, 0.5);
    float *d_emb = up(emb), *d_tn = up(tn), *d_masks = up(masks), *d_dx = dev<float>(size_t(R) * H);
    float *d_dx1 = dev<float>(size_t(R) * H), *d_state = up(Vec(size_t(S) * Rk, 7.0)), *d_state1 = up(Vec(Rk, 7.0));
    int *d_tok = dev<int>(S), *d_prev = dev<int>(S), *d_prev1 = dev<int>(1);
    dspark_anchors(seqs, d_tok, 0);
    dspark_prep_block_seqs(seqs, d_emb, ld_emb, d_tn, 1e-6f, d_masks, H, d_dx, d_prev, d_state, Rk, 0);
    const auto tok = down_i(d_tok, S), prev = down_i(d_prev, S);
    const Vec got_dx = down(d_dx, size_t(R) * H), got_state = down(d_state, size_t(S) * Rk);
    Vec want_dx(size_t(R) * H);
    bool own = true;
    for (int i = 0; i < S; ++i) {
      ops::rmsnorm(&emb[size_t(i) * ld_emb], tn.data(), H, 1e-6, 0.0, &want_dx[size_t(first[i]) * H]);
      std::copy_n(masks.begin(), size_t(rows[i] - 1) * H, want_dx.begin() + size_t(first[i] + 1) * H);
      dspark_prep_block(P[i], d_emb + size_t(i) * ld_emb, d_tn, 1e-6f, d_masks, rows[i], H,
                        d_dx1 + size_t(first[i]) * H, d_prev1, d_state1, Rk, 0);
      own = own && tok[size_t(i)] == anchor[i] && prev[size_t(i)] == anchor[i] && down_i(d_prev1, 1)[0] == anchor[i];
    }
    own = own && std::all_of(got_state.begin(), got_state.end(), [](double v) { return v == 0.0; });
    const std::string tag = " (3 sequences, hd " + std::to_string(hd) + ")";
    expect("dspark_prep_block_seqs dx" + tag, got_dx, want_dx, 1e-5);
    expect_bits("dspark_prep_block_seqs dx: each sequence's own launch", got_dx, down(d_dx1, size_t(R) * H));
    std::printf("  %-4s %-48s\n", own ? "ok" : "FAIL", "dspark_anchors, prev and zero state of each sequence");
    if (!own) ++g_fail;

    // rotary and the K/V of the block rows; a head past binary16's range saturates in both
    Vec qkv = randv(size_t(R) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
    qkv[size_t(3) * ld + q_dim + kv_dim + 5] = 1e6;  // a value of V, row 3
    const float offset = 1.f;
    const double theta = 10000.0;
    float *d_qkv = up(qkv), *d_qn = up(qn), *d_kn = up(kn), *d_q = dev<float>(size_t(R) * q_dim);
    float* d_q1 = dev<float>(size_t(R) * q_dim);
    dspark_attn_prep_seqs(d_qkv, ld, 0, q_dim, q_dim + kv_dim, d_qn, d_kn, offset, 1e-6f, theta, nh, nkv, hd, seqs, d_q,
                          0);
    Vec want_q(size_t(R) * q_dim);
    bool caches = true;
    for (int i = 0; i < S; ++i) {
      for (int r = 0; r < rows[i]; ++r)
        for (int h = 0; h < nh; ++h)
          ops::prep_head(&qkv[size_t(first[i] + r) * ld + h * hd], qn.data(), hd, 1e-6, offset, ctx[i] + r, theta, hd,
                         &want_q[(size_t(first[i] + r) * nh + h) * hd]);
      KvRef kv{dK1[i], dV1[i], nullptr, nullptr};
      kv.saturate = true;
      kv.ring = rings[i];
      attn_prep(d_qkv + size_t(first[i]) * ld, ld, 0, q_dim, q_dim + kv_dim, d_qn, d_kn, offset, 1e-6f, theta, hd, nh,
                nkv, hd, rows[i], P[i], kPosPosition, false, d_q1 + size_t(first[i]) * q_dim, kv, 0);
      const size_t cells = size_t(rings[i] ? ring : cap) * kv_dim;
      const Vec k = down_f16(dK[i], cells), k1 = down_f16(dK1[i], cells);
      const Vec v = down_f16(dV[i], cells), v1 = down_f16(dV1[i], cells);
      caches = caches && bits_equal(k, k1) && bits_equal(v, v1) && k != Kc[i];
    }
    const Vec got_q = down(d_q, size_t(R) * q_dim);
    expect("dspark_attn_prep_seqs q" + tag, got_q, want_q, 1e-5);
    expect_bits("dspark_attn_prep_seqs q: each sequence's own attn_prep", got_q, down(d_q1, size_t(R) * q_dim));
    std::printf("  %-4s %-48s\n", caches ? "ok" : "FAIL", "dspark_attn_prep_seqs K/V: each sequence's own attn_prep");
    if (!caches) ++g_fail;

    // the attention over each one's cache
    const int splits = 16;
    const float scale = 1.f / std::sqrt(float(hd));
    float *d_out = dev<float>(size_t(R) * q_dim), *d_out1 = dev<float>(size_t(R) * q_dim);
    float *d_part = dev<float>(attention_partial_floats(R, nh, hd, splits));
    float *d_part1 = dev<float>(attention_partial_floats(R, nh, hd, splits));
    dspark_block_attention_seqs(d_q, nh, nkv, hd, seqs, scale, d_out, q_dim, d_part, splits, TL);
    Vec want_out(size_t(R) * q_dim, 0.0);
    for (int i = 0; i < S; ++i) {
      dspark_block_attention(d_q + size_t(first[i]) * q_dim, dK[i], dV[i], nh, nkv, hd, rows[i], window[i], scale, P[i],
                             d_out1 + size_t(first[i]) * q_dim, q_dim, d_part1, splits, TL, rings[i]);
      // float64 of the keys the rows read: positions [lo, ctx + rows) of the cache as it stands (a ring's by slot)
      const size_t cells = size_t(rings[i] ? ring : cap) * kv_dim;
      const Vec k = down_f16(dK[i], cells), v = down_f16(dV[i], cells);
      const int lo = window[i] > 0 ? std::max(0, ctx[i] - window[i] + 1) : 0, nk = ctx[i] + rows[i] - lo;
      Vec keys(size_t(nk) * kv_dim), vals(size_t(nk) * kv_dim);
      for (int p = 0; p < nk; ++p) {
        const int cell = rings[i] ? (lo + p) % ring : lo + p;
        std::copy_n(&k[size_t(cell) * kv_dim], kv_dim, &keys[size_t(p) * kv_dim]);
        std::copy_n(&v[size_t(cell) * kv_dim], kv_dim, &vals[size_t(p) * kv_dim]);
      }
      for (int r = 0; r < rows[i]; ++r)
        for (int h = 0; h < nh; ++h)
          ops::attend(&got_q[(size_t(first[i] + r) * nh + h) * hd], keys.data(), vals.data(), nk, nkv, hd,
                      h / (nh / nkv), double(scale), &want_out[(size_t(first[i] + r) * nh + h) * hd]);
    }
    const Vec got_out = down(d_out, size_t(R) * q_dim);
    expect("dspark_block_attention_seqs" + tag, got_out, want_out, 3e-5);
    expect_bits("dspark_block_attention_seqs: each sequence's own launch", got_out, down(d_out1, size_t(R) * q_dim));

    for (int i = 0; i < S; ++i)
      for (void* p : std::initializer_list<void*>{P[i], dK[i], dV[i], dK1[i], dV1[i]}) cudaFree(p);
    for (void* p : std::initializer_list<void*>{d_emb, d_tn, d_masks, d_dx, d_dx1, d_state, d_state1, d_tok, d_prev,
                                                d_prev1, d_qkv, d_qn, d_kn, d_q, d_q1, d_out, d_out1, d_part, d_part1})
      cudaFree(p);
  }

  // 6. A group's launches at their bounds: the tables full, kDraftGroupSeqs sequences of two rows (kDraftGroupRows
  // rows), every other cache a ring: each sequence's rows the bits of its own launches (dspark_prep_block, attn_prep
  // with its K and V cache bytes, dspark_block_attention, dspark_markov_pack) and its own draft (dspark_pick_step);
  // a sequence or a row more than a table holds is refused.
  {
    const int S = kDraftGroupSeqs, R = kDraftGroupRows, nh = 6, nkv = 2, hd = 64, H = 256, Rk = 64, ring = 32;
    const int cap = 400, q_dim = nh * hd, kv_dim = nkv * hd, ld = q_dim + 2 * kv_dim, J = 2 * Rk + 2 * H;
    const int k_off = q_dim, v_off = q_dim + kv_dim;
    const double theta = 10000.0;
    seed("dspark_group_bounds");
    DSparkBlockSeqs blocks{};
    DSparkSeqs steps{};
    blocks.n = S;
    std::vector<DevParams*> P(S);
    std::vector<kv16*> dK(S), dV(S), dK1(S), dV1(S);
    std::vector<float*> d_hr(S);
    std::vector<int*> d_drafts(S);
    std::vector<int> ctx(S), rings(S), window(S);
    for (int i = 0; i < S; ++i) {
      ctx[i] = i == 2 ? 0 : 20 + 37 * i;
      rings[i] = i % 2 ? ring : 0;
      window[i] = rings[i] ? 16 + i : i % 4 == 0 ? 0 : 12 + 4 * i;  // (a ring's window within its cells)
      DevParams hP{};
      hP.position = ctx[i];
      hP.anchor = 11 + 101 * i;
      P[size_t(i)] = dev<DevParams>(1);
      CK(cuda_copy(P[size_t(i)], &hP, sizeof(hP), cudaMemcpyHostToDevice));
      const size_t cells = size_t(rings[i] ? ring : cap) * kv_dim;
      Vec Kc = randv(cells, 0.5), Vc = randv(cells, 0.5);
      dK[size_t(i)] = up_f16(Kc), dV[size_t(i)] = up_f16(Vc), dK1[size_t(i)] = up_f16(Kc), dV1[size_t(i)] = up_f16(Vc);
      d_hr[size_t(i)] = up(randv(size_t(kHring) * H, 0.5));
      d_drafts[size_t(i)] = dev<int>(4);
      blocks.e[i] = DSparkBlockSeq{P[size_t(i)], dK[size_t(i)], dV[size_t(i)], 2 * i, 2, window[i], rings[i], 0};
      steps.e[i] = DSparkSeq{P[size_t(i)], nullptr, d_hr[size_t(i)], nullptr, d_drafts[size_t(i)], nullptr, nullptr};
    }
    float *d_emb = up(randv(size_t(S) * H, 1.0)), *d_tn = up(randv(H, 1.0)), *d_masks = up(randv(H, 0.5));
    float *d_dx = dev<float>(size_t(R) * H), *d_dx1 = dev<float>(size_t(R) * H);
    float *d_state = dev<float>(size_t(S) * Rk), *d_state1 = dev<float>(Rk);
    int *d_tok = dev<int>(S), *d_prev = dev<int>(S), *d_prev1 = dev<int>(1);
    float *d_qkv = up(randv(size_t(R) * ld)), *d_qn = up(randv(hd, 0.2)), *d_kn = up(randv(hd, 0.2));
    float *d_q = dev<float>(size_t(R) * q_dim), *d_q1 = dev<float>(size_t(R) * q_dim);
    float *d_out = dev<float>(size_t(R) * q_dim), *d_out1 = dev<float>(size_t(R) * q_dim);
    const int splits = 16;
    float *d_part = dev<float>(attention_partial_floats(R, nh, hd, splits));
    float *d_part1 = dev<float>(attention_partial_floats(R, nh, hd, splits));
    const float scale = 1.f / std::sqrt(float(hd));
    dspark_anchors(blocks, d_tok, 0);
    dspark_prep_block_seqs(blocks, d_emb, H, d_tn, 1e-6f, d_masks, H, d_dx, d_prev, d_state, Rk, 0);
    dspark_attn_prep_seqs(d_qkv, ld, 0, k_off, v_off, d_qn, d_kn, 1.f, 1e-6f, theta, nh, nkv, hd, blocks, d_q, 0);
    dspark_block_attention_seqs(d_q, nh, nkv, hd, blocks, scale, d_out, q_dim, d_part, splits, TL);
    bool own = true;
    const auto tok = down_i(d_tok, S), prev = down_i(d_prev, S);
    for (int i = 0; i < S; ++i) {
      const size_t at = size_t(2 * i);
      dspark_prep_block(P[size_t(i)], d_emb + size_t(i) * H, d_tn, 1e-6f, d_masks, 2, H, d_dx1 + at * H, d_prev1,
                        d_state1, Rk, 0);
      KvRef kv{dK1[size_t(i)], dV1[size_t(i)], nullptr, nullptr};
      kv.saturate = true;
      kv.ring = rings[i];
      attn_prep(d_qkv + at * ld, ld, 0, k_off, v_off, d_qn, d_kn, 1.f, 1e-6f, theta, hd, nh, nkv, hd, 2, P[size_t(i)],
                kPosPosition, false, d_q1 + at * q_dim, kv, 0);
      dspark_block_attention(d_q1 + at * q_dim, dK1[size_t(i)], dV1[size_t(i)], nh, nkv, hd, 2, window[i], scale,
                             P[size_t(i)], d_out1 + at * q_dim, q_dim, d_part1, splits, TL, rings[i]);
      const size_t cells = size_t(rings[i] ? ring : cap) * kv_dim;
      own = own && tok[size_t(i)] == 11 + 101 * i && prev[size_t(i)] == tok[size_t(i)] &&
            bits_equal(down_f16(dK[size_t(i)], cells), down_f16(dK1[size_t(i)], cells)) &&
            bits_equal(down_f16(dV[size_t(i)], cells), down_f16(dV1[size_t(i)], cells));
    }
    own = own && bits_equal(down(d_dx, size_t(R) * H), down(d_dx1, size_t(R) * H)) &&
          bits_equal(down(d_q, size_t(R) * q_dim), down(d_q1, size_t(R) * q_dim)) &&
          bits_equal(down(d_out, size_t(R) * q_dim), down(d_out1, size_t(R) * q_dim));
    std::printf("  %-4s %-48s\n", own ? "ok" : "FAIL", "a full table's blocks: each sequence's own launches");
    if (!own) ++g_fail;

    // the draft steps' rows of the full table: the joint rows and each sequence's draft
    float *d_st = up(randv(size_t(S) * Rk, 0.5)), *d_w1 = up(randv(size_t(S) * Rk, 0.5));
    float *d_hid = up(randv(size_t(S) * H, 0.5)), *d_joint = dev<float>(size_t(S) * J), *d_joint1 = dev<float>(J);
    dspark_markov_pack(steps, S, d_st, d_w1, d_hid, Rk, H, d_joint, 0);
    const Vec joint = down(d_joint, size_t(S) * J);
    bool rows_own = true;
    for (int i = 0; i < S; ++i) {
      DSparkSeqs one{};
      one.e[0] = steps.e[i];
      dspark_markov_pack(one, 1, d_st + size_t(i) * Rk, d_w1 + size_t(i) * Rk, d_hid + size_t(i) * H, Rk, H,
                         d_joint1, 0);
      const Vec j1 = down(d_joint1, J);
      rows_own = rows_own && std::equal(j1.begin(), j1.end(), joint.begin() + size_t(i) * J);
    }
    std::vector<int> picked(S);
    for (int i = 0; i < S; ++i) picked[size_t(i)] = 500 + 3 * i;
    CK(cuda_copy(d_prev, picked.data(), size_t(S) * sizeof(int), cudaMemcpyHostToDevice));
    dspark_pick_step(steps, S, 1, d_prev, 0);
    for (int i = 0; i < S; ++i) {
      const auto d = down_i(d_drafts[size_t(i)], 4);
      rows_own = rows_own && d[0] == 0 && d[1] == picked[size_t(i)] && d[2] == 0;
    }
    std::printf("  %-4s %-48s\n", rows_own ? "ok" : "FAIL", "a full table's draft steps: each sequence's own");
    if (!rows_own) ++g_fail;

    // past the bounds
    auto refused = [](const std::function<void()>& launch) {
      try {
        launch();
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    DSparkBlockSeqs more = blocks, longer = blocks;
    more.n = S + 1;            // a sequence more than the table's entries
    longer.e[S - 1].rows = 3;  // a row more than a group's
    bool bounded = refused([&] { dspark_anchors(more, d_tok, 0); });
    bounded = bounded && refused([&] {
      dspark_prep_block_seqs(longer, d_emb, H, d_tn, 1e-6f, d_masks, H, d_dx, d_prev, d_state, Rk, 0);
    });
    bounded = bounded && refused([&] {
      dspark_attn_prep_seqs(d_qkv, ld, 0, k_off, v_off, d_qn, d_kn, 1.f, 1e-6f, theta, nh, nkv, hd, longer, d_q, 0);
    });
    bounded = bounded && refused([&] {
      dspark_block_attention_seqs(d_q, nh, nkv, hd, more, scale, d_out, q_dim, d_part, splits, TL);
    });
    bounded = bounded && refused([&] { dspark_markov_pack(steps, S + 1, d_st, d_w1, d_hid, Rk, H, d_joint, 0); });
    bounded = bounded && refused([&] { dspark_pick_step(steps, S + 1, 1, d_prev, 0); });
    std::printf("  %-4s %-48s\n", bounded ? "ok" : "FAIL", "a sequence or a row past a group's tables: refused");
    if (!bounded) ++g_fail;

    for (int i = 0; i < S; ++i)
      for (void* p : std::initializer_list<void*>{P[size_t(i)], dK[size_t(i)], dV[size_t(i)], dK1[size_t(i)],
                                                  dV1[size_t(i)], d_hr[size_t(i)], d_drafts[size_t(i)]})
        cudaFree(p);
    for (void* p : std::initializer_list<void*>{d_emb, d_tn, d_masks, d_dx, d_dx1, d_state, d_state1, d_tok, d_prev,
                                                d_prev1, d_qkv, d_qn, d_kn, d_q, d_q1, d_out, d_out1, d_part, d_part1,
                                                d_st, d_w1, d_hid, d_joint, d_joint1})
      cudaFree(p);
  }
}

void test_inkling2_sublayer_fusion() {
  std::printf("inkling2 shortconv_res_mix_norm + res_src flush\n");
  // 1. shortconv_pass with separate res_src matches memcpy + in-place accumulate bit-for-bit.
  {
    const int R = 6, H = 2560, conv = 4, hist = conv - 1, ch_off = 512, ch_total = H + ch_off;
    seed("inkling2_shortconv_res_src", R, H);
    Vec raw = randv(size_t(R) * H, 1.0);
    Vec cw = randv(size_t(H) * conv, 0.3);
    Vec st0 = randv(size_t(hist) * ch_total, 0.4);
    Vec xsrc = randv(size_t(R) * H, 0.8);
    DevParams* P = params(0, 0);
    const size_t w_stride = size_t(hist) * ch_total;
    float* d_win = dev<float>(FLYX_ROUND_SLOTS * w_stride);
    std::vector<float> h_st0(st0.begin(), st0.end());
    CK(cuda_copy(d_win, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    float* d_raw = up(raw);
    float* d_cw = up(cw);
    float* d_xsrc = up(xsrc);
    float* d_ref = up(xsrc);
    float* d_got = dev<float>(size_t(R) * H);
    shortconv_pass(d_raw, H, d_cw, nullptr, d_win, w_stride, kSlotCur, -1, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, H, conv, 0, P, R, d_ref, H, 0, true);
    shortconv_pass(d_raw, H, d_cw, nullptr, d_win, w_stride, kSlotCur, -1, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, H, conv, 0, P, R, d_got, H, 0, true, d_xsrc);
    expect_device_bits("shortconv_pass res_src == in-place accumulate", d_got, d_ref, size_t(R) * H);
    // An independently stored ShortConv result fixes the rounding before the residual add.
    shortconv_pass(d_raw, H, d_cw, nullptr, d_win, w_stride, kSlotCur, -1, kSkipNever, nullptr, 0, kSlotCur, ch_off,
                   ch_total, H, conv, 0, P, R, d_ref, H, 0, false);
    Vec want = down(d_ref, xsrc.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = float(want[i]) + float(xsrc[i]);
    expect_bits("shortconv residual == stored convolution + residual", down(d_got, want.size()), want);
    cudaFree(P);
    cudaFree(d_win);
    cudaFree(d_raw);
    cudaFree(d_cw);
    cudaFree(d_xsrc);
    cudaFree(d_ref);
    cudaFree(d_got);
  }

  struct Case {
    int rows, H, M, nq;
    SublayerNorm norm;
    bool push, direct, moe_mins;
    bool shift_xsrc = false;
  };
  using Norm = SublayerNorm;
  std::vector<Case> cases{
      {16, 2304, 1, 1, Norm::None, false, true, false},
      {16, 2308, 5, 2, Norm::None, true, false, false},    // partial warp of float4s
      {16, 2305, 7, 3, Norm::None, false, true, false},    // scalar loads
      {16, 2560, 16, 4, Norm::None, true, false, false},
      {16, 2304, 10, 3, Norm::None, true, false, false},
      {16, 2304, 9, 1, Norm::None, false, false, false},
      {16, 2560, 6, 1, Norm::F32, true, false, false},
      {16, 3072, 17, 1, Norm::F32, false, true, false},
      {16, 3069, 10, 1, Norm::F32, false, false, false},   // scalar mix and a partial RMSNorm warp
      {16, 2304, 8, 1, Norm::MoeQ8, false, false, false},
      {16, 2560, 7, 1, Norm::MoeQ8, true, true, true},
      {16, 5120, 3, 1, Norm::MoeQ8, false, true, true},
      {16, 2304, 9, 1, Norm::AttnQ8Split, false, false, false},
      {16, 2304, 10, 3, Norm::AttnQ8Split, true, false, false},
      {16, 2304, 10, 3, Norm::AttnQ8Split, true, false, false, true},
      {16, 2592, 15, 1, Norm::AttnQ8Split, false, false, false},
      {16, 3072, 17, 3, Norm::AttnQ8Split, true, false, false},
      {16, 5120, 4, 3, Norm::AttnQ8Split, true, false, false},
      {16, 2304, 9, 1, Norm::AttnQ8, false, false, false},
      {16, 2592, 15, 1, Norm::AttnQ8, true, false, false},
      {16, 5120, 4, 1, Norm::AttnQ8, false, true, false},
  };
  // The compact bank makes every legal state count and row count inexpensive to exercise.
  for (int m = 1; m <= 64; ++m)
    cases.push_back({1 + (m - 1) % 16, 160, m, 1 + (m - 1) % 4, Norm::None, (m % 2) == 0, false, false});

  // Separate scratch keeps all generic Q8 and split bits available across the prefix launches.
  const size_t scratch_size = scratch_bytes(16, 5120, false);
  uint8_t* scratch_mem = dev<uint8_t>(scratch_size);
  const Scratch scratch = scratch_carve(scratch_mem, scratch_size, 16, 5120, false);
  Launch fused_launch = TL;
  fused_launch.scratch = &scratch;
  auto moe_scratch = [](const Scratch& s) {
    MoeScratch moe{};
    moe.q8_a = s.q8;
    moe.q8_d = s.q8_scale;
    moe.q8_s = s.q8_sums;
    return moe;
  };
  const MoeScratch msc_ref = moe_scratch(*TL.scratch), msc_got = moe_scratch(scratch);

  for (const Case& tc : cases) {
    if (!kernels_fit(sublayer_fits(tc.H), "sublayer, H " + std::to_string(tc.H))) continue;
    const int R = tc.rows, H = tc.H, nb = tc.M - 1 - int(tc.push), nq = tc.nq, conv = 4, hist = conv - 1;
    const int ch_off = 256, ch_total = ch_off + H;
    const size_t w_stride = size_t(hist) * ch_total, r_stride = size_t(R) * ch_total;
    const size_t elems = size_t(R) * H;
    const int next_sel = tc.direct ? kSlotNext : -1;
    const float noff = 0.f, neps = 1e-6f;
    seed("inkling2_sublayer_fusion", R, H, nb, nq, int(tc.push), int(tc.norm), int(tc.moe_mins));
    DevParams* P = params(0, 0);
    float* d_raw = up(randv(elems, 1.0));
    float* d_cw = up(randv(size_t(H) * conv, 0.3));
    Vec xsrc = randv(elems, 0.9);
    if (tc.shift_xsrc) xsrc.insert(xsrc.begin(), 0.);
    float* xsrc_storage = up(xsrc);
    float* d_xsrc = xsrc_storage + int(tc.shift_xsrc);
    float* d_q = up(randv(size_t(nq) * H, 0.5));
    float* d_nw = up(randv(H, 0.5));
    Vec st0 = randv(w_stride, 0.5);
    std::vector<float> history(st0.begin(), st0.end());
    float* d_win_ref = dev<float>(FLYX_ROUND_SLOTS * w_stride);
    float* d_win_got = dev<float>(FLYX_ROUND_SLOTS * w_stride);
    CK(cuda_copy(d_win_ref, history.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
    CK(cuda_copy(d_win_got, d_win_ref, w_stride * sizeof(float), cudaMemcpyDeviceToDevice));
    float* d_rep_ref = dev<float>(kGdnReplaySlots * r_stride);
    float* d_rep_got = dev<float>(kGdnReplaySlots * r_stride);
    float* d_bank_ref = up(randv(size_t(nb + 1) * elems, 0.8));
    float* d_bank_got = dev<float>(size_t(nb + 1) * elems);
    // A shifted x_src selects the original fused scalar dot order even when x_dst is aligned.
    // The unfused mix sees the current residual, so shift that input to reproduce the same lane ownership.
    float* xref_storage = up(xsrc);
    float* d_x_ref = xref_storage + int(tc.shift_xsrc);
    float* d_x_got = dev<float>(elems);
    float* d_mix_ref = dev<float>(nq * elems);
    float* d_mix_got = dev<float>(nq * elems);
    float* d_ny_ref = dev<float>(elems);
    float* d_ny_got = dev<float>(elems);

    if (tc.push)
      CK(cuda_copy(d_bank_ref + nb * elems, d_x_ref, elems * sizeof(float), cudaMemcpyDeviceToDevice));
    shortconv_pass(d_raw, H, d_cw, nullptr, d_win_ref, w_stride, kSlotCur, next_sel, kSkipNever, d_rep_ref, r_stride,
                   kSlotCur, ch_off, ch_total, H, conv, 0, P, R, d_x_ref, H, 0, !tc.push);
    attn_res_mix(d_bank_ref, tc.M - 1, d_x_ref, d_q, nq, R, H, d_mix_ref, 0);
    if (tc.norm == Norm::F32)
      rmsnorm(d_mix_ref, H, d_nw, noff, neps, d_ny_ref, H, R, H, 0);
    else if (tc.norm == Norm::MoeQ8)
      rmsnorm_moe_q8(d_mix_ref, H, d_nw, noff, neps, d_ny_ref, H, R, H, msc_ref, tc.moe_mins, 0);
    else if (tc.norm == Norm::AttnQ8Split)
      rmsnorm_q8_split(d_mix_ref, H, d_nw, noff, neps, R, H, TL);
    else if (tc.norm == Norm::AttnQ8)
      rmsnorm_split(d_mix_ref, H, d_nw, noff, neps, R, H, TL, true);
    const bool q8_rows = tc.norm == Norm::AttnQ8Split || tc.norm == Norm::AttnQ8;  // a round's 8-bit rows, with sums
    const bool vec4_rows = H % 4 == 0 && !tc.shift_xsrc;  // the launcher's float4 rows: every buffer 16-byte aligned

    // Every prefix has the same causal ShortConv inputs. Only the strides between bank states and
    // between query outputs change. The separately launched operations at R give one oracle for all prefixes, and
    // for a row over a cluster of 8 blocks (the default), 4 or one block (option sc_cluster).
    for (int rows = 1; rows <= R; ++rows) {
      if (rows != 1 && rows != 4 && rows != 8 && rows != R) continue;
      const size_t count = size_t(rows) * H, bytes = count * sizeof(float);
      const std::string tag = "sublayer R=" + std::to_string(rows) + "/" + std::to_string(R) +
                              " H=" + std::to_string(H) + " M=" + std::to_string(tc.M) + " nq=" + std::to_string(nq) +
                              " norm=" + std::to_string(int(tc.norm)) + (tc.shift_xsrc ? " shifted x_src" : "");
      bool ok = true;
      std::string ran;  // the blocks a row ran over at each requested size
      for (const int cluster : {8, 4, 1}) {
        if (cluster == 4 && !kEveryKernel) continue;
        KernelOptions cluster_opts = opts(TL);
        cluster_opts.sc_cluster = cluster;
        fused_launch.opt = &cluster_opts;
        // A float4 row runs over the cluster the device gives this kernel (sm_90 and later: the size asked for), any
        // other row over one block.
        const int blocks = vec4_rows ? sublayer_cluster(tc.norm, nq, H, cluster, false) : 1;
        ran += (ran.empty() ? "" : ", ") + std::to_string(blocks);
        if (vec4_rows && sm90_or_newer() && blocks != cluster) {
          std::printf("  FAIL %s cluster=%d: the row ran over %d\n", tag.c_str(), cluster, blocks);
          ok = false;
        }
        if (nb)
          CK(cudaMemcpy2D(d_bank_got, bytes, d_bank_ref, elems * sizeof(float), bytes, nb, cudaMemcpyDeviceToDevice));
        if (tc.push) CK(cudaMemset(d_bank_got + nb * count, 0x55, bytes));
        CK(cudaMemset(d_x_got, 0x55, bytes));
        CK(cudaMemset(d_mix_got, 0x55, nq * bytes));
        CK(cudaMemset(d_ny_got, 0x55, bytes));
        CK(cudaMemset2D(d_rep_got + ch_off, ch_total * sizeof(float), 0x55, H * sizeof(float), rows));
        if (tc.direct)
          CK(cudaMemset2D(d_win_got + w_stride + ch_off, ch_total * sizeof(float), 0x55, H * sizeof(float), hist));
        if (tc.norm == Norm::MoeQ8 || q8_rows) CK(cudaMemset(scratch_mem, 0x55, scratch_size));

        SublayerPostConv spc{d_raw, d_cw, d_win_got, w_stride, kSlotCur, next_sel, kSkipNever,
                             d_rep_got, r_stride, kSlotCur, ch_off, ch_total, conv, tc.push};
        shortconv_res_mix_norm(spc, d_xsrc, d_x_got, d_bank_got, nb, d_q, nq,
                               tc.norm == Norm::None || nq > 1 ? d_mix_got : nullptr, tc.norm, d_nw, noff, neps,
                               d_ny_got, H, tc.norm == Norm::MoeQ8 ? &msc_got : nullptr, tc.moe_mins, P, rows, H,
                               fused_launch);

        auto check = [&](const std::string& name, const auto* got, const auto* ref, size_t n) {
          const size_t nbytes = n * sizeof(*got);
          std::vector<uint8_t> a(nbytes), b(nbytes);
          CK(cuda_copy(a.data(), got, nbytes, cudaMemcpyDeviceToHost));
          CK(cuda_copy(b.data(), ref, nbytes, cudaMemcpyDeviceToHost));
          const auto diff = std::mismatch(a.begin(), a.end(), b.begin());
          if (diff.first != a.end()) {
            std::printf("  FAIL %s cluster=%d %s byte %zu: %02x != %02x\n", tag.c_str(), cluster, name.c_str(),
                        size_t(diff.first - a.begin()), unsigned(*diff.first), unsigned(*diff.second));
            ok = false;
          }
        };
        check("x_dst", d_x_got, d_x_ref, count);
        check("replay", d_rep_got, d_rep_ref, size_t(rows) * ch_total);
        if (tc.push) check("bank push", d_bank_got + nb * count, d_bank_ref + nb * elems, count);
        if (tc.direct && rows == R) {
          check("next window", d_win_got + w_stride, d_win_ref + w_stride, w_stride);
        } else if (tc.direct) {
          // The saved window ends at the last row of this prefix.
          for (int k = 0; k < hist; ++k) {
            const int t = rows - hist + k;
            const float* expected = t < 0 ? d_win_ref + size_t(hist + t) * ch_total + ch_off : d_raw + size_t(t) * H;
            check("next window", d_win_got + w_stride + size_t(k) * ch_total + ch_off, expected, H);
          }
        }
        for (int q = tc.norm == Norm::None ? 0 : 1; q < nq; ++q)
          check("mix q=" + std::to_string(q), d_mix_got + q * count, d_mix_ref + q * elems, count);
        if (tc.norm == Norm::F32 || tc.norm == Norm::MoeQ8) check("norm_y", d_ny_got, d_ny_ref, count);
        if (tc.norm == Norm::MoeQ8 || q8_rows) {
          check("Q8 bytes", scratch.q8, TL.scratch->q8, count);
          check("Q8 scales", scratch.q8_scale, TL.scratch->q8_scale, count / 32);
          if (tc.moe_mins || q8_rows) check("Q8 sums", scratch.q8_sums, TL.scratch->q8_sums, count / 16);
        }
        if (tc.norm == Norm::AttnQ8) {  // the 8-bit rows alone: no bf16 part
          std::vector<uint8_t> part(count * sizeof(bf16));
          CK(cuda_copy(part.data(), scratch.plane(0, rows, H, "the test"), part.size(), cudaMemcpyDeviceToHost));
          if (std::any_of(part.begin(), part.end(), [](uint8_t b) { return b != 0x55; })) {
            std::printf("  FAIL %s cluster=%d wrote a BF16 part\n", tag.c_str(), cluster);
            ok = false;
          }
        }
        if (tc.norm == Norm::AttnQ8Split)
          for (int i = 0; i < 3; ++i)
            check("BF16 part " + std::to_string(i), scratch.plane(i, rows, H, "the test"),
                  TL.scratch->plane(i, rows, H, "the test"), count);
      }
      if (ok) std::printf("  ok   %-48s bit-identical (a row over %s blocks)\n", tag.c_str(), ran.c_str());
      g_fail += !ok;
    }
    cudaFree(P);
    cudaFree(d_raw);
    cudaFree(d_cw);
    cudaFree(xsrc_storage);
    cudaFree(d_q);
    cudaFree(d_nw);
    cudaFree(d_win_ref);
    cudaFree(d_win_got);
    cudaFree(d_rep_ref);
    cudaFree(d_rep_got);
    cudaFree(d_bank_ref);
    cudaFree(d_bank_got);
    cudaFree(xref_storage);
    cudaFree(d_x_got);
    cudaFree(d_mix_ref);
    cudaFree(d_mix_got);
    cudaFree(d_ny_ref);
    cudaFree(d_ny_got);
  }
  cudaFree(scratch_mem);
}

namespace {
// A sequence of a shortconv_res_mix_norm_seqs launch: its rows, the rows of no sequence before it in the launch,
// whether its round writes its next window itself (a plain round's: next_sel kSlotNext, skip kSkipIfStopped) and
// whether it has stopped.
struct SublayerSeqSpec {
  int rows, gap = 0;
  bool direct = false, stopped = false;
};
struct SublayerSeqsCase {
  int H, blocks, queries;  // the bank's blocks before the launch
  SublayerNorm norm;
  bool push, moe_mins;
  int conv = 4;
};

// Where a round's 8-bit row holds value 16 half + i of group `unit` (device.cuh's round_q8_at).
int sublayer_q8_at(int unit, int units, int half) {
  const int span = unit >> 5, in_span = std::min(32, units - (span << 5));
  return (span << 10) + half * 16 * in_span + 16 * (unit & 31);
}
std::vector<uint8_t> device_bytes(const void* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> b(n);
  if (n) CK(cuda_copy(b.data(), p, n, cudaMemcpyDeviceToHost));
  return b;
}
bool all_bytes(const std::vector<uint8_t>& b, uint8_t v) {
  return std::all_of(b.begin(), b.end(), [v](uint8_t x) { return x == v; });
}

// One launch of shortconv_res_mix_norm_seqs for the sequences of `specs` against (a) shortconv_res_mix_norm launched
// for each sequence on its own rows, (b) the generic kernels (a shortconv_pass a sequence, the bank's push,
// attn_res_mix and the norm on every row), byte for byte, and (c) the float64 ops on the launch's inputs.  More than
// FLYX_MAX_ROWS rows in all: a wide round's (Launch::round_rows, the 8-bit rows in a round's layout; no norm in
// three bf16 parts).  One sequence of more than FLYX_MAX_ROWS rows (a wide round of its own): its launch of
// shortconv_res_mix_norm against (b) and (c).
void sublayer_seqs_case(const SublayerSeqsCase& c, const std::vector<SublayerSeqSpec>& specs, const std::string& sets) {
  using Norm = SublayerNorm;
  const int H = c.H, nb = c.blocks, nq = c.queries, conv = c.conv, hist = conv - 1, depth = nb + int(c.push);
  const int ch_off = 256, ch_total = ch_off + H, n = int(specs.size());
  const float noff = 0.f, neps = 1e-6f;
  int most = 0;  // the rows of the sequence of most
  for (const SublayerSeqSpec& q : specs) most = std::max(most, q.rows);
  const bool alone = most > FLYX_MAX_ROWS;  // one sequence's wide round
  const size_t w_stride = size_t(hist) * ch_total, r_stride = size_t(std::max(most, FLYX_MAX_ROWS)) * ch_total;
  const std::string what = "sublayer seqs H=" + std::to_string(H) + " M=" + std::to_string(depth + 1) + " nq=" +
                           std::to_string(nq) + " norm=" + std::to_string(int(c.norm)) + (c.push ? " push" : "") +
                           (c.moe_mins ? " mins" : "") + (conv != 4 ? " conv=" + std::to_string(conv) : "") + ", " +
                           sets;
  seed("inkling2_sublayer_seqs", H, nb, nq, int(c.norm), int(c.push), int(c.moe_mins), conv, n, specs[0].rows);
  std::vector<int> first(specs.size());
  int R = 0;
  for (int i = 0; i < n; ++i) {
    R += specs[size_t(i)].gap;
    first[size_t(i)] = R;
    R += specs[size_t(i)].rows;
  }
  const bool wide = R > FLYX_MAX_ROWS;  // a wide round's rows
  if (wide && c.norm == Norm::AttnQ8Split) return;
  if (alone && n != 1) throw std::logic_error("a sequence's wide round is a round of its own");
  const size_t elems = size_t(R) * H, bytes = elems * sizeof(float);
  const Vec raw = randv(elems, 1.0), cw = randv(size_t(H) * conv, 0.3), xsrc = randv(elems, 0.9);
  const Vec queries = randv(size_t(nq) * H, 0.5), nw = randv(size_t(H), 0.5);
  const Vec bank = randv(size_t(std::max(nb, 1)) * elems, 0.8);
  float *d_raw = up(raw), *d_cw = up(cw), *d_xsrc = up(xsrc), *d_q = up(queries), *d_nw = up(nw), *d_bank = up(bank);

  // Each sequence's parameters, window and replay rows three times over: for its own launch, for the launch of all
  // and for the generic kernels.  The sequences start from different window slots and write different replay slots.
  struct State {
    DevParams* P;
    float *win, *replay;
  };
  std::vector<State> one(specs.size()), all(specs.size()), gen(specs.size());
  std::vector<std::vector<float>> win0(specs.size());
  for (int i = 0; i < n; ++i) {
    win0[size_t(i)] = as_f32(randv(FLYX_ROUND_SLOTS * w_stride, 0.5));
    DevParams p{};
    p.round = i;
    p.stopped = specs[size_t(i)].stopped;
    for (State* s : {&one[size_t(i)], &all[size_t(i)], &gen[size_t(i)]}) {
      s->P = dev<DevParams>(1);
      CK(cuda_copy(s->P, &p, sizeof p, cudaMemcpyHostToDevice));
      s->win = dev<float>(FLYX_ROUND_SLOTS * w_stride);
      s->replay = dev<float>(kGdnReplaySlots * r_stride);
    }
  }
  auto reset_state = [&](std::vector<State>& v) {
    for (int i = 0; i < n; ++i) {
      CK(cuda_copy(v[size_t(i)].win, win0[size_t(i)].data(), FLYX_ROUND_SLOTS * w_stride * 4, cudaMemcpyHostToDevice));
      CK(cudaMemset(v[size_t(i)].replay, 0x55, kGdnReplaySlots * r_stride * 4));
    }
  };
  auto next_sel = [&](int i) { return specs[size_t(i)].direct ? int(kSlotNext) : -1; };
  auto skip = [&](int i) { return specs[size_t(i)].direct ? int(kSkipIfStopped) : int(kSkipNever); };
  auto state_bytes = [&](const State& s) {
    auto b = device_bytes(s.win, FLYX_ROUND_SLOTS * w_stride * 4);
    const auto r = device_bytes(s.replay, kGdnReplaySlots * r_stride * 4);
    b.insert(b.end(), r.begin(), r.end());
    return b;
  };

  // The norm's 8-bit rows and bf16 parts go to a scratch: one for each of the three ways (a wide round's: with
  // room for its rows in 8 bits, the generic kernels' too).
  ScratchRoom room;
  if (wide) room.round_q8 = elems;
  const size_t scratch_size = scratch_bytes(16, 5120, false, false, true, true, kPlanesStaged, room);
  uint8_t *mem_one = dev<uint8_t>(scratch_size), *mem_all = dev<uint8_t>(scratch_size);
  uint8_t* mem_gen = wide ? dev<uint8_t>(scratch_size) : nullptr;
  const Scratch s_one = scratch_carve(mem_one, scratch_size, 16, 5120, false, false, true, true, kPlanesStaged, room);
  const Scratch s_all = scratch_carve(mem_all, scratch_size, 16, 5120, false, false, true, true, kPlanesStaged, room);
  const Scratch s_wide =
      wide ? scratch_carve(mem_gen, scratch_size, 16, 5120, false, false, true, true, kPlanesStaged, room) : Scratch{};
  const Scratch& s_gen = wide ? s_wide : *TL.scratch;
  Launch LG = TL;  // the generic kernels' launch
  LG.scratch = &s_gen;
  LG.round_rows = wide;
  auto moe_scratch = [](const Scratch& s) {
    MoeScratch moe{};
    moe.q8_a = s.q8;
    moe.q8_d = s.q8_scale;
    moe.q8_s = s.q8_sums;
    return moe;
  };
  const MoeScratch msc_one = moe_scratch(s_one), msc_all = moe_scratch(s_all), msc_gen = moe_scratch(s_gen);
  const bool moe_q8 = c.norm == Norm::MoeQ8, round_q8 = c.norm == Norm::AttnQ8Split || c.norm == Norm::AttnQ8;
  const bool q8 = moe_q8 || round_q8, sums = round_q8 || c.moe_mins, parts = c.norm == Norm::AttnQ8Split;
  // The three bf16 parts a row of AttnQ8Split holds beside its 8-bit row (rmsnorm_q8_split's): a float32 norm's high,
  // middle and low parts, whose sum is what the float64 norm is checked against.
  const int planes = parts ? 3 : 0;
  const bool y_rows = c.norm == Norm::F32 || moe_q8, mix_rows = c.norm == Norm::None || nq > 1;
  const int q_lo = c.norm == Norm::None ? 0 : 1;  // a norm takes the first query's mix without writing it
  // What a launch wrote for rows [at, at + rows) of a launch of `total` rows: the residual, the pushed bank block,
  // the mixes, the norm's float32 rows, its 8-bit rows (integers, scales, sums) and its bf16 parts.
  auto rows_bytes = [&](const float* x, const float* bank_rows, const float* mix, const float* ny, const Scratch& sc,
                        int at, int rows, int total) {
    const size_t off = size_t(at) * H, len = size_t(rows) * H;
    auto b = device_bytes(x + off, len * 4);
    auto add = [&b](const std::vector<uint8_t>& v) { b.insert(b.end(), v.begin(), v.end()); };
    if (c.push) add(device_bytes(bank_rows + (size_t(nb) * total + size_t(at)) * H, len * 4));
    if (mix_rows)
      for (int q = q_lo; q < nq; ++q) add(device_bytes(mix + (size_t(q) * total + size_t(at)) * H, len * 4));
    if (y_rows) add(device_bytes(ny + off, len * 4));
    if (q8) {
      add(device_bytes(sc.q8 + off, len));
      add(device_bytes(sc.q8_scale + off / 32, len / 32 * 4));
      if (sums) add(device_bytes(sc.q8_sums + off / 16, len / 16 * 4));
    }
    for (int pl = 0; pl < planes; ++pl) add(device_bytes(sc.plane(pl, total, H, "the test") + off, len * 2));
    return b;
  };

  float *x_all = dev<float>(elems), *bank_all = dev<float>(size_t(depth + 1) * elems);
  float *mix_all = dev<float>(size_t(nq) * elems), *ny_all = dev<float>(elems);
  float *x_gen = dev<float>(elems), *bank_gen = dev<float>(size_t(depth + 1) * elems);
  float *mix_gen = dev<float>(size_t(nq) * elems), *ny_gen = dev<float>(elems);
  auto fill_bank = [&](float* b) {
    if (nb) CK(cuda_copy(b, d_bank, size_t(nb) * bytes, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(b + size_t(nb) * elems, 0x55, bytes));
  };

  // (a) A launch a sequence: its rows of post_raw and x_src, a bank of its rows alone, its own outputs.
  reset_state(one);
  std::vector<std::vector<uint8_t>> want_rows(specs.size()), want_state(specs.size());
  for (int i = 0; i < n && !alone; ++i) {
    const int rows = specs[size_t(i)].rows;
    const size_t at = size_t(first[size_t(i)]) * H, count = size_t(rows) * H;
    float *x1 = dev<float>(count), *bank1 = dev<float>(size_t(depth + 1) * count);
    float *mix1 = dev<float>(size_t(nq) * count), *ny1 = dev<float>(count);
    for (int m = 0; m < nb; ++m)
      CK(cuda_copy(bank1 + size_t(m) * count, d_bank + size_t(m) * elems + at, count * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemset(mem_one, 0x55, scratch_size));
    Launch L1 = TL;
    L1.scratch = &s_one;
    const State& s = one[size_t(i)];
    const SublayerPostConv spc{d_raw + at, d_cw,      s.win,    w_stride, kSlotCur, next_sel(i), skip(i),
                               s.replay,   r_stride,  kSlotCur, ch_off,   ch_total, conv,        c.push};
    shortconv_res_mix_norm(spc, d_xsrc + at, x1, bank1, nb, d_q, nq, mix_rows ? mix1 : nullptr, c.norm, d_nw, noff,
                           neps, ny1, H, moe_q8 ? &msc_one : nullptr, c.moe_mins, s.P, rows, H, L1);
    want_rows[size_t(i)] = rows_bytes(x1, bank1, mix1, ny1, s_one, 0, rows, rows);
    want_state[size_t(i)] = state_bytes(s);
    for (float* p : {x1, bank1, mix1, ny1}) cudaFree(p);
  }

  // (b) The generic kernels: the bank's push and the mix on every row, a shortconv_pass a sequence, the norm.
  reset_state(gen);
  fill_bank(bank_gen);
  CK(cudaMemset(x_gen, 0x55, bytes));
  // The generic kernels' bf16 parts start from the bytes the launches' start from: a part no kernel writes is equal.
  for (int pl = 0; pl < planes; ++pl) CK(cudaMemset(s_gen.plane(pl, R, H, "the test"), 0x55, elems * sizeof(bf16)));
  if (c.push) CK(cuda_copy(bank_gen + size_t(nb) * elems, d_xsrc, bytes, cudaMemcpyDeviceToDevice));
  for (int i = 0; i < n; ++i) {
    const size_t at = size_t(first[size_t(i)]) * H;
    const State& s = gen[size_t(i)];
    shortconv_pass(d_raw + at, H, d_cw, nullptr, s.win, w_stride, kSlotCur, next_sel(i), skip(i), s.replay, r_stride,
                   kSlotCur, ch_off, ch_total, H, conv, 0, s.P, specs[size_t(i)].rows, x_gen + at, H, 0, !c.push,
                   c.push ? nullptr : d_xsrc + at);
  }
  attn_res_mix(bank_gen, depth, x_gen, d_q, nq, R, H, mix_gen, 0);
  if (c.norm == Norm::F32) rmsnorm(mix_gen, H, d_nw, noff, neps, ny_gen, H, R, H, 0);
  else if (moe_q8) rmsnorm_moe_q8(mix_gen, H, d_nw, noff, neps, ny_gen, H, R, H, msc_gen, c.moe_mins, 0);
  else if (c.norm == Norm::AttnQ8Split) rmsnorm_q8_split(mix_gen, H, d_nw, noff, neps, R, H, TL);
  else if (c.norm == Norm::AttnQ8) rmsnorm_split(mix_gen, H, d_nw, noff, neps, R, H, LG, true);
  std::vector<std::vector<uint8_t>> gen_rows(specs.size()), gen_state(specs.size());
  for (int i = 0; i < n; ++i) {
    gen_rows[size_t(i)] =
        rows_bytes(x_gen, bank_gen, mix_gen, ny_gen, s_gen, first[size_t(i)], specs[size_t(i)].rows, R);
    gen_state[size_t(i)] = state_bytes(gen[size_t(i)]);
  }

  // One launch for all of them: the table an entry a row, on the host and on the device.
  std::vector<RelSeq> table(static_cast<size_t>(R));
  for (int i = 0; i < n; ++i) {
    RelSeq e;
    e.P = all[size_t(i)].P;
    e.win = all[size_t(i)].win;
    e.replay = all[size_t(i)].replay;
    e.first = first[size_t(i)];
    e.rows = specs[size_t(i)].rows;
    e.next_sel = next_sel(i);
    e.skip = skip(i);
    for (int r = 0; r < e.rows; ++r) table[size_t(e.first + r)] = e;
  }
  RelSeq* d_table = dev<RelSeq>(table.size());
  CK(cuda_copy(d_table, table.data(), table.size() * sizeof(RelSeq), cudaMemcpyHostToDevice));
  // sc without a sequence's state: the table gives each row's
  const SublayerPostConv spc_all{d_raw,   d_cw,     nullptr,  w_stride, kSlotCur, -1,   kSkipNever,
                                 nullptr, r_stride, kSlotCur, ch_off,   ch_total, conv, c.push};
  bool own = true, generic = true, untouched = true, clustered = true;
  std::string ran;  // the blocks a row ran over at each requested size
  for (const int cluster : {8, 4, 1}) {
    if (cluster == 4 && !kEveryKernel) continue;
    // A float4 row runs over the cluster the device gives this kernel (sm_90 and later: the size asked for), any other
    // row over one block.
    const int blocks = H % 4 == 0 ? sublayer_cluster(c.norm, nq, H, cluster, true) : 1;
    ran += (ran.empty() ? "" : ", ") + std::to_string(blocks);
    clustered = clustered && (H % 4 != 0 || !sm90_or_newer() || blocks == cluster);
    KernelOptions o = opts(TL);
    o.sc_cluster = cluster;
    Launch LA = TL;
    LA.opt = &o;
    LA.scratch = &s_all;
    LA.round_rows = wide;
    reset_state(all);
    fill_bank(bank_all);
    CK(cudaMemset(x_all, 0x55, bytes));
    CK(cudaMemset(mix_all, 0x55, size_t(nq) * bytes));
    CK(cudaMemset(ny_all, 0x55, bytes));
    CK(cudaMemset(mem_all, 0x55, scratch_size));
    if (alone) {  // the sequence's own launch of its wide round
      const State& q = all[0];
      const SublayerPostConv spc{d_raw,    d_cw,     q.win,    w_stride, kSlotCur, next_sel(0), skip(0),
                                 q.replay, r_stride, kSlotCur, ch_off,   ch_total, conv,        c.push};
      shortconv_res_mix_norm(spc, d_xsrc, x_all, bank_all, nb, d_q, nq, mix_rows ? mix_all : nullptr, c.norm, d_nw,
                             noff, neps, ny_all, H, moe_q8 ? &msc_all : nullptr, c.moe_mins, q.P, R, H, LA);
    } else {
      shortconv_res_mix_norm_seqs(table.data(), d_table, R, spc_all, d_xsrc, x_all, bank_all, nb, d_q, nq,
                                  mix_rows ? mix_all : nullptr, c.norm, d_nw, noff, neps, ny_all, H,
                                  moe_q8 ? &msc_all : nullptr, c.moe_mins, H, LA);
    }
    CK(cudaGetLastError());
    for (int i = 0; i < n; ++i) {
      const auto got = rows_bytes(x_all, bank_all, mix_all, ny_all, s_all, first[size_t(i)], specs[size_t(i)].rows, R);
      const auto state = state_bytes(all[size_t(i)]);
      own = own && (alone || (got == want_rows[size_t(i)] && state == want_state[size_t(i)]));
      generic = generic && got == gen_rows[size_t(i)] && state == gen_state[size_t(i)];
    }
    // The rows of no sequence: nothing of them written.
    int r = 0;
    for (int i = 0; i <= n; ++i) {
      const int end = i < n ? first[size_t(i)] : R;
      if (end > r)
        untouched = untouched &&
                    all_bytes(rows_bytes(x_all, bank_all, mix_all, ny_all, s_all, r, end - r, R), 0x55);
      if (i < n) r = end + specs[size_t(i)].rows;
    }
  }
  if (!alone)
    std::printf("  %-4s %s: each sequence's rows, window slots and replay rows the bytes of its own launch "
                "(a row over %s blocks)\n", own ? "ok" : "FAIL", what.c_str(), ran.c_str());
  std::printf("  %-4s %s: %s the generic kernels\n", generic ? "ok" : "FAIL", what.c_str(),
              alone ? "its rows, window slots and replay rows the bytes of" : "and of");
  g_fail += !own + !generic;
  if (!clustered) {
    std::printf("  FAIL %s: a float4 row ran over %s blocks where 8, 4, 1 were asked for\n", what.c_str(), ran.c_str());
    ++g_fail;
  }
  if (!untouched) {
    std::printf("  FAIL %s: wrote a row of no sequence\n", what.c_str());
    ++g_fail;
  }

  // (c) The float64 ops on the launch's inputs (as float32 holds them): each sequence's rows convolved from its
  // window, the residual, the mix over the bank at its rows (from the residual the kernel wrote), the first mix's norm.
  {
    auto f32 = [](Vec v) {
      for (double& x : v) x = double(float(x));
      return v;
    };
    const Vec raw32 = f32(raw), cw32 = f32(cw), xsrc32 = f32(xsrc), q32 = f32(queries), nw32 = f32(nw);
    const Vec bank32 = f32(bank);
    const Vec x_got = down(x_all, elems), mix_got = down(mix_all, size_t(nq) * elems), ny_got = down(ny_all, elems);
    const auto q8_bytes = device_bytes(s_all.q8, elems);
    std::vector<float> q8_d(elems / 32), q8_s(elems / 16);
    if (q8) CK(cuda_copy(q8_d.data(), s_all.q8_scale, q8_d.size() * 4, cudaMemcpyDeviceToHost));
    if (sums) CK(cuda_copy(q8_s.data(), s_all.q8_sums, q8_s.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<Vec> part(static_cast<size_t>(planes));
    for (int pl = 0; pl < planes; ++pl) part[size_t(pl)] = down_bf16(s_all.plane(pl, R, H, "the test"), elems);
    double worst_x = 0, worst_mix = 0, worst_norm = 0;
    bool state_ok = true, q8_ok = true;
    for (int i = 0; i < n; ++i) {
      const SublayerSeqSpec& q = specs[size_t(i)];
      const size_t at = size_t(first[size_t(i)]) * H, count = size_t(q.rows) * H;
      const float* win_in = win0[size_t(i)].data() + size_t(flyx_round_slot(i)) * w_stride;
      Vec st(size_t(hist) * H), y(count);
      for (int k = 0; k < hist; ++k)
        for (int ch = 0; ch < H; ++ch) st[size_t(k) * H + ch] = double(win_in[size_t(k) * ch_total + ch_off + ch]);
      ops::shortconv(raw32.data() + at, cw32.data(), nullptr, st.data(), q.rows, H, conv, 0, y.data());
      Vec want_x(count);
      for (size_t e = 0; e < count; ++e) want_x[e] = c.push ? y[e] : xsrc32[at + e] + y[e];
      const Vec have_x(x_got.begin() + ptrdiff_t(at), x_got.begin() + ptrdiff_t(at + count));
      worst_x = std::max(worst_x, relative_error(have_x, want_x));
      // The next window a plain round wrote: the last rows of the sequence (a stopped one: the window as it was).
      if (q.direct) {
        const Vec got_win = down(all[size_t(i)].win + size_t(flyx_round_slot(i + 1)) * w_stride, w_stride);
        for (int k = 0; k < hist; ++k)
          for (int ch = 0; ch < H; ++ch) {
            const double have = got_win[size_t(k) * ch_total + ch_off + ch];
            const double want = q.stopped ? double(win0[size_t(i)][size_t(flyx_round_slot(i + 1)) * w_stride +
                                                                    size_t(k) * ch_total + ch_off + ch])
                                          : st[size_t(k) * H + ch];
            state_ok = state_ok && have == want;
          }
      }
      for (int r = 0; r < q.rows; ++r) {
        const size_t row = size_t(first[size_t(i)] + r) * H;
        std::vector<const double*> blocks;
        for (int m = 0; m < nb; ++m) blocks.push_back(bank32.data() + size_t(m) * elems + row);
        if (c.push) blocks.push_back(xsrc32.data() + row);
        Vec want_mix(size_t(nq) * H), want_norm(static_cast<size_t>(H));
        ops::attn_res_mix(blocks.data(), depth, x_got.data() + row, q32.data(), nq, H, want_mix.data());
        if (mix_rows)
          for (int qi = q_lo; qi < nq; ++qi) {
            const auto got = mix_got.begin() + ptrdiff_t(size_t(qi) * elems + row);
            const auto want = want_mix.begin() + ptrdiff_t(qi) * H;
            worst_mix = std::max(worst_mix, relative_error(Vec(got, got + H), Vec(want, want + H)));
          }
        if (c.norm == Norm::None) continue;
        ops::rmsnorm(want_mix.data(), nw32.data(), H, neps, noff, want_norm.data());
        Vec have(static_cast<size_t>(H));
        if (y_rows) {
          std::copy_n(ny_got.begin() + ptrdiff_t(row), H, have.begin());
        } else if (parts) {
          for (int ch = 0; ch < H; ++ch) {
            double v = 0;
            for (const Vec& plane : part) v += plane[row + size_t(ch)];
            have[size_t(ch)] = v;
          }
        } else {  // the 8-bit row alone: each value within half a step of its group's scale
          for (int g = 0; g < H / 32; ++g)
            for (int half = 0; half < 2; ++half)
              for (int e = 0; e < 16; ++e) {
                const int ch = 32 * g + 16 * half + e;
                const double d = q8_d[row / 32 + g];
                const double v = d * double(int8_t(q8_bytes[row + sublayer_q8_at(g, H / 32, half) + e]));
                q8_ok = q8_ok && std::fabs(v - want_norm[size_t(ch)]) <= 0.5 * d + 1e-5;
                have[size_t(ch)] = want_norm[size_t(ch)];
              }
        }
        worst_norm = std::max(worst_norm, relative_error(have, want_norm));
        if (q8 && (y_rows || parts)) {  // the 8-bit row: the float32 norm the kernel wrote, by ops::round_q8
          std::vector<float> h32 = as_f32(have);
          std::vector<int8_t> p(static_cast<size_t>(H));
          std::vector<float> d(static_cast<size_t>(H / 32));
          ops::round_q8(h32.data(), H, p.data(), d.data());
          for (int g = 0; g < H / 32; ++g) {
            q8_ok = q8_ok && std::memcmp(&d[size_t(g)], &q8_d[row / 32 + g], 4) == 0;
            int half_sum[2] = {0, 0};
            for (int e = 0; e < 32; ++e) {
              const size_t where = moe_q8 ? row + 32 * g + e : row + sublayer_q8_at(g, H / 32, e >> 4) + (e & 15);
              q8_ok = q8_ok && p[size_t(32 * g + e)] == int8_t(q8_bytes[where]);
              half_sum[e >> 4] += p[size_t(32 * g + e)];
            }
            for (int half = 0; sums && half < 2; ++half) {  // the scale times the sum of each 16 integers
              const float want_sum = d[size_t(g)] * float(half_sum[half]);
              q8_ok = q8_ok && std::memcmp(&want_sum, &q8_s[row / 16 + 2 * g + half], 4) == 0;
            }
          }
        }
      }
    }
    const double tol = 1e-5;
    const bool ok = worst_x <= tol && worst_mix <= tol && worst_norm <= tol && state_ok && q8_ok;
    std::printf("  %-4s %s: vs float64, worst rel err residual %.2e, mix %.2e, norm %.2e (tol %.0e)%s%s\n",
                ok ? "ok" : "FAIL", what.c_str(), worst_x, worst_mix, worst_norm, tol,
                state_ok ? "" : "; NEXT WINDOW", q8_ok ? "" : "; 8-BIT ROWS");
    g_fail += !ok;
  }

  for (std::vector<State>* v : {&one, &all, &gen})
    for (const State& s : *v)
      for (void* p : std::initializer_list<void*>{s.P, s.win, s.replay}) cudaFree(p);
  for (void* p : std::initializer_list<void*>{d_raw, d_cw, d_xsrc, d_q, d_nw, d_bank, x_all, bank_all, mix_all, ny_all,
                                              x_gen, bank_gen, mix_gen, ny_gen, d_table, mem_one, mem_all, mem_gen})
    cudaFree(p);
}
}  // namespace

// shortconv_res_mix_norm_seqs: a round's rows of several sequences in one launch against shortconv_res_mix_norm
// launched for each sequence on its own rows and against the generic kernels, byte for byte (the residual, the pushed
// bank block, the mixes, the norm's float32 rows, 8-bit rows and bf16 parts at the rows' offsets, every sequence's
// window slots and replay rows), and against the float64 ops.  1 to 16 rows in all, sequences of 1 to 16 rows from
// different window and replay slots, plain rounds (a stopped one among them) beside rounds with drafts, rows of no
// sequence between them; every kernel the launch picks from (each norm mode, 1 to 4 queries, rows of up to 2560
// values and of more), with and without the bank's push, a row over clusters of 8 and 4 blocks and over one.  A
// wide round's rows (24, 32 and 64 in all, 16 of a sequence at most) the same way, and a sequence's own wide round
// of 17, 33 and 64 rows (shortconv_res_mix_norm) against the generic kernels and float64: every norm mode but the
// one in three bf16 parts, which takes 1 to 16 rows.
void test_inkling2_sublayer_seqs() {
  std::printf("inkling2 shortconv_res_mix_norm_seqs\n");
  using Norm = SublayerNorm;
  const SublayerSeqsCase cases[] = {
      {2304, 3, 1, Norm::None, false, false},
      {2304, 6, 3, Norm::None, true, false},
      {2308, 4, 2, Norm::None, true, false},     // a partial warp of float4s
      {2305, 5, 4, Norm::None, false, false},    // scalar loads: one block a row
      {2560, 0, 1, Norm::None, true, false, 6},  // the convolution's general path
      {160, 62, 4, Norm::None, true, false, 3},  // every state a mix reads
      {2560, 5, 1, Norm::F32, true, false},
      {3072, 2, 1, Norm::F32, false, false},
      {2304, 6, 1, Norm::MoeQ8, false, false},
      {2560, 4, 1, Norm::MoeQ8, true, true},
      {5120, 1, 1, Norm::MoeQ8, false, true},
      {2304, 6, 1, Norm::AttnQ8Split, false, false},
      {2304, 5, 3, Norm::AttnQ8Split, true, false},
      {2592, 4, 1, Norm::AttnQ8Split, true, false},  // one query on rows of more than 2560 values
      {5120, 2, 3, Norm::AttnQ8Split, false, false},
      {2304, 6, 1, Norm::AttnQ8, false, false},
      {2592, 3, 1, Norm::AttnQ8, true, false},
      {5120, 0, 1, Norm::AttnQ8, false, false},
  };
  std::vector<SublayerSeqSpec> ones, threes;
  for (int i = 0; i < 16; ++i) ones.push_back({1, 0, true, i % 5 == 4});
  for (int i = 0; i < 8; ++i) threes.push_back({3});
  const std::vector<std::pair<const char*, std::vector<SublayerSeqSpec>>> sets = {
      {"one row", {{1, 0, true}}},
      {"3 + 8 + 1 + 4 rows", {{3}, {8}, {1, 0, true}, {4, 0, true}}},
      {"16 sequences of a row", ones},
      {"16 rows of one sequence", {{16}}},
      {"2 + 5 + 1 rows and 3 of none", {{2, 1}, {5, 2}, {1, 0, true, true}}},
      {"8 sequences of 3 rows (a wide round of 24)", threes},
      {"16 + 8 + 1 + 4 rows and 3 of none (a wide round of 32)", {{16}, {8, 2}, {1, 0, true}, {4, 1}}},
      {"16 + 16 + 16 + 16 rows (a wide round of 64)", {{16}, {16}, {16}, {16}}},
      {"17 rows of one sequence (its wide round)", {{17}}},
      {"33 rows of one sequence (its wide round)", {{33}}},
      {"64 rows of one sequence (its wide round)", {{64}}},
  };
  for (const SublayerSeqsCase& c : cases) {
    if (!kernels_fit(sublayer_fits(c.H), "sublayer, H " + std::to_string(c.H))) continue;
    for (const auto& s : sets) sublayer_seqs_case(c, s.second, s.first);
  }
  {  // a table whose entries are not whole sequences' rows, a sequence without a window, a next window that is the
     // one read: errors
    DevParams* P = params(0);
    float* buf = dev<float>(8192);
    RelSeq a;
    a.P = P;
    a.win = buf;
    a.first = 0, a.rows = 2;
    RelSeq torn[2] = {a, a};
    torn[1].first = 1, torn[1].rows = 1;
    RelSeq bare[2] = {a, a};
    bare[0].win = bare[1].win = nullptr;
    RelSeq alias[2] = {a, a};
    alias[0].next_sel = alias[1].next_sel = kSlotCur;
    RelSeq* d_table = dev<RelSeq>(2);
    const SublayerPostConv spc{buf, buf, nullptr, 96, kSlotCur, -1, kSkipNever, nullptr, 0, kSlotCur, 0, 32, 4, false};
    int threw = 0;
    for (const RelSeq* t : {torn, bare, alias}) {
      try {
        shortconv_res_mix_norm_seqs(t, d_table, 2, spc, buf, buf + 4096, nullptr, 0, buf, 1, buf + 2048, Norm::None,
                                    nullptr, 0.f, 1e-6f, nullptr, 32, nullptr, false, 32, TL);
      } catch (const std::invalid_argument&) {
        ++threw;
      }
    }
    std::printf("  %-4s shortconv_res_mix_norm_seqs rejects a torn table, a sequence without a window and a next "
                "window that is the one read\n", threw == 3 ? "ok" : "FAIL");
    g_fail += threw != 3;
    CK(cudaDeviceSynchronize());
    cudaFree(P);
    cudaFree(buf);
    cudaFree(d_table);
  }
}

void test_inkling2_rel_prep_kv_sc() {
  std::printf("inkling2 rel_attn_prep fused KvShortConv\n");
  for (bool is_swa : {true, false}) {
    for (bool fp8 : {false, true}) {
      for (int R : {1, 8}) {
        const int nh = 16, nkv = 4, hd = 128, dr = 16, conv = 4, hist = conv - 1;
        const int q_dim = nh * hd, kv_dim = nkv * hd, ch_total = 2 * kv_dim + 64, pos0 = 25, cap = 64;
        seed("inkling2_rel_prep_kv_sc", int(is_swa), int(fp8), R);
        Vec q_in = randv(size_t(R) * q_dim, 1.0);
        Vec k_raw = randv(size_t(R) * kv_dim, 1.0);
        Vec v_raw = randv(size_t(R) * kv_dim, 1.0);
        Vec r_in = randv(size_t(R) * nh * dr, 1.0);
        Vec qcw = randv(q_dim, 0.5), rcw = randv(nh * dr, 0.5);
        Vec kw = randv(size_t(kv_dim) * conv, 0.3), vw = randv(size_t(kv_dim) * conv, 0.3);
        Vec kdyn = is_swa ? Vec{} : randv(size_t(R) * nkv * conv, 0.2);
        Vec vdyn = is_swa ? Vec{} : randv(size_t(R) * nkv * conv, 0.2);
        Vec st0 = randv(size_t(hist) * ch_total, 0.5);
        std::vector<float> h_st0(st0.begin(), st0.end());

        DevParams* P = params(pos0, 0);
        const size_t w_stride = size_t(hist) * ch_total, r_stride = size_t(R) * ch_total;
        float* d_qin = up(q_in);
        float* d_kraw = up(k_raw);
        float* d_vraw = up(v_raw);
        float* d_rin = up(r_in);
        float* d_qcw = up(qcw);
        float* d_rcw = up(rcw);
        float* d_kw = up(kw);
        float* d_vw = up(vw);
        float* d_kdyn = is_swa ? nullptr : up(kdyn);
        float* d_vdyn = is_swa ? nullptr : up(vdyn);

        float* d_win_ref = dev<float>(FLYX_ROUND_SLOTS * w_stride);
        float* d_win_got = dev<float>(FLYX_ROUND_SLOTS * w_stride);
        CK(cuda_copy(d_win_ref, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_win_got, h_st0.data(), w_stride * sizeof(float), cudaMemcpyHostToDevice));
        float* d_rep_ref = dev<float>(kGdnReplaySlots * r_stride);
        float* d_rep_got = dev<float>(kGdnReplaySlots * r_stride);
        float* d_kconv = dev<float>(size_t(R) * kv_dim);
        float* d_vconv = dev<float>(size_t(R) * kv_dim);
        float* d_qo_ref = dev<float>(size_t(R) * q_dim);
        float* d_qo_got = dev<float>(size_t(R) * q_dim);
        float* d_ro_ref = dev<float>(size_t(R) * nh * dr);
        float* d_ro_got = dev<float>(size_t(R) * nh * dr);

        const size_t kv_elems = size_t(cap) * kv_dim;
        const size_t sc_elems = size_t(cap) * nkv;
        KvRef kv_ref{}, kv_got{};
        if (fp8) {
          kv_ref.k = dev<uint8_t>(kv_elems);
          kv_ref.v = dev<uint8_t>(kv_elems);
          kv_ref.ks = dev<float>(sc_elems);
          kv_ref.vs = dev<float>(sc_elems);
          kv_got.k = dev<uint8_t>(kv_elems);
          kv_got.v = dev<uint8_t>(kv_elems);
          kv_got.ks = dev<float>(sc_elems);
          kv_got.vs = dev<float>(sc_elems);
        } else {
          kv_ref.k = dev<kv16>(kv_elems);
          kv_ref.v = dev<kv16>(kv_elems);
          kv_got.k = dev<kv16>(kv_elems);
          kv_got.v = dev<kv16>(kv_elems);
        }
        const int next_sel = (R == 1) ? kSlotNext : -1;

        // Reference: shortconv_pass(K) + shortconv_pass(V) + rel_attn_prep.
        shortconv_pass(d_kraw, kv_dim, d_kw, d_kdyn, d_win_ref, w_stride, kSlotCur, next_sel, kSkipNever, d_rep_ref,
                       r_stride, kSlotCur, 0, ch_total, kv_dim, conv, nkv, P, R, d_kconv, kv_dim, 0, false);
        shortconv_pass(d_vraw, kv_dim, d_vw, d_vdyn, d_win_ref, w_stride, kSlotCur, next_sel, kSkipNever, d_rep_ref,
                       r_stride, kSlotCur, kv_dim, ch_total, kv_dim, conv, nkv, P, R, d_vconv, kv_dim, 0, false);
        rel_attn_prep(d_qin, q_dim, d_kconv, kv_dim, d_vconv, kv_dim, d_rin, nh * dr, d_qcw, d_rcw, 4.f, 2.f, 1e-6f,
                      128, 0.2f, nh, nkv, hd, dr, R, P, kPosPosition, is_swa, d_qo_ref, d_ro_ref, kv_ref, 0);

        // Fused: single rel_attn_prep with KvShortConv.
        const KvShortConv kv_sc{d_kw,     d_vw,     d_kdyn,   d_vdyn,   d_win_got, w_stride, kSlotCur,
                                next_sel, kSkipNever, d_rep_got, r_stride, kSlotCur,  ch_total, conv};
        rel_attn_prep(d_qin, q_dim, d_kraw, kv_dim, d_vraw, kv_dim, d_rin, nh * dr, d_qcw, d_rcw, 4.f, 2.f, 1e-6f,
                      128, 0.2f, nh, nkv, hd, dr, R, P, kPosPosition, is_swa, d_qo_got, d_ro_got, kv_got, 0, 0, 0,
                      &kv_sc);

        const std::string tag = std::string(is_swa ? "swa" : "global") + (fp8 ? " fp8" : " f16") + " R=" +
                                std::to_string(R);
        expect_device_bits("rel_prep+kv_sc " + tag + " q", d_qo_got, d_qo_ref, size_t(R) * q_dim);
        expect_device_bits("rel_prep+kv_sc " + tag + " r", d_ro_got, d_ro_ref, size_t(R) * nh * dr);
        expect_device_bits("rel_prep+kv_sc " + tag + " replay", d_rep_got, d_rep_ref, r_stride);
        if (next_sel >= 0) expect_device_bits("rel_prep+kv_sc " + tag + " win_out", d_win_got + w_stride, d_win_ref + w_stride, w_stride);
        const size_t kv_bytes = kv_elems * (fp8 ? 1 : 2);
        std::vector<uint8_t> ka(kv_bytes), kb(kv_bytes), va(kv_bytes), vb(kv_bytes);
        CK(cudaDeviceSynchronize());
        CK(cuda_copy(ka.data(), kv_got.k, kv_bytes, cudaMemcpyDeviceToHost));
        CK(cuda_copy(kb.data(), kv_ref.k, kv_bytes, cudaMemcpyDeviceToHost));
        CK(cuda_copy(va.data(), kv_got.v, kv_bytes, cudaMemcpyDeviceToHost));
        CK(cuda_copy(vb.data(), kv_ref.v, kv_bytes, cudaMemcpyDeviceToHost));
        const bool kv_ok = ka == kb && va == vb;
        std::printf("  %-4s %-48s %s\n", kv_ok ? "ok" : "FAIL", ("rel_prep+kv_sc " + tag + " KV bytes").c_str(),
                    kv_ok ? "bit-identical" : "BIT MISMATCH");
        g_fail += !kv_ok;
        if (fp8) {
          expect_device_bits("rel_prep+kv_sc " + tag + " ks", kv_got.ks, kv_ref.ks, sc_elems);
          expect_device_bits("rel_prep+kv_sc " + tag + " vs", kv_got.vs, kv_ref.vs, sc_elems);
          cudaFree(kv_ref.ks);
          cudaFree(kv_ref.vs);
          cudaFree(kv_got.ks);
          cudaFree(kv_got.vs);
        }
        cudaFree(kv_ref.k);
        cudaFree(kv_ref.v);
        cudaFree(kv_got.k);
        cudaFree(kv_got.v);
        cudaFree(P);
        cudaFree(d_qin);
        cudaFree(d_kraw);
        cudaFree(d_vraw);
        cudaFree(d_rin);
        cudaFree(d_qcw);
        cudaFree(d_rcw);
        cudaFree(d_kw);
        cudaFree(d_vw);
        if (d_kdyn) cudaFree(d_kdyn);
        if (d_vdyn) cudaFree(d_vdyn);
        cudaFree(d_win_ref);
        cudaFree(d_win_got);
        cudaFree(d_rep_ref);
        cudaFree(d_rep_got);
        cudaFree(d_kconv);
        cudaFree(d_vconv);
        cudaFree(d_qo_ref);
        cudaFree(d_qo_got);
        cudaFree(d_ro_ref);
        cudaFree(d_ro_got);
      }
    }
  }
}

namespace {
struct RelSeqsShape {
  const char* name;
  int nh, nkv, hd, d_rel, rel_extent, window, ring;
  bool per_head;
};
// A sequence of a launch: its rows, its position before them, the rows of no sequence before it in the launch,
// whether it is a round that writes its next window itself (a plain round's: next_sel kSlotNext, skip kSkipIfStopped),
// the bits of the low-bit copy its cache has beside the exact K/V (0: none), and the slots of its cache where they
// are not the shape's (0: a slot a position; -1: the shape's).
struct RelSeqSpec {
  int rows, position, gap = 0;
  bool direct = false, stopped = false;
  int copy = 0;
  int ring = -1;
};

void seqs_expect(const std::string& what, bool same) {
  std::printf("  %-4s %s\n", same ? "ok" : "FAIL", what.c_str());
  g_fail += !same;
}

// Whether a launcher refuses its operands (throws std::invalid_argument).
bool refused(const std::function<void()>& launch) {
  try {
    launch();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// One launch of each kernel for the sequences of `specs` against a launch a sequence (the launch's options o;
// counters: with the scratch whose counters the round kernel's last block reduces by, else its reducer kernel).
// far_least: option attn_round_far (-1: its default); pdl: programmatic dependent launches, with which the float32
// round kernel starts abreast of the far kernel.
void rel_seqs_case(const RelSeqsShape& c, bool fp8, bool fused_sc, bool counters, const std::vector<RelSeqSpec>& specs,
                   const std::string& sets, int far_least = -1, bool pdl = true) {
  const int nh = c.nh, nkv = c.nkv, hd = c.hd, dr = c.d_rel, q_dim = nh * hd, kv_dim = nkv * hd;
  const int conv = 4, hist = conv - 1, ch_total = 2 * kv_dim + 64, splits = 64;
  const bool is_swa = c.window > 0;
  const float qk_clip = 6.f, rel_clip = 4.f, v_eps = 1e-6f, log_alpha = 0.25f;
  const int log_floor = 32;
  const std::string what = std::string(c.name) + (fp8 ? " fp8" : " f16") + (fused_sc ? "" : ", no fused ShortConv") +
                           (counters ? "" : ", reducer kernel") + ", " + sets +
                           (far_least >= 0 ? ", far tiles from " + std::to_string(far_least) + " on" : "") +
                           (pdl ? "" : ", no dependent launch");
  seed("inkling2_rel_seqs", hd, c.window, int(fp8), int(fused_sc), int(specs.size()), specs[0].rows);
  KernelOptions o = opts(TL);
  if (c.per_head) o.attention = kAttnPerHead;
  if (far_least >= 0) o.attn_round_far = far_least;  // -1: the option's default
  o.pdl = pdl;
  Launch LC = TL;
  LC.opt = &o;
  LC.round_rows = true;
  if (!counters) LC.scratch = nullptr;

  const int n = int(specs.size());
  std::vector<int> first(specs.size());
  int R = 0, most = FLYX_MAX_ROWS;  // the launch's rows; the most rows of a sequence, a round's at least
  for (int i = 0; i < n; ++i) {
    R += specs[size_t(i)].gap;
    first[size_t(i)] = R;
    R += specs[size_t(i)].rows;
    most = std::max(most, specs[size_t(i)].rows);
  }
  auto ring_of = [&](int i) { return specs[size_t(i)].ring >= 0 ? specs[size_t(i)].ring : c.ring; };
  float* d_qin = up(randv(size_t(R) * q_dim, 1.0));
  float* d_kin = up(randv(size_t(R) * kv_dim, 1.0));
  float* d_vin = up(randv(size_t(R) * kv_dim, 1.0));
  float* d_rin = up(randv(size_t(R) * nh * dr, 1.0));
  const Vec gate = randv(size_t(R) * q_dim, 1.0), sink = randv(size_t(R) * nh, 0.5);
  const Vec rel_bias = randv(size_t(c.rel_extent) * dr, 0.3);
  float *d_gate = up(gate), *d_sink = up(sink), *d_rb = up(rel_bias);
  float *d_qcw = up(randv(size_t(q_dim), 0.5)), *d_rcw = up(randv(size_t(nh) * dr, 0.5));
  float *d_kw = up(randv(size_t(kv_dim) * conv, 0.3)), *d_vw = up(randv(size_t(kv_dim) * conv, 0.3));
  // dynamic taps where the layer has them: a global block's
  float* d_kdyn = (fused_sc && !is_swa) ? up(randv(size_t(R) * nkv * conv, 0.2)) : nullptr;
  float* d_vdyn = (fused_sc && !is_swa) ? up(randv(size_t(R) * nkv * conv, 0.2)) : nullptr;

  struct State {
    void *k, *v;
    float *ks, *vs;
    DevParams* P;
    float *win, *replay;
    uint32_t *kq = nullptr, *vq = nullptr;  // the low-bit copy's words and grids, where the sequence has one
    __half2 *kqs = nullptr, *vqs = nullptr;
    KvRef kv() const { return KvRef{k, v, ks, vs}; }
  };
  const size_t w_stride = size_t(hist) * ch_total, r_stride = size_t(most) * ch_total;
  std::vector<State> one(specs.size()), all(specs.size());
  std::vector<size_t> slots(specs.size());
  for (int i = 0; i < n; ++i) {
    const RelSeqSpec& q = specs[size_t(i)];
    const size_t cap = ring_of(i) > 0 ? size_t(ring_of(i)) : size_t(q.position + q.rows + 16), e = cap * kv_dim;
    slots[size_t(i)] = cap;
    std::vector<uint8_t> k8(e), v8(e);
    std::vector<float> ks(cap * nkv), vs(cap * nkv);
    std::vector<uint16_t> k16(e), v16(e);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.001f, 0.01f);
    for (size_t j = 0; j < e; ++j) {  // the cache before the round (e4m3: no NaN code)
      k8[j] = uint8_t(byte(rng)), v8[j] = uint8_t(byte(rng));
      if ((k8[j] & 0x7f) == 0x7f) k8[j] ^= 1;
      if ((v8[j] & 0x7f) == 0x7f) v8[j] ^= 1;
    }
    for (size_t j = 0; j < ks.size(); ++j) ks[j] = sc(rng), vs[j] = sc(rng);
    const Vec kx = randv(e, 0.5), vx = randv(e, 0.5);
    for (size_t j = 0; j < e; ++j) k16[j] = to_f16(kx[j]), v16[j] = to_f16(vx[j]);
    const std::vector<float> win = as_f32(randv(FLYX_ROUND_SLOTS * w_stride, 0.5));
    DevParams p{};
    p.position = q.position;
    p.round = i;  // the sequences' window and replay slots differ
    p.stopped = q.stopped;
    for (State* s : {&one[size_t(i)], &all[size_t(i)]}) {
      const size_t bytes = e * (fp8 ? 1 : 2);
      s->k = dev<uint8_t>(bytes);
      s->v = dev<uint8_t>(bytes);
      CK(cuda_copy(s->k, fp8 ? static_cast<const void*>(k8.data()) : k16.data(), bytes, cudaMemcpyHostToDevice));
      CK(cuda_copy(s->v, fp8 ? static_cast<const void*>(v8.data()) : v16.data(), bytes, cudaMemcpyHostToDevice));
      s->ks = fp8 ? dev<float>(ks.size()) : nullptr;
      s->vs = fp8 ? dev<float>(vs.size()) : nullptr;
      if (fp8) {
        CK(cuda_copy(s->ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
        CK(cuda_copy(s->vs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
      }
      s->P = dev<DevParams>(1);
      CK(cuda_copy(s->P, &p, sizeof p, cudaMemcpyHostToDevice));
      s->win = dev<float>(win.size());
      CK(cuda_copy(s->win, win.data(), win.size() * 4, cudaMemcpyHostToDevice));
      s->replay = dev<float>(kGdnReplaySlots * r_stride);
      if (q.copy) {  // every word and grid 0xcd before the round: what the round's rows do not write stays so
        const size_t words = size_t(strata_positions(int(cap))) * nkv * strata_words(hd, q.copy), grids = cap * nkv;
        s->kq = dev<uint32_t>(words), s->vq = dev<uint32_t>(words);
        s->kqs = dev<__half2>(grids), s->vqs = dev<__half2>(grids);
        CK(cudaMemset(s->kq, 0xcd, words * 4));
        CK(cudaMemset(s->vq, 0xcd, words * 4));
        CK(cudaMemset(s->kqs, 0xcd, grids * sizeof(__half2)));
        CK(cudaMemset(s->vqs, 0xcd, grids * sizeof(__half2)));
      }
    }
  }
  auto kv_of = [&](int i, const State& s) {
    KvRef kv = s.kv();
    kv.ring = ring_of(i);
    if (const int bits = specs[size_t(i)].copy) {
      kv.kq = s.kq, kv.vq = s.vq, kv.kqs = s.kqs, kv.vqs = s.vqs;
      kv.bits = bits, kv.words = strata_words(hd, bits);
    }
    return kv;
  };
  auto next_sel = [&](int i) { return specs[size_t(i)].direct ? int(kSlotNext) : -1; };
  auto skip = [&](int i) { return specs[size_t(i)].direct ? int(kSkipIfStopped) : int(kSkipNever); };

  const size_t q_floats = size_t(R) * q_dim, r_floats = size_t(R) * nh * dr;
  float *q1 = dev<float>(q_floats), *q2 = dev<float>(q_floats), *r1 = dev<float>(r_floats), *r2 = dev<float>(r_floats);
  float *out1 = dev<float>(q_floats), *out2 = dev<float>(q_floats);
  for (float* p : {q1, q2, out1, out2}) CK(cudaMemset(p, 0xff, q_floats * 4));  // NaN: rows of no sequence stay so
  CK(cudaMemset(r1, 0xff, r_floats * 4));
  CK(cudaMemset(r2, 0xff, r_floats * 4));
  float *part1 = dev<float>(attention_partial_floats(most, nh, hd, splits)),
        *part2 = dev<float>(attention_partial_floats(R, nh, hd, splits));

  // A launch a sequence: its rows of the launch's row buffers, its own cache, parameters, window and replay.
  std::vector<Q8Rows> q8_one(specs.size());
  std::vector<std::vector<uint8_t>> planes_one(specs.size());
  // the fused outputs: the scratch's 8-bit rows (a round's, and a wide round's of more than FLYX_MAX_ROWS rows: the
  // rows the output projection reads there) and its bf16 planes (a round's 16 rows at most)
  const bool staged = counters && hd % 32 == 0, parts = staged && R <= FLYX_MAX_ROWS;
  if (staged && size_t(R) * q_dim > TL.scratch->q8_round_cap)
    throw std::logic_error("the test scratch holds no round of " + std::to_string(R) + " rows in 8 bits");
  for (int i = 0; i < n; ++i) {
    const RelSeqSpec& q = specs[size_t(i)];
    const State& s = one[size_t(i)];
    const KvRef kv = kv_of(i, s);
    const size_t at = size_t(first[size_t(i)]);
    const KvShortConv sc{d_kw, d_vw, d_kdyn ? d_kdyn + at * nkv * conv : nullptr,
                         d_vdyn ? d_vdyn + at * nkv * conv : nullptr, s.win, w_stride, kSlotCur, next_sel(i), skip(i),
                         s.replay, r_stride, kSlotCur, ch_total, conv};
    rel_attn_prep(d_qin + at * q_dim, q_dim, d_kin + at * kv_dim, kv_dim, d_vin + at * kv_dim, kv_dim,
                  d_rin + at * nh * dr, nh * dr, d_qcw, d_rcw, qk_clip, rel_clip, v_eps, log_floor, log_alpha, nh, nkv,
                  hd, dr, q.rows, s.P, kPosPosition, is_swa, q1 + at * q_dim, r1 + at * nh * dr, kv, 0, 0, 0,
                  fused_sc ? &sc : nullptr);
    auto attend = [&](float* out, bool q8) {
      rel_attention(q1 + at * q_dim, r1 + at * nh * dr, kv, d_rb, d_sink + at * nh, nh, d_gate + at * q_dim, q_dim, nh,
                    nkv, hd, dr, c.rel_extent, c.window, q.rows, s.P, out, q_dim, part1, splits, LC, 0, {}, q8);
    };
    attend(out1 + at * q_dim, false);
    if (staged) {
      attend(nullptr, true);
      q8_one[size_t(i)] = q8_rows(q.rows, q_dim, true);
    }
    if (parts) {
      attend(nullptr, false);
      for (int pl = 0; pl < 3; ++pl) {
        const auto b = device_bytes(TL.scratch->plane(pl, q.rows, q_dim, "test"), size_t(q.rows) * q_dim * 2);
        planes_one[size_t(i)].insert(planes_one[size_t(i)].end(), b.begin(), b.end());
      }
    }
  }

  // One launch: the table an entry a row, on the host and on the device.
  std::vector<RelSeq> table(static_cast<size_t>(R));
  for (int i = 0; i < n; ++i) {
    const State& s = all[size_t(i)];
    RelSeq e;
    e.kv = kv_of(i, s);
    e.P = s.P;
    e.win = s.win;
    e.replay = s.replay;
    e.first = first[size_t(i)];
    e.rows = specs[size_t(i)].rows;
    e.next_sel = next_sel(i);
    e.skip = skip(i);
    for (int r = 0; r < e.rows; ++r) table[size_t(e.first + r)] = e;
  }
  RelSeq* d_table = dev<RelSeq>(table.size());
  CK(cuda_copy(d_table, table.data(), table.size() * sizeof(RelSeq), cudaMemcpyHostToDevice));
  const KvShortConv sc_all{d_kw,   d_vw,    d_kdyn, d_vdyn,   nullptr,  w_stride, kSlotCur,
                           -1,     kSkipNever, nullptr, r_stride, kSlotCur, ch_total, conv};
  bool ran = rel_attn_prep_seqs(table.data(), d_table, R, d_qin, q_dim, d_kin, kv_dim, d_vin, kv_dim, d_rin, nh * dr,
                                d_qcw, d_rcw, qk_clip, rel_clip, v_eps, log_floor, log_alpha, nh, nkv, hd, dr, is_swa,
                                q2, r2, 0, fused_sc ? &sc_all : nullptr);
  auto attend_all = [&](float* out, bool q8) {
    return rel_attention_seqs(table.data(), d_table, R, q2, r2, d_rb, d_sink, nh, d_gate, q_dim, nh, nkv, hd, dr,
                              c.rel_extent, c.window, out, q_dim, part2, splits, LC, q8);
  };
  ran = attend_all(out2, false) && ran;
  CK(cudaGetLastError());
  seqs_expect(what + ": launched", ran);
  seqs_expect(what + ": q and r",
              device_bytes(q1, q_floats * 4) == device_bytes(q2, q_floats * 4) &&
                  device_bytes(r1, r_floats * 4) == device_bytes(r2, r_floats * 4));
  bool cache = true, sconv = true, copies = true, any_copy = false;
  for (int i = 0; i < n; ++i) {
    const State &a = one[size_t(i)], &b = all[size_t(i)];
    const size_t bytes = slots[size_t(i)] * kv_dim * (fp8 ? 1 : 2), scales = slots[size_t(i)] * nkv * 4;
    cache = device_bytes(a.k, bytes) == device_bytes(b.k, bytes) && cache;
    cache = device_bytes(a.v, bytes) == device_bytes(b.v, bytes) && cache;
    if (fp8)
      cache = device_bytes(a.ks, scales) == device_bytes(b.ks, scales) &&
              device_bytes(a.vs, scales) == device_bytes(b.vs, scales) && cache;
    if (const int bits = specs[size_t(i)].copy) {
      const size_t words = size_t(strata_positions(int(slots[size_t(i)]))) * nkv * strata_words(hd, bits) * 4;
      const size_t grids = slots[size_t(i)] * nkv * sizeof(__half2);
      const auto kq = device_bytes(a.kq, words), kqs = device_bytes(a.kqs, grids);
      copies = kq == device_bytes(b.kq, words) && device_bytes(a.vq, words) == device_bytes(b.vq, words) &&
               kqs == device_bytes(b.kqs, grids) && device_bytes(a.vqs, grids) == device_bytes(b.vqs, grids) && copies;
      // ... and the round wrote it: its first row's grid of KV head 0 is no longer the fill
      const size_t g0 = size_t(specs[size_t(i)].position) * nkv * sizeof(__half2);
      copies = !(kqs[g0] == 0xcd && kqs[g0 + 1] == 0xcd && kqs[g0 + 2] == 0xcd && kqs[g0 + 3] == 0xcd) && copies;
      any_copy = true;
    }
    sconv = device_bytes(a.win, FLYX_ROUND_SLOTS * w_stride * 4) == device_bytes(b.win, FLYX_ROUND_SLOTS * w_stride * 4) &&
            device_bytes(a.replay, kGdnReplaySlots * r_stride * 4) ==
                device_bytes(b.replay, kGdnReplaySlots * r_stride * 4) && sconv;
  }
  seqs_expect(what + ": the caches" + (fp8 ? " and their scales" : ""), cache);
  if (any_copy) seqs_expect(what + ": the low-bit copies' words and grids", copies);
  if (fused_sc) seqs_expect(what + ": the K/V ShortConv's replay rows and next windows", sconv);
  seqs_expect(what + ": float32 outputs", device_bytes(out1, q_floats * 4) == device_bytes(out2, q_floats * 4));
  if (staged) {
    // The fused outputs at the rows' offsets: the scratch's rows poisoned first, so that a row no block wrote shows.
    const Scratch& ts = *TL.scratch;
    CK(cudaMemset(ts.q8, 0x55, q_floats));
    CK(cudaMemset(ts.q8_scale, 0x55, q_floats / 32 * 4));
    CK(cudaMemset(ts.q8_sums, 0x55, q_floats / 16 * 4));
    ran = attend_all(nullptr, true);
    const Q8Rows got = q8_rows(R, q_dim, true);
    bool same = ran;
    for (int i = 0; i < n; ++i) {
      const Q8Rows& w = q8_one[size_t(i)];
      const size_t at = size_t(first[size_t(i)]) * q_dim;
      same = same && std::memcmp(got.q.data() + at, w.q.data(), w.q.size()) == 0 &&
             std::memcmp(got.d.data() + at / 32, w.d.data(), w.d.size() * 4) == 0 &&
             std::memcmp(got.sums.data() + at / 16, w.sums.data(), w.sums.size() * 4) == 0;
    }
    seqs_expect(what + ": 8-bit output rows (integers, scales, sums) at their rows' offsets", same);
  }
  if (parts) {
    const Scratch& ts = *TL.scratch;
    for (int pl = 0; pl < 3; ++pl) CK(cudaMemset(ts.plane(pl, R, q_dim, "test"), 0x55, q_floats * 2));
    ran = attend_all(nullptr, false);
    bool same = ran;
    for (int i = 0; i < n; ++i) {
      const size_t at = size_t(first[size_t(i)]) * q_dim * 2, len = size_t(specs[size_t(i)].rows) * q_dim * 2;
      for (int pl = 0; pl < 3; ++pl) {
        const auto b = device_bytes(reinterpret_cast<const uint8_t*>(ts.plane(pl, R, q_dim, "test")) + at, len);
        same = same && std::memcmp(b.data(), planes_one[size_t(i)].data() + size_t(pl) * len, len) == 0;
      }
    }
    seqs_expect(what + ": bf16 output parts at their rows' offsets", same);
  }
  // Against the float64 attention on what the kernels read: the q and r the prep wrote, each cache as it holds it.
  {
    const Vec q_att = down(q2, q_floats), r_att = down(r2, r_floats), got = down(out2, q_floats);
    const double scale = 1.0 / std::sqrt(double(hd));
    double worst = 0.0;
    bool far_rows = false;
    for (int i = 0; i < n; ++i) {
      const RelSeqSpec& q = specs[size_t(i)];
      const State& s = all[size_t(i)];
      const size_t cap = slots[size_t(i)], e = cap * kv_dim, total = size_t(q.position + q.rows);
      const auto kb = device_bytes(s.k, e * (fp8 ? 1 : 2)), vb = device_bytes(s.v, e * (fp8 ? 1 : 2));
      std::vector<float> ks, vs;
      if (fp8) {
        ks.resize(cap * nkv), vs.resize(cap * nkv);
        CK(cuda_copy(ks.data(), s.ks, ks.size() * 4, cudaMemcpyDeviceToHost));
        CK(cuda_copy(vs.data(), s.vs, vs.size() * 4, cudaMemcpyDeviceToHost));
      }
      Vec K(total * kv_dim, 0.0), V(total * kv_dim, 0.0);
      const size_t lo = c.window > 0 ? size_t(std::max(0, q.position - c.window + 1)) : 0;
      for (size_t j = lo; j < total; ++j) {
        const size_t slot = ring_of(i) > 0 ? j % size_t(ring_of(i)) : j;
        for (int x = 0; x < kv_dim; ++x) {
          const size_t src = slot * kv_dim + x, dst = j * kv_dim + x;
          if (fp8) {
            K[dst] = ops::e4m3_to_double(kb[src]) * double(ks[slot * nkv + x / hd]);
            V[dst] = ops::e4m3_to_double(vb[src]) * double(vs[slot * nkv + x / hd]);
          } else {
            uint16_t ku, vu;
            std::memcpy(&ku, kb.data() + 2 * src, 2);
            std::memcpy(&vu, vb.data() + 2 * src, 2);
            K[dst] = from_f16(ku);
            V[dst] = from_f16(vu);
          }
        }
      }
      for (int r = 0; r < q.rows; ++r) {
        const size_t row = size_t(first[size_t(i)] + r);
        Vec want(static_cast<size_t>(q_dim));
        const Vec have(got.begin() + ptrdiff_t(row * q_dim), got.begin() + ptrdiff_t((row + 1) * q_dim));
        for (int hh = 0; hh < nh; ++hh) {
          ops::attend_rel(&q_att[(row * nh + hh) * hd], &r_att[(row * nh + hh) * dr], K.data(), V.data(),
                          rel_bias.data(), sink[row * nh + hh], q.position + r, c.window, nkv, hd, dr, c.rel_extent,
                          hh / (nh / nkv), scale, &want[size_t(hh) * hd]);
          for (int d = 0; d < hd; ++d) want[size_t(hh) * hd + d] *= ops::sigmoid(gate[row * q_dim + hh * hd + d]);
        }
        worst = std::max(worst, relative_error(have, want));
        // A row whose far key tiles the far kernel took (k_rel_round_far's rule): binary16 queries and weights.
        const int tiles = (q.position + r - c.rel_extent + 1) / 32;
        far_rows = far_rows || (c.hd == 128 && nh == 3 * nkv && dr == 16 && !c.per_head && c.window <= 0 &&
                                ring_of(i) <= 0 && o.attn_round_far > 0 && tiles >= o.attn_round_far);
      }
    }
    const double tol = far_rows ? (fp8 ? 3e-3 : 2e-3) : fp8 ? 5e-4 : 3e-5;
    std::printf("  %-4s %s: outputs vs float64, worst row rel err %.2e (tol %.0e)\n", worst <= tol ? "ok" : "FAIL",
                what.c_str(), worst, tol);
    g_fail += !(worst <= tol);
  }
  if (counters && c.hd == 128 && nh == 3 * nkv && dr == 16 && !c.per_head) {
    const auto counts = down_i(TL.scratch->round_count, size_t(R) * nkv);
    seqs_expect(what + ": the split counters zero after the launches",
                std::all_of(counts.begin(), counts.end(), [](int v) { return v == 0; }));
  }
  for (std::vector<State>* v : {&one, &all})
    for (const State& s : *v)
      for (void* p : std::initializer_list<void*>{s.k, s.v, s.ks, s.vs, s.P, s.win, s.replay, s.kq, s.vq, s.kqs, s.vqs})
        cudaFree(p);
  for (void* p : std::initializer_list<void*>{d_qin, d_kin, d_vin, d_rin, d_gate, d_sink, d_rb, d_qcw, d_rcw, d_kw,
                                              d_vw, d_kdyn, d_vdyn, q1, q2, r1, r2, out1, out2, part1, part2,
                                              d_table})
    cudaFree(p);
}
}  // namespace

// rel_attn_prep_seqs and rel_attention_seqs: several sequences' round rows in one launch of each kernel against
// rel_attn_prep and rel_attention launched for each sequence on its own rows, byte for byte: q and r, the caches
// (binary16 or e4m3 and their scales), the fused K/V ShortConv's replay rows and next windows, and the outputs in
// float32, in 8 bits and as bf16 parts at their rows' offsets; and the float32 outputs against the float64 attention.
// 1 to 16 rows in all, sequences of 1 to 16 rows at their own positions (a key against thousands, sliding windows
// that wrap their rings), rows of no sequence between them; and a wide round's rows (24, 32 and 64 in all, 16 of a
// sequence at most, with rows of no sequence among them): the float32 outputs and the 8-bit rows the output
// projection reads there, with the fused K/V ShortConv and without, and with far key tiles.  Inkling-2-Mini's head
// shape (k_rel_round_gqa, with its counters and with its reducer kernel), the grouped kernel's and the per-head
// kernel's.  On the global shapes of head dim 64 and more also sequences whose caches have a low-bit copy beside
// sequences whose caches have none (a server's first session and its others): the copies' words and grids, byte for
// byte.  With the far kernel (option attn_round_far) also a sequence of more rows than that kernel groups, the float32
// kernel after the far kernel instead of abreast of it, and a ring cache beside caches of a slot a position: one launch
// without the far kernel, refused where a sequence's own launch has it.
void test_inkling2_rel_seqs() {
  std::printf("inkling2 rel_attn_prep_seqs + rel_attention_seqs\n");
  const RelSeqsShape shapes[] = {
      {"hd128 G3 global", 6, 2, 128, 16, 64, 0, 0, false},
      {"hd128 G3 ring", 6, 2, 128, 16, 32, 48, 112, false},
      {"hd32 G2 global", 4, 2, 32, 8, 16, 0, 0, false},
      {"hd32 G2 ring", 4, 2, 32, 8, 16, 8, 72, false},
      {"hd64 per head global", 4, 2, 64, 8, 16, 0, 0, true},
      {"hd64 per head ring", 4, 2, 64, 8, 24, 40, 104, true},
  };
  std::vector<RelSeqSpec> ones;
  for (int i = 0; i < 16; ++i) ones.push_back({1, 5 + 61 * i, 0, true, i % 5 == 4});
  const std::vector<std::pair<const char*, std::vector<RelSeqSpec>>> sets = {
      {"one row", {{1, 77, 0, true}}},
      {"3 + 8 + 1 + 4 rows", {{3, 120}, {8, 497}, {1, 1000, 0, true}, {4, 3, 0, true}}},
      {"16 sequences of a row", ones},
      {"16 rows of one sequence", {{16, 250}}},
      {"2 + 5 + 1 rows and 3 of none", {{2, 40, 1}, {5, 300, 2}, {1, 9, 0, true}}},
  };
  // a wide round's rows (more than FLYX_MAX_ROWS in all, FLYX_MAX_ROWS of a sequence at most)
  std::vector<RelSeqSpec> threes;
  for (int i = 0; i < 8; ++i) threes.push_back({3, 9 + 131 * i, 0, i % 3 == 2, i == 5});
  const std::vector<std::pair<const char*, std::vector<RelSeqSpec>>> wide_sets = {
      {"8 sequences of 3 rows (a wide round of 24)", threes},
      {"16 + 8 + 1 + 4 rows and 3 of none (a wide round of 32)",
       {{16, 250}, {8, 497, 2}, {1, 1000, 0, true}, {4, 3, 1, true}}},
      {"16 + 16 + 16 + 16 rows (a wide round of 64)", {{16, 40}, {16, 700}, {16, 5}, {16, 1300}}},
  };
  for (const RelSeqsShape& c : shapes)
    for (bool fp8 : {false, true}) {
      if (!kernels_fit(rel_attention_fits(c.nh, c.nkv, c.hd, c.d_rel), c.name)) continue;
      for (const auto& s : sets) rel_seqs_case(c, fp8, true, true, s.second, s.first);
      for (const auto& s : wide_sets)
        for (bool fused_sc : {true, false}) rel_seqs_case(c, fp8, fused_sc, true, s.second, s.first);
      rel_seqs_case(c, fp8, false, true, sets[1].second, sets[1].first);
      rel_seqs_case(c, fp8, true, false, sets[1].second, sets[1].first);
      // a row over one key beside rows over thousands
      if (!c.ring) rel_seqs_case(c, fp8, true, true, {{1, 0, 0, true}, {2, 5000}, {3, 1023}}, "1 + 2 + 3 rows, 1 to 5002 keys");
      // the far kernel of several sequences (k_rel_round_far_seqs): sequences with far tiles and without, a
      // sequence's rows across a tile's end, rows of no sequence between them
      if (c.hd == 128 && !c.ring) {
        rel_seqs_case(c, fp8, true, true, sets[1].second, sets[1].first, 1);
        rel_seqs_case(c, fp8, true, false, sets[1].second, sets[1].first, 1);
        rel_seqs_case(c, fp8, true, true, sets[3].second, sets[3].first, 1);
        rel_seqs_case(c, fp8, true, true, sets[4].second, sets[4].first, 2);
        rel_seqs_case(c, fp8, true, true, {{1, 0, 0, true}, {2, 5000}, {3, 1023}}, "1 + 2 + 3 rows, 1 to 5002 keys", 30);
        // without dependent launches: the float32 kernel after the far kernel
        rel_seqs_case(c, fp8, true, true, sets[1].second, sets[1].first, 1, false);
        // a sequence of more rows than the far kernel groups (20: its rows 16..19 a group of their own) among
        // others, with the counters and with the reducer kernel
        const std::vector<RelSeqSpec> long_seq = {{20, 5000}, {3, 2000, 1}, {9, 5100}};
        rel_seqs_case(c, fp8, false, true, long_seq, "20 + 3 + 9 rows and one of none", 1);
        rel_seqs_case(c, fp8, false, false, long_seq, "20 + 3 + 9 rows and one of none", 1);
        // a wide round's sequences with far tiles and without (32 rows: 16 + 8 + 1 + 4 and 3 of none)
        rel_seqs_case(c, fp8, true, true,
                      {{16, 5000}, {8, 497, 2}, {1, 5100, 0, true}, {4, 3, 1, true}},
                      "16 + 8 + 1 + 4 rows and 3 of none (a wide round of 32), 4 to 5015 keys", 1);
        // a ring cache beside caches of a slot a position, without far tiles: one launch (with them: refused, below)
        rel_seqs_case(c, fp8, true, true, {{3, 5000}, {2, 300, 0, false, false, 0, 8192}, {4, 5200}},
                      "3 + 2 + 4 rows, the second sequence's cache a ring", 0);
      }
      // caches with a low-bit copy (2 bits: Inkling-2-Mini's; 3 bits) among caches without
      if (!c.ring && c.hd >= 64) {
        rel_seqs_case(c, fp8, true, true, {{3, 120, 0, false, false, 2}, {2, 497}, {4, 40, 1, false, false, 2}},
                      "3 + 2 + 4 rows, the first and the last with a 2-bit copy");
        rel_seqs_case(c, fp8, true, true, {{5, 33}, {1, 700, 0, true, false, 2}},
                      "5 + 1 rows, the plain round with a 2-bit copy");
        if (c.hd == 128)
          rel_seqs_case(c, fp8, false, true, {{2, 250, 0, false, false, 3}, {6, 15, 0, false, false, 2}, {1, 90}},
                        "2 + 6 + 1 rows, a 3-bit and a 2-bit copy");
      }
    }
  {  // what a launch does not take: FP8 and binary16 caches together (false, nothing ran); a table whose entries are
     // not whole sequences' rows (an error)
    DevParams* P = params(3);
    float* buf = dev<float>(4096);
    RelSeq a, b;
    a.kv.k = a.kv.v = buf;
    b.kv.k = b.kv.v = b.kv.ks = b.kv.vs = buf;
    a.P = b.P = P;
    a.first = 0, b.first = 1, a.rows = b.rows = 1;
    const RelSeq mixed[2] = {a, b};
    RelSeq* d_mixed = dev<RelSeq>(2);
    CK(cuda_copy(d_mixed, mixed, sizeof mixed, cudaMemcpyHostToDevice));
    const bool prep = rel_attn_prep_seqs(mixed, d_mixed, 2, buf, 128, buf, 32, buf, 32, buf, 32, buf, buf, 6.f, 4.f,
                                         1e-6f, 32, 0.25f, 4, 1, 32, 8, false, buf, buf, 0);
    const bool attn = rel_attention_seqs(mixed, d_mixed, 2, buf, buf, buf, buf, 4, buf, 128, 4, 1, 32, 8, 16, 0, buf,
                                         128, buf, 64, TL);
    seqs_expect("rel_attn_prep_seqs and rel_attention_seqs refuse FP8 and binary16 caches together", !prep && !attn);
    // ... and rel_attention_seqs a ring cache beside a cache of a slot a position where a launch of the latter's
    // own takes far key tiles on tensor cores (the round kernel's shape, no sliding window, option attn_round_far):
    // the far kernel is a launch's for every sequence or for none.
    RelSeq lin = a, rng = a;
    rng.first = 1;
    rng.kv.ring = 4096;
    const RelSeq both[2] = {lin, rng};
    KernelOptions far_on = opts(TL);
    far_on.attn_round_far = 128;
    Launch LF = TL;
    LF.opt = &far_on;
    LF.round_rows = true;
    const bool both_taken = rel_attention_seqs(both, d_mixed, 2, buf, buf, buf, buf, 3, buf, 384, 3, 1, 128, 16, 16, 0,
                                               buf, 384, buf, 64, LF);
    seqs_expect("rel_attention_seqs refuses a ring cache beside a cache of a slot a position where the latter's own "
                "launch has the far kernel",
                !both_taken);
    // What picks the kernels: the caches' kind, whichever sequences and rows hold it.
    RelSeq a2 = a, b0 = b, c = a;
    a2.first = 1, b0.first = 0;
    c.kv.kq = c.kv.vq = reinterpret_cast<uint32_t*>(buf);  // a cache with a low-bit copy
    c.kv.bits = 2, c.kv.words = 4;
    RelSeq ring = a, sunk = a;
    ring.kv.ring = 4096;  // a ring the lean key loop takes: no step of a split laps it
    sunk.kv.ring = 4096, sunk.kv.sink = 1;  // a ring with a sink: the loop with its tests
    RelSeq c3 = c, c3_after = c;
    c3.kv.bits = c3_after.kv.bits = 3, c3.kv.words = c3_after.kv.words = 24;  // at head dim 256: the compact layout
    c3_after.first = 1;
    const RelSeq two16[2] = {a, a2}, two8[2] = {b0, b}, one16[2] = {a, RelSeq{}}, copied[2] = {c, RelSeq{}};
    const RelSeq ringed[2] = {ring, RelSeq{}}, sinked[2] = {sunk, RelSeq{}};
    const RelSeq compact[2] = {c3, RelSeq{}}, layouts[2] = {c, c3_after};
    const int k16 = rel_seqs_kernels(two16, 2, 32, 64), k8 = rel_seqs_kernels(two8, 2, 32, 64);
    const int kring = rel_seqs_kernels(ringed, 2, 32, 64), ksunk = rel_seqs_kernels(sinked, 2, 32, 64);
    const int kboth = rel_seqs_kernels(both, 2, 32, 64);
    seqs_expect("rel_seqs_kernels: a kind for binary16 caches, another for FP8 ones, another with a low-bit copy, "
                "another for a ring, another for a ring the lean key loop does not take, another for a ring beside a "
                "cache of a slot a position, none for FP8 and binary16 together; the same whichever rows are a "
                "sequence's",
                k16 >= 0 && k8 >= 0 && k16 != k8 && rel_seqs_kernels(mixed, 2, 32, 64) == -1 &&
                    rel_seqs_kernels(one16, 2, 32, 64) == k16 && rel_seqs_kernels(copied, 2, 32, 64) >= 0 &&
                    rel_seqs_kernels(copied, 2, 32, 64) != k16 && kring >= 0 && ksunk >= 0 && kring != k16 &&
                    ksunk != k16 && ksunk != kring && kboth >= 0 && kboth != k16 && kboth != kring &&
                    kboth != ksunk && kboth <= 127);
    const int k2 = rel_seqs_kernels(copied, 2, 256, 64), k3 = rel_seqs_kernels(compact, 2, 256, 64);
    seqs_expect("rel_seqs_kernels: a kind for each layout of the low-bit copies, none for the two together",
                k2 >= 0 && k3 >= 0 && k2 != k3 && rel_seqs_kernels(layouts, 2, 256, 64) == -1);
    RelSeq torn[2] = {a, a};
    torn[1].first = 1;  // row 1 names a sequence of one row from row 1 with row 0's cache: but row 0 says rows [0, 1)
    torn[0].rows = 2;   // ... and row 0 a sequence of two rows whose second row disagrees
    bool threw = false;
    try {
      rel_attention_seqs(torn, d_mixed, 2, buf, buf, buf, buf, 4, buf, 128, 4, 1, 32, 8, 16, 0, buf, 128, buf, 64, TL);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    seqs_expect("rel_attention_seqs rejects a table whose entries are not whole sequences' rows", threw);
    CK(cudaDeviceSynchronize());
    cudaFree(P);
    cudaFree(buf);
    cudaFree(d_mixed);
  }
}

namespace {
// A case of test_inkling2_rel_round: the attention of a round's rows from `position` on over a cache whose every slot
// holds a key, at Inkling-2-Mini's head shape, in the forms of its kernel.
struct RelRoundCase {
  const char* name;
  int nkv, rel_extent, window, ring, ring_pad, splits;
};

// far_least: 0, the float32 kernel's forms with every key its own (option attn_round_far=0); more,
// test_inkling2_rel_round_far's checks with that many far tiles the least a row takes on tensor cores.  rows: a
// round's 1 to 16, or a wide round's up to FLYX_MAX_WIDE_ROWS (the float32 rows and the fused 8-bit rows of either: a
// wide round's output projection reads its rows in 8 bits where the scratch holds them).
void rel_round_case(const RelRoundCase& c, bool fp8, int position, int rows, bool sink_inf = false, int far_least = 0) {
  constexpr int hd = 128, dr = 16;
  const int nkv = c.nkv, nh = 3 * nkv, q_dim = nh * hd, kv_dim = nkv * hd;
  const std::string what = std::string(c.name) + (fp8 ? " fp8, " : " f16, ") + std::to_string(rows) + " rows at " +
                           std::to_string(position) + (sink_inf ? ", a sink of +inf" : "") +
                           (far_least ? ", far tiles from " + std::to_string(far_least) + " on" : "");
  seed("inkling2_rel_round", c.window, c.ring, c.splits, int(fp8), position, rows);
  const size_t cap = c.ring > 0 ? size_t(c.ring) : size_t(position + rows + 16), e = cap * kv_dim;
  // the cache: every slot a key (e4m3: no NaN code)
  std::vector<uint8_t> k8(e), v8(e);
  std::vector<uint16_t> k16(e), v16(e);
  std::vector<float> ks(cap * nkv), vs(cap * nkv);
  {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.001f, 0.01f);
    for (size_t j = 0; j < e; ++j) {
      k8[j] = uint8_t(byte(rng)), v8[j] = uint8_t(byte(rng));
      if ((k8[j] & 0x7f) == 0x7f) k8[j] ^= 1;
      if ((v8[j] & 0x7f) == 0x7f) v8[j] ^= 1;
    }
    for (size_t j = 0; j < ks.size(); ++j) ks[j] = sc(rng), vs[j] = sc(rng);
    const Vec kx = randv(e, 0.5), vx = randv(e, 0.5);
    for (size_t j = 0; j < e; ++j) k16[j] = to_f16(kx[j]), v16[j] = to_f16(vx[j]);
  }
  const size_t bytes = e * (fp8 ? 1 : 2);
  void *d_k = dev<uint8_t>(bytes), *d_v = dev<uint8_t>(bytes);
  CK(cuda_copy(d_k, fp8 ? static_cast<const void*>(k8.data()) : k16.data(), bytes, cudaMemcpyHostToDevice));
  CK(cuda_copy(d_v, fp8 ? static_cast<const void*>(v8.data()) : v16.data(), bytes, cudaMemcpyHostToDevice));
  float *d_ks = nullptr, *d_vs = nullptr;
  if (fp8) {
    d_ks = dev<float>(ks.size()), d_vs = dev<float>(vs.size());
    CK(cuda_copy(d_ks, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice));
    CK(cuda_copy(d_vs, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice));
  }
  KvRef kv{d_k, d_v, d_ks, d_vs};
  kv.ring = c.ring;
  kv.ring_pad = c.ring_pad;

  const Vec q = randv(size_t(rows) * q_dim, 1.0), r = randv(size_t(rows) * nh * dr, 1.0);
  const Vec gate = randv(size_t(rows) * q_dim, 1.0), rel_bias = randv(size_t(c.rel_extent) * dr, 0.3);
  Vec sink = randv(size_t(rows) * nh, 0.5);
  if (sink_inf) sink[size_t(rows - 1) * nh + 1] = INFINITY;  // that head's logits are all -inf
  float *d_q = up(q), *d_r = up(r), *d_gate = up(gate), *d_rb = up(rel_bias), *d_sink = up(sink);
  float* part = dev<float>(attention_partial_floats(std::max(rows, FLYX_MAX_ROWS), nh, hd, 64));
  float* out = dev<float>(size_t(rows) * q_dim);
  DevParams* P = params(position);

  // A form's outputs: float32 rows and the fused 8-bit rows, with the scratch's counters or the reducer kernel.
  struct Got {
    std::vector<uint8_t> f32;
    Q8Rows q8;
  };
  int least = 0;  // option attn_round_far of the runs
  bool abreast = true;  // option pdl: the float32 kernel a programmatic dependent of the far kernel
  auto run = [&](bool lean, int ctas, bool counters, int at, int n, const DevParams* Pn) {
    KernelOptions o = opts(TL);
    o.attn_round_lean = lean;
    o.attn_round_ctas = ctas;
    o.attn_round_far = least;
    o.pdl = abreast;
    Launch L = TL;
    L.opt = &o;
    L.round_rows = true;
    if (!counters) L.scratch = nullptr;
    const size_t a = size_t(at);
    auto attend = [&](float* dst, bool q8) {
      rel_attention(d_q + a * q_dim, d_r + a * nh * dr, kv, d_rb, d_sink + a * nh, nh, d_gate + a * q_dim, q_dim, nh,
                    nkv, hd, dr, c.rel_extent, c.window, n, Pn, dst, q_dim, part, c.splits, L, 0, {}, q8);
    };
    Got g;
    CK(cudaMemset(out, 0xff, size_t(rows) * q_dim * 4));
    attend(out, false);
    g.f32 = device_bytes(out, size_t(n) * q_dim * 4);
    if (counters) {
      attend(nullptr, true);
      g.q8 = q8_rows(n, q_dim, true);
    }
    CK(cudaGetLastError());
    return g;
  };
  auto same = [](const Got& a, const Got& b) { return a.f32 == b.f32 && a.q8 == b.q8; };

  // The kernel without its forms (attn_round_lean=0, attn_round_ctas=48): the loop with its tests, a block a split.
  const Got want = run(false, 48, true, 0, rows, P);
  bool lean = same(run(true, 48, true, 0, rows, P), want);
  bool dealt = same(run(true, 0, true, 0, rows, P), want) && same(run(false, 0, true, 0, rows, P), want);
  for (int ctas : {1, 2, 3, 5, 7, 16, 24, 31, 47})
    for (bool l : {false, true}) dealt = same(run(l, ctas, true, 0, rows, P), want) && dealt;
  seqs_expect(what + ": the lean key loop == the loop with its tests (float32 and 8-bit rows)", lean);
  seqs_expect(what + ": the splits dealt over 1 to 47 blocks, and by the GPU, == a block a split, both loops", dealt);
  const Got reducer = run(false, 48, false, 0, rows, P);
  seqs_expect(what + ": with the reducer kernel, both loops, 48 blocks and 5",
              reducer.f32 == want.f32 && run(true, 48, false, 0, rows, P).f32 == want.f32 &&
                  run(true, 5, false, 0, rows, P).f32 == want.f32 && run(false, 5, false, 0, rows, P).f32 == want.f32);
  // A row alone == the row in the round (the lean loop, the GPU's blocks): its float32 output and its 8-bit row
  // (integers, scales, sums).
  auto row_of = [&](const Got& round, const Got& one, int i) {
    const size_t at = size_t(i) * q_dim, n = size_t(q_dim);
    return std::memcmp(one.f32.data(), round.f32.data() + at * 4, n * 4) == 0 &&
           std::memcmp(one.q8.q.data(), round.q8.q.data() + at, n) == 0 &&
           std::memcmp(one.q8.d.data(), round.q8.d.data() + at / 32, n / 32 * 4) == 0 &&
           std::memcmp(one.q8.sums.data(), round.q8.sums.data() + at / 16, n / 16 * 4) == 0;
  };
  bool alone = true;
  for (int i = 0; i < rows; ++i) {
    DevParams* Pi = params(position + i);
    alone = alone && row_of(want, run(true, 0, true, i, 1, Pi), i);
    cudaFree(Pi);
  }
  seqs_expect(what + ": each row alone == the row in the round (float32 and 8-bit rows)", alone);
  const auto counts = down_i(TL.scratch->round_count, size_t(rows) * nkv);
  seqs_expect(what + ": the split counters zero after the launches",
              std::all_of(counts.begin(), counts.end(), [](int v) { return v == 0; }));

  // The far kernel beside the float32 kernel.  A row's far tiles by the kernels' rule, on the host: a launch has
  // the far kernel on a layer without a window, over a cache of a slot a position, with room for the far partials.
  auto far_tiles = [&](int p) {
    const int tiles = (p - c.rel_extent + 1) / 32;
    return c.window <= 0 && c.ring <= 0 && c.splits >= 64 && tiles >= far_least ? tiles : 0;
  };
  Got got_far;
  int rows_far = 0;
  if (far_least > 0) {
    least = far_least;
    got_far = run(true, 0, true, 0, rows, P);
    bool forms = same(run(false, 48, true, 0, rows, P), got_far);
    for (int ctas : {1, 5}) forms = same(run(true, ctas, true, 0, rows, P), got_far) && forms;
    seqs_expect(what + ": the float32 kernel's forms beside the far kernel (float32 and 8-bit rows)", forms);
    abreast = false;
    const bool in_turn = same(run(true, 0, true, 0, rows, P), got_far) && same(run(false, 48, true, 0, rows, P), got_far);
    abreast = true;
    seqs_expect(what + ": the float32 kernel after the far kernel (pdl off) == abreast of it (float32 and 8-bit rows)",
                in_turn);
    seqs_expect(what + ": with the reducer kernel, both loops",
                run(true, 0, false, 0, rows, P).f32 == got_far.f32 && run(false, 48, false, 0, rows, P).f32 == got_far.f32);
    bool row_alone = true, near_same = true;
    for (int i = 0; i < rows; ++i) {
      DevParams* Pi = params(position + i);
      const size_t at = size_t(i) * q_dim * 4, n = size_t(q_dim) * 4;
      row_alone = row_alone && row_of(got_far, run(true, 0, true, i, 1, Pi), i);
      cudaFree(Pi);
      if (far_tiles(position + i) > 0) ++rows_far;
      else near_same = near_same && std::memcmp(got_far.f32.data() + at, want.f32.data() + at, n) == 0;
    }
    seqs_expect(what + ": each row alone == the row in the round (float32 and 8-bit rows)", row_alone);
    seqs_expect(what + ": the " + std::to_string(rows - rows_far) + " rows without far tiles the bytes of the float32 " +
                    "kernel alone, " + std::to_string(rows_far) + " rows with",
                near_same);
    const auto after = down_i(TL.scratch->round_count, size_t(rows) * nkv);
    seqs_expect(what + ": the split counters zero after the launches",
                std::all_of(after.begin(), after.end(), [](int v) { return v == 0; }));
    least = 0;
  }

  // Against the float64 attention on the same q, r and cache.
  if (!sink_inf) {
    const size_t total = size_t(position + rows);
    Vec K(total * kv_dim, 0.0), V(total * kv_dim, 0.0);
    const size_t lo = c.window > 0 ? size_t(std::max(0, position - c.window + 1)) : 0;
    const size_t mod = c.ring > 0 ? size_t(c.ring - c.ring_pad) : 0;
    for (size_t j = lo; j < total; ++j) {
      const size_t slot = c.ring > 0 ? size_t(c.ring_pad) + j % mod : j;
      for (int x = 0; x < kv_dim; ++x) {
        const size_t src = slot * kv_dim + x, dst = j * kv_dim + x;
        if (fp8) {
          K[dst] = ops::e4m3_to_double(k8[src]) * double(ks[slot * nkv + x / hd]);
          V[dst] = ops::e4m3_to_double(v8[src]) * double(vs[slot * nkv + x / hd]);
        } else {
          K[dst] = from_f16(k16[src]);
          V[dst] = from_f16(v16[src]);
        }
      }
    }
    const Vec q32 = down(d_q, size_t(rows) * q_dim), r32 = down(d_r, size_t(rows) * nh * dr);
    const Vec s32 = down(d_sink, size_t(rows) * nh), g32 = down(d_gate, size_t(rows) * q_dim);
    const Vec rb32 = down(d_rb, size_t(c.rel_extent) * dr);
    std::vector<float> got(size_t(rows) * q_dim), got2(far_least > 0 ? got.size() : 0);
    std::memcpy(got.data(), want.f32.data(), got.size() * 4);
    if (far_least > 0) std::memcpy(got2.data(), got_far.f32.data(), got2.size() * 4);
    const double scale = 1.0 / std::sqrt(double(hd));
    // worst: the float32 kernel's rows; worst_far: the rows with far tiles in the launch with the far kernel
    double worst = 0.0, worst_far = 0.0;
    for (int i = 0; i < rows; ++i) {
      Vec ref(static_cast<size_t>(q_dim));
      const Vec have(got.begin() + ptrdiff_t(i) * q_dim, got.begin() + ptrdiff_t(i + 1) * q_dim);
      for (int hh = 0; hh < nh; ++hh) {
        ops::attend_rel(&q32[(size_t(i) * nh + hh) * hd], &r32[(size_t(i) * nh + hh) * dr], K.data(), V.data(),
                        rb32.data(), s32[size_t(i) * nh + hh], position + i, c.window, nkv, hd, dr, c.rel_extent,
                        hh / 3, scale, &ref[size_t(hh) * hd]);
        for (int d = 0; d < hd; ++d) ref[size_t(hh) * hd + d] *= ops::sigmoid(g32[size_t(i) * q_dim + hh * hd + d]);
      }
      worst = std::max(worst, relative_error(have, ref));
      if (far_least > 0 && far_tiles(position + i) > 0)
        worst_far = std::max(worst_far, relative_error(Vec(got2.begin() + ptrdiff_t(i) * q_dim,
                                                           got2.begin() + ptrdiff_t(i + 1) * q_dim),
                                                       ref));
    }
    const double tol = fp8 ? 5e-4 : 3e-5;
    std::printf("  %-4s %s: outputs vs float64, worst row rel err %.2e (tol %.0e)\n", worst <= tol ? "ok" : "FAIL",
                what.c_str(), worst, tol);
    g_fail += !(worst <= tol);
    if (rows_far > 0) {
      // binary16 queries and weights on the far tiles: the prompt passes' tolerance
      const double tol_far = fp8 ? 3e-3 : 2e-3;
      std::printf("  %-4s %s: the rows with far tiles vs float64, worst row rel err %.2e (tol %.0e)\n",
                  worst_far <= tol_far ? "ok" : "FAIL", what.c_str(), worst_far, tol_far);
      g_fail += !(worst_far <= tol_far);
    }
  }
  for (void* ptr : std::initializer_list<void*>{d_k, d_v, d_ks, d_vs, d_q, d_r, d_gate, d_rb, d_sink, part, out, P})
    cudaFree(ptr);
}
}  // namespace

// k_rel_round_gqa in its forms (options attn_round_lean and attn_round_ctas) against the kernel without them (the
// loop with a test and a division a key, a block a split), byte for byte: the float32 outputs and the fused 8-bit
// rows, with the scratch's counters and with the reducer kernel; each row of a round against the row alone; the
// counters left at zero; and the outputs against the float64 attention.  1 to 16 rows; global layers from one key to
// thousands (rows that cross a tile's end, and the 48th tile's, where the splits wrap; long rows, whose blocks the
// GPU's count deals otherwise); sliding windows before they fill, full, and wrapped round their rings: a ring whose
// slots step from key to key, one with a pad slot, one too short for a step (the loop with its tests takes it);
// fewer splits than 48; a head whose every logit is -inf; a wide round's 40 and 64 rows (their 8-bit rows too).
void test_inkling2_rel_round() {
  std::printf("inkling2 k_rel_round_gqa: the lean key loop, the splits dealt over blocks\n");
  const RelRoundCase global{"global", 2, 64, 0, 0, 0, 64}, global8{"global, 8 KV heads", 8, 1024, 0, 0, 0, 64};
  const RelRoundCase wide{"window 1024", 2, 1024, 1024, 1104, 0, 64};
  const RelRoundCase padded{"window 1024, a pad slot", 2, 1024, 1024, 1105, 1, 64};
  const RelRoundCase tight{"window 40 in a ring of 104", 2, 24, 40, 104, 0, 64};
  const RelRoundCase few{"window 1024, 16 splits", 2, 1024, 1024, 1104, 0, 16};
  const RelRoundCase three{"global, 3 splits", 2, 64, 0, 0, 0, 3};
  for (bool fp8 : {false, true}) {
    for (int position : {0, 5, 15, 760, 767, 2000, 5003})
      for (int rows : {1, 2, 16}) rel_round_case(global, fp8, position, rows);
    rel_round_case(global, fp8, 9000, 5);
    rel_round_case(global8, fp8, 3000, 3);
    // long rows (each split 8 tiles or more), where one row's blocks and two rows' are fewer than the splits
    for (int rows : {1, 2, 3}) rel_round_case(global8, fp8, 6200, rows);
    rel_round_case(three, fp8, 2000, 2);
    for (int position : {0, 9, 300, 1016, 1030, 2057, 5000})
      for (int rows : {1, 3, 16}) rel_round_case(wide, fp8, position, rows);
    for (int position : {0, 1020, 4000}) rel_round_case(padded, fp8, position, 7);
    for (int position : {0, 31, 47, 500})
      for (int rows : {1, 16}) rel_round_case(tight, fp8, position, rows);
    rel_round_case(few, fp8, 1500, 4);
    rel_round_case(few, fp8, 200, 9);
    rel_round_case(three, fp8, 700, 6);
    rel_round_case(global, fp8, 2000, 4, true);
    rel_round_case(wide, fp8, 3000, 2, true);
    // a wide round's rows (17 to FLYX_MAX_WIDE_ROWS of one sequence)
    rel_round_case(global, fp8, 2000, 40);
    rel_round_case(wide, fp8, 2057, 64);
  }
}

// k_rel_round_far beside k_rel_round_gqa (option attn_round_far): a round's rows whose key tiles beyond the bias
// extent the far kernel takes on tensor cores, the float32 kernel the keys after them.  Each row alone == the row in
// its round, byte for byte (a row's far tiles are its own position's: rows before the first far tile, across it,
// across a tile's end; 1 to 16 rows); the float32 kernel's forms and the reducer kernel beside it the same bytes,
// and the float32 kernel launched after the far kernel instead of abreast of it;
// the rows that take no far tile, and every row of a launch without the far kernel (a sliding window; partials
// without room for the far ones), the bytes of the float32 kernel alone; the 8-bit rows with the float32 ones; the
// counters left at zero; the rows with far tiles against the float64 attention within the prompt passes' tolerance
// (binary16 queries and weights).  Fewer far tiles than far splits and thousands; the two tables' count (128); a head
// whose every logit is -inf; binary16 and FP8 caches; and a wide round's 17 to 64 rows, a row alone == the row in it.
void test_inkling2_rel_round_far() {
  std::printf("inkling2 k_rel_round_far: a round's far key tiles on tensor cores\n");
  const RelRoundCase global{"global", 2, 64, 0, 0, 0, 64}, global8{"global, 8 KV heads", 8, 1024, 0, 0, 0, 64};
  const RelRoundCase wide{"window 1024", 2, 1024, 1024, 1104, 0, 64};
  const RelRoundCase three{"global, 3 splits", 2, 64, 0, 0, 0, 3};
  for (bool fp8 : {false, true}) {
    for (int position : {80, 95, 120, 300, 570, 2000, 5003})
      for (int rows : {1, 2, 16}) rel_round_case(global, fp8, position, rows, false, 1);
    rel_round_case(global, fp8, 9000, 5, false, 1);
    rel_round_case(global, fp8, 3000, 7, false, 40);
    // the two tables' count (128): rows across the first position that takes far tiles (64 + 128 * 32 - 1), and past
    // it
    for (int position : {4150, 4159, 5003}) rel_round_case(global, fp8, position, 16, false, 128);
    for (int rows : {1, 3, 16}) rel_round_case(global8, fp8, 6200, rows, false, 128);
    rel_round_case(global8, fp8, 6200, 9, false, 1);
    rel_round_case(global, fp8, 2000, 4, true, 1);
    rel_round_case(wide, fp8, 3000, 3, false, 1);
    rel_round_case(three, fp8, 2000, 2, false, 1);
    // a wide round's rows (17 to FLYX_MAX_WIDE_ROWS of one sequence), which the far kernel takes 16 at a time from
    // the first: a last group of one row, of 16, rows across the first position that takes far tiles
    for (int rows : {17, 33, 64}) rel_round_case(global, fp8, 5003, rows, false, 1);
    rel_round_case(global, fp8, 4150, 33, false, 128);
    rel_round_case(global8, fp8, 6200, 17, false, 128);
  }
}

// accept_seqs: the accepts of a round's sequences in one launch against accept a sequence, byte for byte: each
// sequence's parameters, its ring's entries and its reply's counts.  Chain rounds of 0 to 15 drafts (a plain round's
// accept too), all, some and none of them accepted, a stop token among the choices, a reply at its limit, a
// sequence that had stopped (its round does nothing), with and without penalties (the reply counted) and the drafts'
// confidence; 1, 8 and kRoundSeqs sequences, and more refused.  And each sequence's entry and parameters against
// ops::accepted_drafts and ops::reply_ends on the host.
void test_inkling2_accept_seqs() {
  std::printf("inkling2 accept_seqs\n");
  constexpr int kVocab = 97, kStopA = 90, kStopB = 91;
  struct Spec {
    DevParams p{};
    DevGen g{};
    std::vector<int> drafts, choice;
    int width = 0;
    bool conf = false;
  };
  struct State {
    DevParams* P;
    DevGen* G;
    int *drafts, *choice, *count, *seen, *n_seen;
    flyx_round_result* ring;
    float *prob, *margin;
  };
  for (int n : {1, 8, kRoundSeqs}) {
    seed("inkling2_accept_seqs", n);
    std::vector<Spec> specs(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      Spec& q = specs[size_t(i)];
      q.width = (i * 5 + n) % FLYX_MAX_ROWS;
      q.p.position = 100 + 37 * i;
      q.p.anchor = 3 + i;
      q.p.round = 2 + i;
      q.p.last_n = i % 3;
      q.p.last_slot = flyx_round_slot(q.p.round - 1);
      q.p.last_round = q.p.round - 1;
      q.p.start = q.p.position - 1 - q.p.last_n;
      q.p.seq_no = 5ull + 3ull * static_cast<unsigned long long>(i);
      q.p.stopped = i % 7 == 5;
      q.g.n_stop = 2;
      q.g.stop[0] = kStopA;
      q.g.stop[1] = kStopB;
      q.g.limit = i % 4 == 3 ? q.p.position + 2 : 0;
      q.g.max_ctx = 4096;
      q.g.presence = i % 2 ? 0.5f : 0.f;
      q.g.frequency = i % 3 == 1 ? 0.25f : 0.f;
      q.conf = i % 2 == 0;
      const int w = q.width, taken = (i * 3) % (w + 1);  // the drafts that match their rows' choices
      q.choice.resize(size_t(w) + 1);
      q.drafts.resize(size_t(std::max(w, 1)));
      for (int r = 0; r <= w; ++r) q.choice[size_t(r)] = int(rng() % 89);
      if (i % 5 == 2 && w >= 2) q.choice[1] = kStopA;  // a stop token among the rows' choices
      if (i % 5 == 4) q.choice[size_t(w)] = kStopB;    // and as the last row's
      for (int r = 0; r < w; ++r)
        q.drafts[size_t(r)] = r < taken ? q.choice[size_t(r)] : (q.choice[size_t(r)] + 1 + int(rng() % 80)) % 89;
    }
    std::vector<uint8_t> ring0(sizeof(flyx_round_result) * kRing);
    for (size_t b = 0; b < ring0.size(); ++b) ring0[b] = static_cast<unsigned char>(b * 37 + 11);
    const std::vector<float> conf0 = as_f32(randv(FLYX_MAX_ROWS, 1.0));
    State st[2][kRoundSeqs];
    for (int copy : {0, 1})
      for (int i = 0; i < n; ++i) {
        const Spec& q = specs[size_t(i)];
        State& d = st[copy][i];
        d.P = up_plane(std::vector<DevParams>{q.p});
        d.G = up_plane(std::vector<DevGen>{q.g});
        d.drafts = up_plane(q.drafts);
        d.choice = up_plane(q.choice);
        std::vector<int> count(kVocab, 0), seen(kVocab, -1), n_seen{2};
        count[size_t(q.choice[0])] = 2;  // a reply that has two tokens already
        seen[0] = q.choice[0];
        count[88] = 1;
        seen[1] = 88;
        if (q.choice[0] == 88) count[88] = 3, n_seen[0] = 1;
        d.count = up_plane(count);
        d.seen = up_plane(seen);
        d.n_seen = up_plane(n_seen);
        d.ring = dev<flyx_round_result>(kRing);
        CK(cuda_copy(d.ring, ring0.data(), ring0.size(), cudaMemcpyHostToDevice));
        d.prob = up_plane(conf0);
        d.margin = up_plane(conf0);
      }
    std::vector<AcceptSeq> table(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const Spec& q = specs[size_t(i)];
      const State& a = st[0][i];
      const State& b = st[1][i];
      accept(a.P, a.G, a.drafts, a.choice, q.width, a.ring, Reply{a.count, a.seen, a.n_seen}, 0,
             q.conf ? a.prob : nullptr, q.conf ? a.margin : nullptr);
      table[size_t(i)] = {b.P, b.G, b.drafts, b.choice, b.ring, Reply{b.count, b.seen, b.n_seen},
                          q.conf ? b.prob : nullptr, q.conf ? b.margin : nullptr, q.width};
    }
    accept_seqs(table.data(), n, 0);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> got[2];
    for (int copy : {0, 1})
      for (int i = 0; i < n; ++i) {
        const State& d = st[copy][i];
        for (const auto& part : {device_bytes(d.P, sizeof(DevParams)), device_bytes(d.ring, ring0.size()),
                                 device_bytes(d.count, kVocab * sizeof(int)),
                                 device_bytes(d.seen, kVocab * sizeof(int)), device_bytes(d.n_seen, sizeof(int))})
          got[copy].insert(got[copy].end(), part.begin(), part.end());
      }
    const std::string tag = std::to_string(n) + " sequences";
    seqs_expect("accept_seqs == a launch a sequence, " + tag, got[1] == got[0]);
    bool model = true;
    for (int i = 0; i < n; ++i) {
      const Spec& q = specs[size_t(i)];
      const State& d = st[1][i];
      DevParams p{};
      CK(cuda_copy(&p, d.P, sizeof p, cudaMemcpyDeviceToHost));
      std::vector<flyx_round_result> ring(kRing);
      CK(cuda_copy(ring.data(), d.ring, ring0.size(), cudaMemcpyDeviceToHost));
      const flyx_round_result& e = ring[size_t((q.p.seq_no + 1) % kRing)];
      const std::vector<int> count = down_i(d.count, kVocab);
      model = model && p.seq_no == q.p.seq_no + 1 && e.seq_no == p.seq_no;
      if (q.p.stopped) {
        model = model && p.noop == 1 && e.stopped == 1 && p.position == q.p.position && e.position == q.p.position &&
                e.n_tokens == 0;
        continue;
      }
      const int w = q.width, a = ops::accepted_drafts(q.drafts.data(), q.choice.data(), w, q.g.stop, q.g.n_stop);
      const int ends = ops::reply_ends(q.choice[size_t(a)], q.p.position + a + 1, q.g.limit, q.g.max_ctx, q.g.stop,
                                       q.g.n_stop);
      model = model && p.noop == 0 && e.n_tokens == a + 1 && e.n_accepted == a && e.n_drafts == w &&
              p.last_n == a && p.start == q.p.position && p.position == q.p.position + a + 1 &&
              p.anchor == q.choice[size_t(a)] && p.round == q.p.round + 1 && p.last_round == q.p.round &&
              p.last_slot == flyx_round_slot(q.p.round) && p.stopped == ends && e.stopped == ends &&
              e.position == p.position;
      const bool counted = q.g.presence != 0.f || q.g.frequency != 0.f;
      std::vector<int> want(kVocab, 0);
      want[size_t(q.choice[0])] = 2;
      want[88] = q.choice[0] == 88 ? 3 : 1;
      for (int r = 0; r <= a; ++r) {
        model = model && e.tokens[r] == q.choice[size_t(r)];
        if (counted) ++want[size_t(q.choice[size_t(r)])];
      }
      for (int r = 0; r < w; ++r) model = model && e.drafts[r] == q.drafts[size_t(r)] && e.parents[r] == r - 1;
      for (int r = 0; r < w && q.conf; ++r)
        model = model && e.draft_prob[r] == conf0[size_t(r)] && e.draft_margin[r] == conf0[size_t(r)];
      model = model && count == want;
    }
    seqs_expect("accept_seqs: each sequence's entry, parameters and counts as ops::accepted_drafts and "
                "ops::reply_ends give them, " + tag, model);
    for (int copy : {0, 1})
      for (int i = 0; i < n; ++i) {
        const State& d = st[copy][i];
        for (void* p : std::initializer_list<void*>{d.P, d.G, d.drafts, d.choice, d.count, d.seen, d.n_seen, d.ring,
                                                    d.prob, d.margin})
          CK(cudaFree(p));
      }
  }
  const std::vector<AcceptSeq> more(kRoundSeqs + 1);
  seqs_expect("accept_seqs: " + std::to_string(more.size()) + " sequences refused",
              refused([&] { accept_seqs(more.data(), int(more.size()), 0); }));
}

// shortconv_fold_seqs: a round's commit of several sequences in one launch against shortconv_fold a sequence, byte
// for byte: every window slot of every layer of every sequence.  1, 5 and kRoundSeqs sequences (more refused) of 3
// layers of 448 channels, convolutions of 4, 25 and kMaxShortConv taps, their last rounds from different slots, 1 to
// 16 accepted rows (fewer than the convolution's history and more: the window's own rows move up, or the replay's
// rows fill it) and a sequence whose round did nothing (its windows untouched).  And against the fold on the host:
// the slot after the last round's holds the last conv - 1 of the window's rows and the accepted replay rows, the
// other slots what they held.
void test_inkling2_shortconv_fold_seqs() {
  std::printf("inkling2 shortconv_fold_seqs\n");
  constexpr int kLayers = 3, kChannels = 448, kReplayRows = 16;
  const size_t r_stride = size_t(kReplayRows) * kChannels, rep_floats = kGdnReplaySlots * r_stride;
  for (const int conv : {4, 25, kMaxShortConv})
    for (int n : {1, 5, kRoundSeqs}) {
      const int hist = conv - 1;
      const size_t w_stride = size_t(hist) * kChannels, win_floats = FLYX_ROUND_SLOTS * w_stride;
      seed("inkling2_shortconv_fold_seqs", n, conv);
      std::vector<DevParams> hp(static_cast<size_t>(n));
      std::vector<DevParams*> P(static_cast<size_t>(n));
      std::vector<std::vector<float>> win0(size_t(n) * kLayers), rep0(size_t(n) * kLayers);
      std::vector<float*> d_rep(size_t(n) * kLayers), d_win[2];
      std::vector<ShortConvLayer*> d_layers[2];
      for (int i = 0; i < n; ++i) {
        DevParams& p = hp[size_t(i)];
        p.round = 4 + i;
        p.last_round = p.round - 1;
        p.last_slot = flyx_round_slot(p.last_round);
        p.last_n = (i * 7 + n) % kReplayRows;  // 0 .. 15 drafts accepted: 1 .. 16 rows
        p.position = 60 + 11 * i;
        p.noop = n > 1 && i == 2;
        P[size_t(i)] = up_plane(std::vector<DevParams>{p});
        for (int l = 0; l < kLayers; ++l) {
          win0[size_t(i) * kLayers + l] = as_f32(randv(win_floats, 0.5));
          rep0[size_t(i) * kLayers + l] = as_f32(randv(rep_floats, 0.4));
          d_rep[size_t(i) * kLayers + l] = up_plane(rep0[size_t(i) * kLayers + l]);
        }
      }
      for (int copy : {0, 1})
        for (int i = 0; i < n; ++i) {
          std::vector<ShortConvLayer> layers(kLayers);
          for (int l = 0; l < kLayers; ++l) {
            d_win[copy].push_back(up_plane(win0[size_t(i) * kLayers + l]));
            layers[size_t(l)] = {d_win[copy].back(), d_rep[size_t(i) * kLayers + l]};
          }
          d_layers[copy].push_back(up_plane(layers));
        }
      std::vector<FoldSeq> table(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        shortconv_fold(d_layers[0][size_t(i)], kLayers, w_stride, r_stride, kSlotLast, kSlotAfterLast, kSlotLast,
                       kChannels, conv, P[size_t(i)], 0, &P[size_t(i)]->last_n, true, 0);
        table[size_t(i)] = {d_layers[1][size_t(i)], P[size_t(i)]};
      }
      shortconv_fold_seqs(table.data(), n, kLayers, w_stride, r_stride, kSlotLast, kSlotAfterLast, kSlotLast, kChannels,
                          conv, true, 0);
      CK(cudaDeviceSynchronize());
      std::vector<uint8_t> got[2];
      for (int copy : {0, 1})
        for (float* w : d_win[copy]) {
          const std::vector<uint8_t> part = device_bytes(w, win_floats * sizeof(float));
          got[copy].insert(got[copy].end(), part.begin(), part.end());
        }
      const std::string tag = std::to_string(n) + " sequences, conv " + std::to_string(conv);
      seqs_expect("shortconv_fold_seqs == a launch a sequence, " + tag, got[1] == got[0]);
      bool model = true;
      for (int i = 0; i < n; ++i)
        for (int l = 0; l < kLayers; ++l) {
          const DevParams& p = hp[size_t(i)];
          std::vector<float> want = win0[size_t(i) * kLayers + l];
          const std::vector<float>& rep = rep0[size_t(i) * kLayers + l];
          if (!p.noop) {
            const size_t in = size_t(p.last_slot) * w_stride, out = size_t(flyx_round_slot(p.last_slot + 1)) * w_stride;
            const size_t rp = size_t(p.last_round % kGdnReplaySlots) * r_stride;
            const int nr = p.last_n + 1;
            for (int k = 0; k < hist; ++k)
              for (int c = 0; c < kChannels; ++c) {
                const int src = nr - hist + k;
                want[out + size_t(k) * kChannels + c] =
                    src < 0 ? win0[size_t(i) * kLayers + l][in + size_t(hist + src) * kChannels + c]
                            : rep[rp + size_t(src) * kChannels + c];
              }
          }
          std::vector<float> have(win_floats);
          CK(cuda_copy(have.data(), d_win[1][size_t(i) * kLayers + l], win_floats * sizeof(float),
                       cudaMemcpyDeviceToHost));
          model = model && std::memcmp(have.data(), want.data(), win_floats * sizeof(float)) == 0;
        }
      seqs_expect("shortconv_fold_seqs: every window the fold on the host, " + tag, model);
      for (int copy : {0, 1}) {
        for (float* w : d_win[copy]) CK(cudaFree(w));
        for (ShortConvLayer* q : d_layers[copy]) CK(cudaFree(q));
      }
      for (float* r : d_rep) CK(cudaFree(r));
      for (DevParams* q : P) CK(cudaFree(q));
    }
  const std::vector<FoldSeq> more(kRoundSeqs + 1);
  const bool bounded = refused([&] {
    shortconv_fold_seqs(more.data(), int(more.size()), kLayers, size_t(3) * kChannels, r_stride, kSlotLast,
                        kSlotAfterLast, kSlotLast, kChannels, 4, true, 0);
  });
  seqs_expect("shortconv_fold_seqs: " + std::to_string(more.size()) + " sequences refused", bounded);
}

// hring_put_seqs and draft_ctx_kv_seqs: a round's context rows of several sequences in one launch of each against
// hring_put and draft_ctx_kv a sequence, byte for byte: each sequence's hidden ring and its drafter caches (every
// cell: those of its rows' positions written, the others kept).  Sequences of 1 to 16 rows of the launch's rows from
// different positions, caches of a slot a position and rings, one and two layers a launch, a sequence whose round
// did nothing (untouched where the launch skips those), kRoundSeqs sequences (more refused), by the round's start and
// by the position.
void test_inkling2_context_seqs() {
  std::printf("inkling2 hring_put_seqs, draft_ctx_kv_seqs\n");
  constexpr int kH = 300, kNkv = 2, kHd = 64, kCap = 128;
  const double theta = 10000.0;
  const std::vector<std::pair<const char*, std::vector<int>>> sets = {
      {"one row", {1}},
      {"3 + 8 + 1 + 4 rows", {3, 8, 1, 4}},
      {"16 rows of one sequence", {16}},
      {"16 sequences of a row", std::vector<int>(kRoundSeqs, 1)},
      {"2 + 2 + 2 + 2 + 2 + 2 + 2 + 2 rows", std::vector<int>(8, 2)},
  };
  for (int layers : {1, 2})
    for (const auto& set : sets)
      for (int by_start : {1, 0}) {
        const std::vector<int>& rows = set.second;
        const int n = int(rows.size());
        int R = 0;
        for (int r : rows) R += r;
        seed("inkling2_context_seqs", layers, n, R, by_start);
        const int ld = layers * 2 * kNkv * kHd;
        const size_t layer_stride = size_t(kCap) * kNkv * kHd, cache = size_t(layers) * layer_stride;
        float* d_hn = up(randv(size_t(R) * kH, 1.0));
        float* d_kv = up(randv(size_t(R) * ld, 1.0));
        float* d_norm = up(randv(size_t(layers) * kHd, 0.3));
        std::vector<DevParams*> P(static_cast<size_t>(n));
        std::vector<int> ring_of(static_cast<size_t>(n));
        const std::vector<float> hring0 = as_f32(randv(size_t(kHring) * kH, 0.5));
        Vec cache0 = randv(cache, 0.5);
        round_f16(cache0);
        float* d_hring[2][kRoundSeqs];
        kv16 *dK[2][kRoundSeqs], *dV[2][kRoundSeqs];
        for (int i = 0; i < n; ++i) {
          DevParams p{};
          p.start = 7 + 5 * i;
          p.position = p.start + 1 + i % 3;
          p.round = 3 + i;
          p.noop = n > 2 && i == 1;
          P[size_t(i)] = up_plane(std::vector<DevParams>{p});
          ring_of[size_t(i)] = i % 3 == 2 ? 24 : 0;  // a ring of 24 cells, or a slot a position
          for (int copy : {0, 1}) {
            d_hring[copy][i] = up_plane(hring0);
            dK[copy][i] = up_f16(cache0);
            dV[copy][i] = up_f16(cache0);
          }
        }
        const int pos_sel = by_start ? kPosStart : kPosPosition;
        const bool skip = by_start != 0;
        std::vector<HringSeq> rings(static_cast<size_t>(n));
        std::vector<CtxKvSeq> caches(static_cast<size_t>(n));
        for (int i = 0, at = 0; i < n; at += rows[size_t(i)], ++i) {
          const int r = rows[size_t(i)];
          hring_put(P[size_t(i)], pos_sel, skip, d_hn + size_t(at) * kH, kH, r, d_hring[0][i], kH, 0);
          draft_ctx_kv(d_kv + size_t(at) * ld, ld, d_norm, 1e-6f, theta, layers, kNkv, kHd, r, P[size_t(i)], pos_sel,
                       skip, dK[0][i], dV[0][i], layer_stride, 0, ring_of[size_t(i)]);
          rings[size_t(i)] = {P[size_t(i)], d_hring[1][i], at, r};
          caches[size_t(i)] = {P[size_t(i)], dK[1][i], dV[1][i], layer_stride, at, r, ring_of[size_t(i)]};
        }
        hring_put_seqs(rings.data(), n, pos_sel, skip, d_hn, kH, kH, 0);
        draft_ctx_kv_seqs(caches.data(), n, d_kv, ld, d_norm, 1e-6f, theta, layers, kNkv, kHd, pos_sel, skip, 0);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ring_bytes[2], cache_bytes[2];
        for (int copy : {0, 1})
          for (int i = 0; i < n; ++i) {
            const auto h = device_bytes(d_hring[copy][i], hring0.size() * sizeof(float));
            ring_bytes[copy].insert(ring_bytes[copy].end(), h.begin(), h.end());
            for (const kv16* c : {dK[copy][i], dV[copy][i]}) {
              const auto b = device_bytes(c, cache * sizeof(kv16));
              cache_bytes[copy].insert(cache_bytes[copy].end(), b.begin(), b.end());
            }
          }
        const std::string tag = std::string(set.first) + ", " + std::to_string(layers) +
                                (layers > 1 ? " layers" : " layer") +
                                (by_start ? ", from the round's start" : ", from the position");
        seqs_expect("hring_put_seqs == a launch a sequence, " + tag, ring_bytes[1] == ring_bytes[0]);
        seqs_expect("draft_ctx_kv_seqs == a launch a sequence, " + tag, cache_bytes[1] == cache_bytes[0]);
        // Something was written: a sequence's ring and caches differ from what they held (but the one skipped).
        bool wrote = true;
        const size_t ring_size = hring0.size() * sizeof(float), cache_size = cache * sizeof(kv16);
        std::vector<uint8_t> ring_before(ring_size);
        std::memcpy(ring_before.data(), hring0.data(), ring_size);
        kv16* fresh = up_f16(cache0);
        const std::vector<uint8_t> cache_before = device_bytes(fresh, cache_size);
        CK(cudaFree(fresh));
        for (int i = 0; i < n; ++i) {
          const bool skipped = skip && n > 2 && i == 1;
          const auto ring_at = ring_bytes[1].begin() + std::ptrdiff_t(size_t(i) * ring_size);
          wrote = wrote && std::equal(ring_before.begin(), ring_before.end(), ring_at) == skipped;
          for (int half : {0, 1}) {  // K's cache, then V's
            const auto cache_at = cache_bytes[1].begin() + std::ptrdiff_t((size_t(i) * 2 + half) * cache_size);
            wrote = wrote && std::equal(cache_before.begin(), cache_before.end(), cache_at) == skipped;
          }
        }
        seqs_expect("hring_put_seqs, draft_ctx_kv_seqs: every sequence's ring and caches written, but a round's "
                    "that did nothing, " + tag, wrote);
        for (int i = 0; i < n; ++i) {
          CK(cudaFree(P[size_t(i)]));
          for (int copy : {0, 1})
            for (void* p : std::initializer_list<void*>{d_hring[copy][i], dK[copy][i], dV[copy][i]}) CK(cudaFree(p));
        }
        for (void* p : std::initializer_list<void*>{d_hn, d_kv, d_norm}) CK(cudaFree(p));
      }
  const std::vector<HringSeq> rings(kRoundSeqs + 1);
  const std::vector<CtxKvSeq> caches(kRoundSeqs + 1);
  const bool bounded =
      refused([&] { hring_put_seqs(rings.data(), int(rings.size()), kPosStart, true, nullptr, kH, kH, 0); }) &&
      refused([&] {
        draft_ctx_kv_seqs(caches.data(), int(caches.size()), nullptr, 2 * kNkv * kHd, nullptr, 1e-6f, theta, 1, kNkv,
                          kHd, kPosStart, true, 0);
      });
  seqs_expect("hring_put_seqs, draft_ctx_kv_seqs: " + std::to_string(rings.size()) + " sequences refused", bounded);
}

void test_inkling2_materialize_strata() {
  std::printf("inkling2 materialize_strata_from_kv\n");
  const int nkv = 4, hd = 128, bits = 2, cap = 64;
  const int words = StrataLayout(hd, bits).words();
  const int qpos = strata_positions(cap);
  const size_t q_words = size_t(qpos) * nkv * words;
  const size_t g_elems = size_t(cap) * nkv;
  const int pos_end = 43;
  const int split_pos = 19;

  for (const kv_storage::KvFormat fmt :
       {kv_storage::KvFormat::binary16, kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
    const bool fp8 = fmt == kv_storage::KvFormat::fp8;
    const bool nvfp4 = fmt == kv_storage::KvFormat::nvfp4;
    const bool scaled = fp8 || nvfp4;
    for (int grid_mode : {0, 1}) {
      seed("inkling2_mat_strata", int(fmt), grid_mode);
      const size_t kv_elems = size_t(cap) * nkv * hd;
      const Vec h_k_src_d = randv(kv_elems, 0.7);
      const Vec h_v_src_d = randv(kv_elems, 0.7);
      std::vector<float> h_k_src(kv_elems), h_v_src(kv_elems);
      for (size_t i = 0; i < kv_elems; ++i) {
        h_k_src[i] = float(h_k_src_d[i]);
        h_v_src[i] = float(h_v_src_d[i]);
      }
      std::vector<double> h_k_exact(kv_elems, 0.0), h_v_exact(kv_elems, 0.0);

      // Prepare exact stored KV (NVFP4+scales, FP8+scales or binary16) on host + GPU + pinned host (host_read) and exact float64 copy.
      void *d_k = nullptr, *d_v = nullptr, *h_k_pin = nullptr, *h_v_pin = nullptr;
      float *d_ks = nullptr, *d_vs = nullptr, *h_ks_pin = nullptr, *h_vs_pin = nullptr;
      if (nvfp4) {
        const size_t pr = ops::kv_nvfp4_row_bytes(nkv, hd);
        const size_t kv_bytes = size_t(cap) * pr;
        std::vector<uint8_t> kq4(kv_bytes, 0), vq4(kv_bytes, 0);
        std::vector<float> ksc(g_elems, 1.f), vsc(g_elems, 1.f);
        for (int p = 0; p < pos_end; ++p) {
          ops::kv_nvfp4_pack(&h_k_src[size_t(p) * nkv * hd], nkv, hd, kq4.data() + size_t(p) * pr,
                             ksc.data() + size_t(p) * nkv);
          ops::kv_nvfp4_pack(&h_v_src[size_t(p) * nkv * hd], nkv, hd, vq4.data() + size_t(p) * pr,
                             vsc.data() + size_t(p) * nkv);
          ops::kv_nvfp4_unpack(kq4.data() + size_t(p) * pr, ksc.data() + size_t(p) * nkv, nkv, hd,
                               h_k_exact.data() + size_t(p) * nkv * hd);
          ops::kv_nvfp4_unpack(vq4.data() + size_t(p) * pr, vsc.data() + size_t(p) * nkv, nkv, hd,
                               h_v_exact.data() + size_t(p) * nkv * hd);
        }
        CK(cudaMalloc(&d_k, kv_bytes));
        CK(cudaMalloc(&d_v, kv_bytes));
        CK(cudaMalloc(&d_ks, g_elems * sizeof(float)));
        CK(cudaMalloc(&d_vs, g_elems * sizeof(float)));
        CK(cuda_copy(d_k, kq4.data(), kv_bytes, cudaMemcpyHostToDevice));
        CK(cuda_copy(d_v, vq4.data(), kv_bytes, cudaMemcpyHostToDevice));
        CK(cuda_copy(d_ks, ksc.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_vs, vsc.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaHostAlloc(&h_k_pin, kv_bytes, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_v_pin, kv_bytes, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_ks_pin, g_elems * sizeof(float), cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_vs_pin, g_elems * sizeof(float), cudaHostAllocMapped));
        std::memcpy(h_k_pin, kq4.data(), kv_bytes);
        std::memcpy(h_v_pin, vq4.data(), kv_bytes);
        std::memcpy(h_ks_pin, ksc.data(), g_elems * sizeof(float));
        std::memcpy(h_vs_pin, vsc.data(), g_elems * sizeof(float));
      } else if (fp8) {
        std::vector<uint8_t> kq8(kv_elems), vq8(kv_elems);
        std::vector<float> ksc(g_elems), vsc(g_elems);
        for (int p = 0; p < pos_end; ++p) {
          for (int kh = 0; kh < nkv; ++kh) {
            float km = 0.f, vm = 0.f;
            for (int d = 0; d < hd; ++d) {
              const size_t at = (size_t(p) * nkv + kh) * hd + d;
              km = std::max(km, std::fabs(h_k_src[at]));
              vm = std::max(vm, std::fabs(h_v_src[at]));
            }
            const float ks = km / 448.f, vs = vm / 448.f;
            ksc[size_t(p) * nkv + kh] = ks;
            vsc[size_t(p) * nkv + kh] = vs;
            for (int d = 0; d < hd; ++d) {
              const size_t at = (size_t(p) * nkv + kh) * hd + d;
              const uint8_t kc = ks > 0.f ? __nv_cvt_float_to_fp8(h_k_src[at] / ks, __NV_SATFINITE, __NV_E4M3) : 0;
              const uint8_t vc = vs > 0.f ? __nv_cvt_float_to_fp8(h_v_src[at] / vs, __NV_SATFINITE, __NV_E4M3) : 0;
              kq8[at] = kc;
              vq8[at] = vc;
              h_k_exact[at] = double(__half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3))) * double(ks);
              h_v_exact[at] = double(__half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3))) * double(vs);
            }
          }
        }
        CK(cudaMalloc(&d_k, kv_elems));
        CK(cudaMalloc(&d_v, kv_elems));
        CK(cudaMalloc(&d_ks, g_elems * sizeof(float)));
        CK(cudaMalloc(&d_vs, g_elems * sizeof(float)));
        CK(cuda_copy(d_k, kq8.data(), kv_elems, cudaMemcpyHostToDevice));
        CK(cuda_copy(d_v, vq8.data(), kv_elems, cudaMemcpyHostToDevice));
        CK(cuda_copy(d_ks, ksc.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_vs, vsc.data(), g_elems * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaHostAlloc(&h_k_pin, kv_elems, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_v_pin, kv_elems, cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_ks_pin, g_elems * sizeof(float), cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_vs_pin, g_elems * sizeof(float), cudaHostAllocMapped));
        std::memcpy(h_k_pin, kq8.data(), kv_elems);
        std::memcpy(h_v_pin, vq8.data(), kv_elems);
        std::memcpy(h_ks_pin, ksc.data(), g_elems * sizeof(float));
        std::memcpy(h_vs_pin, vsc.data(), g_elems * sizeof(float));
      } else {
        std::vector<kv16> kh16(kv_elems), vh16(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
          kh16[i] = __float2half_rn(h_k_src[i]);
          vh16[i] = __float2half_rn(h_v_src[i]);
          h_k_exact[i] = double(__half2float(kh16[i]));
          h_v_exact[i] = double(__half2float(vh16[i]));
        }
        CK(cudaMalloc(&d_k, kv_elems * sizeof(kv16)));
        CK(cudaMalloc(&d_v, kv_elems * sizeof(kv16)));
        CK(cuda_copy(d_k, kh16.data(), kv_elems * sizeof(kv16), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_v, vh16.data(), kv_elems * sizeof(kv16), cudaMemcpyHostToDevice));
        CK(cudaHostAlloc(&h_k_pin, kv_elems * sizeof(kv16), cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_v_pin, kv_elems * sizeof(kv16), cudaHostAllocMapped));
        std::memcpy(h_k_pin, kh16.data(), kv_elems * sizeof(kv16));
        std::memcpy(h_v_pin, vh16.data(), kv_elems * sizeof(kv16));
      }

      auto alloc_draft = [&]() {
        struct DraftBuf {
          uint32_t *kq = nullptr, *vq = nullptr;
          __half2 *kqs = nullptr, *vqs = nullptr;
        } b;
        CK(cudaMalloc(&b.kq, q_words * sizeof(uint32_t)));
        CK(cudaMalloc(&b.vq, q_words * sizeof(uint32_t)));
        CK(cudaMalloc(&b.kqs, g_elems * sizeof(__half2)));
        CK(cudaMalloc(&b.vqs, g_elems * sizeof(__half2)));
        CK(cudaMemset(b.kq, 0, q_words * sizeof(uint32_t)));
        CK(cudaMemset(b.vq, 0, q_words * sizeof(uint32_t)));
        CK(cudaMemset(b.kqs, 0, g_elems * sizeof(__half2)));
        CK(cudaMemset(b.vqs, 0, g_elems * sizeof(__half2)));
        return b;
      };
      auto b_full = alloc_draft();
      auto b_inc = alloc_draft();
      auto b_host = alloc_draft();

      KvRef kv_full{d_k, d_v, d_ks, d_vs, b_full.kq, b_full.vq, b_full.kqs, b_full.vqs, bits, words, grid_mode};
      KvRef kv_inc{d_k, d_v, d_ks, d_vs, b_inc.kq, b_inc.vq, b_inc.kqs, b_inc.vqs, bits, words, grid_mode};
      KvRef kv_host{h_k_pin, h_v_pin, h_ks_pin, h_vs_pin, b_host.kq, b_host.vq, b_host.kqs, b_host.vqs, bits, words,
                    grid_mode};
      kv_full.fmt = kv_inc.fmt = kv_host.fmt = fmt;
      kv_host.host_writes = true;

      materialize_strata_from_kv(kv_full, nkv, hd, 0, pos_end, 0);
      materialize_strata_from_kv(kv_inc, nkv, hd, 0, split_pos, 0);
      materialize_strata_from_kv(kv_inc, nkv, hd, split_pos, pos_end, 0);
      materialize_strata_from_kv(kv_host, nkv, hd, 0, pos_end, 0);
      CK(cudaDeviceSynchronize());

      std::vector<uint32_t> kq_full(q_words), vq_full(q_words), kq_inc(q_words), vq_inc(q_words), kq_host(q_words),
          vq_host(q_words);
      std::vector<__half2> kqs_full(g_elems), vqs_full(g_elems), kqs_inc(g_elems), vqs_inc(g_elems), kqs_host(g_elems),
          vqs_host(g_elems);
      CK(cuda_copy(kq_full.data(), b_full.kq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vq_full.data(), b_full.vq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(kqs_full.data(), b_full.kqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vqs_full.data(), b_full.vqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));
      CK(cuda_copy(kq_inc.data(), b_inc.kq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vq_inc.data(), b_inc.vq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(kqs_inc.data(), b_inc.kqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vqs_inc.data(), b_inc.vqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));
      CK(cuda_copy(kq_host.data(), b_host.kq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vq_host.data(), b_host.vq, q_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(kqs_host.data(), b_host.kqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));
      CK(cuda_copy(vqs_host.data(), b_host.vqs, g_elems * sizeof(__half2), cudaMemcpyDeviceToHost));

      const bool inc_ok = (kq_full == kq_inc) && (vq_full == vq_inc) &&
                          std::memcmp(kqs_full.data(), kqs_inc.data(), g_elems * sizeof(__half2)) == 0 &&
                          std::memcmp(vqs_full.data(), vqs_inc.data(), g_elems * sizeof(__half2)) == 0;
      const bool host_ok = (kq_full == kq_host) && (vq_full == vq_host) &&
                           std::memcmp(kqs_full.data(), kqs_host.data(), g_elems * sizeof(__half2)) == 0 &&
                           std::memcmp(vqs_full.data(), vqs_host.data(), g_elems * sizeof(__half2)) == 0;

      // Float64 FWHT + uniform quantization + StrataLayout reference check (Gate 1).
      const StrataLayout L(hd, bits);
      const int top = (1 << bits) - 1;
      const double inv_s = 1.0 / std::sqrt(double(hd));
      double max_grid_err = 0.0;
      int code_mismatch = 0;
      for (int p = 0; p < pos_end; ++p) {
        for (int kh = 0; kh < nkv; ++kh) {
          auto check_vec = [&](const std::vector<double>& exact, const std::vector<uint32_t>& qbuf,
                               const std::vector<__half2>& gbuf, bool is_k) {
            std::vector<double> x(hd);
            for (int d = 0; d < hd; ++d) x[d] = exact[(size_t(p) * nkv + kh) * hd + d];
            for (int len = 1; len < hd; len <<= 1) {
              for (int i = 0; i < hd; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                  const double a = x[i + j], b = x[i + j + len];
                  x[i + j] = a + b;
                  x[i + j + len] = a - b;
                }
              }
            }
            for (double& v : x) v *= inv_s;
            double lo = 0.0, step = 0.0;
            if (grid_mode) {
              double mean = 0.0;
              for (double v : x) mean += v;
              mean /= double(hd);
              double var = 0.0;
              for (double v : x) var += (v - mean) * (v - mean);
              const double c = 0.9957;
              step = c * std::sqrt(var / double(hd));
              lo = mean - double((top + 1) / 2) * step;
            } else {
              double mn = x[0], mx = x[0];
              for (double v : x) {
                mn = std::min(mn, v);
                mx = std::max(mx, v);
              }
              lo = mn;
              step = (mx - mn) / double(top + 1);
            }
            const __half2 ref_g = __floats2half2_rn(float(lo), float(step));
            const __half2 got_g = gbuf[size_t(p) * nkv + kh];
            max_grid_err = std::max(max_grid_err, std::fabs(double(__low2float(got_g)) - double(__low2float(ref_g))));
            max_grid_err =
                std::max(max_grid_err, std::fabs(double(__high2float(got_g)) - double(__high2float(ref_g))));
            const double glo = double(__low2float(got_g)), gstep = double(__high2float(got_g));
            const size_t woff = strata_words_at(p, kh, nkv, words);
            const int p16 = p & 15;
            for (int d = 0; d < hd; ++d) {
              int idx = 0, shift = 0;
              if (is_k) L.k_code(p16, d, &idx, &shift);
              else L.v_code(p16, d, &idx, &shift);
              const int got_c = int((qbuf[woff + idx] >> shift) & uint32_t(top));
              const double z = gstep > 0.0 ? (x[d] - glo) / gstep : 0.0;
              const int ref_c = gstep > 0.0 ? std::clamp(int(std::floor(z)), 0, top) : 0;
              const bool near_tie = std::fabs(z - std::round(z)) < 1e-4;
              if (got_c != ref_c && !near_tie) ++code_mismatch;
            }
          };
          check_vec(h_k_exact, kq_full, kqs_full, true);
          check_vec(h_v_exact, vq_full, vqs_full, false);
        }
      }
      const bool ref_ok = (max_grid_err <= 2e-3) && (code_mismatch == 0);
      const bool all_ok = inc_ok && host_ok && ref_ok;
      const std::string tag = std::string("materialize_strata ") + (nvfp4 ? "nvfp4" : fp8 ? "fp8" : "f16") +
                              " grid=" + std::to_string(grid_mode);
      std::printf("  %-4s %-48s inc=%d host=%d grid_err=%.2e mismatch=%d\n", all_ok ? "ok" : "FAIL", tag.c_str(),
                  int(inc_ok), int(host_ok), max_grid_err, code_mismatch);
      g_fail += !all_ok;

      for (auto b : {b_full, b_inc, b_host}) {
        cudaFree(b.kq);
        cudaFree(b.vq);
        cudaFree(b.kqs);
        cudaFree(b.vqs);
      }
      cudaFree(d_k);
      cudaFree(d_v);
      cudaFreeHost(h_k_pin);
      cudaFreeHost(h_v_pin);
      if (scaled) {
        cudaFree(d_ks);
        cudaFree(d_vs);
        cudaFreeHost(h_ks_pin);
        cudaFreeHost(h_vs_pin);
      }
    }
  }
}

}  // namespace flyx::optest
