// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' fast whole-expert CPU path (the pool's dots on the staged 8-bit inputs, Gate 4)
// against the rounds' GPU kernels: within accumulation-order tolerance where the CPU takes Q8_0/NVFP4 visits, the
// GPU's own bits where visits stay on it (other block types, refused, late or busy); the mailbox's
// slot-reuse, timeout and preemption-safety behavior unchanged.  Gateless MXFP4 experts: the GPU's bits on either side.
#include "tests/backends/cuda/op_test.cuh"
#include "tests/backends/cuda/moe_calls.h"

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cuda/atomic>
#include <mutex>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace flyx::optest {
namespace {

template <class T>
std::vector<T> fetch(const T* p, size_t n) {
  std::vector<T> v(n);
  CK(cuda_copy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

void check(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

// FLYX_DT_GGML_NVFP4: NVFP4 experts' planes under the q8 rounds.
const char* type_name(int dtype) { return dtype == FLYX_DT_GGML_NVFP4 ? "NVFP4 q8" : block_type(dtype).name; }

// Whether the pool takes this visit's gate|up (mirroring HybridPool::start): every hybrid block type in aligned
// whole blocks within the mailbox bound; every other visit stays on the GPU (refused).
bool pool_takes_gate_up(int dtype, int K) {
  const int align = cold_split_block_align(dtype);
  return align > 0 && K > 0 && K % align == 0 && K <= kColdSplitMaxK;
}
bool pool_takes_down(int dtype, int I) {
  const int align = cold_split_block_align(dtype);
  return cold_hybrid_down_type(dtype) && align > 0 && I > 0 && I % align == 0 && I <= kColdSplitMaxK;
}
// Higham's binary32 dot-product error factor gamma_n = n * u / (1 - n * u), u = 2^-24.
double f32_gamma(int n) {
  const double nu = double(std::max(1, n)) * std::ldexp(1.0, -24);
  return nu / (1.0 - nu);
}

// Decode one split-plane weight row (any hybrid block type) into exact float64 weights `w[0..K)` and
// per-term magnitude `w_abs[0..K)` (for Q4_K, |d*sc*q| + |dmin*m| bounds both fused and separate-min evaluations;
// for all other types, |w[k]|).
void decode_split_row_f64(int dtype, const uint8_t* payload_row, const void* scales_row, int K,
                          double* w, double* w_abs, std::vector<uint8_t>& file_buf) {
  if (dtype == FLYX_DT_GGML_NVFP4) {
    const auto* sc = static_cast<const uint8_t*>(scales_row);
    for (int k = 0; k < K; ++k) {
      const uint8_t byte = payload_row[k / 2];
      const uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0xFu);
      const uint8_t sb = sc[k / 16];
      const double s = (sb & 0x7Fu) == 0x7Fu ? 0.0 : ops::e4m3_to_double(sb);
      const double val = ops::e2m1_to_double(code) * s;
      w[k] = val;
      w_abs[k] = std::fabs(val);
    }
    return;
  }
  const int vals = flyx_block_values(dtype);
  const int blk_bytes = flyx_block_bytes(dtype);
  const size_t n_blocks = size_t(K / vals);
  file_buf.resize(n_blocks * size_t(blk_bytes));
  blocks_unpack(dtype, payload_row, static_cast<const uint16_t*>(scales_row), n_blocks, file_buf.data());
  if (dtype == FLYX_DT_GGML_Q4_K) {
    for (size_t bi = 0; bi < n_blocks; ++bi) {
      const auto b = ops::ggml::block_at<ops::ggml::block_q4_K>(file_buf.data(), bi);
      const double d = ops::ggml::half(b.data.data.d);
      const double dmin = ops::ggml::half(b.data.data.dmin);
      for (int g = 0; g < 8; ++g) {
        int scale = 0, minimum = 0;
        ops::ggml::k_scale_min(b.scales, g, &scale, &minimum);
        const double ds = d * scale, dm = dmin * minimum;
        for (int l = 0; l < 32; ++l) {
          const int code = (b.qs[g / 2 * 32 + l] >> (4 * (g % 2))) & 15;
          const double pos = ds * code;
          const size_t k = bi * 256 + size_t(g) * 32 + size_t(l);
          w[k] = pos - dm;
          w_abs[k] = std::fabs(pos) + std::fabs(dm);
        }
      }
    }
    return;
  }
  for (int k = 0; k < K; ++k) {
    const double val = ops::ggml::value(dtype, file_buf.data(), size_t(k));
    w[k] = val;
    w_abs[k] = std::fabs(val);
  }
}

struct RefVal {
  double val = 0.0;
  double tol = 0.0;
};

struct SplitHostExperts {
  int dtype = 0;
  const uint8_t* payload = nullptr;
  const uint8_t* scales = nullptr;
  size_t expert_payload = 0;
  size_t expert_scales = 0;
  const double* gains = nullptr;
};

// Exact float64 dot product and per-output float32 accumulation bound for a decoded weight row `(w, w_abs)`.
RefVal dot_ref_f64(const double* w, const double* w_abs, const double* x, int K, double gain) {
  double sum = 0.0, abs_sum = 0.0;
  for (int k = 0; k < K; ++k) {
    const double xk = x[k];
    sum += w[k] * xk;
    abs_sum += w_abs[k] * std::fabs(xk);
  }
  return {gain * sum, 4.0 * f32_gamma(K) * std::fabs(gain) * abs_sum + 1e-6};
}

// Exact float64 SiTU (beta > 0) or SwiGLU (beta <= 0) activation with exact interval arithmetic over
// [g.val - g.tol, g.val + g.tol] x [u.val - u.tol, u.val + u.tol]:
// - lin(u) = (beta > 0 && lb > 0 ? lb * tanh(u / lb) : u) is strictly monotonically increasing on (-inf, +inf).
// - act_g(g) = (beta > 0 ? beta * tanh(g / beta) * sigmoid(g) : g * sigmoid(g)) is smooth and unimodal on
//   (-inf, +inf) with a unique global minimum g* < 0 (the unique root of d_act_g(g) / sigmoid(g) == 0).
RefVal act_ref_f64(RefVal g, RefVal u, double beta, double lb) {
  const double eps_u = std::ldexp(1.0, -24);
  auto act_g = [&](double gv) {
    return beta > 0.0 ? beta * std::tanh(gv / beta) * ops::sigmoid(gv) : gv * ops::sigmoid(gv);
  };
  // Sign of d(act_g)/dg with positive factor sigmoid(g) factored out so large negative g never underflows to 0.
  auto d_sign = [&](double gv) {
    const double sg = ops::sigmoid(gv);
    if (beta > 0.0) {
      const double th = std::tanh(gv / beta);
      return (1.0 - th * th) + beta * th * (1.0 - sg);
    }
    return 1.0 + gv * (1.0 - sg);
  };
  auto lin = [&](double uv) { return (beta > 0.0 && lb > 0.0) ? lb * std::tanh(uv / lb) : uv; };

  const double dg = std::max(0.0, g.tol), du = std::max(0.0, u.tol);
  const double g_lo = g.val - dg, g_hi = g.val + dg;
  const double u_lo = u.val - du, u_hi = u.val + du;

  const double ag_lo_end = act_g(g_lo), ag_hi_end = act_g(g_hi);
  double act_lo = std::min(ag_lo_end, ag_hi_end);
  double act_hi = std::max(ag_lo_end, ag_hi_end);
  if (g_lo < 0.0) {
    double a = g_lo, b = std::min(g_hi, 0.0);
    if (a < -10.0 && d_sign(-10.0) < 0.0) a = -10.0;
    if (d_sign(a) < 0.0 && d_sign(b) > 0.0) {
      for (int iter = 0; iter < 64; ++iter) {
        const double mid = 0.5 * (a + b);
        if (d_sign(mid) < 0.0) a = mid;
        else b = mid;
      }
      const double ag_min = act_g(0.5 * (a + b));
      act_lo = std::min(act_lo, ag_min);
      act_hi = std::max(act_hi, ag_min);
    }
  }
  const double lin_lo = lin(u_lo), lin_hi = lin(u_hi);
  const double p0 = act_lo * lin_lo, p1 = act_lo * lin_hi, p2 = act_hi * lin_lo, p3 = act_hi * lin_hi;
  const double val_lo = std::min({p0, p1, p2, p3});
  const double val_hi = std::max({p0, p1, p2, p3});
  const double val = act_g(g.val) * lin(u.val);
  const double tol =
      std::max(val - val_lo, val_hi - val) + 16.0 * eps_u * std::max(std::fabs(val_lo), std::fabs(val_hi)) + 1e-6;
  return {val, tol};
}

void hybrid_act_interval_case() {
  bool ok = true;
  // Asymmetric curvature endpoint: gate = 1 +/- 1e-6, up = 8 +/- 1, beta = 6, lb = 8.
  {
    const RefVal ref = act_ref_f64({1.0, 1e-6}, {8.0, 1.0}, 6.0, 8.0);
    const double d_lo = std::fabs(ops::situ(1.0, 7.0, 6.0, 8.0) - ref.val);
    const double d_hi = std::fabs(ops::situ(1.0, 9.0, 6.0, 8.0) - ref.val);
    ok &= d_lo > 0.334 && ref.tol >= d_lo && ref.tol >= d_hi && ref.tol < 0.35;
    for (double gv : {1.0 - 1e-6, 1.0, 1.0 + 1e-6})
      for (double uv : {7.0, 8.0, 9.0}) ok &= std::fabs(ops::situ(gv, uv, 6.0, 8.0) - ref.val) <= ref.tol;
  }
  // Critical-point-spanning negative gate intervals for both SiTU and SwiGLU (positive, zero-crossing, negative up).
  for (bool is_situ : {true, false}) {
    const double beta = is_situ ? 6.0 : 0.0, lb = is_situ ? 8.0 : 0.0;
    for (double u_mid : {2.0, 0.1, -2.0}) {
      const RefVal g{-1.2, 0.8}, u{u_mid, 0.5};
      const RefVal ref = act_ref_f64(g, u, beta, lb);
      double max_dev = 0.0;
      for (int ig = 0; ig <= 40; ++ig) {
        const double gv = (g.val - g.tol) + (2.0 * g.tol) * double(ig) / 40.0;
        for (int iu = 0; iu <= 20; ++iu) {
          const double uv = (u.val - u.tol) + (2.0 * u.tol) * double(iu) / 20.0;
          const double exact = is_situ ? ops::situ(gv, uv, beta, lb) : ops::silu(gv) * uv;
          const double dev = std::fabs(exact - ref.val);
          max_dev = std::max(max_dev, dev);
          ok &= dev <= ref.tol;
        }
      }
      ok &= ref.tol <= max_dev + 0.01;
    }
  }
  check(ok, "act_ref_f64 exact interval bounds: SiTU asymmetric endpoint and critical-point-spanning SiTU/SwiGLU");
}

// Staged Q8 inputs reconstructed in exact float64: double(q8_a[r, k]) * double(q8_d[r, k/32]).
std::vector<double> q8_inputs_f64(const std::vector<int8_t>& q8_a, const std::vector<float>& q8_d, int R, int K) {
  const int units = K / 32;
  std::vector<double> out(size_t(R) * size_t(K));
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < K; ++k)
      out[size_t(r) * size_t(K) + size_t(k)] =
          double(q8_a[size_t(r) * size_t(K) + size_t(k)]) * double(q8_d[size_t(r) * size_t(units) + size_t(k / 32)]);
  return out;
}

// Per-output float64 reference & error bound for stacked (up == nullptr) or separate (up != nullptr) gate|up.
std::vector<RefVal> compute_gate_up_ref(const SplitHostExperts& gate, const SplitHostExperts* up,
                                        const std::vector<double>& x_staged, const std::vector<int>& ids, int E,
                                        int top_k, int I, int K, bool fused, double beta, double lb) {
  const int M = int(ids.size());
  const int out_cols = fused ? I : 2 * I;
  std::vector<RefVal> out(size_t(M) * size_t(out_cols));
  std::vector<std::vector<int>> by_e(static_cast<size_t>(E));
  for (int p = 0; p < M; ++p) by_e[size_t(ids[size_t(p)])].push_back(p);

  const size_t gp_row = cold_row_payload_bytes(gate.dtype, K), gs_row = cold_row_scale_bytes(gate.dtype, K);
  const SplitHostExperts& u = up ? *up : gate;
  const size_t up_row = cold_row_payload_bytes(u.dtype, K), us_row = cold_row_scale_bytes(u.dtype, K);
  const int u_row_off = up ? 0 : I;

  std::vector<double> wg(static_cast<size_t>(K)), wg_abs(static_cast<size_t>(K)), wu(static_cast<size_t>(K)),
      wu_abs(static_cast<size_t>(K));
  std::vector<uint8_t> file_buf;
  for (int e = 0; e < E; ++e) {
    if (by_e[size_t(e)].empty()) continue;
    const double gg = gate.gains ? gate.gains[e] : 1.0;
    const double ug = u.gains ? u.gains[e] : 1.0;
    const uint8_t* gp_base = gate.payload + size_t(e) * gate.expert_payload;
    const uint8_t* gs_base = gate.scales + size_t(e) * gate.expert_scales;
    const uint8_t* up_base = u.payload + size_t(e) * u.expert_payload;
    const uint8_t* us_base = u.scales + size_t(e) * u.expert_scales;
    for (int i = 0; i < I; ++i) {
      decode_split_row_f64(gate.dtype, gp_base + size_t(i) * gp_row, gs_base + size_t(i) * gs_row, K, wg.data(),
                           wg_abs.data(), file_buf);
      const size_t ur = size_t(u_row_off + i);
      decode_split_row_f64(u.dtype, up_base + ur * up_row, us_base + ur * us_row, K, wu.data(), wu_abs.data(),
                           file_buf);
      for (int p : by_e[size_t(e)]) {
        const double* xr = x_staged.data() + size_t(p / top_k) * size_t(K);
        const RefVal gv = dot_ref_f64(wg.data(), wg_abs.data(), xr, K, gg);
        const RefVal uv = dot_ref_f64(wu.data(), wu_abs.data(), xr, K, ug);
        if (fused) {
          out[size_t(p) * size_t(I) + size_t(i)] = act_ref_f64(gv, uv, beta, lb);
        } else {
          out[size_t(p) * size_t(2 * I) + size_t(i)] = gv;
          out[size_t(p) * size_t(2 * I) + size_t(I + i)] = uv;
        }
      }
    }
  }
  return out;
}

// Re-quantize float64 activations `act[0..I)` with per-element uncertainty `d_act[0..I)` through 8-bit group staging
// (`ops::round_q8_group`), computing exact dequantized values `a_q8` and strict per-element uncertainty `d_a_q8`.
void stage_act_q8_ref(const RefVal* act, int I, std::vector<double>& a_q8, std::vector<double>& d_a_q8) {
  const double eps_u = std::ldexp(1.0, -24);
  a_q8.resize(size_t(I));
  d_a_q8.resize(size_t(I));
  for (int base = 0; base < I; base += 32) {
    const int cnt = std::min(32, I - base);
    double grp_v[32];
    double d_max = 0.0;
    for (int j = 0; j < cnt; ++j) {
      grp_v[j] = act[base + j].val;
      d_max = std::max(d_max, act[base + j].tol);
    }
    int8_t q_ref[32]{};
    float d_ref_f = 0.f;
    ops::round_q8_group(grp_v, cnt, q_ref, d_ref_f);
    const double d_ref = double(d_ref_f);
    const double d_d = d_max / 127.0 + 4.0 * eps_u * d_ref;
    for (int j = 0; j < cnt; ++j) {
      const double qv = double(q_ref[j]);
      a_q8[size_t(base + j)] = qv * d_ref;
      if (d_ref == 0.0) {
        d_a_q8[size_t(base + j)] = act[base + j].tol + d_d;
      } else if (d_d < 0.5 * d_ref) {
        const double val_ref = grp_v[j] / d_ref;
        const double dv = (act[base + j].tol + std::fabs(val_ref) * d_d) / (d_ref - d_d) + 4.0 * eps_u * 127.0;
        const double dist_to_tie = std::max(0.0, 0.5 - std::fabs(val_ref - qv));
        const double dq = dv >= dist_to_tie ? std::floor(dv - dist_to_tie) + 1.0 : 0.0;
        d_a_q8[size_t(base + j)] = std::fabs(qv) * d_d + dq * (d_ref + d_d);
      } else {
        d_a_q8[size_t(base + j)] = std::fabs(qv * d_ref) + act[base + j].tol + 127.0 * (d_ref + d_d);
      }
    }
  }
}

RefVal dot_ref_uncertain_f64(const double* w, const double* w_abs, const double* x_ref, const double* dx,
                             int I, double gain) {
  double sum = 0.0, abs_sum = 0.0, prop = 0.0;
  for (int i = 0; i < I; ++i) {
    const double xi = x_ref[i];
    sum += w[i] * xi;
    abs_sum += w_abs[i] * std::fabs(xi);
    prop += std::fabs(w[i]) * dx[i];
  }
  const double ag = std::fabs(gain);
  return {gain * sum, ag * prop + 4.0 * f32_gamma(I) * ag * abs_sum + 1e-6};
}

struct WholeExpertRefs {
  std::vector<RefVal> slots_q8;   // [M * H]: down over q8-staged activations (GPU and q8-down CPU pairs)
  std::vector<RefVal> slots_f32;  // [M * H]: down over float32 activations (CPU Q4_K whole-expert pairs)
};

WholeExpertRefs compute_whole_expert_ref(const SplitHostExperts& gate, const SplitHostExperts* up,
                                         const SplitHostExperts& down, const std::vector<double>& x_staged,
                                         const std::vector<int>& ids, int E, int top_k, int H, int I, int K,
                                         double beta, double lb, bool need_f32_down) {
  const int M = int(ids.size());
  const auto act_ref = compute_gate_up_ref(gate, up, x_staged, ids, E, top_k, I, K, true, beta, lb);
  std::vector<std::vector<double>> aq_v(static_cast<size_t>(M)), aq_d(static_cast<size_t>(M));
  std::vector<std::vector<double>> af_v, af_d;
  if (need_f32_down) {
    af_v.resize(size_t(M));
    af_d.resize(size_t(M));
  }
  for (int p = 0; p < M; ++p) {
    stage_act_q8_ref(act_ref.data() + size_t(p) * size_t(I), I, aq_v[size_t(p)], aq_d[size_t(p)]);
    if (need_f32_down) {
      af_v[size_t(p)].resize(size_t(I));
      af_d[size_t(p)].resize(size_t(I));
      for (int i = 0; i < I; ++i) {
        af_v[size_t(p)][size_t(i)] = act_ref[size_t(p) * size_t(I) + size_t(i)].val;
        af_d[size_t(p)][size_t(i)] = act_ref[size_t(p) * size_t(I) + size_t(i)].tol;
      }
    }
  }
  WholeExpertRefs res;
  res.slots_q8.resize(size_t(M) * size_t(H));
  if (need_f32_down) res.slots_f32.resize(size_t(M) * size_t(H));

  std::vector<std::vector<int>> by_e(static_cast<size_t>(E));
  for (int p = 0; p < M; ++p) by_e[size_t(ids[size_t(p)])].push_back(p);

  const size_t dp_row = cold_row_payload_bytes(down.dtype, I), ds_row = cold_row_scale_bytes(down.dtype, I);
  std::vector<double> wd(static_cast<size_t>(I)), wd_abs(static_cast<size_t>(I));
  std::vector<uint8_t> file_buf;
  for (int e = 0; e < E; ++e) {
    if (by_e[size_t(e)].empty()) continue;
    const double dg = down.gains ? down.gains[e] : 1.0;
    const uint8_t* dp_base = down.payload + size_t(e) * down.expert_payload;
    const uint8_t* ds_base = down.scales + size_t(e) * down.expert_scales;
    for (int h = 0; h < H; ++h) {
      decode_split_row_f64(down.dtype, dp_base + size_t(h) * dp_row, ds_base + size_t(h) * ds_row, I, wd.data(),
                           wd_abs.data(), file_buf);
      for (int p : by_e[size_t(e)]) {
        res.slots_q8[size_t(p) * size_t(H) + size_t(h)] =
            dot_ref_uncertain_f64(wd.data(), wd_abs.data(), aq_v[size_t(p)].data(), aq_d[size_t(p)].data(), I, dg);
        if (need_f32_down) {
          res.slots_f32[size_t(p) * size_t(H) + size_t(h)] =
              dot_ref_uncertain_f64(wd.data(), wd_abs.data(), af_v[size_t(p)].data(), af_d[size_t(p)].data(), I, dg);
        }
      }
    }
  }
  return res;
}

RefVal combine_weighted_ref(const WholeExpertRefs& refs, const std::vector<uint8_t>& pair_f32, const Vec& ew,
                            int r, int top_k, int H, int h) {
  double sum = 0.0, prop = 0.0, abs_sum = 0.0;
  for (int k = 0; k < top_k; ++k) {
    const int p = r * top_k + k;
    const double w = double(float(ew[size_t(p)]));
    const RefVal& s = pair_f32[size_t(p)] ? refs.slots_f32[size_t(p) * size_t(H) + size_t(h)]
                                          : refs.slots_q8[size_t(p) * size_t(H) + size_t(h)];
    sum += w * s.val;
    prop += std::fabs(w) * s.tol;
    abs_sum += std::fabs(w * s.val);
  }
  return {sum, prop + 4.0 * f32_gamma(top_k) * abs_sum + 1e-6};
}

// E experts of N rows of K weights the CPU takes, random (NVFP4: every e2m1 code, e4m3 scales up to 2^4), in device
// memory or mapped host pages (the device's pointers are the host's then), gains rs; the payload and scale planes
// (split layout, as the pool's workers read them) and their bytes.
struct TestExperts {
  ExpertMat w{};
  const uint8_t* payload = nullptr;
  const void* scales = nullptr;
  size_t payload_bytes = 0, scale_bytes = 0;
  bool host = false;
  int dtype = 0, K = 0;
};
TestExperts test_experts(int dtype, int E, int N, int K, float* rs, bool host) {
  TestExperts t;
  t.host = host;
  t.w.n_experts = E;
  t.w.N = N;
  t.w.rs = rs;
  if (dtype == FLYX_DT_GGML_NVFP4) {
    std::vector<uint8_t> q(size_t(E) * N * (K / 2)), sc(size_t(E) * N * (K / 16));
    for (auto& b : q) b = uint8_t(rng());
    for (auto& b : sc) b = uint8_t((rng() & 0x80) | (rng() % 0x58));
    uint8_t *dq = nullptr, *ds = nullptr;
    if (host) {
      CK(cudaHostAlloc(&dq, q.size(), cudaHostAllocMapped));
      CK(cudaHostAlloc(&ds, sc.size(), cudaHostAllocMapped));
      std::memcpy(dq, q.data(), q.size());
      std::memcpy(ds, sc.data(), sc.size());
    } else {
      dq = dev<uint8_t>(q.size());
      ds = dev<uint8_t>(sc.size());
      CK(cuda_copy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(ds, sc.data(), sc.size(), cudaMemcpyHostToDevice));
    }
    t.w.q = dq;
    t.w.s = ds;
    t.payload = dq;
    t.scales = ds;
  } else {
    const BlockType& bt = block_type(dtype);
    t.w.blk = up_blocks(dtype, random_blocks(bt, size_t(E) * N * (K / flyx_block_values(dtype))), E * N, host);
    t.w.blk.q8 = true;
    t.payload = t.w.blk.data;
    t.scales = t.w.blk.scales;
  }
  t.payload_bytes = size_t(E) * N * cold_row_payload_bytes(dtype, K);
  t.scale_bytes = size_t(E) * N * cold_row_scale_bytes(dtype, K);
  t.dtype = dtype;
  t.K = K;
  return t;
}
void free_experts(const TestExperts& t) {
  for (const void* p : {static_cast<const void*>(t.payload), t.scales}) {
    if (t.host) CK(cudaFreeHost(const_cast<void*>(p)));
    else CK(cudaFree(const_cast<void*>(p)));
  }
}

// The rounds whose gate|up the CPU's reproduces, which the GPU's side of a test runs: NVFP4's q8 rounds
// (FLYX_DT_GGML_NVFP4; the tensor cores' order the CPU cannot follow), the dp4a tile on 8-bit inputs for the GGML block
// types (any rounds).
Launch paired_rounds(int dtype, KernelOptions* storage) {
  *storage = opts(TL);
  if (dtype == FLYX_DT_GGML_NVFP4) storage->moe_nvfp4_rounds = kNvfp4RoundsQ8;
  Launch L = TL;
  L.opt = storage;
  return L;
}

void hybrid_case(int dtype, int K, int I, int R, bool gains) {
  // The workers' fast dots (cold_split_project over split planes) against the rounds' q8 GPU kernels: within
  // accumulation-order tolerance (Gate 4), for the block types it takes in aligned whole blocks.
  if (K % cold_split_block_align(dtype) != 0) return;
  constexpr int E = 5, top_k = 2;
  const int N = 2 * I, ldx = K + 7, ld = N + 3, M = R * top_k, units = K / 32;
  seed("hybrid_gate_up", dtype * 131 + K + 7 * I + R);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int p = 0; p < M; ++p) ids[size_t(p)] = int(rng() % E);
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  Vec xs = randv(size_t(R) * ldx, 0.25);
  for (int i = 0; i < 32 && i < K; ++i) xs[size_t(i)] = 0.0;  // a group of zeros: its scale is 0
  float* x = up(xs);
  float* rs = gains ? up({0.75, 1.125, 0.5, 1.5, 0.625}) : nullptr;
  const TestExperts experts = test_experts(dtype, E, N, K, rs, false);
  const ExpertMat& w = experts.w;
  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  float* out = dev<float>(size_t(M) * ld);
  CK(cudaMemset(out, 0xff, size_t(M) * ld * sizeof(float)));
  KernelOptions rounds;
  moe_gate_up(x, ldx, w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, false, out, ld, &sc,
              paired_rounds(dtype, &rounds));
  CK(cudaDeviceSynchronize());

  const auto gpu = fetch(out, size_t(M) * ld);
  const auto q8 = fetch(sc.q8_a, size_t(R) * K);
  const auto q8d = fetch(sc.q8_d, size_t(R) * units);
  // The staged inputs as the split-plane dots read them.
  std::vector<ColdQ8> in_q8(size_t(R) * units);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < K; ++i) {
      ColdQ8& group = in_q8[size_t(r) * units + i / 32];
      group.d = q8d[size_t(r) * units + i / 32];
      group.q[i % 32] = q8[size_t(r) * K + i];
    }
  const size_t p_row = cold_row_payload_bytes(dtype, K), s_row = cold_row_scale_bytes(dtype, K);
  const size_t expert_payload = experts.payload_bytes / E, expert_scales = experts.scale_bytes / E;
  const auto payload = fetch(experts.payload, experts.payload_bytes);
  const auto scales = fetch(static_cast<const uint8_t*>(experts.scales), experts.scale_bytes);
  const std::vector<float> gain = gains ? fetch(rs, E) : std::vector<float>(E, 1.f);
  std::vector<double> gain_d(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) gain_d[size_t(e)] = double(gain[size_t(e)]);
  const auto x_f64 = q8_inputs_f64(q8, q8d, R, K);
  const SplitHostExperts h_gate{dtype, payload.data(), scales.data(), expert_payload, expert_scales, gain_d.data()};
  const auto ref = compute_gate_up_ref(h_gate, nullptr, x_f64, ids, E, top_k, I, K, false, 0.0, 0.0);

  for (CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
    if (isa > cold_fast_isa()) continue;
    std::vector<float> cpu(size_t(M) * ld, -1.f);
    std::vector<uint8_t> tmp(cold_split_scratch_bytes(K));
    bool taken = true;
    for (int e = 0; e < E; ++e) {
      // An expert's pairs as one job (its rows' inputs and outputs by index), the way a round's are.
      std::vector<int> x_rows, out_rows;
      for (int p = 0; p < M; ++p)
        if (ids[size_t(p)] == e) x_rows.push_back(p / top_k), out_rows.push_back(p);
      if (x_rows.empty()) continue;
      std::vector<const ColdQ8*> q8_rows;
      for (int r : x_rows) q8_rows.push_back(in_q8.data() + size_t(r) * units);
      // Two column ranges, as two workers take them.
      for (int half = 0; half < 2; ++half) {
        const int c0 = half ? N / 3 : 0, c1 = half ? N : N / 3;
        taken &= cold_split_project(dtype, payload.data() + size_t(e) * expert_payload, p_row,
                                    scales.data() + size_t(e) * expert_scales, s_row, c0, c1, K, q8_rows.data(),
                                    out_rows.data(), int(x_rows.size()), gain[size_t(e)], cpu.data(), size_t(ld),
                                    tmp.data(), isa);
      }
    }
    size_t close = 0, total = 0;
    for (int p = 0; p < M; ++p) {
      for (int n = 0; n < N; ++n, ++total) {
        const RefVal& rv = ref[size_t(p) * size_t(N) + size_t(n)];
        close += std::fabs(double(cpu[size_t(p) * ld + n]) - rv.val) <= rv.tol &&
                 std::fabs(double(gpu[size_t(p) * ld + n]) - rv.val) <= rv.tol;
      }
    }
    const char* name = isa == CpuIsa::avx512 ? "AVX-512" : isa == CpuIsa::avx2 ? "AVX2" : "scalar";
    const std::string label = std::string("hybrid gate|up ") + type_name(dtype) + " K=" + std::to_string(K) +
                              " N=" + std::to_string(N) + " R=" + std::to_string(R) + (gains ? " gains " : " ") +
                              name + ": within accumulation tolerance of the GPU";
    check(taken && close == total, label + " (" + std::to_string(close) + " / " + std::to_string(total) + ")");
  }
  for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              out})
    if (p) CK(cudaFree(p));
  free_experts(experts);
}

// Fix the eligible experts before publication so the mixed rounds and the sweep use the same routes.
// The first k distinct experts with the fewest rows take part, ties in routing order.
std::vector<int> experts_by_rows(const std::vector<int>& ids) {
  std::vector<int> unique;
  for (int e : ids)
    if (std::find(unique.begin(), unique.end(), e) == unique.end()) unique.push_back(e);
  const auto count = [&](int e) { return std::count(ids.begin(), ids.end(), e); };
  std::stable_sort(unique.begin(), unique.end(), [&](int a, int b) { return count(a) < count(b); });
  return unique;
}

void mark_cpu_experts(uint8_t* cpu_ok, int E, const std::vector<int>& ids, int k = -1) {
  const auto unique = experts_by_rows(ids);
  if (k < 0) k = (int(unique.size()) + 1) / 2;
  std::vector<uint8_t> mask(size_t(E), 0);
  for (int i = 0; i < std::min(k, int(unique.size())); ++i) mask[size_t(unique[i])] = 1;
  CK(cuda_copy(cpu_ok, mask.data(), mask.size(), cudaMemcpyHostToDevice));
}

// A round's GPU side with the CPU's workers (hybrid.cu, hybrid_pool.cpp) against the round's own gate|up GEMM: the
// experts' pages are host memory, hybrid_publish hands the workers half the candidates, the GEMM takes the other
// pairs, and hybrid_wait and hybrid_finish land the CPU's; the activations (fused) or the raw rows bit for bit, for
// every way the CPU's part can end: answered in time; refused (pages not marked readable); late (no worker serves the
// mailbox: the wait runs out and the GPU computes them); busy (a generation still unanswered: the GPU takes them all);
// and two mailboxes on two streams the same workers serve at once.  Wrap and wrap refused: answered and refused at the
// generation after 0x7fffffff (a sequence's 2^31st visit), which wraps to 1: unmasked it was 0x80000000, its own refusal
// (gen | kHybridRefused), and a refused visit then read as answered and landed the mailbox's old sums.
enum class HybridMode { in_time, refused, late, busy, two, wrap, wrap_refused };

struct HybridBox {
  HybridMailbox* box = nullptr;
  HybridVisit* visit = nullptr;
  int* ids = nullptr;
  float* out = nullptr;
  MoeScratch sc{};  // the staged inputs shared, the grouping its own (two streams at once)
};

// How long a case that holds a visit to the CPU's answer waits for it, on the GPU (hybrid_wait) or on the host.  On a
// host whose cores other processes keep busy (ctest -j) a visit's kernels can start after the workers' watch has
// ended, and a worker asleep looks at the doorbells again only within its 200 ms wait (HybridPool::work): a wait of
// 200 ms gives up as that answer comes.  A visit still unanswered after kWakeStallMs is late.
constexpr int kWakeStallMs = 2000;

// A round's visit of R rows over E experts (top_k a row, K inputs, I SiTU columns): by default a small one; the
// Inkling-2 shape (K = 2304, I = 1152, top-8) too, whose GEMMs take the variants that shape takes.
struct HybridRoundShape {
  int E = 8, top_k = 2, K = 512, I = 64;
  int threads = 2, rounds = 1;  // the pool's workers; the rounds run one after the other, each checked
};

void hybrid_round_case(int dtype, int R, bool fused, HybridMode mode, HybridRoundShape shape = {}) {
  const int E = shape.E, top_k = shape.top_k, K = shape.K, I = shape.I, N = 2 * I;
  const int M = R * top_k, ldx = K, ld = fused ? I : N, N_work = fused ? I : N;
  // Whether the pool takes this visit (mirroring HybridPool::start): Q8_0/GGML-NVFP4 gate|up in whole blocks only;
  // every other visit stays on the GPU (refused), so those rounds give the round's own bits in every mode.
  const bool cpu_takes = pool_takes_gate_up(dtype, K);
  seed("hybrid_round", dtype, R, int(fused), int(mode), K);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int r = 0; r < R; ++r) {  // top_k distinct experts a row
    std::vector<int> pick;
    while (int(pick.size()) < top_k) {
      const int e = int(rng() % E);
      if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
    }
    for (int k = 0; k < top_k; ++k) ids[size_t(r) * top_k + k] = pick[size_t(k)];
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  const Vec xs = randv(size_t(R) * ldx, 0.25);
  float* x = up(xs);
  Vec gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) gains[size_t(e)] = 0.5 + 0.125 * (e % 9);
  float* rs = up(gains);
  const TestExperts experts = test_experts(dtype, E, N, K, rs, true);  // host pages
  const ExpertMat& w = experts.w;
  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  const float beta = 6.f, lb = 8.f;
  float* want_d = dev<float>(size_t(M) * ld);
  KernelOptions rounds;
  const Launch paired = paired_rounds(dtype, &rounds);
  moe_stage_q8(x, ldx, K, R, sc, moe_q8_mins(w), TL.st);
  moe_gate_up(x, ldx, w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, fused, want_d, ld, &sc, paired,
              [&](MoeGateUp& p) { p.q8_ready = true; });
  CK(cudaDeviceSynchronize());
  const auto want = fetch(want_d, size_t(M) * ld);
  const bool mode_answered =
      (mode == HybridMode::in_time || mode == HybridMode::two || mode == HybridMode::wrap) && cpu_takes;
  std::vector<RefVal> gu_ref;
  if (mode_answered) {
    const auto x_f64 = q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
    const SplitHostExperts h_gate{dtype, experts.payload, static_cast<const uint8_t*>(experts.scales),
                                  experts.payload_bytes / E, experts.scale_bytes / E, gains.data()};
    gu_ref = compute_gate_up_ref(h_gate, nullptr, x_f64, ids, E, top_k, I, K, fused, beta, lb);
  }

  const size_t payload_bytes = experts.payload_bytes, scale_bytes = experts.scale_bytes;
  HybridPool pool(shape.threads, cold_fast_isa());
  constexpr size_t kPage = 4096;
  for (auto [base, bytes] : {std::pair{experts.payload, payload_bytes},
                             std::pair{static_cast<const uint8_t*>(experts.scales), scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p)
      pool.set_readable(base, p, mode != HybridMode::refused && mode != HybridMode::wrap_refused);
  }
  uint8_t* cpu_ok = dev<uint8_t>(E);
  mark_cpu_experts(cpu_ok, E, ids);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, N, &layout);
  const int boxes = mode == HybridMode::two ? 2 : 1;
  std::vector<HybridBox> hb(static_cast<size_t>(boxes));
  std::vector<cudaStream_t> streams(size_t(boxes), TL.st);
  // Give each box its own cache layer. The worker must release its host places on success and on refusal,
  // but the GPU giving up alone must leave them protected until the visit is retired.
  uint32_t* busy = nullptr;
  CK(cudaHostAlloc(&busy, size_t(boxes) * sizeof(uint32_t), cudaHostAllocMapped));
  std::fill_n(busy, boxes, 0u);
  for (int i = 0; i < boxes; ++i) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, box_bytes, cudaHostAllocMapped));
    std::memset(p, 0, box_bytes);
    auto* box = static_cast<HybridMailbox*>(p);
    box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->ds_at = layout.ds_at, box->out_at = layout.out_at,
    box->ld_out = layout.ld_out;
    box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
    hb[size_t(i)].box = box;
    hb[size_t(i)].visit = dev<HybridVisit>(1);
    CK(cudaMemset(hb[size_t(i)].visit, 0, sizeof(HybridVisit)));
    hb[size_t(i)].ids = dev<int>(ids.size());
    hb[size_t(i)].out = dev<float>(size_t(M) * ld);
    hb[size_t(i)].sc = sc;
    hb[size_t(i)].sc.pairs = dev<int>(ids.size());
    hb[size_t(i)].sc.tasks = dev<MoeTask>(ids.size());
    hb[size_t(i)].sc.n_tasks = dev<int>(1);
    CK(cudaMemset(hb[size_t(i)].out, 0xff, size_t(M) * ld * sizeof(float)));
    const bool wraps = mode == HybridMode::wrap || mode == HybridMode::wrap_refused;
    if (wraps) {  // the last 31-bit generation rung and answered
      constexpr uint32_t last = 0x7fffffffu;
      box->doorbell = box->ticket = last;
      CK(cuda_copy(&hb[size_t(i)].visit->gen, &last, sizeof(last), cudaMemcpyHostToDevice));
    }
    if (mode != HybridMode::late) pool.add(box);
    if (mode == HybridMode::busy) {
      const uint32_t gen = 5;
      CK(cuda_copy(&hb[size_t(i)].visit->gen, &gen, sizeof(gen), cudaMemcpyHostToDevice));
    }
    if (mode == HybridMode::two) CK(cudaStreamCreateWithFlags(&streams[size_t(i)], cudaStreamNonBlocking));
  }
  // The setup's memsets and copies ran on the legacy stream, which two mailboxes' non-blocking streams do not wait
  // for: a busy device could otherwise clear a visit's count or its outputs after the round wrote them.
  CK(cudaDeviceSynchronize());
  for (int round = 0; round < shape.rounds; ++round) {
  // Reuse a mailbox across cache splits and ordinary CPU visits. Only the splits count as cache misses.
  const bool cached = round % 2 == 0;
  if (round)
    for (int i = 0; i < boxes; ++i) CK(cudaMemset(hb[size_t(i)].out, 0xff, size_t(M) * ld * sizeof(float)));
  CK(cudaDeviceSynchronize());
  pool.wake();
  const int wait_us = mode == HybridMode::late ? 300 : kWakeStallMs * 1000;
  for (int i = 0; i < boxes; ++i) {
    const HybridBox& b = hb[size_t(i)];
    Launch L = paired;
    L.st = streams[size_t(i)];
    HybridPublish a;
    a.slots = eidx;
    a.rows = R;
    a.top_k = top_k;
    a.experts = E;
    a.cpu_ok = cpu_ok;
    a.q8_a = sc.q8_a;
    a.q8_d = sc.q8_d;
    a.K = K;
    a.N = N;
    a.dtype = dtype;
    a.payload = experts.payload;
    a.scales = experts.scales;
    a.expert_payload = payload_bytes / E;
    a.expert_scales = scale_bytes / E;
    a.gains = rs;
    a.box = b.box;
    a.cache_busy = cached ? busy + i : nullptr;
    a.box_K = layout.K_max;
    a.box_N = layout.N_max;
    a.visit = b.visit;
    a.ids_out = b.ids;
    hybrid_publish(a, L.st);
    moe_gate_up(x, ldx, w, b.ids, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, fused, b.out, ld, &b.sc, L,
                [&](MoeGateUp& p) { p.q8_ready = true; p.bank = R > 1 ? BankRange{0, E} : BankRange{}; });
    hybrid_wait(b.box, b.visit, wait_us, L.st);
    const ExpertMat blocks = nvfp4_q8_view(w);  // NVFP4's planes as the q8 rounds' blocks; GGML ones as they are
    HybridFinish f;
    f.box = b.box;
    f.visit = b.visit;
    f.q8_a = sc.q8_a;
    f.q8_d = sc.q8_d;
    f.q8_s = sc.q8_s;
    f.W = blocks.blk.data;
    f.D = blocks.blk.scales;
    f.RS = rs;
    f.N = N;
    f.I = I;
    f.K = K;
    f.top_k = top_k;
    f.situ_beta = beta;
    f.situ_linear_beta = lb;
    f.out = b.out;
    f.ld_out = ld;
    hybrid_finish(f, dtype, fused, M, L.st);
  }
  CK(cudaDeviceSynchronize());
  const char* names[] = {"in time", "refused", "late", "busy", "two mailboxes", "wrap", "wrap refused"};
  for (int i = 0; i < boxes; ++i) {
    const auto got = fetch(hb[size_t(i)].out, size_t(M) * ld);
    HybridVisit v{};
    CK(cuda_copy(&v, hb[size_t(i)].visit, sizeof(v), cudaMemcpyDeviceToHost));
    const bool handed = v.count > 0;
    const bool answered =
        (mode == HybridMode::in_time || mode == HybridMode::two || mode == HybridMode::wrap) && cpu_takes;
    bool same = true;
    if (answered && cpu_takes) {
      // Independent per-output float64 reference & exact product error bound (Gate 4); GPU-kept pairs stay bit-for-bit.
      const auto got_ids = fetch(hb[size_t(i)].ids, ids.size());
      for (int p = 0; p < M; ++p) {
        if (got_ids[size_t(p)] >= 0)
          same &= std::memcmp(&got[size_t(p) * ld], &want[size_t(p) * ld], size_t(N_work) * sizeof(float)) == 0;
        for (int n = 0; n < N_work; ++n) {
          const RefVal& rv = gu_ref[size_t(p) * size_t(N_work) + size_t(n)];
          same &= std::fabs(double(got[size_t(p) * ld + n]) - rv.val) <= rv.tol;
        }
      }
    } else {
      for (int p = 0; p < M; ++p)
        same &= std::memcmp(&got[size_t(p) * ld], &want[size_t(p) * ld], size_t(N_work) * sizeof(float)) == 0;
    }
    const uint32_t cache_visits = handed ? uint32_t(round / 2 + 1) : 0;
    const uint64_t cache_experts = uint64_t(hb[size_t(i)].box->jobs) * cache_visits;
    const bool state = (mode == HybridMode::busy ? !handed
                        : answered                ? handed && !v.late
                                                  : handed && v.late) &&
                       (!!busy[i] == (cached && mode == HybridMode::late && handed)) &&
                       (!(mode == HybridMode::wrap || mode == HybridMode::wrap_refused) || v.gen == 1) &&
                       // Replaying the same routes accumulates the same number of experts per visit.
                       v.handed == (handed ? uint32_t(round + 1) : 0u) &&
                       v.landed_late == (handed && v.late ? v.handed : 0u) &&
                       v.cache.visits == cache_visits && v.cache.experts == cache_experts &&
                       v.cache.late_experts == (v.late ? cache_experts : 0) &&
                       (!handed || (hb[size_t(i)].box->active_rows == R && hb[size_t(i)].box->rows == kHybridMaxRows));
    if (shape.rounds > 1 && same && state && round + 1 < shape.rounds) continue;  // one line for the rounds
    check(same && state, std::string("hybrid round ") + type_name(dtype) + " K=" + std::to_string(K) +
                             " R=" + std::to_string(R) +
                             (fused ? " fused " : " raw ") + names[int(mode)] +
                             (shape.rounds > 1 ? ", " + std::to_string(shape.threads) + " workers, round " +
                                                     std::to_string(round + 1) + " of " + std::to_string(shape.rounds)
                                               : std::string()) +
                             (answered ? ": within tolerance (fast CPU pairs " + std::to_string(v.count) + ")"
                                        : ": the round's bits (CPU pairs " + std::to_string(v.count) + ", late " +
                             std::to_string(v.late) + ")"));
    if (!(same && state)) round = shape.rounds;
  }
  }
  for (int i = 0; i < boxes; ++i) {
    pool.remove(hb[size_t(i)].box);
    CK(cudaFreeHost(hb[size_t(i)].box));
    const HybridBox& b = hb[size_t(i)];
    for (void* p : std::initializer_list<void*>{b.visit, b.ids, b.out, b.sc.pairs, b.sc.tasks, b.sc.n_tasks})
      CK(cudaFree(p));
    if (mode == HybridMode::two) CK(cudaStreamDestroy(streams[size_t(i)]));
  }
  for (int i = 0; i < boxes; ++i)
    if (busy[i]) check(false, "retiring the mailbox did not release the cache layer");
  CK(cudaFreeHost(busy));
  for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              want_d, cpu_ok})
    if (p) CK(cudaFree(p));
  free_experts(experts);
}

// The two wake-policy cases below check the window the workers watch the mailboxes in (awake_until_for_test(), on
// the steady clock), not how soon a visit is answered: on a host whose cores other processes keep busy (ctest -j) the
// scheduler can keep a spinning worker, or the thread timing it, off a core for over 100 ms, and a sleep_for of 15 ms
// can run past the window, so there a visit's latency proves nothing about the policy.  A visit still unanswered
// after kWakeStallMs fails (a worker asleep looks again within its 200 ms wait).

int64_t steady_ns(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

// The workers stay awake kAwakeMs past the last visit they started, not only past the round's launch: visits rung
// every 15 ms for longer than that (a round of a narrow link's: 130 ms at width 3) are each answered at once.  With
// the window from the launch alone the workers slept from 50 ms on, and a visit then waited for the workers' next
// look (200 ms) while the GPU gave up on it (a session's last visits of every round, late).  So every visit, once
// answered, has left the window open at least kAwakeMs past the moment it was rung.
void hybrid_awake_case() {
  // A Q8_0 visit the fast workers take (the wake policy is dtype-independent).
  constexpr int K = 256, N = 64, dtype = FLYX_DT_GGML_Q8_0;
  std::vector<uint8_t> payload(size_t(N) * size_t(K), 0x11);
  std::vector<uint16_t> scales(size_t(N) * (K / 32), 0);
  HybridPool pool(2, cold_fast_isa());
  for (auto [base, size] : {std::pair{static_cast<const uint8_t*>(payload.data()), payload.size()},
                            std::pair{reinterpret_cast<const uint8_t*>(scales.data()), scales.size() * 2}}) {
    const size_t pages = (size + 4095) / 4096;
    pool.add_plane(base, pages, 4096);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  HybridMailbox layout{};
  const size_t bytes = hybrid_mailbox_layout(K, N, &layout);
  void* mem = ::operator new(bytes, std::align_val_t(64));
  std::memset(mem, 0, bytes);
  auto* box = static_cast<HybridMailbox*>(mem);
  box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->ds_at = layout.ds_at, box->out_at = layout.out_at,
  box->ld_out = layout.ld_out;
  box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
  box->dtype = dtype, box->K = K, box->N = N, box->jobs = 1, box->active_rows = 1;
  box->job[0].payload = uint64_t(uintptr_t(payload.data()));
  box->job[0].scales = uint64_t(uintptr_t(scales.data()));
  box->job[0].rows = 1;
  pool.add(box);
  using clock = std::chrono::steady_clock;
  constexpr int kVisits = 8;
  const int64_t awake_ns = int64_t(HybridPool::kAwakeMs) * 1000000;
  const auto t0 = clock::now();
  pool.wake();
  int answered = 0, awake_past = 0;
  double worst_ms = 0;
  for (uint32_t gen = 1; gen <= uint32_t(kVisits); ++gen) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::atomic_thread_fence(std::memory_order_release);
    const auto rung = clock::now();
    box->doorbell = gen;
    while ((box->ticket & ~kHybridRefused) != gen && clock::now() - rung < std::chrono::milliseconds(kWakeStallMs))
      std::this_thread::yield();
    worst_ms = std::max(worst_ms, std::chrono::duration<double, std::milli>(clock::now() - rung).count());
    if (box->ticket != gen) continue;
    std::atomic_thread_fence(std::memory_order_acquire);  // the window the lead widened before it started the visit
    ++answered;
    awake_past += pool.awake_until_for_test() >= steady_ns(rung) + awake_ns;
  }
  const double span_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  pool.remove(box);
  ::operator delete(mem, std::align_val_t(64));
  check(answered == kVisits && awake_past == kVisits,
        "hybrid workers: visits every 15 ms over " + std::to_string(int(span_ms)) + " ms, " +
            std::to_string(answered) + " of " + std::to_string(kVisits) + " answered (the slowest in " +
            std::to_string(worst_ms) + " ms), " + std::to_string(awake_past) +
            " leaving them awake kAwakeMs past it (awake past the last visit)");
}

// Rounds longer than kAwakeMs (a narrow link's): launches 120 ms apart keep the workers watching for twice the rounds'
// length past the last one, so a visit 100 ms after it, past kAwakeMs from it and from any visit, is answered at once.
// Before, the window closed kAwakeMs after the launch, the lead was asleep by then and answered only at its sleep's
// end, 150 ms later.  The pool times a round from one wake() to the next.  The gap it measures is at least the one
// between this thread's clock reads after the first call and before the second.  It is at most the one from before
// the first to after the second.  A gap of kRoundMaxMs or more does not count as a round.
void hybrid_long_round_case() {
  // A Q8_0 visit the fast workers take (the wake policy is dtype-independent).
  constexpr int K = 256, N = 64, dtype = FLYX_DT_GGML_Q8_0;
  std::vector<uint8_t> payload(size_t(N) * size_t(K), 0x11);
  std::vector<uint16_t> scales(size_t(N) * (K / 32), 0);
  HybridPool pool(2, cold_fast_isa());
  for (auto [base, size] : {std::pair{static_cast<const uint8_t*>(payload.data()), payload.size()},
                            std::pair{reinterpret_cast<const uint8_t*>(scales.data()), scales.size() * 2}}) {
    const size_t pages = (size + 4095) / 4096;
    pool.add_plane(base, pages, 4096);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  HybridMailbox layout{};
  const size_t bytes = hybrid_mailbox_layout(K, N, &layout);
  void* mem = ::operator new(bytes, std::align_val_t(64));
  std::memset(mem, 0, bytes);
  auto* box = static_cast<HybridMailbox*>(mem);
  box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->ds_at = layout.ds_at, box->out_at = layout.out_at,
  box->ld_out = layout.ld_out;
  box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
  box->dtype = dtype, box->K = K, box->N = N, box->jobs = 1, box->active_rows = 1;
  box->job[0].payload = uint64_t(uintptr_t(payload.data()));
  box->job[0].scales = uint64_t(uintptr_t(scales.data()));
  box->job[0].rows = 1;
  pool.add(box);
  using clock = std::chrono::steady_clock;
  int64_t before[3] = {}, after[3] = {};
  for (int launch = 0; launch < 3; ++launch) {
    if (launch) std::this_thread::sleep_for(std::chrono::milliseconds(120));
    before[launch] = steady_ns(clock::now());
    pool.wake();
    after[launch] = steady_ns(clock::now());
  }
  const int64_t window_ns = pool.awake_until_for_test() - before[2];
  const int64_t round_min_ns = std::min(before[1] - after[0], before[2] - after[1]);
  const bool timed =
      std::min(after[1] - before[0], after[2] - before[1]) < int64_t(HybridPool::kRoundMaxMs) * 1000000;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::atomic_thread_fence(std::memory_order_release);
  const auto rung = clock::now();
  box->doorbell = 1;
  while ((box->ticket & ~kHybridRefused) != 1 && clock::now() - rung < std::chrono::milliseconds(kWakeStallMs))
    std::this_thread::yield();
  const double ms = std::chrono::duration<double, std::milli>(clock::now() - rung).count();
  const bool answered = box->ticket == 1;
  pool.remove(box);
  ::operator delete(mem, std::align_val_t(64));
  if (!timed)
    std::printf("  note: hybrid workers: the host held this thread %d ms or more between launches twice: no round to "
                "time, the window not checked\n",
                HybridPool::kRoundMaxMs);
  check(answered && (!timed || window_ns >= 2 * round_min_ns),
        "hybrid workers: launches at least " + std::to_string(round_min_ns / 1000000) +
            " ms apart keep them awake " + std::to_string(window_ns / 1000000) +
            " ms past the last (twice a round at least); a visit 100 ms after it " +
            (answered ? "answered" : "not answered") + " in " + std::to_string(ms) +
            " ms (awake for the rounds' length)");
}

// Whole-expert hybrid round (gate|up + exact SiTU + q8 + down) against the GPU's exact-SiTU round: bit-identical
// down_buf and weighted sum both when the CPU answers in time and when the wait runs out and the GPU falls back.
void hybrid_whole_expert_case(int dtype, int R, bool late, HybridRoundShape shape, bool sweep = false) {
  const int E = shape.E, top_k = shape.top_k, K = shape.K, I = shape.I, N = 2 * I, H = K;
  const int M = R * top_k;
  seed("hybrid_whole_expert", dtype, R, int(late), K, I);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int r = 0; r < R; ++r) {
    std::vector<int> pick;
    while (int(pick.size()) < top_k) {
      const int e = int(rng() % E);
      if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
    }
    for (int k = 0; k < top_k; ++k) ids[size_t(r) * top_k + k] = pick[size_t(k)];
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  const Vec ew_h = randv(size_t(M), 0.5);
  float* ew = up(ew_h);
  Vec g_gains(static_cast<size_t>(E)), d_gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    g_gains[size_t(e)] = 0.5 + 0.125 * (e % 9);
    d_gains[size_t(e)] = 0.75 + 0.0625 * (e % 7);
  }
  float* rs_g = up(g_gains);
  float* rs_d = up(d_gains);
  const TestExperts gate = test_experts(dtype, E, N, K, rs_g, true);
  const TestExperts down = test_experts(dtype, E, H, I, rs_d, true);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = std::max(size_t(R) * K, size_t(M) * I);
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.down_buf = dev<float>(size_t(M) * H);

  const float beta = 6.f, lb = 8.f;
  float* act = dev<float>(size_t(M) * I);
  float* want_out_d = dev<float>(size_t(R) * H);
  float* got_out_d = dev<float>(size_t(R) * H);
  KernelOptions rounds;
  Launch paired = paired_rounds(dtype, &rounds);
  rounds.moe_situ = kSituExact;
  paired.round_rows = R;
  paired.pass_rows = R;

  // Baseline GPU-only whole expert.
  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  CK(cudaDeviceSynchronize());
  const auto x_q8_a = fetch(sc.q8_a, size_t(R) * K);
  const auto x_q8_d = fetch(sc.q8_d, size_t(R) * (K / 32));
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired,
              [&](MoeGateUp& p) { p.q8_ready = true; });
  moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, want_out_d, H, false, &sc, paired);
  CK(cudaDeviceSynchronize());
  const auto want_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto want_out = fetch(want_out_d, size_t(R) * H);

  // Whole-expert hybrid run.
  HybridPool pool(4, cold_fast_isa());
  constexpr size_t kPage = 4096;
  for (auto [base, bytes] : {std::pair{gate.payload, gate.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(gate.scales), gate.scale_bytes},
                             std::pair{down.payload, down.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(down.scales), down.scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  uint8_t* cpu_ok = dev<uint8_t>(E);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, std::max(N, H), &layout);
  void* raw_box = nullptr;
  CK(cudaHostAlloc(&raw_box, box_bytes, cudaHostAllocMapped));
  std::memset(raw_box, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw_box);
  *box = layout;
  if (!late) {
    pool.add(box);
    pool.wake();
  }
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* ids_out = dev<int>(ids.size());
  CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
  CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * H * sizeof(float)));

  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  HybridPublish pub;
  pub.slots = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.q8_a = sc.q8_a;
  pub.q8_d = sc.q8_d;
  if (moe_q8_mins(gate.w)) pub.q8_s = sc.q8_s;
  pub.K = K;
  pub.N = N;
  pub.dtype = dtype;
  pub.payload = gate.payload;
  pub.scales = gate.scales;
  pub.expert_payload = gate.payload_bytes / E;
  pub.expert_scales = gate.scale_bytes / E;
  pub.gains = rs_g;
  pub.down_dtype = dtype;
  pub.down_N = H;
  pub.I = I;
  pub.situ_beta = beta;
  pub.situ_linear_beta = lb;
  pub.down_payload = down.payload;
  pub.down_scales = down.scales;
  pub.down_expert_payload = down.payload_bytes / E;
  pub.down_expert_scales = down.scale_bytes / E;
  pub.down_gains = rs_d;
  pub.box = box;
  pub.box_K = box->K_max;
  pub.box_N = box->N_max;
  pub.visit = visit;
  pub.ids_out = ids_out;
  // Use the same seeded routes and matrices for every candidate, including the plain GPU control.
  auto run = [&] {
    hybrid_publish(pub, TL.st);

    const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
    const int grouped =
        moe_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired,
                    [&](MoeGateUp& p) { p.q8_ready = true; p.bank = every; });
    moe_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired,
             [&](MoeDown& p) { p.grouped = grouped; p.bank = every; p.defer_reduce = true; });
    hybrid_wait(box, visit, late ? 10 : 500000, TL.st);
    const int pairs = std::min(M, kHybridMaxJobs * R);
    {
      const ExpertMat blocks = nvfp4_q8_view(gate.w);
      HybridFinish fin;
      fin.box = box;
      fin.visit = visit;
      fin.q8_a = box->x();
      fin.q8_d = box->dx();
      fin.q8_s = box->ds();
      fin.W = blocks.blk.data;
      fin.D = blocks.blk.scales;
      fin.RS = rs_g;
      fin.N = N;
      fin.I = I;
      fin.K = K;
      fin.top_k = top_k;
      fin.situ_beta = beta;
      fin.situ_linear_beta = lb;
      fin.exact_situ = true;
      fin.only_if_late = true;
      fin.out = act;
      fin.ld_out = I;
      hybrid_finish(fin, dtype, true, pairs, TL.st);
    }
    hybrid_stage_q8_late(visit, act, I, I, sc, pairs, TL.st, moe_q8_mins(down.w));
    {
      const ExpertMat blocks = nvfp4_q8_view(down.w);
      HybridFinish fin;
      fin.box = box;
      fin.visit = visit;
      fin.q8_a = sc.q8_a;
      fin.q8_d = sc.q8_d;
      fin.q8_s = sc.q8_s;
      fin.W = blocks.blk.data;
      fin.D = blocks.blk.scales;
      fin.RS = rs_d;
      fin.N = H;
      fin.I = H;
      fin.K = I;
      fin.top_k = top_k;
      fin.out = sc.down_buf;
      fin.ld_out = H;
      hybrid_finish_down(fin, dtype, pairs, TL.st);
    }
    moe_sum_slots(sc.down_buf, ew, R, top_k, H, got_out_d, false, TL.st);
  };
  const bool adaptive = !late && dtype == FLYX_DT_GGML_Q8_0;
  if (adaptive) {
    // Rounded Q8_0 replay fixture (ns), independent of live clocks. Exercise strong asymmetric DDR contention.
    pub.split = {158000, 180000, 495000, 181000, 11000, 2000, 71000, 45000, 170, 35000};
  }
  if (sweep) {
    const auto policy = pub.split;
    for (int k = 0; k <= kHybridMaxJobs + 1; ++k) {
      pub.split = k > kHybridMaxJobs ? policy : flyx_cold_split{};
      mark_cpu_experts(cpu_ok, E, ids, k > kHybridMaxJobs ? E : k);
      std::vector<double> samples;
      for (int rep = -3; rep < 21; ++rep) {
        auto start = std::chrono::steady_clock::now();
        moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
        if (k == 0) {
          moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired,
                      [&](MoeGateUp& p) { p.q8_ready = true; });
          moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired);
        } else {
          run();
        }
        CK(cudaDeviceSynchronize());
        if (rep >= 0)
          samples.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
      }
      std::sort(samples.begin(), samples.end());
      const auto v = fetch(visit, 1)[0];
      std::printf("split R=%d %s k=%d pairs=%d median_us=%.1f late_total=%u\n", R,
                  k > kHybridMaxJobs ? "adaptive" : "fixed", v.count ? box->jobs : 0, v.count, samples[10], v.landed_late);
    }
    moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  } else if (adaptive) {
    CK(cudaMemset(cpu_ok, 1, E));
  } else {
    mark_cpu_experts(cpu_ok, E, ids);
  }
  run();
  CK(cudaDeviceSynchronize());

  const auto got_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto got_out = fetch(got_out_d, size_t(R) * H);
  const auto got_ids = fetch(ids_out, ids.size());
  const auto got_visit = fetch(visit, 1)[0];
  if (adaptive) {
    const auto unique = experts_by_rows(ids);
    const auto count = [&](int e) { return int(std::count(ids.begin(), ids.end(), e)); };
    int best_k = 0, best_pairs = 0, pairs = 0;
    const int n = int(unique.size());
    int best = n * 158000;
    for (int k = 1; k <= std::min(n, kHybridMaxJobs); ++k) {
      pairs += count(unique[k - 1]);
      // Independent continuous-time reference. Subtract work at the shared rates, then
      // finish at the solo rates. All experts in this fixture live in host memory.
      const int wake = 45000 + 170 * std::min(pairs, R);
      const double left = std::max(0., double(n - k) - wake / 158000.);
      const double overlap = std::min(left * 495000., k * 181000.);
      const double cpu = wake + std::max(overlap + (k - overlap / 181000.) * 180000., pairs * 71000.);
      const double gpu = std::max((n - k) * 158000. + overlap * (1. - 158000. / 495000.), (M - pairs) * 2000.);
      const int elapsed = int(std::round(std::max(cpu, gpu))) + 35000;
      if (elapsed < best) {
        best = elapsed;
        best_k = k;
        best_pairs = pairs;
      }
    }
    bool match = got_visit.count == best_pairs && box->jobs == best_k;
    for (int p = 0; p < M; ++p)
      match &= (got_ids[p] < 0) == (std::find(unique.begin(), unique.end(), ids[p]) - unique.begin() < best_k);
    check(match, "routed split matches exhaustive CPU oracle R=" + std::to_string(R) +
                     " take=" + std::to_string(best_k) + " pairs=" + std::to_string(best_pairs));
  }
  if (!late) pool.remove(box);

  const bool takes = pool_takes_gate_up(dtype, K) && pool_takes_down(dtype, I);
  const bool expected_late = late || !takes;
  size_t same_slots = 0, same_out = 0;
  if (expected_late) {
    for (size_t i = 0; i < want_slots.size(); ++i) same_slots += (got_slots[i] == want_slots[i]);
    for (size_t i = 0; i < want_out.size(); ++i) same_out += (got_out[i] == want_out[i]);
  } else {
    const bool need_f32_down = false;
    const auto x_f64 = q8_inputs_f64(x_q8_a, x_q8_d, R, K);
    const SplitHostExperts h_gate{dtype, gate.payload, static_cast<const uint8_t*>(gate.scales),
                                  gate.payload_bytes / E, gate.scale_bytes / E, g_gains.data()};
    const SplitHostExperts h_down{dtype, down.payload, static_cast<const uint8_t*>(down.scales),
                                  down.payload_bytes / E, down.scale_bytes / E, d_gains.data()};
    const auto refs =
        compute_whole_expert_ref(h_gate, nullptr, h_down, x_f64, ids, E, top_k, H, I, K, beta, lb, need_f32_down);
    std::vector<uint8_t> pair_f32(size_t(M), 0);
    for (int p = 0; p < M; ++p) pair_f32[size_t(p)] = (need_f32_down && got_ids[size_t(p)] < 0) ? 1 : 0;
    const bool q4k_exact = (dtype == FLYX_DT_GGML_Q4_K);
    size_t exact_bits_slots = 0, exact_bits_out = 0;
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got_ids[size_t(p)] >= 0;
      const auto& slot_vec = pair_f32[size_t(p)] ? refs.slots_f32 : refs.slots_q8;
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(p) * H + h;
        const RefVal& rv = slot_vec[i];
        const bool same_bit = std::memcmp(&got_slots[i], &want_slots[i], sizeof(float)) == 0;
        exact_bits_slots += same_bit;
        const bool ok_gpu = (!gpu_pair && !q4k_exact) || same_bit;
        same_slots += ok_gpu && std::fabs(double(got_slots[i]) - rv.val) <= rv.tol;
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(r) * H + h;
        const RefVal rv = combine_weighted_ref(refs, pair_f32, ew_h, r, top_k, H, h);
        const bool same_bit = std::memcmp(&got_out[i], &want_out[i], sizeof(float)) == 0;
        exact_bits_out += same_bit;
        same_out += (!q4k_exact || same_bit) && std::fabs(double(got_out[i]) - rv.val) <= rv.tol;
      }
    }
    if (q4k_exact) {
      check(exact_bits_slots == want_slots.size() && exact_bits_out == want_out.size(),
            "hybrid whole-expert Q4_K R=" + std::to_string(R) + " 0-ULP bit-exact vs GPU FQ4_K (slots " +
                std::to_string(exact_bits_slots) + "/" + std::to_string(want_slots.size()) + " out " +
                std::to_string(exact_bits_out) + "/" + std::to_string(want_out.size()) + ")");
    }
  }
  const bool state_ok = got_visit.count > 0 && (expected_late ? got_visit.late != 0 : got_visit.late == 0);
  check(state_ok && same_slots == want_slots.size() && same_out == want_out.size(),
        std::string("hybrid whole-expert ") + type_name(dtype) + " R=" + std::to_string(R) +
            (expected_late ? " late/refused" : " in time") + " count=" + std::to_string(got_visit.count) +
            " slots " + std::to_string(same_slots) + "/" + std::to_string(want_slots.size()) + " out " +
            std::to_string(same_out) + "/" + std::to_string(want_out.size()));

  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, ew, rs_g, rs_d, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, sc.down_buf, act, want_out_d, got_out_d, cpu_ok, visit, ids_out})
    if (p) CK(cudaFree(p));
  free_experts(gate);
  free_experts(down);
}

// Separate gate/up hybrid round: matching (NVFP4 q8, Q8_0, Q4_K, IQ3_XXS) and mixed
// (Q8_0 gate + IQ3_XXS up) layouts, fused (matching q8) and unfused (col_off = 0 and I), in-time and late fallback.
void hybrid_separate_round_case(int gate_dtype, int up_dtype, int R, bool fused, bool late) {
  const int E = 8, top_k = 4, K = 512, I = 128, N = 2 * I, M = R * top_k;
  const bool can_fuse = fused && gate_dtype == up_dtype;
  const int N_work = can_fuse ? I : N;
  const int ld = N_work;
  seed("hybrid_separate_round", gate_dtype, up_dtype, R, int(can_fuse), int(late));
  std::vector<int> ids(size_t(M), 0);
  for (int r = 0; r < R; ++r) {
    std::vector<int> pick;
    while (int(pick.size()) < top_k) {
      const int e = int(rng() % E);
      if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
    }
    for (int k = 0; k < top_k; ++k) ids[size_t(r) * top_k + k] = pick[size_t(k)];
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  const Vec xs = randv(size_t(R) * K, 0.25);
  float* x = up(xs);
  Vec g_gains(static_cast<size_t>(E)), u_gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    g_gains[size_t(e)] = 0.5 + 0.125 * (e % 9);
    u_gains[size_t(e)] = 0.625 + 0.0625 * (e % 7);
  }
  float* rs_g = up(g_gains);
  float* rs_u = up(u_gains);
  const TestExperts gate = test_experts(gate_dtype, E, I, K, rs_g, true);
  const TestExperts up_e = test_experts(up_dtype, E, I, K, rs_u, true);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = size_t(M) * K;
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  const float beta = 0.f, lb = 0.f;  // SwiGLU (Qwen4Exp)
  float* want_d = dev<float>(size_t(M) * ld);
  float* got_d = dev<float>(size_t(M) * ld);
  KernelOptions rounds;
  const Launch paired = paired_rounds(gate_dtype, &rounds);
  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w) || moe_q8_mins(up_e.w), TL.st);
  if (can_fuse) {
    moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, true, want_d, ld, &sc, paired,
                [&](MoeGateUp& p) { p.W_up = up_e.w; p.q8_ready = true; });
  } else {
    moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, false, want_d, ld, &sc, paired,
                [&](MoeGateUp& p) { p.q8_ready = true; });
    moe_gate_up(x, K, up_e.w, eidx, R, top_k, I, K, MoeAct{}, false, want_d + I, ld, &sc, paired,
                [&](MoeGateUp& p) { p.q8_ready = true; });
  }
  CK(cudaDeviceSynchronize());
  const auto want = fetch(want_d, size_t(M) * ld);

  HybridPool pool(4, cold_fast_isa());
  constexpr size_t kPage = 4096;
  for (auto [base, bytes] : {std::pair{gate.payload, gate.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(gate.scales), gate.scale_bytes},
                             std::pair{up_e.payload, up_e.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(up_e.scales), up_e.scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  uint8_t* cpu_ok = dev<uint8_t>(E);
  mark_cpu_experts(cpu_ok, E, ids);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, N, &layout);
  void* raw_box = nullptr;
  CK(cudaHostAlloc(&raw_box, box_bytes, cudaHostAllocMapped));
  std::memset(raw_box, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw_box);
  *box = layout;
  if (!late) {
    pool.add(box);
    pool.wake();
  }
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* ids_out = dev<int>(ids.size());
  CK(cudaMemset(got_d, 0xff, size_t(M) * ld * sizeof(float)));

  HybridPublish pub;
  pub.slots = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.q8_a = sc.q8_a;
  pub.q8_d = sc.q8_d;
  pub.K = K;
  pub.N = N;
  pub.dtype = gate_dtype;
  pub.payload = gate.payload;
  pub.scales = gate.scales;
  pub.expert_payload = gate.payload_bytes / E;
  pub.expert_scales = gate.scale_bytes / E;
  pub.gains = rs_g;
  pub.up_dtype = up_dtype;
  pub.up_payload = up_e.payload;
  pub.up_scales = up_e.scales;
  pub.up_expert_payload = up_e.payload_bytes / E;
  pub.up_expert_scales = up_e.scale_bytes / E;
  pub.up_gains = rs_u;
  pub.box = box;
  pub.box_K = layout.K_max;
  pub.box_N = layout.N_max;
  pub.visit = visit;
  pub.ids_out = ids_out;
  hybrid_publish(pub, TL.st);

  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  if (can_fuse) {
    moe_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, true, got_d, ld, &sc, paired,
                [&](MoeGateUp& p) { p.W_up = up_e.w; p.q8_ready = true; p.bank = every; });
  } else {
    moe_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, false, got_d, ld, &sc, paired,
                [&](MoeGateUp& p) { p.q8_ready = true; p.bank = every; });
    moe_gate_up(x, K, up_e.w, ids_out, R, top_k, I, K, MoeAct{}, false, got_d + I, ld, &sc, paired,
                [&](MoeGateUp& p) { p.q8_ready = true; p.bank = every; });
  }
  hybrid_wait(box, visit, late ? 10 : 500000, TL.st);
  if (can_fuse) {
    const ExpertMat gb = nvfp4_q8_view(gate.w);
    const ExpertMat ub = nvfp4_q8_view(up_e.w);
    HybridFinish fin;
    fin.box = box;
    fin.visit = visit;
    fin.q8_a = sc.q8_a;
    fin.q8_d = sc.q8_d;
    fin.q8_s = sc.q8_s;
    fin.W = gb.blk.data;
    fin.D = gb.blk.scales;
    fin.RS = rs_g;
    fin.W_up = ub.blk.data;
    fin.D_up = ub.blk.scales;
    fin.RS_up = rs_u;
    fin.N = I;
    fin.I = I;
    fin.K = K;
    fin.top_k = top_k;
    fin.situ_beta = beta;
    fin.situ_linear_beta = lb;
    fin.out = got_d;
    fin.ld_out = ld;
    hybrid_finish(fin, gate_dtype, true, M, TL.st);
  } else {
    auto run_half = [&](const TestExperts& t, int dt, float* rs, int col_off) {
      const ExpertMat b = nvfp4_q8_view(t.w);
      HybridFinish fin;
      fin.box = box;
      fin.visit = visit;
      fin.q8_a = sc.q8_a;
      fin.q8_d = sc.q8_d;
      fin.q8_s = sc.q8_s;
      fin.W = b.blk.data;
      fin.D = b.blk.scales;
      fin.RS = rs;
      fin.N = I;
      fin.I = I;
      fin.K = K;
      fin.top_k = top_k;
      fin.col_off = col_off;
      fin.out = got_d + col_off;
      fin.ld_out = ld;
      hybrid_finish(fin, dt, false, M, TL.st);
    };
    run_half(gate, gate_dtype, rs_g, 0);
    run_half(up_e, up_dtype, rs_u, I);
  }
  CK(cudaDeviceSynchronize());

  const auto got = fetch(got_d, size_t(M) * ld);
  const auto got_ids = fetch(ids_out, ids.size());
  const auto got_visit = fetch(visit, 1)[0];
  if (!late) pool.remove(box);
  // Both halves aligned in whole blocks; else refused.
  const bool takes = pool_takes_gate_up(gate_dtype, K) && pool_takes_gate_up(up_dtype, K);
  const bool expected_late = late || !takes;
  size_t same = 0;
  if (expected_late) {
    for (size_t i = 0; i < want.size(); ++i) same += (got[i] == want[i]);
  } else {
    const auto x_f64 = q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
    const SplitHostExperts h_gate{gate_dtype, gate.payload, static_cast<const uint8_t*>(gate.scales),
                                  gate.payload_bytes / E, gate.scale_bytes / E, g_gains.data()};
    const SplitHostExperts h_up{up_dtype, up_e.payload, static_cast<const uint8_t*>(up_e.scales),
                                up_e.payload_bytes / E, up_e.scale_bytes / E, u_gains.data()};
    const auto gu_ref = compute_gate_up_ref(h_gate, &h_up, x_f64, ids, E, top_k, I, K, can_fuse, beta, lb);
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got_ids[size_t(p)] >= 0;
      for (int n = 0; n < ld; ++n) {
        const size_t i = size_t(p) * ld + n;
        const RefVal& rv = gu_ref[i];
        const bool ok_gpu = !gpu_pair || got[i] == want[i];
        same += ok_gpu && std::fabs(double(got[i]) - rv.val) <= rv.tol;
      }
    }
  }
  const bool state_ok = got_visit.count > 0 && (expected_late ? got_visit.late != 0 : got_visit.late == 0);
  check(state_ok && same == want.size(),
        std::string("hybrid separate gate/up ") + type_name(gate_dtype) + "+" + type_name(up_dtype) +
            " R=" + std::to_string(R) + (can_fuse ? " fused" : " unfused") +
            (expected_late ? " late/refused" : " in time") + " count=" + std::to_string(got_visit.count) + " " +
            std::to_string(same) + "/" + std::to_string(want.size()));

  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, rs_g, rs_u, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, want_d, got_d, cpu_ok, visit, ids_out})
    if (p) CK(cudaFree(p));
  free_experts(gate);
  free_experts(up_e);
}

// Separate gate/up whole-expert hybrid round against GPU-only exact-SiTU round: bit-identical
// down_buf and weighted sum both in-time and when late fallback runs on GPU.
void hybrid_separate_whole_expert_case(int dtype, int R, bool late) {
  const int I = (dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_IQ3_XXS) ? 256 : 128;
  const int E = 8, top_k = 4, K = 512, N = 2 * I, H = K, M = R * top_k;
  seed("hybrid_separate_whole", dtype, R, int(late));
  std::vector<int> ids(size_t(M), 0);
  for (int r = 0; r < R; ++r) {
    std::vector<int> pick;
    while (int(pick.size()) < top_k) {
      const int e = int(rng() % E);
      if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
    }
    for (int k = 0; k < top_k; ++k) ids[size_t(r) * top_k + k] = pick[size_t(k)];
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  const Vec ew_h = randv(size_t(M), 0.5);
  float* ew = up(ew_h);
  Vec g_gains(static_cast<size_t>(E)), u_gains(static_cast<size_t>(E)), d_gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    g_gains[size_t(e)] = 0.5 + 0.125 * (e % 9);
    u_gains[size_t(e)] = 0.625 + 0.0625 * (e % 5);
    d_gains[size_t(e)] = 0.75 + 0.0625 * (e % 7);
  }
  float* rs_g = up(g_gains);
  float* rs_u = up(u_gains);
  float* rs_d = up(d_gains);
  const TestExperts gate = test_experts(dtype, E, I, K, rs_g, true);
  const TestExperts up_e = test_experts(dtype, E, I, K, rs_u, true);
  const TestExperts down = test_experts(dtype, E, H, I, rs_d, true);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = std::max(size_t(R) * K, size_t(M) * I);
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.down_buf = dev<float>(size_t(M) * H);

  const float beta = 0.f, lb = 0.f;  // SwiGLU (Qwen4Exp)
  float* act = dev<float>(size_t(M) * I);
  float* want_out_d = dev<float>(size_t(R) * H);
  float* got_out_d = dev<float>(size_t(R) * H);
  KernelOptions rounds;
  Launch paired = paired_rounds(dtype, &rounds);
  rounds.moe_situ = kSituExact;
  paired.round_rows = R;
  paired.pass_rows = R;

  // Baseline GPU-only whole expert.
  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  CK(cudaDeviceSynchronize());
  const auto x_q8_a = fetch(sc.q8_a, size_t(R) * K);
  const auto x_q8_d = fetch(sc.q8_d, size_t(R) * (K / 32));
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, true, act, I, &sc, paired,
              [&](MoeGateUp& p) { p.W_up = up_e.w; p.q8_ready = true; });
  moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, want_out_d, H, false, &sc, paired);
  CK(cudaDeviceSynchronize());
  const auto want_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto want_out = fetch(want_out_d, size_t(R) * H);

  // Separate whole-expert hybrid run.
  HybridPool pool(4, cold_fast_isa());
  constexpr size_t kPage = 4096;
  for (auto [base, bytes] : {std::pair{gate.payload, gate.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(gate.scales), gate.scale_bytes},
                             std::pair{up_e.payload, up_e.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(up_e.scales), up_e.scale_bytes},
                             std::pair{down.payload, down.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(down.scales), down.scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  uint8_t* cpu_ok = dev<uint8_t>(E);
  mark_cpu_experts(cpu_ok, E, ids);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, std::max(N, H), &layout);
  void* raw_box = nullptr;
  CK(cudaHostAlloc(&raw_box, box_bytes, cudaHostAllocMapped));
  std::memset(raw_box, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw_box);
  *box = layout;
  if (!late) {
    pool.add(box);
    pool.wake();
  }
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* ids_out = dev<int>(ids.size());
  CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
  CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * H * sizeof(float)));

  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  HybridPublish pub;
  pub.slots = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.q8_a = sc.q8_a;
  pub.q8_d = sc.q8_d;
  if (moe_q8_mins(gate.w)) pub.q8_s = sc.q8_s;
  pub.K = K;
  pub.N = N;
  pub.dtype = dtype;
  pub.payload = gate.payload;
  pub.scales = gate.scales;
  pub.expert_payload = gate.payload_bytes / E;
  pub.expert_scales = gate.scale_bytes / E;
  pub.gains = rs_g;
  pub.up_dtype = dtype;
  pub.up_payload = up_e.payload;
  pub.up_scales = up_e.scales;
  pub.up_expert_payload = up_e.payload_bytes / E;
  pub.up_expert_scales = up_e.scale_bytes / E;
  pub.up_gains = rs_u;
  pub.down_dtype = dtype;
  pub.down_N = H;
  pub.I = I;
  pub.situ_beta = beta;
  pub.situ_linear_beta = lb;
  pub.down_payload = down.payload;
  pub.down_scales = down.scales;
  pub.down_expert_payload = down.payload_bytes / E;
  pub.down_expert_scales = down.scale_bytes / E;
  pub.down_gains = rs_d;
  pub.box = box;
  pub.box_K = box->K_max;
  pub.box_N = box->N_max;
  pub.visit = visit;
  pub.ids_out = ids_out;
  hybrid_publish(pub, TL.st);

  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  const int grouped = moe_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, true, act, I, &sc, paired,
                                  [&](MoeGateUp& p) { p.W_up = up_e.w; p.q8_ready = true; p.bank = every; });
  moe_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired,
           [&](MoeDown& p) { p.grouped = grouped; p.bank = every; p.defer_reduce = true; });
  hybrid_wait(box, visit, late ? 10 : 500000, TL.st);
  const int pairs = std::min(M, kHybridMaxJobs * R);
  {
    const ExpertMat gb = nvfp4_q8_view(gate.w);
    const ExpertMat ub = nvfp4_q8_view(up_e.w);
    HybridFinish fin;
    fin.box = box;
    fin.visit = visit;
    fin.q8_a = box->x();
    fin.q8_d = box->dx();
    fin.q8_s = box->ds();
    fin.W = gb.blk.data;
    fin.D = gb.blk.scales;
    fin.RS = rs_g;
    fin.W_up = ub.blk.data;
    fin.D_up = ub.blk.scales;
    fin.RS_up = rs_u;
    fin.N = I;
    fin.I = I;
    fin.K = K;
    fin.top_k = top_k;
    fin.situ_beta = beta;
    fin.situ_linear_beta = lb;
    fin.exact_situ = true;
    fin.only_if_late = true;
    fin.out = act;
    fin.ld_out = I;
    hybrid_finish(fin, dtype, true, pairs, TL.st);
  }
  hybrid_stage_q8_late(visit, act, I, I, sc, pairs, TL.st, moe_q8_mins(down.w));
  {
    const ExpertMat db = nvfp4_q8_view(down.w);
    HybridFinish fin;
    fin.box = box;
    fin.visit = visit;
    fin.q8_a = sc.q8_a;
    fin.q8_d = sc.q8_d;
    fin.q8_s = sc.q8_s;
    fin.W = db.blk.data;
    fin.D = db.blk.scales;
    fin.RS = rs_d;
    fin.N = H;
    fin.I = H;
    fin.K = I;
    fin.top_k = top_k;
    fin.out = sc.down_buf;
    fin.ld_out = H;
    hybrid_finish_down(fin, dtype, pairs, TL.st);
  }
  moe_sum_slots(sc.down_buf, ew, R, top_k, H, got_out_d, false, TL.st);
  CK(cudaDeviceSynchronize());

  const auto got_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto got_out = fetch(got_out_d, size_t(R) * H);
  const auto got_ids = fetch(ids_out, ids.size());
  const auto got_visit = fetch(visit, 1)[0];
  if (!late) pool.remove(box);

  // Separate gate/up whole-expert in aligned whole blocks, or refused (Gate 4).
  const bool takes = pool_takes_gate_up(dtype, K) && pool_takes_down(dtype, I);
  const bool expected_late = late || !takes;
  size_t same_slots = 0, same_out = 0;
  if (expected_late) {
    for (size_t i = 0; i < want_slots.size(); ++i) same_slots += (got_slots[i] == want_slots[i]);
    for (size_t i = 0; i < want_out.size(); ++i) same_out += (got_out[i] == want_out[i]);
  } else {
    const bool need_f32_down = false;
    const auto x_f64 = q8_inputs_f64(x_q8_a, x_q8_d, R, K);
    const SplitHostExperts h_gate{dtype, gate.payload, static_cast<const uint8_t*>(gate.scales),
                                  gate.payload_bytes / E, gate.scale_bytes / E, g_gains.data()};
    const SplitHostExperts h_up{dtype, up_e.payload, static_cast<const uint8_t*>(up_e.scales),
                                up_e.payload_bytes / E, up_e.scale_bytes / E, u_gains.data()};
    const SplitHostExperts h_down{dtype, down.payload, static_cast<const uint8_t*>(down.scales),
                                  down.payload_bytes / E, down.scale_bytes / E, d_gains.data()};
    const auto refs =
        compute_whole_expert_ref(h_gate, &h_up, h_down, x_f64, ids, E, top_k, H, I, K, beta, lb, need_f32_down);
    std::vector<uint8_t> pair_f32(size_t(M), 0);
    for (int p = 0; p < M; ++p) pair_f32[size_t(p)] = (need_f32_down && got_ids[size_t(p)] < 0) ? 1 : 0;
    const bool q4k_exact = (dtype == FLYX_DT_GGML_Q4_K);
    size_t exact_bits_slots = 0, exact_bits_out = 0;
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got_ids[size_t(p)] >= 0;
      const auto& slot_vec = pair_f32[size_t(p)] ? refs.slots_f32 : refs.slots_q8;
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(p) * H + h;
        const RefVal& rv = slot_vec[i];
        const bool same_bit = std::memcmp(&got_slots[i], &want_slots[i], sizeof(float)) == 0;
        exact_bits_slots += same_bit;
        const bool ok_gpu = (!gpu_pair && !q4k_exact) || same_bit;
        same_slots += ok_gpu && std::fabs(double(got_slots[i]) - rv.val) <= rv.tol;
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(r) * H + h;
        const RefVal rv = combine_weighted_ref(refs, pair_f32, ew_h, r, top_k, H, h);
        const bool same_bit = std::memcmp(&got_out[i], &want_out[i], sizeof(float)) == 0;
        exact_bits_out += same_bit;
        same_out += (!q4k_exact || same_bit) && std::fabs(double(got_out[i]) - rv.val) <= rv.tol;
      }
    }
    if (q4k_exact) {
      check(exact_bits_slots == want_slots.size() && exact_bits_out == want_out.size(),
            "hybrid whole-expert Q4_K R=" + std::to_string(R) + " 0-ULP bit-exact vs GPU FQ4_K (slots " +
                std::to_string(exact_bits_slots) + "/" + std::to_string(want_slots.size()) + " out " +
                std::to_string(exact_bits_out) + "/" + std::to_string(want_out.size()) + ")");
    }
  }
  const bool state_ok = got_visit.count > 0 && (expected_late ? got_visit.late != 0 : got_visit.late == 0);
  check(state_ok && same_slots == want_slots.size() && same_out == want_out.size(),
        std::string("hybrid separate whole-expert ") + type_name(dtype) + " R=" + std::to_string(R) +
            (expected_late ? " late/refused" : " in time") + " count=" + std::to_string(got_visit.count) +
            " slots " + std::to_string(same_slots) + "/" + std::to_string(want_slots.size()) + " out " +
            std::to_string(same_out) + "/" + std::to_string(want_out.size()));

  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, ew, rs_g, rs_u, rs_d, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a,
                                              sc.q8_d, sc.q8_s, sc.down_buf, act, want_out_d, got_out_d, cpu_ok, visit,
                                              ids_out})
    if (p) CK(cudaFree(p));
  free_experts(gate);
  free_experts(up_e);
  free_experts(down);
}

void hybrid_mode_switch_case(int dtype, int R) {
  const int E = 8, top_k = 4, K = 512, I = 256, N = 2 * I, H = 512, M = R * top_k;
  seed("hybrid_mode_switch", dtype, R);
  // Route half from full-cold slots [0..3] and half from granule-boundary slots [4..7] (gate|up host, down hot).
  std::vector<int> ids(static_cast<size_t>(M));
  for (int r = 0; r < R; ++r) {
    ids[size_t(r) * top_k + 0] = (r + 0) % 4;
    ids[size_t(r) * top_k + 1] = 4 + (r + 0) % 4;
    ids[size_t(r) * top_k + 2] = (r + 1) % 4;
    ids[size_t(r) * top_k + 3] = 4 + (r + 1) % 4;
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  const Vec ew_h = randv(size_t(M), 0.5);
  float* ew = up(ew_h);
  Vec g_gains(static_cast<size_t>(E)), d_gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    g_gains[size_t(e)] = 0.5 + 0.125 * (e % 9);
    d_gains[size_t(e)] = 0.75 + 0.0625 * (e % 7);
  }
  float* rs_g = up(g_gains);
  float* rs_d = up(d_gains);
  const TestExperts gate = test_experts(dtype, E, N, K, rs_g, true);
  const TestExperts down = test_experts(dtype, E, H, I, rs_d, true);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = std::max(size_t(R) * K, size_t(M) * I);
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.q8_s = dev<float>(sc.stage_elems / 16);
  sc.down_buf = dev<float>(size_t(M) * H);

  const float beta = 6.f, lb = 8.f;
  float* act = dev<float>(size_t(M) * I);
  float* want_out_d = dev<float>(size_t(R) * H);
  float* got_out_d = dev<float>(size_t(R) * H);
  KernelOptions rounds;
  Launch paired = paired_rounds(dtype, &rounds);
  rounds.moe_situ = kSituExact;
  paired.round_rows = R;
  paired.pass_rows = R;

  moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
  CK(cudaDeviceSynchronize());
  const auto x_q8_a = fetch(sc.q8_a, size_t(R) * K);
  const auto x_q8_d = fetch(sc.q8_d, size_t(R) * (K / 32));
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired,
              [&](MoeGateUp& p) { p.q8_ready = true; });
  moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, want_out_d, H, false, &sc, paired);
  CK(cudaDeviceSynchronize());
  const auto want_out = fetch(want_out_d, size_t(R) * H);
  const bool need_f32_down = false;
  const auto x_f64 = q8_inputs_f64(x_q8_a, x_q8_d, R, K);
  const SplitHostExperts h_gate{dtype, gate.payload, static_cast<const uint8_t*>(gate.scales),
                                gate.payload_bytes / E, gate.scale_bytes / E, g_gains.data()};
  const SplitHostExperts h_down{dtype, down.payload, static_cast<const uint8_t*>(down.scales),
                                down.payload_bytes / E, down.scale_bytes / E, d_gains.data()};
  const auto whole_refs =
      compute_whole_expert_ref(h_gate, nullptr, h_down, x_f64, ids, E, top_k, H, I, K, beta, lb, need_f32_down);

  HybridPool pool(4, cold_fast_isa());
  constexpr size_t kPage = 4096;
  // Gate|up: every slot readable. Down: only slots [0..3] readable; [4..7] mimic hot granule-boundary slots.
  for (auto [base, bytes] : {std::pair{gate.payload, gate.payload_bytes},
                             std::pair{static_cast<const uint8_t*>(gate.scales), gate.scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
  }
  const size_t dp_stride = down.payload_bytes / E, ds_stride = down.scale_bytes / E;
  for (auto [base, bytes, stride] : {std::tuple{down.payload, down.payload_bytes, dp_stride},
                                     std::tuple{static_cast<const uint8_t*>(down.scales), down.scale_bytes, ds_stride}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    const size_t half_pages = (4 * stride + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < half_pages; ++p) pool.set_readable(base, p, true);
  }
  std::vector<uint8_t> h_cpu_ok(E, 1), h_cpu_ok_down(E, 0);
  for (int e = 0; e < 4; ++e) h_cpu_ok_down[size_t(e)] = 1;
  uint8_t* cpu_ok = dev<uint8_t>(E);
  uint8_t* cpu_ok_down = dev<uint8_t>(E);
  CK(cuda_copy(cpu_ok, h_cpu_ok.data(), E, cudaMemcpyHostToDevice));
  CK(cuda_copy(cpu_ok_down, h_cpu_ok_down.data(), E, cudaMemcpyHostToDevice));

  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, std::max(N, H), &layout);
  void* raw_box = nullptr;
  CK(cudaHostAlloc(&raw_box, box_bytes, cudaHostAllocMapped));
  std::memset(raw_box, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw_box);
  *box = layout;
  pool.add(box);
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* ids_out = dev<int>(ids.size());

  bool all_ok = true;
  bool saw_boundary_gate_up = false, excluded_boundary_whole = true;
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  const int pairs = std::min(M, kHybridMaxJobs * R);
  // The same pool handles successive visits with and without a CPU down projection.
  for (bool use_down : {false, true, false, true}) {
    pool.wake();
    CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
    CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * H * sizeof(float)));
    moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
    HybridPublish pub;
    pub.slots = eidx;
    pub.rows = R;
    pub.top_k = top_k;
    pub.experts = E;
    pub.cpu_ok = use_down ? cpu_ok_down : cpu_ok;
    pub.q8_a = sc.q8_a;
    pub.q8_d = sc.q8_d;
    if (use_down && moe_q8_mins(gate.w)) pub.q8_s = sc.q8_s;
    pub.K = K;
    pub.N = N;
    pub.dtype = dtype;
    pub.payload = gate.payload;
    pub.scales = gate.scales;
    pub.expert_payload = gate.payload_bytes / E;
    pub.expert_scales = gate.scale_bytes / E;
    pub.gains = rs_g;
    if (use_down) {
      pub.down_dtype = dtype;
      pub.down_N = H;
      pub.I = I;
      pub.situ_beta = beta;
      pub.situ_linear_beta = lb;
      pub.down_payload = down.payload;
      pub.down_scales = down.scales;
      pub.down_expert_payload = dp_stride;
      pub.down_expert_scales = ds_stride;
      pub.down_gains = rs_d;
    }
    pub.box = box;
    pub.box_K = box->K_max;
    pub.box_N = box->N_max;
    pub.visit = visit;
    pub.ids_out = ids_out;
    hybrid_publish(pub, TL.st);

    const int grouped = moe_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act,
                                    I, &sc, paired, [&](MoeGateUp& p) { p.q8_ready = true; p.bank = every; });
    if (!use_down) {
      hybrid_wait(box, visit, 500000, TL.st);
      const ExpertMat blocks = nvfp4_q8_view(gate.w);
      HybridFinish fin;
      fin.box = box;
      fin.visit = visit;
      fin.q8_a = sc.q8_a;
      fin.q8_d = sc.q8_d;
      fin.q8_s = sc.q8_s;
      fin.W = blocks.blk.data;
      fin.D = blocks.blk.scales;
      fin.RS = rs_g;
      fin.N = N;
      fin.I = I;
      fin.K = K;
      fin.top_k = top_k;
      fin.situ_beta = beta;
      fin.situ_linear_beta = lb;
      fin.exact_situ = true;
      fin.out = act;
      fin.ld_out = I;
      hybrid_finish(fin, dtype, true, pairs, TL.st);
      moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired);
    } else {
      moe_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired,
               [&](MoeDown& p) { p.grouped = grouped; p.bank = every; p.defer_reduce = true; });
      hybrid_wait(box, visit, 500000, TL.st);
      {
        const ExpertMat blocks = nvfp4_q8_view(gate.w);
        HybridFinish fin;
        fin.box = box;
        fin.visit = visit;
        fin.q8_a = box->x();
        fin.q8_d = box->dx();
        fin.q8_s = box->ds();
        fin.W = blocks.blk.data;
        fin.D = blocks.blk.scales;
        fin.RS = rs_g;
        fin.N = N;
        fin.I = I;
        fin.K = K;
        fin.top_k = top_k;
        fin.situ_beta = beta;
        fin.situ_linear_beta = lb;
        fin.exact_situ = true;
        fin.only_if_late = true;
        fin.out = act;
        fin.ld_out = I;
        hybrid_finish(fin, dtype, true, pairs, TL.st);
      }
      hybrid_stage_q8_late(visit, act, I, I, sc, pairs, TL.st, moe_q8_mins(down.w));
      {
        const ExpertMat blocks = nvfp4_q8_view(down.w);
        HybridFinish fin;
        fin.box = box;
        fin.visit = visit;
        fin.q8_a = sc.q8_a;
        fin.q8_d = sc.q8_d;
        fin.q8_s = sc.q8_s;
        fin.W = blocks.blk.data;
        fin.D = blocks.blk.scales;
        fin.RS = rs_d;
        fin.N = H;
        fin.I = H;
        fin.K = I;
        fin.top_k = top_k;
        fin.out = sc.down_buf;
        fin.ld_out = H;
        hybrid_finish_down(fin, dtype, pairs, TL.st);
      }
      moe_sum_slots(sc.down_buf, ew, R, top_k, H, got_out_d, false, TL.st);
    }
    CK(cudaDeviceSynchronize());
    const auto got_out = fetch(got_out_d, size_t(R) * H);
    const auto got_visit = fetch(visit, 1)[0];
    const auto got_ids = fetch(ids_out, ids.size());
    // The pool takes Q8_0/GGML-NVFP4 whole experts in whole blocks; other types stay on the GPU (refused): in time
    // with the fast path means within tolerance (Gate 4), everywhere else the round's bits.
    const bool takes = pool_takes_gate_up(dtype, K) && (!use_down || pool_takes_down(dtype, I));
    size_t same = 0;
    if (!takes) {
      for (size_t i = 0; i < want_out.size(); ++i) same += (got_out[i] == want_out[i]);
    } else {
      std::vector<uint8_t> pair_f32(size_t(M), 0);
      for (int p = 0; p < M; ++p) pair_f32[size_t(p)] = (use_down && need_f32_down && got_ids[size_t(p)] < 0) ? 1 : 0;
      for (int r = 0; r < R; ++r) {
        for (int h = 0; h < H; ++h) {
          const size_t i = size_t(r) * H + h;
          const RefVal rv = combine_weighted_ref(whole_refs, pair_f32, ew_h, r, top_k, H, h);
          same += std::fabs(double(got_out[i]) - rv.val) <= rv.tol;
        }
      }
    }
    all_ok &= got_visit.count > 0 && (takes ? got_visit.late == 0 : got_visit.late != 0) &&
              same == want_out.size();
    for (size_t p = 0; p < ids.size(); ++p) {
      if (ids[p] >= 4) {
        if (!use_down && got_ids[p] < 0) saw_boundary_gate_up = true;
        if (use_down && got_ids[p] < 0) excluded_boundary_whole = false;
      }
    }
  }
  pool.remove(box);
  check(all_ok && saw_boundary_gate_up && excluded_boundary_whole,
        std::string("hybrid alternating gate|up and whole experts ") + type_name(dtype) + " R=" +
            std::to_string(R) + " boundary_gate_up=" + std::to_string(saw_boundary_gate_up) +
            " boundary_excluded_whole=" + std::to_string(excluded_boundary_whole));

  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, ew, rs_g, rs_d, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, sc.down_buf, act, want_out_d, got_out_d, cpu_ok, cpu_ok_down,
                                              visit, ids_out})
    if (p) CK(cudaFree(p));
  free_experts(gate);
  free_experts(down);
}

// ---- gateless experts (squared ReLU) -------------------------------------------------------------------------------

// The squared ReLU and its 8-bit rows on the GPU against the CPU's (cold_relu2, prepare_cold_q8), bit for bit, limits 0
// and 16 (NemoChonk's): every float32 from 2^-10 to 2^10 in an order that mixes the magnitudes of a group of 32, then
// one bit pattern in 128 over all of them, NaN, the infinities, subnormals and both signs too.  swiglu's rows,
// swiglu_moe_q8's staging and, for the first pairs, hybrid_stage_q8_late's.  Rows with a result that is not finite,
// which the CPU refuses, are compared as float32 alone.
void hybrid_relu2_case() {
  constexpr int I = 4096, kBits = 25, rows = (1 << kBits) / I;
  constexpr size_t n = size_t(1) << kBits;
  float* u = dev<float>(n);
  float* act = dev<float>(n);
  MoeScratch sc{};
  sc.stage_elems = n;
  sc.q8_a = dev<int8_t>(n);
  sc.q8_d = dev<float>(n / 32);
  HybridVisit late{};
  late.count = kHybridMaxPairs;
  late.late = 1;
  for (int q = 0; q < late.count; ++q) late.pair[q] = q;
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cuda_copy(visit, &late, sizeof(late), cudaMemcpyHostToDevice));
  std::vector<float> v(n), want(n);
  std::vector<ColdQ8> staged(n / 32);
  std::vector<uint8_t> finite(size_t(rows), 0);
  const CpuIsa isa = cold_fast_isa();
  for (const float limit : {0.f, 16.f}) {
    size_t values = 0, bad_values = 0, bad_staged = 0, bad_late = 0, refused_rows = 0;
    const auto rows_differ = [&](int count) {
      const auto q = fetch(sc.q8_a, size_t(count) * I);
      const auto d = fetch(sc.q8_d, size_t(count) * (I / 32));
      size_t bad = 0;
      for (int r = 0; r < count; ++r)
        for (size_t g = size_t(r) * (I / 32); finite[size_t(r)] && g < size_t(r + 1) * (I / 32); ++g)
          bad += std::memcmp(&q[g * 32], staged[g].q, 32) != 0 || std::memcmp(&d[g], &staged[g].d, sizeof(float)) != 0;
      return bad;
    };
    for (int chunk = 0; chunk <= 5; ++chunk) {  // four octaves a chunk, then the sparse sweep
      for (size_t i = 0; i < n; ++i) {
        const uint32_t dense = (uint32_t(127 - 10 + 4 * chunk) << 23) + (uint32_t(i) * 0x9E3779B1u & uint32_t(n - 1));
        const uint32_t bits = chunk < 5 ? dense : uint32_t(i) * 128u + (uint32_t(i) * 77u & 127u);
        std::memcpy(&v[i], &bits, sizeof(bits));
      }
      for (int r = 0; r < rows; ++r) {
        const size_t at = size_t(r) * I;
        finite[size_t(r)] = cold_relu2(&v[at], I, limit, &want[at], isa);
        refused_rows += !finite[size_t(r)];
        if (finite[size_t(r)]) prepare_cold_q8(&want[at], &staged[at / 32], I, isa);
      }
      CK(cuda_copy(u, v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      swiglu(u, I, I, act, I, rows, TL.st, FLYX_MOE_RELU2, false, limit);
      swiglu_moe_q8(u, I, I, rows, sc, false, TL.st, FLYX_MOE_RELU2, limit);
      CK(cudaDeviceSynchronize());
      const auto got = fetch(act, n);
      for (size_t i = 0; i < n; ++i)
        bad_values +=
            std::memcmp(&got[i], &want[i], sizeof(float)) != 0 && !(std::isnan(got[i]) && std::isnan(want[i]));
      bad_staged += rows_differ(rows);
      CK(cudaMemset(sc.q8_a, 0x5a, n));
      CK(cudaMemset(sc.q8_d, 0x5a, n / 32 * sizeof(float)));
      hybrid_stage_q8_late(visit, u, I, I, sc, late.count, TL.st, false, true, limit);
      CK(cudaDeviceSynchronize());
      bad_late += rows_differ(late.count);
      values += n;
    }
    check(bad_values == 0 && bad_staged == 0 && bad_late == 0 && refused_rows > 0 && refused_rows < size_t(rows) / 2,
          "relu2 of limit " + std::to_string(int(limit)) + " on the GPU = cold_relu2, and staged = prepare_cold_q8: " +
              std::to_string(values) + " values, " + std::to_string(bad_values) + " apart; groups apart " +
              std::to_string(bad_staged) + ", late " + std::to_string(bad_late) + "; rows not finite " +
              std::to_string(refused_rows));
  }
  for (void* p : std::initializer_list<void*>{u, act, sc.q8_a, sc.q8_d, visit}) CK(cudaFree(p));
}

// The float64 reference of gateless whole experts, as compute_whole_expert_ref's of gated ones: up's sums, relu2 of
// `limit` over each one's interval (it never falls), its 8-bit groups, down's sums [M * H].
std::vector<RefVal> gateless_ref(const SplitHostExperts& up, const SplitHostExperts& down,
                                 const std::vector<double>& x_staged, const std::vector<int>& ids, int E, int top_k,
                                 int H, int I, int K, double limit) {
  const int M = int(ids.size());
  std::vector<RefVal> act(size_t(M) * I), out(size_t(M) * H);
  std::vector<std::vector<double>> aq(static_cast<size_t>(M)), dq(static_cast<size_t>(M));
  std::vector<double> w(size_t(std::max(I, K))), w_abs(w.size());
  std::vector<uint8_t> file_buf;
  const auto each_row = [&](const SplitHostExperts& p, int e, int n_rows, int cols, auto&& use) {
    const size_t p_row = cold_row_payload_bytes(p.dtype, cols), s_row = cold_row_scale_bytes(p.dtype, cols);
    for (int n = 0; n < n_rows; ++n) {
      decode_split_row_f64(p.dtype, p.payload + size_t(e) * p.expert_payload + size_t(n) * p_row,
                           p.scales + size_t(e) * p.expert_scales + size_t(n) * s_row, cols, w.data(), w_abs.data(),
                           file_buf);
      use(n);
    }
  };
  for (int e = 0; e < E; ++e) {
    std::vector<int> pairs;
    for (int p = 0; p < M; ++p)
      if (ids[size_t(p)] == e) pairs.push_back(p);
    if (pairs.empty()) continue;
    each_row(up, e, I, K, [&](int i) {
      for (int p : pairs) {
        const RefVal u = dot_ref_f64(w.data(), w_abs.data(), x_staged.data() + size_t(p / top_k) * K, K, up.gains[e]);
        const double v = ops::relu2(u.val, limit), lo = ops::relu2(u.val - u.tol, limit);
        const double hi = ops::relu2(u.val + u.tol, limit);
        act[size_t(p) * I + i] = {v, std::max(v - lo, hi - v) + 16.0 * std::ldexp(hi, -24)};
      }
    });
    for (int p : pairs) stage_act_q8_ref(&act[size_t(p) * I], I, aq[size_t(p)], dq[size_t(p)]);
    each_row(down, e, H, I, [&](int h) {
      for (int p : pairs)
        out[size_t(p) * H + h] =
            dot_ref_uncertain_f64(w.data(), w_abs.data(), aq[size_t(p)].data(), dq[size_t(p)].data(), I, down.gains[e]);
    });
  }
  return out;
}

// Whole experts with no gate (up, relu2 of `limit`, down) of NemoChonk's shape, MXFP4 with 8-bit inputs: a latent K,
// 4,096 columns, 10 experts a row.  The round on the GPU alone against float64; then, on one mailbox, visits the CPU
// answers in time, refuses (a page it may not read), answers again, leaves unanswered (the GPU computes the pairs
// itself), and one after that, which hands over nothing.  Each has the first's down rows and weighted sums bit for bit.
void hybrid_gateless_case(int R, float limit) {
  constexpr int dtype = FLYX_DT_GGML_MXFP4, E = 24, top_k = 10, K = 768, I = 4096, H = K;
  const int M = R * top_k;
  seed("hybrid_gateless", R, int(limit));
  // Half of ten experts repeated on all 16 rows gives 80 pairs, spanning several finish grid rows.
  const bool repeated = R == 16 && limit == 0.f;
  std::vector<int> ids;
  for (int r = 0; r < R; ++r) {
    std::vector<int> all(E);
    for (int e = 0; e < E; ++e) all[size_t(e)] = e;
    std::shuffle(all.begin(), repeated ? all.begin() + top_k : all.end(), rng);
    ids.insert(ids.end(), all.begin(), all.begin() + top_k);
  }
  int* eidx = dev<int>(ids.size());
  CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* x = up(randv(size_t(R) * K, 0.25));
  float* ew = up(randv(size_t(M), 0.5));
  Vec u_gains(E, 1.0), d_gains(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) d_gains[size_t(e)] = 0.75 + 0.0625 * (e % 7);
  float* rs_u = up(u_gains);
  float* rs_d = up(d_gains);
  const TestExperts ups = test_experts(dtype, E, I, K, rs_u, true);
  const TestExperts down = test_experts(dtype, E, H, I, rs_d, true);

  MoeScratch sc{};
  sc.chunk_rows = R;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = dev<int>(ids.size());
  sc.tasks = dev<MoeTask>(ids.size());
  sc.n_tasks = dev<int>(1);
  sc.stage_elems = std::max(size_t(R) * K, size_t(M) * I);
  sc.q8_a = dev<int8_t>(sc.stage_elems);
  sc.q8_d = dev<float>(sc.stage_elems / 32);
  sc.down_buf = dev<float>(size_t(M) * H);
  float* act = dev<float>(size_t(M) * I);
  float* out = dev<float>(size_t(R) * H);
  KernelOptions rounds;
  Launch L = paired_rounds(dtype, &rounds);
  L.round_rows = R;
  L.pass_rows = R;
  const MoeAct relu2{FLYX_MOE_RELU2, 0.f, limit};
  const std::string name = "hybrid gateless MXFP4 R=" + std::to_string(R) + " limit " + std::to_string(int(limit));

  // Up gains that put the sums about the limit: their root mean square 12.
  moe_gate_up(x, K, ups.w, eidx, R, top_k, I, K, relu2, false, act, I, &sc, L);
  CK(cudaDeviceSynchronize());
  double squares = 0;
  for (const float v : fetch(act, size_t(M) * I)) squares += double(v) * v;
  const double rms = std::sqrt(squares / (double(M) * I));
  std::vector<float> scaled(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    scaled[size_t(e)] = float((0.75 + 0.0625 * (e % 9)) * 12.0 / rms);
    u_gains[size_t(e)] = scaled[size_t(e)];
  }
  CK(cuda_copy(rs_u, scaled.data(), scaled.size() * sizeof(float), cudaMemcpyHostToDevice));

  // The GPU reference stages ReLU2 separately. The split round writes Q8 in up, skipping the CPU's pairs (-1).
  const auto gpu_experts = [&](const int* ids_in, BankRange bank, bool defer) {
    MoeScratch staged = sc;
    int grouped;
    if (defer) {
      const auto q8 = moe_q8_out_in(act, M, I, false);
      grouped = moe_gate_up(x, K, ups.w, ids_in, R, top_k, I, K, relu2, true, nullptr, I, &sc, L,
                            [&](MoeGateUp& p) { p.out_q8 = q8; p.q8_ready = true; p.bank = bank; });
      staged = moe_down_scratch(sc, q8, M, I);
    } else {
      grouped = moe_gate_up(x, K, ups.w, ids_in, R, top_k, I, K, relu2, false, act, I, &sc, L,
                            [&](MoeGateUp& p) { p.q8_ready = true; p.bank = bank; });
      swiglu_moe_q8(act, I, I, M, sc, false, TL.st, FLYX_MOE_RELU2, limit);
    }
    moe_down(act, I, down.w, ids_in, ew, R, top_k, H, I, out, H, false, &staged, L,
             [&](MoeDown& p) { p.q8_ready = true; p.grouped = grouped; p.bank = bank; p.defer_reduce = defer; });
  };
  moe_stage_q8(x, K, K, R, sc, false, TL.st);
  CK(cudaDeviceSynchronize());
  const auto x_f64 = q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
  gpu_experts(eidx, BankRange{}, false);
  CK(cudaDeviceSynchronize());
  const auto want_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto want_out = fetch(out, size_t(R) * H);
  {
    const SplitHostExperts h_up{dtype, ups.payload, static_cast<const uint8_t*>(ups.scales), ups.payload_bytes / E,
                                ups.scale_bytes / E, u_gains.data()};
    const SplitHostExperts h_down{dtype, down.payload, static_cast<const uint8_t*>(down.scales),
                                  down.payload_bytes / E, down.scale_bytes / E, d_gains.data()};
    const auto ref = gateless_ref(h_up, h_down, x_f64, ids, E, top_k, H, I, K, limit);
    size_t within = 0;
    double off = 0, size = 0, allowed = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      const double d = double(want_slots[i]) - ref[i].val;
      within += std::fabs(d) <= ref[i].tol;
      off += d * d, size += ref[i].val * ref[i].val, allowed += ref[i].tol * ref[i].tol;
    }
    check(within == ref.size() && off < 1e-6 * size,
          name + ": the GPU's down rows against float64, " + std::to_string(within) + "/" + std::to_string(ref.size()) +
              " within tolerance, off by " + std::to_string(std::sqrt(off / size)) + " (allowed " +
              std::to_string(std::sqrt(allowed / size)) + ")");
  }

  HybridPool pool(4, cold_fast_isa());
  static constexpr size_t kPage = 4096;
  const auto pages_of = [](size_t bytes) { return (bytes + kPage - 1) / kPage; };
  for (const TestExperts* t : {&ups, &down})
    for (auto [base, bytes] : {std::pair{t->payload, t->payload_bytes},
                               std::pair{static_cast<const uint8_t*>(t->scales), t->scale_bytes}}) {
      pool.add_plane(base, pages_of(bytes), kPage);
      for (size_t p = 0; p < pages_of(bytes); ++p) pool.set_readable(base, p, true);
    }
  const auto down_readable = [&](bool readable) {
    pool.quiesce();
    for (size_t p = 0; p < pages_of(down.payload_bytes); ++p) pool.set_readable(down.payload, p, readable);
    pool.resume();
  };
  uint8_t* cpu_ok = dev<uint8_t>(E);
  mark_cpu_experts(cpu_ok, E, ids);
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, std::max(I, H), &layout);
  void* raw_box = nullptr;
  CK(cudaHostAlloc(&raw_box, box_bytes, cudaHostAllocMapped));
  std::memset(raw_box, 0, box_bytes);
  auto* box = static_cast<HybridMailbox*>(raw_box);
  *box = layout;
  pool.add(box);
  HybridVisit* visit = dev<HybridVisit>(1);
  CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
  int* ids_out = dev<int>(ids.size());

  HybridPublish pub;
  pub.slots = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.q8_a = sc.q8_a;
  pub.q8_d = sc.q8_d;
  pub.K = K;
  pub.N = pub.I = I;
  pub.dtype = pub.down_dtype = dtype;
  pub.down_N = H;
  pub.gateless = true;
  pub.act_limit = limit;
  pub.payload = ups.payload;
  pub.scales = ups.scales;
  pub.expert_payload = ups.payload_bytes / E;
  pub.expert_scales = ups.scale_bytes / E;
  pub.gains = rs_u;
  pub.down_payload = down.payload;
  pub.down_scales = down.scales;
  pub.down_expert_payload = down.payload_bytes / E;
  pub.down_expert_scales = down.scale_bytes / E;
  pub.down_gains = rs_d;
  pub.box = box;
  pub.box_K = box->K_max;
  pub.box_N = box->N_max;
  pub.visit = visit;
  pub.ids_out = ids_out;

  const auto rejects = [&](auto&& change) {
    HybridPublish bad = pub;
    change(bad);
    try {
      hybrid_publish(bad, TL.st);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  check(rejects([](HybridPublish& p) { p.gateless = false; }) && rejects([](HybridPublish& p) { p.N = 2 * p.I; }) &&
            rejects([](HybridPublish& p) { p.down_dtype = 0; }) &&
            rejects([](HybridPublish& p) { p.up_dtype = p.dtype; }),
        name + ": hybrid_publish takes N == I without a gate alone, and gateless experts whole alone");
  check(rejects([&](HybridPublish& p) {
          p.dtype = p.down_dtype = kColdBf16Rows;
          p.xf = x;
        }),
        name + ": hybrid_publish refuses gateless experts on bf16 rows");

  const auto finish = [&](cudaStream_t st) {
    const int pairs = std::min(M, kHybridMaxJobs * R);
    HybridFinish fin;
    fin.box = box;
    fin.visit = visit;
    fin.top_k = top_k;
    // Late: the raw up rows where the round's were, which its activation has read by now.
    fin.q8_a = box->x();
    fin.q8_d = box->dx();
    fin.W = ups.w.blk.data;
    fin.D = ups.w.blk.scales;
    fin.RS = rs_u;
    fin.N = fin.I = I;
    fin.K = K;
    fin.only_if_late = true;
    fin.out = act;
    fin.ld_out = I;
    hybrid_finish(fin, dtype, false, pairs, st);
    hybrid_stage_q8_late(visit, act, I, I, sc, pairs, st, false, true, limit);
    fin.q8_a = sc.q8_a;
    fin.q8_d = sc.q8_d;
    fin.W = down.w.blk.data;
    fin.D = down.w.blk.scales;
    fin.RS = rs_d;
    fin.N = fin.I = H;
    fin.K = I;
    fin.out = sc.down_buf;
    fin.ld_out = H;
    hybrid_finish_down(fin, dtype, pairs, st);
    moe_sum_slots(sc.down_buf, ew, R, top_k, H, out, false, st);
  };
  // Replay the same finish graph with different pair counts and CPU outcomes. The other shapes run eagerly.
  cudaGraphExec_t replay = nullptr;
  if (R == 4) {
    cudaStream_t st = nullptr;
    cudaGraph_t graph = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    finish(st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&replay, graph, 0));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
  }

  enum Answer { in_time, refused, unanswered, none };
  const auto visits = [&](Answer answer, const std::string& what, int expected_pairs = -1) {
    moe_stage_q8(x, K, K, R, sc, false, TL.st);
    CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
    CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * H * sizeof(float)));
    CK(cudaMemset(out, 0xff, size_t(R) * H * sizeof(float)));
    CK(cudaDeviceSynchronize());
    pool.wake();
    hybrid_publish(pub, TL.st);
    gpu_experts(ids_out, R > 1 ? BankRange{0, E} : BankRange{}, true);
    hybrid_wait(box, visit, answer == unanswered ? 300 : kWakeStallMs * 1000, TL.st);
    if (replay) CK(cudaGraphLaunch(replay, TL.st));
    else finish(TL.st);
    CK(cudaDeviceSynchronize());
    const auto slots = fetch(sc.down_buf, size_t(M) * H);
    const auto sums = fetch(out, size_t(R) * H);
    const auto left = fetch(ids_out, ids.size());
    const auto v = fetch(visit, 1)[0];
    const int handed = int(std::count(left.begin(), left.end(), -1));
    const bool state = answer == none ? v.count == 0 && handed == 0
                                      : v.count > 1 && v.count == handed && v.late == (answer != in_time) &&
                                            (expected_pairs < 0 || v.count == expected_pairs);
    const bool same = std::memcmp(slots.data(), want_slots.data(), slots.size() * sizeof(float)) == 0 &&
                      std::memcmp(sums.data(), want_out.data(), sums.size() * sizeof(float)) == 0;
    check(state && same, name + ", " + what + ": the GPU round's bits (" + std::to_string(v.count) + " of " +
                             std::to_string(M) + " pairs handed over, late " + std::to_string(v.late) + ")");
  };
  const int expected = R == 1 || repeated ? M / 2 : -1;
  visits(in_time, "in time", expected);
  if (R == 1) {
    // Ten distinct candidates exceed the worker mailbox's capacity.
    CK(cudaMemset(cpu_ok, 1, E));
    visits(in_time, "full mailbox", kHybridMaxJobs);
    mark_cpu_experts(cpu_ok, E, ids);
  }
  down_readable(false);
  visits(refused, "refused", expected);
  down_readable(true);
  if (replay) {
    // More routed pairs than experts guarantees one expert is needed by multiple rows.
    int rows[E]{};
    for (int e : ids) ++rows[e];
    const int e = int(std::max_element(rows, rows + E) - rows);
    CK(cudaMemset(cpu_ok, 0, E));
    CK(cudaMemset(cpu_ok + e, 1, 1));
    visits(in_time, "one repeated expert after a refusal", rows[e]);
    mark_cpu_experts(cpu_ok, E, ids);
  } else {
    visits(in_time, "in time after a refusal", expected);
  }
  pool.remove(box);
  visits(unanswered, "late", expected);
  visits(none, "none while a visit is unanswered");

  if (replay) CK(cudaGraphExecDestroy(replay));
  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, ew, rs_u, rs_d, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.down_buf, act, out, cpu_ok, visit, ids_out})
    CK(cudaFree(p));
  free_experts(ups);
  free_experts(down);
}

}  // namespace

void test_hybrid_gateless() {
  hybrid_relu2_case();
  for (int R : {1, 4, 16})
    for (float limit : {0.f, 16.f}) hybrid_gateless_case(R, limit);
}

void sweep_hybrid_split() {
  for (int rows : {1, 4, 8})
    hybrid_whole_expert_case(FLYX_DT_GGML_Q8_0, rows, false, HybridRoundShape{16, 8, 2304, 1152}, true);
}

void test_hybrid_gate_up() {
  // A visit's generation: 31 bits from 1, wrapping past 0x7fffffff to 1; its refusal never equals it.
  {
    bool apart = true;
    for (uint32_t g : {0u, 1u, 0x7ffffffeu, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
      const uint32_t n = hybrid_next_gen(g);
      apart &= n != 0 && !(n & kHybridRefused) && (n | kHybridRefused) != n;
    }
    check(apart && hybrid_next_gen(0) == 1 && hybrid_next_gen(41) == 42 && hybrid_next_gen(0x7ffffffeu) == 0x7fffffffu &&
              hybrid_next_gen(0x7fffffffu) == 1,
          "hybrid_next_gen: 31-bit generations from 1, past 0x7fffffff back to 1, never their own refusal");
  }
  hybrid_act_interval_case();
  hybrid_awake_case();
  hybrid_long_round_case();
  // The fast path takes Q8_0 and NVFP4 gate|up in whole blocks (K=256: 8 groups; 2304: 72 groups, a last round
  // of 8; 4352: 136; NVFP4's 16-value groups: 16, 144 and 272). Other block types stay on the GPU (covered by the
  // refusal tests in cold_dot_test and the refused modes below).
  // All fast whole-expert gate|up q8 types over aligned blocks (K=256..4352).
  for (int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_IQ3_XXS}) {
    hybrid_case(dtype, 256, 5, 1, true);
    hybrid_case(dtype, 512, 17, 2, false);
    hybrid_case(dtype, 2304, 35, 4, true);
    hybrid_case(dtype, 4352, 9, 16, true);
  }
  for (int dtype : {FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0,
                    FLYX_DT_GGML_NVFP4})
    for (int R : {1, 4})
      for (bool fused : {true, false})
        for (HybridMode mode : {HybridMode::in_time, HybridMode::refused, HybridMode::late, HybridMode::busy,
                                HybridMode::two, HybridMode::wrap, HybridMode::wrap_refused})
          hybrid_round_case(dtype, R, fused, mode);
  // Every gate|up type the CPU takes at Inkling-2's shape, rounds of 1 and 4 rows: the CPU's answer in time, and the
  // GPU's own pairs where it is late, both the bits of the GEMM the round runs.
  for (int dtype : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_S,
                    FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_NVFP4})
    for (int R : {1, 4})
      for (bool fused : {true, false})
        for (HybridMode mode : {HybridMode::in_time, HybridMode::late})
          hybrid_round_case(dtype, R, fused, mode, HybridRoundShape{16, 8, 2304, 1152});
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0})
    for (int R : {1, 4})
      for (bool late : {false, true})
        hybrid_whole_expert_case(dtype, R, late, HybridRoundShape{16, 8, 2304, 1152});
  for (int dtype : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
    for (int R : {1, 4})
      for (bool late : {false, true})
        hybrid_whole_expert_case(dtype, R, late, HybridRoundShape{16, 8, 2304, 1024});
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
    for (int R : {1, 4})
      for (bool fused : {true, false})
        for (bool late : {false, true}) hybrid_separate_round_case(dtype, dtype, R, fused, late);
  for (int R : {1, 4})
    for (bool late : {false, true}) {
      hybrid_separate_round_case(FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_IQ3_XXS, R, false, late);
      hybrid_separate_round_case(FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS, R, false, late);
    }
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
    for (int R : {1, 4})
      for (bool late : {false, true}) hybrid_separate_whole_expert_case(dtype, R, late);
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
    for (int R : {1, 4}) hybrid_mode_switch_case(dtype, R);
  // A worker the system cannot start: the pool's constructor throws after joining the workers it started (before, their
  // threads, still joinable, terminated the process), and a pool after it starts all of its own.
  {
    HybridPool::fail_worker_for_test = 3;
    bool thrown = false;
    try {
      HybridPool pool(8, cold_fast_isa());
    } catch (const std::system_error&) {
      thrown = true;
    }
    HybridPool::fail_worker_for_test = -1;
    HybridPool again(8, cold_fast_isa());
    check(thrown && again.threads() == 8, "a hybrid worker refused its thread: the pool throws, the process lives");
  }
  // 64 workers, more than the machine's CPUs, and 48 rounds of two mailboxes one after the other, so visits alternate
  // slots and workers are preempted mid-visit: one preempted as its chunk counts as done must not take the count of a
  // later visit that reused the slot and answer that visit early (each round's bits checked).
  hybrid_round_case(FLYX_DT_GGML_IQ2_XXS, 4, true, HybridMode::two, HybridRoundShape{8, 2, 512, 64, 64, 48});

  // Blocking #1: real hybrid_publish + HybridPool + hybrid_wait + hybrid_finish at Q8_0 K=288 and GGML_NVFP4 K=320,
  // plus refusal of dtype-unaligned widths.
  for (int R : {1, 2})
    for (bool fused : {true, false}) {
      hybrid_round_case(FLYX_DT_GGML_Q8_0, R, fused, HybridMode::in_time, HybridRoundShape{8, 2, 288, 64});
      hybrid_round_case(FLYX_DT_GGML_NVFP4, R, fused, HybridMode::in_time, HybridRoundShape{8, 2, 320, 64});
    }

  // A hybrid round captured in a CUDA graph: the publish, the GEMM, the wait and the finish replay with the CPU's
  // answer in time, within tolerance (GPU-kept pairs bit for bit).
  {
    constexpr int E = 8, top_k = 2, K = 288, I = 64, N = 2 * I, R = 1, M = R * top_k;
    seed("hybrid_graph_replay", K);
    std::vector<int> ids = {1, 4};
    int* eidx = dev<int>(ids.size());
    CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    float* x = up(randv(size_t(R) * K, 0.25));
    const Vec gains = {0.5, 0.75, 1.0, 1.25, 0.625, 0.875, 1.125, 1.5};
    float* rs = up(gains);
    const TestExperts experts = test_experts(FLYX_DT_GGML_Q8_0, E, N, K, rs, true);
    const ExpertMat& w = experts.w;
    MoeScratch sc{};
    sc.chunk_rows = R;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = dev<int>(ids.size());
    sc.tasks = dev<MoeTask>(ids.size());
    sc.n_tasks = dev<int>(1);
    sc.stage_elems = size_t(M) * K;
    sc.q8_a = dev<int8_t>(sc.stage_elems);
    sc.q8_d = dev<float>(sc.stage_elems / 32);
    sc.q8_s = dev<float>(sc.stage_elems / 16);
    float* want_d = dev<float>(size_t(M) * I);
    float* out_d = dev<float>(size_t(M) * I);
    KernelOptions rounds;
    const Launch paired = paired_rounds(FLYX_DT_GGML_Q8_0, &rounds);
    moe_stage_q8(x, K, K, R, sc, moe_q8_mins(w), TL.st);
    moe_gate_up(x, K, w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, want_d, I, &sc, paired,
                [&](MoeGateUp& p) { p.q8_ready = true; });
    CK(cudaDeviceSynchronize());
    const auto want = fetch(want_d, size_t(M) * I);
    const auto x_f64 = q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
    const SplitHostExperts h_gate{FLYX_DT_GGML_Q8_0, experts.payload, static_cast<const uint8_t*>(experts.scales),
                                  experts.payload_bytes / E, experts.scale_bytes / E, gains.data()};
    const auto gu_ref = compute_gate_up_ref(h_gate, nullptr, x_f64, ids, E, top_k, I, K, true, 6.0, 8.0);

    HybridPool pool(2, cold_fast_isa());
    constexpr size_t kPage = 4096;
    for (auto [base, bytes] : {std::pair{experts.payload, experts.payload_bytes},
                               std::pair{static_cast<const uint8_t*>(experts.scales), experts.scale_bytes}}) {
      const size_t pages = (bytes + kPage - 1) / kPage;
      pool.add_plane(base, pages, kPage);
      for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
    }
    HybridScratchShape sshape;
    sshape.max_K = K;
    sshape.need_q8 = true;
    pool.reserve_scratch(sshape);

    HybridMailbox layout{};
    const size_t box_bytes = hybrid_mailbox_layout(K, N, &layout);
    void* box_mem = nullptr;
    CK(cudaHostAlloc(&box_mem, box_bytes, cudaHostAllocMapped));
    std::memset(box_mem, 0, box_bytes);
    auto* box = static_cast<HybridMailbox*>(box_mem);
    box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->ds_at = layout.ds_at, box->out_at = layout.out_at;
    box->ld_out = layout.ld_out, box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
    pool.add(box);
    HybridVisit* visit = dev<HybridVisit>(1);
    CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
    int* pub_ids = dev<int>(ids.size());
    uint8_t* cpu_ok = dev<uint8_t>(E);
    CK(cudaMemset(cpu_ok, 1, E));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Launch L = paired;
    L.st = st;
    HybridPublish pub;
    pub.slots = eidx;
    pub.rows = R;
    pub.top_k = top_k;
    pub.experts = E;
    pub.cpu_ok = cpu_ok;
    pub.q8_a = sc.q8_a;
    pub.q8_d = sc.q8_d;
    pub.K = K;
    pub.N = N;
    pub.dtype = FLYX_DT_GGML_Q8_0;
    pub.payload = experts.payload;
    pub.scales = experts.scales;
    pub.expert_payload = experts.payload_bytes / E;
    pub.expert_scales = experts.scale_bytes / E;
    pub.gains = rs;
    pub.box = box;
    pub.box_K = layout.K_max;
    pub.box_N = layout.N_max;
    pub.visit = visit;
    pub.ids_out = pub_ids;

    HybridFinish fin;
    fin.box = box;
    fin.visit = visit;
    fin.q8_a = sc.q8_a;
    fin.q8_d = sc.q8_d;
    fin.q8_s = sc.q8_s;
    fin.W = w.blk.data;
    fin.D = w.blk.scales;
    fin.RS = rs;
    fin.N = N;
    fin.I = I;
    fin.K = K;
    fin.top_k = top_k;
    fin.situ_beta = 6.f;
    fin.situ_linear_beta = 8.f;
    fin.out = out_d;
    fin.ld_out = I;

    // Unaligned width throws before capture, while K=288 captures cleanly.
    bool bad_threw = false;
    try {
      HybridPublish bad_pub = pub;
      bad_pub.K = 272;
      hybrid_publish(bad_pub, st);
    } catch (const std::logic_error&) {
      bad_threw = true;
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec_graph = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    moe_stage_q8(x, K, K, R, sc, moe_q8_mins(w), st);
    hybrid_publish(pub, st);
    moe_gate_up(x, K, w, pub_ids, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, out_d, I, &sc, L,
                [&](MoeGateUp& p) { p.q8_ready = true; p.bank = {0, E}; });
    hybrid_wait(box, visit, kWakeStallMs * 1000, st);
    hybrid_finish(fin, FLYX_DT_GGML_Q8_0, true, M, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec_graph, graph, 0));

    // Two replays of the one captured graph, the CPU answering in time in each.
    bool match1 = true;
    for (int replay = 0; replay < 2; ++replay) {
      pool.wake();
      CK(cudaMemsetAsync(out_d, 0xff, size_t(M) * I * sizeof(float), st));
      CK(cudaGraphLaunch(exec_graph, st));
      CK(cudaStreamSynchronize(st));
      HybridVisit v1{};
      CK(cuda_copy(&v1, visit, sizeof(v1), cudaMemcpyDeviceToHost));
      const auto got1 = fetch(out_d, size_t(M) * I);
      const auto got1_ids = fetch(pub_ids, ids.size());
      // handed counts the visits that handed the CPU pairs: one more each replay.
      match1 &= v1.count > 0 && v1.handed == uint32_t(replay + 1) && !v1.late && box->active_rows == R &&
                !v1.cache.visits && !v1.cache.experts && !v1.cache.waited_ns;
      for (int p = 0; p < M; ++p) {
        const bool gpu_pair = got1_ids[size_t(p)] >= 0;
        for (int i = 0; i < I; ++i) {
          const size_t k = size_t(p) * size_t(I) + size_t(i);
          const RefVal& rv = gu_ref[k];
          match1 &= (!gpu_pair || got1[k] == want[k]) && std::fabs(double(got1[k]) - rv.val) <= rv.tol;
        }
      }
    }

    CK(cudaGraphExecDestroy(exec_graph));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    pool.remove(box);
    CK(cudaFreeHost(box_mem));
    for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                                want_d, out_d, visit, pub_ids, cpu_ok})
      CK(cudaFree(p));
    free_experts(experts);
    check(bad_threw && match1, "hybrid CUDA graph replay: the CPU's answer in time on every replay (K=288 Q8_0)");
  }
  test_dense_cpu_mlp_exact();
}

// The smallest I, a multiple of 256 from 4096 to 16384, whose stacked Q4_K gate|up (2 I columns) a one-row round runs
// as RoundGlu on this GPU (gemm_blocks_round_glu_takes: a block a 32-output group that fills the GPU's SMs, I / 32 at
// least their count, and the GPU's round rule for the columns a dp4a one of 4 rows or fewer, in no windows); 0: none.
int round_glu_inter() {
  Scratch room{};
  room.q8_glu_cap = size_t(16384);
  Launch L = TL;
  L.scratch = &room;
  for (int I = 4096; I <= 16384; I += 256) {
    BlockMat gate_up{};
    gate_up.dtype = FLYX_DT_GGML_Q4_K;
    gate_up.rows = 2 * I;
    gate_up.q8 = true;
    if (gemm_blocks_round_glu_takes(&gate_up, 1, 1, I, L)) return I;
  }
  return 0;
}

// Gate 4 GPU-vs-CPU verification for dense Q4_K SwiGLU MLP (1..FLYX_MAX_ROWS, stacked & separate gate/up,
// with and without post_norm + out_scale): verifies CPU dense_cpu_mlp_run (weights read in place) + GPU norm_add /
// vision_residual_add matches BOTH fused GPU mlp (RoundGlu at wide I and swiglu_split at narrow I,
// moe_situ=exact) AND unfused GPU mlp (fusion=0, moe_situ=exact) bit-for-bit (0 ULP).
// The wide I is the GPU's (round_glu_inter): I = 4096's 128 groups fill an RTX 5070 Ti's 70 SMs but not an RTX 5090's
// 170 or an RTX PRO 6000's 188, where both sizes took swiglu_split and RoundGlu went untested (its check failed).
void test_dense_cpu_mlp_exact() {
  const size_t bsz = sizeof(ops::ggml::block_q4_K);
  bool saw_round_glu = false;
  bool saw_swiglu_split = false;
  const int wide_i = round_glu_inter();
  std::vector<std::pair<int, int>> shapes{{512, 768}, {512, 4096}};
  if (wide_i > 4096) shapes.push_back({512, wide_i});

  for (const auto [H, I] : shapes) {
    seed("dense_cpu_mlp_exact", H, I);

    auto make_q4k_host = [&](int rows, int cols) {
      const size_t n_sb = size_t(cols / 256);
      std::vector<uint8_t> raw(size_t(rows) * n_sb * bsz);
      for (size_t b = 0; b < size_t(rows) * n_sb; ++b) {
        ops::ggml::block_q4_K blk{};
        const float d = 0.02f + 0.18f * float(rng() & 0xFFFFu) / 65535.f;
        const float dm = 0.01f + 0.09f * float(rng() & 0xFFFFu) / 65535.f;
        blk.data.data.d = to_f16(d);
        blk.data.data.dmin = to_f16(dm);
        for (int k = 0; k < 12; ++k) blk.scales[k] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int k = 0; k < 128; ++k) blk.qs[k] = static_cast<uint8_t>(rng() & 0xFFu);
        std::memcpy(raw.data() + b * bsz, &blk, bsz);
      }
      return raw;
    };

    const auto raw_gate = make_q4k_host(I, H);
    const auto raw_up = make_q4k_host(I, H);
    const auto raw_down = make_q4k_host(H, I);
    std::vector<uint8_t> raw_gu;
    raw_gu.reserve(raw_gate.size() + raw_up.size());
    raw_gu.insert(raw_gu.end(), raw_gate.begin(), raw_gate.end());
    raw_gu.insert(raw_gu.end(), raw_up.begin(), raw_up.end());

    BlockMat w_gu_stacked = up_blocks(FLYX_DT_GGML_Q4_K, raw_gu, 2 * I);
    BlockMat w_gate = up_blocks(FLYX_DT_GGML_Q4_K, raw_gate, I);
    BlockMat w_up = up_blocks(FLYX_DT_GGML_Q4_K, raw_up, I);
    BlockMat w_down = up_blocks(FLYX_DT_GGML_Q4_K, raw_down, H);
    w_gu_stacked.q8 = w_gate.q8 = w_up.q8 = w_down.q8 = true;

    const Vec x0 = randv(size_t(16) * size_t(H), 0.5);
    const Vec norm_w_v = randv(size_t(H), 1.0);
    const Vec post_w_v = randv(size_t(H), 1.0);
    const Vec out_scale_v = {0.875};
    float* d_norm_w = up(norm_w_v);
    float* d_post_w = up(post_w_v);
    float* d_out_scale = up(out_scale_v);

    float* d_x_fused = dev<float>(size_t(16) * size_t(H));
    float* d_x_unfused = dev<float>(size_t(16) * size_t(H));
    float* d_x_cpu = dev<float>(size_t(16) * size_t(H));
    float* d_h = dev<float>(size_t(16) * size_t(H));
    float* d_proj = dev<float>(size_t(16) * size_t(2 * I));
    float* d_act = dev<float>(size_t(16) * size_t(I));

    const int sc_k = std::max(H, I);
    const size_t sc_bytes = scratch_bytes(16, sc_k, /*q8_parts=*/true, /*f32_rows=*/false, /*q8=*/true, /*glu=*/true, 0);
    unsigned char* sc_mem = dev<unsigned char>(sc_bytes);
    Scratch sc = scratch_in(sc_mem, sc_bytes, 16, sc_k, /*q8_parts=*/true, /*f32_rows=*/false, 0);

    DenseCpuMlpScratch cpu_sc;
    const DenseCpuMlpLayer cpu_stacked = dense_cpu_mlp_layer(H, I, raw_gu.data(), nullptr, raw_down.data());
    const DenseCpuMlpLayer cpu_sep = dense_cpu_mlp_layer(H, I, raw_gate.data(), raw_up.data(), raw_down.data());
    const DenseCpuMlpLayer cpu_panels =
        dense_cpu_mlp_layer(H, I, raw_gu.data(), nullptr, raw_down.data(), DenseCpuMlpLayout::panels);

    KernelOptions opt = *TL.opt;
    opt.moe_situ = kSituExact;
    Launch L = TL;
    L.opt = &opt;
    L.scratch = &sc;

    for (bool post : {false, true}) {
      for (int R : {1, 4, 5, 8, 9, 16}) {  // 4 and 5: either side of kQ4KRowsSideBySide; 9: a second set of eight
        const size_t n = size_t(R) * size_t(H);
        std::vector<float> x_host(n);
        for (size_t i = 0; i < n; ++i) x_host[i] = float(x0[i]);
        CK(cuda_copy(d_x_fused, x_host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_x_unfused, x_host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(d_x_cpu, x_host.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        // 1. GPU fused path (RoundGlu when eligible, else swiglu_split, exact=true).
        rmsnorm_split(d_x_fused, H, d_norm_w, 0.f, 1e-6f, R, H, L, true);
        if (gemm_blocks_round_glu_takes(&w_gu_stacked, 1, R, I, L)) {
          saw_round_glu = true;
          const RoundGlu glu{d_proj, 2 * I, I, FLYX_MOE_SWIGLU, true};
          Launch gu = L;
          gu.glu = &glu;
          gemm_blocks_staged(w_gu_stacked, H, d_proj, 2 * I, R, false, gu);
          const Scratch act_q8 = glu_inputs(*L.scratch);
          Launch dn = L;
          dn.scratch = &act_q8;
          gemm_blocks_staged(w_down, I, post ? d_h : d_x_fused, H, R, !post, dn);
        } else {
          saw_swiglu_split = true;
          gemm_blocks_staged(w_gu_stacked, H, d_proj, 2 * I, R, false, L);
          swiglu_split(d_proj, 2 * I, I, R, L, true, nullptr, {}, FLYX_MOE_SWIGLU, true);
          gemm_blocks_staged(w_down, I, post ? d_h : d_x_fused, H, R, !post, L);
        }
        if (post) norm_add(d_x_fused, H, d_h, H, d_post_w, 0.f, 1e-6f, d_out_scale, R, H, L.st);

        // 2. GPU unfused path (fusion=0, separate gate/up, exact=true).
        rmsnorm(d_x_unfused, H, d_norm_w, 0.f, 1e-6f, d_h, H, R, H, L.st);
        blocks_stage(d_h, H, H, R, L, true);
        gemm_blocks_staged(w_gate, H, d_proj, 2 * I, R, false, L);
        gemm_blocks_staged(w_up, H, d_proj + I, 2 * I, R, false, L);
        swiglu(d_proj, 2 * I, I, d_act, I, R, L.st, FLYX_MOE_SWIGLU, true);
        blocks_stage(d_act, I, I, R, L, true);
        gemm_blocks_staged(w_down, I, post ? d_h : d_x_unfused, H, R, !post, L);
        if (post) norm_add(d_x_unfused, H, d_h, H, d_post_w, 0.f, 1e-6f, d_out_scale, R, H, L.st);

        // 3. CPU dense Q4_K MLP hybrid path (GPU rmsnorm -> CPU dense_cpu_mlp_run -> GPU norm_add / residual_add).
        rmsnorm(d_x_cpu, H, d_norm_w, 0.f, 1e-6f, d_h, H, R, H, L.st);
        CK(cudaStreamSynchronize(L.st));
        const auto h_in = fetch(d_h, n);
        std::vector<float> h_out_stacked(n, 0.f), h_out_sep(n, 0.f), h_out_panels(n, 0.f);
        dense_cpu_mlp_run(cpu_stacked, h_in.data(), H, R, h_out_stacked.data(), H, cpu_sc, nullptr,
                          Q4KPanelIsa::auto_best);
        dense_cpu_mlp_run(cpu_sep, h_in.data(), H, R, h_out_sep.data(), H, cpu_sc, nullptr, Q4KPanelIsa::auto_best);
        dense_cpu_mlp_run(cpu_panels, h_in.data(), H, R, h_out_panels.data(), H, cpu_sc, nullptr,
                          Q4KPanelIsa::auto_best);
        CK(cuda_copy_async(d_h, h_out_stacked.data(), n * sizeof(float), cudaMemcpyHostToDevice, L.st));
        if (post) norm_add(d_x_cpu, H, d_h, H, d_post_w, 0.f, 1e-6f, d_out_scale, R, H, L.st);
        else vision_residual_add(d_x_cpu, d_h, nullptr, R, H, L.st);
        CK(cudaStreamSynchronize(L.st));

        const auto got_fused = fetch(d_x_fused, n);
        const auto got_unfused = fetch(d_x_unfused, n);
        const auto got_cpu = fetch(d_x_cpu, n);
        const bool eq_fused = std::memcmp(got_cpu.data(), got_fused.data(), n * sizeof(float)) == 0;
        const bool eq_unfused = std::memcmp(got_cpu.data(), got_unfused.data(), n * sizeof(float)) == 0;
        const bool eq_sep = std::memcmp(h_out_stacked.data(), h_out_sep.data(), n * sizeof(float)) == 0;
        const bool eq_panels = std::memcmp(h_out_stacked.data(), h_out_panels.data(), n * sizeof(float)) == 0;
        check(eq_fused && eq_unfused && eq_sep && eq_panels,
              std::string("dense CPU Q4_K MLP, read in place and from panels, 0-ULP vs GPU mlp_block (I=") +
                  std::to_string(I) + ", R=" + std::to_string(R) + (post ? ", post_norm+scale)" : ", plain residual)"));
      }
    }

    for (const BlockMat& bm : {w_gu_stacked, w_gate, w_up, w_down}) {
      CK(cudaFree(const_cast<uint8_t*>(bm.data)));
      if (bm.scales) CK(cudaFree(const_cast<uint16_t*>(bm.scales)));
    }
    for (void* p : std::initializer_list<void*>{d_norm_w, d_post_w, d_out_scale, d_x_fused, d_x_unfused, d_x_cpu, d_h,
                                                d_proj, d_act, sc_mem})
      CK(cudaFree(p));
  }
  // No I up to 16384 takes RoundGlu (the GPU's rules keep a Q4_K MLP's gate|up off it): the fused path it would test
  // never runs a Q4_K MLP here, so swiglu_split alone is asked for.
  if (!wide_i) std::printf("  note: no Q4_K gate|up of I 4096..16384 takes RoundGlu on this GPU\n");
  check(saw_swiglu_split && (saw_round_glu || !wide_i),
        "dense CPU Q4_K MLP GPU test exercised both fused RoundGlu and swiglu_split paths (RoundGlu from I=" +
            std::to_string(wide_i) + ")");
}

}  // namespace flyx::optest
