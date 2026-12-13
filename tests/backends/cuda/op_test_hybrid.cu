// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' fast whole-expert CPU path (the pool's float dots on dequantized inputs, Gate 4)
// against the rounds' GPU kernels: within accumulation-order tolerance where the CPU takes Q8_0/NVFP4 visits, the
// GPU's own bits where visits stay on it (other block types, refused, late, busy or held); the mailbox's
// slot-reuse, timeout and preemption-safety behavior unchanged.
#include "tests/backends/cuda/op_test.cuh"

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/runtime/offload/cold_driver.h"
#include "backends/cuda/runtime/offload/cold_work_executor.h"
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
  CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

void check(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

// FLYX_DT_NVFP4: NVFP4 experts under the vector rounds (float32 inputs); FLYX_DT_GGML_NVFP4: the same planes under the
// q8 rounds (8-bit inputs).
bool nvfp4_planes(int dtype) { return dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4; }
const char* type_name(int dtype) {
  return dtype == FLYX_DT_NVFP4 ? "NVFP4" : dtype == FLYX_DT_GGML_NVFP4 ? "NVFP4 q8" : block_type(dtype).name;
}

// Whether the pool takes this visit's gate|up (mirroring HybridPool::start): all 9 hybrid block types in aligned
// whole blocks within the mailbox bound; every other visit stays on the GPU (refused).
bool pool_takes_gate_up(int dtype, int K) {
  const int align = cold_split_block_align(dtype);
  return align > 0 && K > 0 && K % align == 0 && K <= kColdSplitMaxK;
}
bool pool_takes_down(int dtype, int I) {
  const int align = cold_split_block_align(dtype);
  return !cold_split_f32_input(dtype) && cold_hybrid_down_type(dtype) && align > 0 && I > 0 && I % align == 0 &&
         I <= kColdSplitMaxK;
}
// Higham's binary32 dot-product error factor gamma_n = n * u / (1 - n * u), u = 2^-24.
double f32_gamma(int n) {
  const double nu = double(std::max(1, n)) * std::ldexp(1.0, -24);
  return nu / (1.0 - nu);
}

// Decode one split-plane weight row (any of the 9 hybrid block types) into exact float64 weights `w[0..K)` and
// per-term magnitude `w_abs[0..K)` (for Q4_K, |d*sc*q| + |dmin*m| bounds both fused and separate-min evaluations;
// for all other types, |w[k]|).
void decode_split_row_f64(int dtype, const uint8_t* payload_row, const void* scales_row, int K,
                          double* w, double* w_abs, std::vector<uint8_t>& file_buf) {
  if (nvfp4_planes(dtype)) {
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

// Float32 inputs reconstructed in exact float64 (matching what `up(xs)` uploaded to device).
std::vector<double> f32_inputs_f64(const Vec& xs, int R, int ldx, int K) {
  std::vector<double> out(size_t(R) * size_t(K));
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < K; ++k) out[size_t(r) * size_t(K) + size_t(k)] = double(float(xs[size_t(r) * size_t(ldx) + size_t(k)]));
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
  if (nvfp4_planes(dtype)) {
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
      CK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(ds, sc.data(), sc.size(), cudaMemcpyHostToDevice));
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

// The rounds whose gate|up the CPU's reproduces, which the GPU's side of a test runs: NVFP4's vector kernels
// (moe_nvfp4_rounds=vec; the default rounds take the tensor cores, whose order the CPU cannot follow) or its q8 rounds
// (FLYX_DT_GGML_NVFP4), the dp4a tile on 8-bit inputs for the GGML block types (any rounds).
Launch paired_rounds(int dtype, KernelOptions* storage) {
  *storage = opts(TL);
  if (dtype == FLYX_DT_NVFP4) storage->moe_nvfp4_rounds = kNvfp4RoundsVec;
  if (dtype == FLYX_DT_GGML_NVFP4) storage->moe_nvfp4_rounds = kNvfp4RoundsQ8;
  Launch L = TL;
  L.opt = storage;
  return L;
}

void hybrid_case(int dtype, int K, int I, int R, bool gains) {
  // The workers' fast dots (cold_split_f32_dot over split planes) against the rounds' q8 GPU kernels: within
  // accumulation-order tolerance (Gate 4), for the q8-input hybrid block types in aligned whole blocks.
  const int align = cold_split_block_align(dtype);
  if (!cold_split_dot_type(dtype) || cold_split_f32_input(dtype) || align <= 0 || K % align != 0) return;
  constexpr int E = 5, top_k = 2;
  const int N = 2 * I, ldx = K + 7, ld = N + 3, M = R * top_k, units = K / 32;
  seed("hybrid_gate_up", dtype * 131 + K + 7 * I + R);
  std::vector<int> ids(static_cast<size_t>(M), 0);
  for (int p = 0; p < M; ++p) ids[size_t(p)] = int(rng() % E);
  int* eidx = dev<int>(ids.size());
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  // Dequantized staged inputs, as the pool's workers read them.
  std::vector<float> in(size_t(R) * K);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < K; ++i) in[size_t(r) * K + i] = float(q8[size_t(r) * K + i]) * q8d[size_t(r) * units + i / 32];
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
    for (int e = 0; e < E; ++e) {
      // An expert's pairs as one job (its rows' inputs and outputs by index), the way a round's are.
      std::vector<int> x_rows, out_rows;
      for (int p = 0; p < M; ++p)
        if (ids[size_t(p)] == e) x_rows.push_back(p / top_k), out_rows.push_back(p);
      if (x_rows.empty()) continue;
      // Two column ranges, as two workers take them.
      for (int half = 0; half < 2; ++half) {
        const int c0 = half ? N / 3 : 0, c1 = half ? N : N / 3;
        for (size_t r = 0; r < x_rows.size(); ++r)
          for (int c = c0; c < c1; ++c)
            cpu[size_t(out_rows[r]) * ld + c] =
                gain[size_t(e)] *
                cold_split_f32_dot(dtype, payload.data() + size_t(e) * expert_payload + size_t(c) * p_row,
                              scales.data() + size_t(e) * expert_scales + size_t(c) * s_row,
                              in.data() + size_t(x_rows[r]) * K, K, tmp.data(), isa);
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
    check(close == total, label + " (" + std::to_string(close) + " / " + std::to_string(total) + ")");
  }
  for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              out})
    if (p) CK(cudaFree(p));
  free_experts(experts);
}

// A round's GPU side with the CPU's workers (hybrid.cu, hybrid_pool.cpp) against the round's own gate|up GEMM: the
// experts' pages are host memory, hybrid_publish hands the workers half the candidates, the GEMM takes the other
// pairs, and hybrid_wait and hybrid_finish land the CPU's; the activations (fused) or the raw rows bit for bit, for
// every way the CPU's part can end: answered in time; refused (pages not marked readable); late (no worker serves the
// mailbox: the wait runs out and the GPU computes them); busy (a generation still unanswered: the GPU takes them all);
// and two mailboxes on two streams the same workers serve at once.  Wrap and wrap refused: answered and refused at the
// generation after 0x7fffffff (a sequence's 2^31st visit), which wraps to 1: unmasked it was 0x80000000, its own refusal
// (gen | kHybridRefused), and a refused visit then read as answered and landed the mailbox's old sums.
// Held: the online bias at -kHybridMaxJobs, so the CPU takes none of the visit (the GPU computes every pair).
enum class HybridMode { in_time, refused, late, busy, two, wrap, wrap_refused, held };

struct HybridBox {
  HybridMailbox* box = nullptr;
  HybridVisit* visit = nullptr;
  int* ids = nullptr;
  float* out = nullptr;
  MoeScratch sc{};  // the staged inputs shared, the grouping its own (two streams at once)
};

// A round's visit of R rows over E experts (top_k a row, K inputs, I SiTU columns): by default a small one; the
// Inkling-2 shape (K = 2304, I = 1152, top-8) too, whose GEMMs take the variants that shape takes.
struct HybridRoundShape {
  int E = 8, top_k = 2, K = 512, I = 64;
  int threads = 2, rounds = 1;  // the pool's workers; the rounds run one after the other, each checked
};

void hybrid_round_case(int dtype, int R, bool fused, HybridMode mode, HybridRoundShape shape = {}) {
  const int E = shape.E, top_k = shape.top_k, K = shape.K, I = shape.I, N = 2 * I;
  const int M = R * top_k, ldx = K, ld = fused ? I : N, N_work = fused ? I : N;
  const bool f32 = cold_split_f32_input(dtype);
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
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  if (!f32) moe_stage_q8(x, ldx, K, R, sc, moe_q8_mins(w), TL.st);
  moe_gate_up(x, ldx, w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, fused, want_d, ld, &sc, paired, !f32);
  CK(cudaDeviceSynchronize());
  const auto want = fetch(want_d, size_t(M) * ld);
  const bool mode_answered =
      (mode == HybridMode::in_time || mode == HybridMode::two || mode == HybridMode::wrap) && cpu_takes;
  std::vector<RefVal> gu_ref;
  if (mode_answered) {
    const auto x_f64 = f32 ? f32_inputs_f64(xs, R, ldx, K)
                           : q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
    const SplitHostExperts h_gate{dtype, experts.payload, static_cast<const uint8_t*>(experts.scales),
                                  experts.payload_bytes / E, experts.scale_bytes / E, gains.data()};
    gu_ref = compute_gate_up_ref(h_gate, nullptr, x_f64, ids, E, top_k, I, K, fused, beta, lb);
  }

  const size_t payload_bytes = experts.payload_bytes, scale_bytes = experts.scale_bytes;
  HybridPool pool(shape.threads, cold_fast_isa());
  uint8_t* held_host = nullptr;  // held: the online share, in mapped host memory as the pool keeps it
  const volatile uint8_t* held_share = nullptr;
  if (mode == HybridMode::held) {
    CK(cudaHostAlloc(reinterpret_cast<void**>(&held_host), kHybridSlots, cudaHostAllocMapped));
    std::memset(held_host, 255, kHybridSlots);
    held_host[3] = 0;
    void* device = nullptr;
    CK(cudaHostGetDevicePointer(&device, held_host, 0));
    held_share = static_cast<const volatile uint8_t*>(device);
  }
  constexpr size_t kPage = 4096;
  for (auto [base, bytes] : {std::pair{experts.payload, payload_bytes},
                             std::pair{static_cast<const uint8_t*>(experts.scales), scale_bytes}}) {
    const size_t pages = (bytes + kPage - 1) / kPage;
    pool.add_plane(base, pages, kPage);
    for (size_t p = 0; p < pages; ++p)
      pool.set_readable(base, p, mode != HybridMode::refused && mode != HybridMode::wrap_refused);
  }
  uint8_t* cpu_ok = dev<uint8_t>(E);
  CK(cudaMemset(cpu_ok, 1, E));
  HybridMailbox layout{};
  const size_t box_bytes = hybrid_mailbox_layout(K, N, &layout);
  const int boxes = mode == HybridMode::two ? 2 : 1;
  std::vector<HybridBox> hb(static_cast<size_t>(boxes));
  std::vector<cudaStream_t> streams(size_t(boxes), TL.st);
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
      CK(cudaMemcpy(&hb[size_t(i)].visit->gen, &last, sizeof(last), cudaMemcpyHostToDevice));
    }
    if (mode != HybridMode::late) pool.add(box);
    if (mode == HybridMode::busy) {
      const uint32_t gen = 5;
      CK(cudaMemcpy(&hb[size_t(i)].visit->gen, &gen, sizeof(gen), cudaMemcpyHostToDevice));
    }
    if (mode == HybridMode::two) CK(cudaStreamCreateWithFlags(&streams[size_t(i)], cudaStreamNonBlocking));
  }
  // The setup's memsets and copies ran on the legacy stream, which two mailboxes' non-blocking streams do not wait
  // for: a busy device could otherwise clear a visit's count or its outputs after the round wrote them.
  CK(cudaDeviceSynchronize());
  for (int round = 0; round < shape.rounds; ++round) {
  if (round)
    for (int i = 0; i < boxes; ++i) CK(cudaMemset(hb[size_t(i)].out, 0xff, size_t(M) * ld * sizeof(float)));
  CK(cudaDeviceSynchronize());
  pool.wake();
  const int wait_us = mode == HybridMode::late ? 300 : 200000;
  for (int i = 0; i < boxes; ++i) {
    const HybridBox& b = hb[size_t(i)];
    Launch L = paired;
    L.st = streams[size_t(i)];
    HybridPublish a;
    a.slots = eidx;
    a.ids = eidx;
    a.rows = R;
    a.top_k = top_k;
    a.experts = E;
    a.cpu_ok = cpu_ok;
    a.take = hybrid_share_take(500);
    if (mode == HybridMode::held) {
      a.share = held_share;
      a.slot = 3;
    }
    if (f32) {
      a.xf = x;
    } else {
      a.q8_a = sc.q8_a;
      a.q8_d = sc.q8_d;
    }
    a.K = K;
    a.N = N;
    a.dtype = dtype;
    a.payload = experts.payload;
    a.scales = experts.scales;
    a.expert_payload = payload_bytes / E;
    a.expert_scales = scale_bytes / E;
    a.gains = rs;
    a.box = b.box;
    a.box_K = layout.K_max;
    a.box_N = layout.N_max;
    a.visit = b.visit;
    a.ids_out = b.ids;
    hybrid_publish(a, L.st);
    moe_bank_gate_up(x, ldx, w, b.ids, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, fused, b.out, ld, &b.sc, L,
                     !f32, nullptr, R > 1 ? BankRange{0, E} : BankRange{});
    hybrid_wait(b.box, b.visit, wait_us, L.st);
    HybridFinish f;
    f.box = b.box;
    f.visit = b.visit;
    if (f32) {
      f.xf = x;
      f.W = w.q;
      f.S = w.s;
    } else {
      const ExpertMat blocks = nvfp4_q8_view(w);  // NVFP4's planes as the q8 rounds' blocks; GGML ones as they are
      f.q8_a = sc.q8_a;
      f.q8_d = sc.q8_d;
      f.q8_s = sc.q8_s;
      f.W = blocks.blk.data;
      f.D = blocks.blk.scales;
    }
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
  const char* names[] = {"in time", "refused", "late", "busy", "two mailboxes", "wrap", "wrap refused", "held"};
  for (int i = 0; i < boxes; ++i) {
    const auto got = fetch(hb[size_t(i)].out, size_t(M) * ld);
    HybridVisit v{};
    CK(cudaMemcpy(&v, hb[size_t(i)].visit, sizeof(v), cudaMemcpyDeviceToHost));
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
    const bool state = (mode == HybridMode::busy || mode == HybridMode::held ? !handed
                        : answered                                         ? handed && !v.late
                                                                           : handed && v.late) &&
                       (!(mode == HybridMode::wrap || mode == HybridMode::wrap_refused) || v.gen == 1) &&
                       // the wait recorded for the CPU's online take: this generation, waited for or not
                       (!handed || hb[size_t(i)].box->waited_gen == v.gen) &&
                       (!handed || v.late == (hb[size_t(i)].box->waited_ns == kHybridWaitedLate)) &&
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
  for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                              want_d, cpu_ok})
    if (p) CK(cudaFree(p));
  if (held_host) CK(cudaFreeHost(held_host));
  free_experts(experts);
}

// The workers stay awake kAwakeMs past the last visit they started, not only past the round's launch: visits rung
// every 15 ms for longer than that (a round of a narrow link's: 130 ms at width 3) are each answered at once.  With
// the window from the launch alone the workers slept from 50 ms on, and a visit then waited for the workers' next
// look (200 ms) while the GPU gave up on it (a session's last visits of every round, late).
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
  const auto t0 = clock::now();
  pool.wake();
  double worst_ms = 0;
  bool answered = true;
  for (uint32_t gen = 1; gen <= 8; ++gen) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    std::atomic_thread_fence(std::memory_order_release);
    const auto rung = clock::now();
    box->doorbell = gen;
    while ((box->ticket & ~kHybridRefused) != gen && clock::now() - rung < std::chrono::milliseconds(100))
      std::this_thread::yield();
    answered &= box->ticket == gen;
    worst_ms = std::max(worst_ms, std::chrono::duration<double, std::milli>(clock::now() - rung).count());
  }
  const double span_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  pool.remove(box);
  ::operator delete(mem, std::align_val_t(64));
  check(answered && worst_ms < 40 && span_ms > 2 * HybridPool::kAwakeMs,
        "hybrid workers: visits every 15 ms over " + std::to_string(int(span_ms)) +
            " ms answered, the slowest in " + std::to_string(worst_ms) + " ms (awake past the last visit)");
}

// Rounds longer than kAwakeMs (a narrow link's): launches 120 ms apart, then one visit 100 ms after the last launch,
// past kAwakeMs from it and from any visit, is answered at once: the launch keeps the workers watching for twice the
// rounds' length.  Before, the lead was asleep by then and answered only at its sleep's end, 150 ms later.
// A live plan's restart of the online take (HybridPool::restart, plan_apply): every slot at the start share within the
// ceiling asked (never above the load's), the arm's revision moved (an observation from before is discarded), and a
// per-token controller restarted at zero on its plain rounds; nothing to restart without an online take.
void hybrid_restart_case() {
  bool ok = true;
  {
    HybridPool idle(1, cold_fast_isa());
    ok &= !idle.tuned() && !idle.restart(0, -1);
  }
  for (bool per_token : {false, true}) {
    HybridPool pool(1, cold_fast_isa());
    std::vector<uint8_t> shares(kHybridSlots, 0);
    pool.tune(shares.data(), 128, 160, per_token, false);
    auto all = [&](int v) { return std::all_of(shares.begin(), shares.end(), [&](uint8_t s) { return s == v; }); };
    const uint64_t r0 = pool.revision(1), w0 = pool.revision(64);
    ok &= pool.tuned() && pool.ceiling() == 160 && all(128) && !HybridPool::plain_arm(r0);
    ok &= pool.restart(0, -1) && all(0) && pool.revision(1) != r0 && pool.revision(64) != w0 &&
          HybridPool::plain_arm(pool.revision(1)) == per_token && pool.tune_stats().cap == (per_token ? 0 : 160);
    ok &= pool.restart(255, -1) && all(160) && !HybridPool::plain_arm(pool.revision(1));
    ok &= pool.restart(64, 100) && all(64) && pool.tune_stats().cap == 100;
    ok &= pool.restart(-1, -1) && all(128) && pool.tune_stats().cap == 160;
  }
  // A prior (seed): a measured slot keeps its share; an unmeasured one takes the seed, at least the probe step and at
  // most the ceiling.
  {
    HybridTuner t(128, 160);
    int share = 0;
    t.measured(0, 0, 1000000, &share);  // slot 0 answered in time: measured
    const int learned = t.share(0);
    t.seed(0);
    ok &= t.share(0) == learned && t.share(2) == HybridTuner::kStep;
    t.seed(255);
    ok &= t.share(0) == learned && t.share(2) == 160;
    HybridPool pool(1, cold_fast_isa());
    std::vector<uint8_t> shares(kHybridSlots, 0);
    ok &= !pool.seed(64);
    pool.tune(shares.data(), 128, 160, false, false);
    const uint64_t r0 = pool.revision(1);
    ok &= pool.seed(64) && shares[3] == 64 && pool.revision(1) != r0;
  }
  // Dual-mode live restart: restart(..., mode) overrides a previously settled mode_decided_ and rejects invalid modes.
  {
    HybridPool pool(1, cold_fast_isa());
    std::vector<uint8_t> shares(kHybridSlots, 0);
    pool.tune(shares.data(), 128, 160, true, false, false, true);
    ok &= pool.modes() == ((1 << 1) | (1 << 2)) && !pool.down_mode(1) && !pool.down_mode(kHybridTakeWideRows);
    ok &= !pool.restart(64, 100, 3) && !pool.restart(64, 100, -1);
    ok &= pool.restart(64, 100, 2) && pool.down_mode(1) && pool.down_mode(kHybridTakeWideRows);
    // Drive observations until a mode trial starts or settles; restart(..., 1) must still switch back to gate|up.
    for (int i = 0; i < 400; ++i) {
      const uint64_t rev = pool.revision(1);
      const bool whole = HybridPool::down_arm(rev);
      pool.completed(1, 1, whole ? 9000000LL : 11000000LL, rev);
    }
    ok &= pool.restart(64, 100, 1) && !pool.down_mode(1) && !pool.down_mode(kHybridTakeWideRows);
    ok &= pool.restart(64, 100, 2) && pool.down_mode(1) && pool.down_mode(kHybridTakeWideRows);
    // Single-mode pool rejects the unsupported mode on restart.
    HybridPool single(1, cold_fast_isa());
    single.tune(shares.data(), 128, 160, false, false, false, false);
    ok &= single.modes() == (1 << 1) && !single.restart(64, 100, 2) && single.restart(64, 100, 1);
  }
  check(ok, "hybrid restart and seed: a restart starts at the share asked within the load's ceiling, its arm's "
            "revision moves, a per-token controller at zero runs plain rounds, dual-mode restart switches mode priors "
            "past settlement, and invalid modes are refused; a seed sets only unmeasured slots, at least the probe "
            "step; neither without an online take");
}

// K5's two modes, chosen by the take with the share (HybridTuner::set_modes), each run started by a prior in the worse
// mode: where whole pairs make the rounds 10% shorter the controller moves to them and keeps them; where they make them
// 10% longer it moves to gate|up and keeps it, its mode trials growing rarer.  Either way the trials stay within the exploration budget, and a prior (seed_mode) moves the
// mode only before a mode trial has decided.  Both per token and per round (the online share).
void hybrid_mode_tuner_case() {
  bool ok = true;
  std::string detail;
  for (bool per_token : {true, false})
    for (bool faster : {true, false}) {
      HybridTuner t(160, 160, per_token, false);
      t.set_modes(true, false);
      t.seed_mode(!faster);  // a prior: the worse mode first
      const bool seeded = t.whole_pair() == !faster;
      int share = 0;
      int64_t elapsed = 0, extra = 0;
      for (int i = 0; i < 20000; ++i) {
        t.measured(0, 0, i * 10000000LL, &share);
        const bool whole = t.whole_pair();
        const int64_t ns = whole ? (faster ? 9000000 : 11000000) : 10000000;
        elapsed += ns;
        extra += ns - (faster ? 9000000 : 10000000);  // beyond the better mode's rounds
        t.round(ns, 1);
      }
      const auto& s = t.stats();
      const bool chose = t.whole_pair() == faster && s.mode_trials >= 1 && s.mode_moves >= 1;
      t.seed_mode(!t.whole_pair());  // a prior after a decision: ignored
      const bool kept = t.whole_pair() == faster;
      // The rounds spent beyond the better mode's: the trials' share (and the seeded start's, before the first trial).
      const double spent = double(extra) / double(elapsed);
      ok &= seeded && chose && kept && (!per_token || spent < 0.02);
      detail += std::string(per_token ? " per token" : " per round") + (faster ? ", whole faster: " : ", whole slower: ") +
                std::to_string(s.mode_trials) + " trials, " + std::to_string(s.mode_moves) + " moves, " +
                std::to_string(100 * spent).substr(0, 4) + "% spent;";
    }
  {
    // The other mode's graph captured on a mode trial's first switch (5 ms, its round that much longer, the budget spent
    // early in a load): that pair is not counted and the trial still reaches its verdict, moving at the first trial.
    HybridTuner c(160, 160, true, false);
    c.set_modes(true, false);
    int share = 0;
    bool was_whole = false, recaptured = false;
    for (int i = 0; i < 4000 && !c.stats().mode_moves; ++i) {
      c.measured(0, 0, i * 10000000LL, &share);
      const bool whole = c.whole_pair();
      int64_t ns = whole ? 9000000 : 10000000;
      if (whole && !was_whole && !recaptured) {
        recaptured = true;
        c.captured(5000000, false);
        ns += 5000000;
      }
      was_whole = whole;
      c.round(ns, 1);
    }
    const auto& s = c.stats();
    const bool first = recaptured && s.mode_moves == 1 && s.mode_trials == 1 && c.whole_pair();
    ok &= first;
    detail += std::string(" recaptured on the first switch: ") + std::to_string(s.mode_trials) + " trials, " +
              std::to_string(s.mode_moves) + " moves, last " + std::to_string(s.mode_pairs) + " pairs;";
  }
  {
    // Each mode at its own cap: whole pairs (the CPU's larger part a visit) settle lower, where gate|up ties with them,
    // while gate|up at the ceiling is 7% faster.  Whole pairs alone first (their cap's search), then both modes open:
    // the mode trial runs gate|up at the ceiling (it has no cap of its own yet) and the take moves there.
    auto ms = [](bool whole, int cap) {
      if (cap == 0) return 12.0;
      return whole ? (cap > 128 ? 10.0 + (cap - 128) / 127.0 : 10.0 + (128 - cap) / 64.0) : 9.5 + (255 - cap) / 127.0;
    };
    HybridTuner m(255, 255, true, false);
    m.set_modes(false, true);
    int share = 0, i = 0;
    for (; i < 6000; ++i) {
      m.measured(0, 0, i * 10000000LL, &share);
      m.round(int64_t(1e6 * ms(m.whole_pair(), m.cap())), 1);
    }
    const int whole_cap = m.cap();
    m.set_modes(true, true);
    for (; i < 20000 && !m.stats().mode_moves; ++i) {
      m.measured(0, 0, i * 10000000LL, &share);
      m.round(int64_t(1e6 * ms(m.whole_pair(), m.cap())), 1);
    }
    const bool own_cap = whole_cap < 223 && m.stats().mode_moves == 1 && !m.whole_pair() && m.cap() == 255;
    ok &= own_cap;
    detail += " whole pairs settled at cap " + std::to_string(whole_cap) + ", then " +
              std::to_string(m.stats().mode_trials) + " mode trials, " + std::to_string(m.stats().mode_moves) +
              " moves, cap " + std::to_string(m.cap()) + (own_cap ? ";" : " (NOT ITS OWN CAP);");
  }
  {
    // A slot's take in each mode: slow whole-pair answers lower whole pairs' share alone; the gate|up arm's stays.
    HybridTuner u(160, 160, false, false);
    u.set_modes(true, false);
    int sh = 0;
    for (int i = 0; i < 4; ++i) u.measured(2, HybridTuner::kSlowNs + 1, i, &sh, 1);
    const bool gate_up_kept = u.share(2) == 160;
    u.seed_mode(true);
    ok &= gate_up_kept && u.share(2) == 160 - 4 * HybridTuner::kStep;
    detail += std::string(" per-mode shares ") + (gate_up_kept && u.share(2) == 160 - 4 * HybridTuner::kStep ? "kept apart;" : "MIXED;");
  }
  check(ok, "hybrid mode tuner: the take moves to the mode whose rounds are shorter and keeps it, a prior moves it only "
            "before a mode trial decides, trials within budget:" + detail);
}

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
  for (int launch = 0; launch < 3; ++launch) {
    if (launch) std::this_thread::sleep_for(std::chrono::milliseconds(120));
    pool.wake();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::atomic_thread_fence(std::memory_order_release);
  const auto rung = clock::now();
  box->doorbell = 1;
  while ((box->ticket & ~kHybridRefused) != 1 && clock::now() - rung < std::chrono::milliseconds(400))
    std::this_thread::yield();
  const double ms = std::chrono::duration<double, std::milli>(clock::now() - rung).count();
  const bool answered = box->ticket == 1;
  pool.remove(box);
  ::operator delete(mem, std::align_val_t(64));
  check(answered && ms < 40, "hybrid workers: rounds of 120 ms, a visit 100 ms after a launch answered in " +
                                 std::to_string(ms) + " ms (awake for the rounds' length)");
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
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired, true);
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
  CK(cudaMemset(cpu_ok, 1, E));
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
  pub.ids = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.take = hybrid_share_take(500);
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
        moe_bank_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc,
                         paired, true, nullptr, every);
    moe_bank_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired, nullptr, grouped,
                  {every, true});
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
    pub.take = hybrid_share_take(1000);
    // Rounded Q8_0 replay fixture (ns), independent of live clocks. Exercise strong asymmetric DDR contention.
    pub.split = {158000, 180000, 495000, 181000, 11000, 2000, 71000, 45000, 170, 35000};
  }
  if (sweep) {
    const auto policy = pub.split;
    for (int k = 0; k <= kHybridMaxJobs + 1; ++k) {
      pub.split = k > kHybridMaxJobs ? policy : flyx_cold_split{};
      for (int j = 0; j < kHybridTakeEntries; ++j) pub.take.k[j] = uint8_t(std::min({j, k, kHybridMaxJobs}));
      std::vector<double> samples;
      for (int rep = -3; rep < 21; ++rep) {
        auto start = std::chrono::steady_clock::now();
        moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
        if (k == 0) {
          moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc,
                      paired, true);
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
  }
  run();
  CK(cudaDeviceSynchronize());

  const auto got_slots = fetch(sc.down_buf, size_t(M) * H);
  const auto got_out = fetch(got_out_d, size_t(R) * H);
  const auto got_ids = fetch(ids_out, ids.size());
  const auto got_visit = fetch(visit, 1)[0];
  if (adaptive) {
    std::vector<int> unique;
    for (int e : ids)
      if (std::find(unique.begin(), unique.end(), e) == unique.end()) unique.push_back(e);
    const auto count = [&](int e) { return int(std::count(ids.begin(), ids.end(), e)); };
    std::stable_sort(unique.begin(), unique.end(), [&](int a, int b) { return count(a) < count(b); });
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
    const bool need_f32_down = (dtype == FLYX_DT_GGML_Q4_K);
    const auto x_f64 = q8_inputs_f64(x_q8_a, x_q8_d, R, K);
    const SplitHostExperts h_gate{dtype, gate.payload, static_cast<const uint8_t*>(gate.scales),
                                  gate.payload_bytes / E, gate.scale_bytes / E, g_gains.data()};
    const SplitHostExperts h_down{dtype, down.payload, static_cast<const uint8_t*>(down.scales),
                                  down.payload_bytes / E, down.scale_bytes / E, d_gains.data()};
    const auto refs =
        compute_whole_expert_ref(h_gate, nullptr, h_down, x_f64, ids, E, top_k, H, I, K, beta, lb, need_f32_down);
    std::vector<uint8_t> pair_f32(size_t(M), 0);
    for (int p = 0; p < M; ++p) pair_f32[size_t(p)] = (need_f32_down && got_ids[size_t(p)] < 0) ? 1 : 0;
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got_ids[size_t(p)] >= 0;
      const auto& slot_vec = pair_f32[size_t(p)] ? refs.slots_f32 : refs.slots_q8;
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(p) * H + h;
        const RefVal& rv = slot_vec[i];
        const bool ok_gpu = !gpu_pair || got_slots[i] == want_slots[i];
        same_slots += ok_gpu && std::fabs(double(got_slots[i]) - rv.val) <= rv.tol;
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(r) * H + h;
        const RefVal rv = combine_weighted_ref(refs, pair_f32, ew_h, r, top_k, H, h);
        same_out += std::fabs(double(got_out[i]) - rv.val) <= rv.tol;
      }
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

// Separate gate/up hybrid round (expert_hybrid=1): matching (NVFP4 q8, NVFP4 vec, Q8_0, IQ3_XXS) and mixed
// (Q8_0 gate + IQ3_XXS up) layouts, fused (matching q8) and unfused (col_off = 0 and I), in-time and late fallback.
void hybrid_separate_round_case(int gate_dtype, int up_dtype, int R, bool fused, bool late) {
  const int E = 8, top_k = 4, K = 512, I = 128, N = 2 * I, M = R * top_k;
  const bool f32 = gate_dtype == FLYX_DT_NVFP4;
  const bool can_fuse = fused && !f32 && gate_dtype == up_dtype;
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
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  if (!f32) moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w) || moe_q8_mins(up_e.w), TL.st);
  if (can_fuse) {
    moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, true, want_d, ld, &sc, paired, true, nullptr, nullptr,
                &up_e.w);
  } else {
    moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, false, want_d, ld, &sc, paired, !f32);
    moe_gate_up(x, K, up_e.w, eidx, R, top_k, I, K, MoeAct{}, false, want_d + I, ld, &sc, paired, !f32);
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
  CK(cudaMemset(cpu_ok, 1, E));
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
  pub.ids = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.take = hybrid_share_take(500);
  if (f32) {
    pub.xf = x;
  } else {
    pub.q8_a = sc.q8_a;
    pub.q8_d = sc.q8_d;
  }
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
    moe_bank_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, true, got_d, ld, &sc, paired, true, nullptr,
                     every, nullptr, &up_e.w);
  } else {
    moe_bank_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, false, got_d, ld, &sc, paired, !f32, nullptr,
                     every);
    moe_bank_gate_up(x, K, up_e.w, ids_out, R, top_k, I, K, MoeAct{}, false, got_d + I, ld, &sc, paired, !f32, nullptr,
                     every);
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
      HybridFinish fin;
      fin.box = box;
      fin.visit = visit;
      if (f32) {
        fin.xf = x;
        fin.W = t.w.q;
        fin.S = t.w.s;
      } else {
        const ExpertMat b = nvfp4_q8_view(t.w);
        fin.q8_a = sc.q8_a;
        fin.q8_d = sc.q8_d;
        fin.q8_s = sc.q8_s;
        fin.W = b.blk.data;
        fin.D = b.blk.scales;
      }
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
  // Both halves aligned in whole blocks and matching input kind (q8 vs f32); else refused.
  const bool takes = pool_takes_gate_up(gate_dtype, K) && pool_takes_gate_up(up_dtype, K) &&
                     cold_split_f32_input(gate_dtype) == cold_split_f32_input(up_dtype);
  const bool expected_late = late || !takes;
  size_t same = 0;
  if (expected_late) {
    for (size_t i = 0; i < want.size(); ++i) same += (got[i] == want[i]);
  } else {
    const auto x_f64 = f32 ? f32_inputs_f64(xs, R, K, K)
                           : q8_inputs_f64(fetch(sc.q8_a, size_t(R) * K), fetch(sc.q8_d, size_t(R) * (K / 32)), R, K);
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

// Separate gate/up whole-expert hybrid round (expert_hybrid=2) against GPU-only exact-SiTU round: bit-identical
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
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{}, true, act, I, &sc, paired, true, nullptr, nullptr,
              &up_e.w);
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
  CK(cudaMemset(cpu_ok, 1, E));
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
  pub.ids = eidx;
  pub.rows = R;
  pub.top_k = top_k;
  pub.experts = E;
  pub.cpu_ok = cpu_ok;
  pub.take = hybrid_share_take(500);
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
  const int grouped = moe_bank_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{}, true, act, I, &sc, paired,
                                       true, nullptr, every, nullptr, &up_e.w);
  moe_bank_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired, nullptr, grouped,
                {every, true});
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
    const bool need_f32_down = (dtype == FLYX_DT_GGML_Q4_K);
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
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got_ids[size_t(p)] >= 0;
      const auto& slot_vec = pair_f32[size_t(p)] ? refs.slots_f32 : refs.slots_q8;
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(p) * H + h;
        const RefVal& rv = slot_vec[i];
        const bool ok_gpu = !gpu_pair || got_slots[i] == want_slots[i];
        same_slots += ok_gpu && std::fabs(double(got_slots[i]) - rv.val) <= rv.tol;
      }
    }
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < H; ++h) {
        const size_t i = size_t(r) * H + h;
        const RefVal rv = combine_weighted_ref(refs, pair_f32, ew_h, r, top_k, H, h);
        same_out += std::fabs(double(got_out[i]) - rv.val) <= rv.tol;
      }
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

void hybrid_pool_mode_case() {
  volatile uint8_t shares[kHybridSlots]{};
  HybridPool pool(2, cold_fast_isa());
  // Initially mode 1 on both row classes, plain_arm false before tune.
  bool ok = !pool.down_mode(1) && !pool.down_mode(kHybridTakeWideRows) && !HybridPool::plain_arm(pool.revision(1));
  // tune() with per_token + spin_first sets plain_arm=true and whole_pair=false on both row classes.
  pool.tune(shares, 128, 160, true, true, false);
  const uint64_t n0 = pool.revision(1), w0 = pool.revision(kHybridTakeWideRows);
  ok &= HybridPool::plain_arm(n0) && !HybridPool::down_arm(n0) && HybridPool::plain_arm(w0) && !HybridPool::down_arm(w0);
  // Setting narrow to whole-pair bumps only narrow's revision and preserves plain_arm; wide untouched.
  pool.set_mode(1, true);
  const uint64_t n1 = pool.revision(1), w1 = pool.revision(kHybridTakeWideRows);
  ok &= n1 != n0 && (n1 >> 2) == (n0 >> 2) + 1 && HybridPool::plain_arm(n1) && HybridPool::down_arm(n1) && w1 == w0;
  // Re-applying the same mode is a no-op (no spurious revision bump).
  pool.set_mode(1, true);
  ok &= pool.revision(1) == n1;
  // Setting wide independently bumps only wide's revision.
  pool.set_mode(kHybridTakeWideRows, true);
  const uint64_t w2 = pool.revision(kHybridTakeWideRows);
  ok &= w2 != w1 && (w2 >> 2) == (w1 >> 2) + 1 && HybridPool::plain_arm(w2) && HybridPool::down_arm(w2) &&
        pool.revision(1) == n1;
  // Re-tuning with whole_pair=true, spin_first=false sets down_arm=true and plain_arm=false cleanly.
  pool.tune(shares, 128, 255, true, false, true);
  const uint64_t n2 = pool.revision(1), w3 = pool.revision(kHybridTakeWideRows);
  ok &= !HybridPool::plain_arm(n2) && HybridPool::down_arm(n2) && !HybridPool::plain_arm(w3) && HybridPool::down_arm(w3);
  // Flipping narrow back to mode 1 bumps narrow only and preserves wide=mode 2.
  pool.set_mode(1, false);
  const uint64_t n3 = pool.revision(1);
  ok &= n3 != n2 && !HybridPool::plain_arm(n3) && !HybridPool::down_arm(n3) && pool.down_mode(kHybridTakeWideRows);
  // Stale observation from pre-switch revision is ignored cleanly.
  pool.completed(1, 1, 10000000, n2);
  ok &= pool.revision(1) == n3;
  check(ok, "HybridPool::set_mode: per-row-class mode in revision, atomic with plain_arm, no spurious bump");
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
  CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
  moe_gate_up(x, K, gate.w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true, act, I, &sc, paired, true);
  moe_down(act, I, down.w, eidx, ew, R, top_k, H, I, want_out_d, H, false, &sc, paired);
  CK(cudaDeviceSynchronize());
  const auto want_out = fetch(want_out_d, size_t(R) * H);
  const bool need_f32_down = (dtype == FLYX_DT_GGML_Q4_K);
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
  CK(cudaMemcpy(cpu_ok, h_cpu_ok.data(), E, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(cpu_ok_down, h_cpu_ok_down.data(), E, cudaMemcpyHostToDevice));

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
  bool saw_boundary_in_m1 = false, excluded_boundary_in_m2 = true;
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  const int pairs = std::min(M, kHybridMaxJobs * R);
  // Alternate gate|up-only (mode 1) and whole-pair (mode 2) on one HybridPool across 4 rounds.
  for (bool whole_pair : {false, true, false, true}) {
    pool.set_mode(R, whole_pair);
    const bool use_down = HybridPool::down_arm(pool.revision(R));
    all_ok &= (use_down == whole_pair);
    pool.wake();
    CK(cudaMemset(act, 0xff, size_t(M) * I * sizeof(float)));
    CK(cudaMemset(sc.down_buf, 0xff, size_t(M) * H * sizeof(float)));
    moe_stage_q8(x, K, K, R, sc, moe_q8_mins(gate.w), TL.st);
    HybridPublish pub;
    pub.slots = eidx;
    pub.ids = eidx;
    pub.rows = R;
    pub.top_k = top_k;
    pub.experts = E;
    pub.cpu_ok = use_down ? cpu_ok_down : cpu_ok;
    pub.take = hybrid_share_take(1000);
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

    const int grouped = moe_bank_gate_up(x, K, gate.w, ids_out, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, beta, lb}, true,
                                         act, I, &sc, paired, true, nullptr, every);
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
      moe_bank_down(act, I, down.w, ids_out, ew, R, top_k, H, I, got_out_d, H, false, &sc, paired, nullptr, grouped,
                    {every, true});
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
        if (!use_down && got_ids[p] < 0) saw_boundary_in_m1 = true;
        if (use_down && got_ids[p] < 0) excluded_boundary_in_m2 = false;
      }
    }
  }
  pool.remove(box);
  check(all_ok && saw_boundary_in_m1 && excluded_boundary_in_m2,
        std::string("hybrid mode switching + split cpu_ok/cpu_ok_down ") + type_name(dtype) + " R=" +
            std::to_string(R) + " boundary_m1=" + std::to_string(saw_boundary_in_m1) +
            " boundary_excluded_m2=" + std::to_string(excluded_boundary_in_m2));

  CK(cudaFreeHost(raw_box));
  for (void* p : std::initializer_list<void*>{eidx, x, ew, rs_g, rs_d, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d,
                                              sc.q8_s, sc.down_buf, act, want_out_d, got_out_d, cpu_ok, cpu_ok_down,
                                              visit, ids_out})
    if (p) CK(cudaFree(p));
  free_experts(gate);
  free_experts(down);
}

}  // namespace

// The GPU side of the CPU cold-expert path's handed-off visits, as hybrid_experts queues them: each visit's ticket
// (its routes in host memory), then a wait for the host's word that its cold rows are written.
__global__ void k_driver_visits(uint32_t* ticket, const uint32_t* published, uint32_t first, int n) {
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> t(*ticket);
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> word(*const_cast<uint32_t*>(published));
  for (int i = 0; i < n; ++i) {
    const uint32_t g = first + uint32_t(i);
    t.store(g, ::cuda::memory_order_release);
    while (word.load(::cuda::memory_order_acquire) != g) __nanosleep(64);
  }
}

// ColdDriver (cold_driver.h): the visits' host sides in the order queued, each visit's word written (computed or not:
// no queued sum waits forever), a failure latched for its own sequence (its later visits released uncomputed, another
// sequence's computed) and handed over once by take_error; drain returns once every queued visit has run.
void cold_driver_case() {
  uint32_t *ticket = nullptr, *published = nullptr, *d_ticket = nullptr, *d_published = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&ticket), sizeof(uint32_t), cudaHostAllocMapped));
  CK(cudaHostAlloc(reinterpret_cast<void**>(&published), sizeof(uint32_t), cudaHostAllocMapped));
  *ticket = *published = 0;
  CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ticket), ticket, 0));
  CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_published), published, 0));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const int a_tag = 0, b_tag = 0;
  const auto* a = reinterpret_cast<const flyx_seq*>(&a_tag);
  const auto* b = reinterpret_cast<const flyx_seq*>(&b_tag);
  std::mutex mu;
  std::vector<uint32_t> ran;
  bool timed_out = false;
  {
    ColdDriver driver(ticket, published, 200, [&](const ColdDriver::Visit& v, double) {
      {
        std::lock_guard lock(mu);
        ran.push_back(v.generation);
      }
      if (v.generation == 3 || v.generation == 11) throw std::runtime_error("visit failed");
    });
    // The stream's end, or the words a broken driver left unwritten (so a failure here does not hang the suite).
    auto finish = [&] {
      const auto t0 = std::chrono::steady_clock::now();
      while (cudaStreamQuery(st) == cudaErrorNotReady) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) {
          timed_out = true;
          *reinterpret_cast<volatile uint32_t*>(published) = *reinterpret_cast<volatile uint32_t*>(ticket);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      CK(cudaGetLastError());
    };
    // Visits 1-7: 3 fails (sequence a); 4, 5 and 7 are a's, released uncomputed; 6 is b's, computed.
    const ColdDriver::Visit vs[] = {{nullptr, a, st, 1, 1}, {nullptr, b, st, 1, 2}, {nullptr, a, st, 1, 3},
                                    {nullptr, a, st, 1, 4}, {nullptr, a, st, 1, 5}, {nullptr, b, st, 1, 6},
                                    {nullptr, a, st, 1, 7}};
    for (const auto& v : vs) driver.post(v);  // queued before the GPU reaches them, as a round's launch does
    k_driver_visits<<<1, 1, 0, st>>>(d_ticket, d_published, 1, 7);
    driver.drain();
    const bool drained = driver.idle() && *published == 7;
    finish();
    check(drained && !timed_out, "cold driver: drain returns with every queued visit's word written");
    check(ran == std::vector<uint32_t>{1, 2, 3, 6},
          "cold driver: visits in queue order; a failed sequence's later visits released uncomputed, another's run");
    bool b_clean = true, a_thrown = false, a_once = true;
    try {
      driver.take_error(b);
    } catch (const std::exception&) {
      b_clean = false;
    }
    try {
      driver.take_error(a);
    } catch (const std::exception& e) {
      a_thrown = std::string(e.what()) == "visit failed";
    }
    try {
      driver.take_error(a);
    } catch (const std::exception&) {
      a_once = false;
    }
    check(b_clean && a_thrown && a_once, "cold driver: the failure reaches its own sequence, once");
    // After the failure is taken, a's visits compute again.
    driver.post({nullptr, a, st, 1, 8});
    k_driver_visits<<<1, 1, 0, st>>>(d_ticket, d_published, 8, 1);
    finish();
    driver.drain();
    check(!timed_out && ran.back() == 8 && *published == 8, "cold driver: a sequence computes again once its failure is taken");
    // Missed-ticket recovery: visit 9 is posted without any kernel writing ticket=9 on the idle stream.
    // drain() must detect cudaSuccess with *ticket < 9, mark dead_ to abort wait_ticket(), and publish 9.
    const size_t before_miss = ran.size();
    driver.post({nullptr, a, st, 1, 9});
    driver.drain();
    check(driver.idle() && *published == 9 && ran.size() == before_miss,
          "cold driver: drain aborts missed-ticket wait on idle stream without deadlocking");
    // reset() clears dead_ and the sequence's failure so subsequent visits wait normally and execute run_.
    driver.reset(a);
    driver.post({nullptr, a, st, 1, 10});
    k_driver_visits<<<1, 1, 0, st>>>(d_ticket, d_published, 10, 1);
    finish();
    driver.drain();
    bool clean_after_reset = true;
    try {
      driver.take_error(a);
    } catch (const std::exception&) {
      clean_after_reset = false;
    }
    check(!timed_out && clean_after_reset && ran.back() == 10 && *published == 10,
          "cold driver: reset clears dead_ so subsequent visits wait for tickets and compute");
    // Session close with an untaken failure and destroyed stream: forget(a) clears the stale entry so reusing
    // the same flyx_seq* address computes normally and drain() never queries the destroyed stream.
    cudaStream_t tmp_st = nullptr;
    CK(cudaStreamCreateWithFlags(&tmp_st, cudaStreamNonBlocking));
    driver.post({nullptr, a, tmp_st, 1, 11});
    k_driver_visits<<<1, 1, 0, tmp_st>>>(d_ticket, d_published, 11, 1);
    driver.drain();
    driver.forget(a);
    CK(cudaStreamSynchronize(tmp_st));
    CK(cudaStreamDestroy(tmp_st));
    driver.post({nullptr, a, st, 1, 12});
    k_driver_visits<<<1, 1, 0, st>>>(d_ticket, d_published, 12, 1);
    finish();
    driver.drain();
    bool clean_after_reuse = true;
    try {
      driver.take_error(a);
    } catch (const std::exception&) {
      clean_after_reuse = false;
    }
    check(!timed_out && clean_after_reuse && ran.back() == 12 && *published == 12,
          "cold driver: forget clears untaken failure and cleared waiting_ avoids querying a closed session's stream");
  }
  CK(cudaStreamDestroy(st));
  CK(cudaFreeHost(ticket));
  CK(cudaFreeHost(published));
}

void sweep_hybrid_split() {
  for (int rows : {1, 4, 8})
    hybrid_whole_expert_case(FLYX_DT_GGML_Q8_0, rows, false, HybridRoundShape{16, 8, 2304, 1152}, true);
}

void test_hybrid_gate_up() {
  {
    constexpr size_t bytes = 8192;
    uint8_t *host = nullptr, *device = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&host), 2 * bytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0));
    std::vector<uint8_t> expected(2 * bytes);
    for (size_t i = 0; i < bytes; ++i) {
      expected[i] = uint8_t(17 * i + (i >> 5));
      expected[bytes + i] = uint8_t(29 * i + (i >> 7) + 1);
    }
    bool exact = true;
    for (size_t offset : {0u, 1u}) {
      std::memcpy(host, expected.data(), expected.size());
      std::vector<uint8_t> swapped = expected;
      const size_t count = bytes - 2 * offset;
      std::swap_ranges(swapped.begin() + offset, swapped.begin() + offset + count, swapped.begin() + bytes + offset);
      swap_page_bytes(device + offset, device + bytes + offset, count, nullptr);
      CK(cudaDeviceSynchronize());
      exact &= std::equal(swapped.begin(), swapped.end(), host);
    }
    CK(cudaFreeHost(host));
    check(exact, "swap_page_bytes: exact aligned and unaligned exchanges in mapped host memory");
  }
  // The online take's controller: kEarlyVisits answers in time raise a slot's share by kStep, a slow one lowers it by
  // kStep, a late one by a quarter (both double its probe interval); a share with no answer for its interval is tried
  // kStep higher; shares stay within 0 and 255; other slots untouched.
  {
    HybridTuner t(128);
    constexpr int64_t ms = 1000000;
    constexpr int step = HybridTuner::kStep;
    int share = 0, raised = 0;
    for (int i = 0; i < HybridTuner::kEarlyVisits; ++i) raised += t.measured(5, 0, i * ms, &share);
    const bool up = raised == 1 && t.share(5) == 128 + step && share == 128 + step;  // the CPU kept ahead: more
    const bool slow = t.measured(5, HybridTuner::kSlowNs + 1, 10 * ms, &share) && t.share(5) == 128;
    const bool late = t.measured(5, kHybridWaitedLate, 11 * ms, &share) && t.share(5) == 128 - 32;
    for (int i = 0; i < HybridTuner::kEarlyVisits - 1; ++i) raised += t.measured(5, 0, (12 + i) * ms, &share);
    const bool streak = raised == 1 && t.share(5) == 96;  // a slow or late answer restarts the streak
    const bool wait = t.probe(120 * ms).empty();  // the slow and late answers doubled the interval to 200 ms
    const auto probed = t.probe(230 * ms);
    const bool probe = probed.size() == 1 && probed[0] == std::pair{5, 96 + step} && t.share(4) == 128;
    for (int i = 0; i < 40; ++i) t.measured(6, kHybridWaitedLate, (200 + i) * ms, &share);
    for (int i = 0; i < 40 * HybridTuner::kEarlyVisits; ++i) t.measured(7, 0, (300 + i) * ms, &share);
    const bool bounded = t.share(6) == 0 && t.share(7) == 255;
    check(up && slow && late && streak && wait && probe && bounded && t.stats().late == 41 && t.stats().slow == 1 &&
              t.stats().low == 0 && t.stats().high == 255,
          "HybridTuner: answers in time raise a slot's share, slow and late ones lower it, an idle one is probed");
  }
  // The cap, tuned by the rounds' length: 24 slots whose answers are always in time, rounds of modelled length with
  // 3% noise (a fixed generator).  Where a larger share costs the rounds what the GPU's wait does not show (shortest at
  // 128, 8% longer at 255) the cap comes down near 128 from 255; where any share costs them (off is best: 3% at 128),
  // to off; where more is always better (a narrow link) it never moves; rounds of no known length decide nothing.
  {
    struct Sim {
      HybridTuner t;
      uint64_t rng = 1;
      int below = 0;
      explicit Sim(int start) : t(start) {}
      void run(int rounds, double (*cost)(double)) {
        int64_t now = 0, last = 0;
        for (int r = 0; r < rounds; ++r) {
          t.round(last);
          double e = 0;
          for (int s = 0; s < 24; ++s) {
            int share = 0;
            e += t.share(2 * s);
            t.measured(2 * s, 0, now, &share);
          }
          below += t.cap() < 255;
          rng = rng * 6364136223846793005ull + 1442695040888963407ull;
          const double noise = 0.03 * (double(rng >> 11) / double(1ull << 52) - 1.0);
          last = int64_t(cost(e / 24) * (1 + noise));
          now += last;
        }
      }
    };
    Sim contention(255);
    contention.run(1024, [](double e) { return 1e7 * (1 + 0.08 * std::fabs(e - 128) / 127 - 0.03 * std::min(e, 128.0) / 128); });
    const int cap = contention.t.stats().cap;
    const bool down = cap >= 96 && cap <= 160 && contention.t.stats().moves >= 3;
    Sim busy(128);
    busy.run(1024, [](double e) { return 1e7 * (1 + 0.03 * e / 128); });
    const bool off = busy.t.stats().cap <= 16;
    Sim narrow(128);
    narrow.run(1024, [](double e) { return 1e8 * (1 - 0.16 * e / 255); });
    const bool kept = narrow.t.stats().cap == 255 && narrow.t.stats().moves == 0 && narrow.below <= 96 &&
                      narrow.t.share(0) == narrow.t.cap();
    HybridTuner unknown(255);
    int share = 0;
    for (int i = 0; i < 24; ++i) unknown.measured(0, 0, 0, &share);
    for (int r = 0; r < 4096; ++r) unknown.round(0);
    const bool none = unknown.stats().trials > 0 && unknown.stats().moves == 0 && unknown.cap() == 255;
    // A slow answer at a share above the cap lowers it from the cap it came at.
    const int at = contention.t.cap();
    contention.t.measured(0, HybridTuner::kSlowNs + 1, 0, &share);
    const bool from_cap = contention.t.share(0) == at - HybridTuner::kStep && share == at - HybridTuner::kStep;
    check(down && off && kept && none && from_cap,
          "HybridTuner: the cap comes down to " + std::to_string(cap * 100 / 255) + "% where rounds grow with the share "
          "the GPU's wait misses, to " + std::to_string(busy.t.stats().cap * 100 / 255) + "% where any share costs, "
          "stays at 100% on a narrow link (" + std::to_string(narrow.below) + " rounds of 1024 tried lower), never "
          "moves without round lengths");
  }
  {
    // Zero share has shorter rounds but commits half as many tokens. The per-token trial
    // must reject it, then adopt it when it has the smaller cost for the same output.
    HybridTuner timed(160, 160, true);
    int share = 0;
    bool saw_spin = false, exceeded = false;
    for (int i = 0; i < 512; ++i) {
      timed.measured(0, 0, i * 10000000LL, &share);
      const int cap = timed.cap();
      exceeded |= cap > 160;
      saw_spin |= cap == 0;
      timed.round(cap ? 18000000 : 10000000, cap ? 2 : 1);
    }
    const bool held = timed.stats().cap == 160;
    HybridTuner from_spin(128, 160, true, true);
    const bool started_at_zero = from_spin.share(0) == 0;
    for (int i = 0; i < 512; ++i) {
      if (from_spin.cap()) from_spin.measured(0, 0, i * 10000000LL, &share);
      from_spin.round(10000000, from_spin.cap() ? 2 : 1);
    }
    check(started_at_zero && from_spin.stats().cap > 0,
          "hybrid can restore productive work after the DDR prior selected spinning");
    HybridTuner expensive(160, 160, true);
    for (int i = 0; i < 8192; ++i) {
      expensive.measured(0, 0, i * 10000000LL, &share);
      expensive.round(10000000 + 50000 * expensive.cap(), 1);
    }
    check(saw_spin && !exceeded && held && expensive.stats().cap == 0,
          "hybrid per-token trial compares equal-output costs at the DDR ceiling and the spinning control");
  }
  {
    // Per token, an incumbent at zero runs the plain round (no hand-off kernels); a spin reference against a positive
    // incumbent keeps the hybrid's graph.  Probes of a positive share from zero spend at most kExploreBudget of the
    // rounds' time, the hybrid graph's capture (predicted by the plain graph's) included, and still find a share that
    // pays.
    HybridTuner zero(128, 160, true, true), positive(160, 160, true, false), online(128);
    int share = 0;
    const bool states = zero.plain() && !positive.plain() && !online.plain() && zero.cap() == 0;
    bool reference = false, reference_plain = false;
    for (int i = 0; i < 64 && !reference; ++i) {
      positive.measured(0, 0, i * 10000000LL, &share);
      positive.round(10000000, 1);
      reference = positive.spin_trial() && positive.cap() == 0;
      reference_plain = positive.plain();
    }
    reference_plain = reference && !reference_plain;  // the reference's zero-share round keeps the hybrid's graph
    // Probes lose 30% of a 10 ms round; the plain graph took 20 ms to capture, so did the hybrid one.
    constexpr int64_t round_ns = 10000000, capture_ns = 20000000;
    zero.captured(capture_ns, true);
    int64_t plain_ns = 0, probe_extra_ns = capture_ns;
    bool captured = false;
    for (int i = 0; i < 20000; ++i) {
      const bool plain = zero.plain();
      if (!plain && !captured) {
        zero.captured(capture_ns, false);
        captured = true;
      }
      if (!plain) zero.measured(0, 0, i * round_ns, &share);
      const int64_t ns = plain ? round_ns : round_ns * 13 / 10;
      plain_ns += plain ? ns : 0;
      probe_extra_ns += plain ? 0 : ns - round_ns;
      zero.round(ns, 1);
    }
    const bool bounded = zero.stats().cap == 0 && zero.stats().zero_probes > 0 &&
                         double(probe_extra_ns) <= 1.5 * HybridTuner::kExploreBudget * double(plain_ns) + round_ns;
    HybridTuner pays(128, 160, true, true);
    pays.captured(capture_ns, true);
    for (int i = 0; i < 20000 && pays.plain(); ++i) pays.round(round_ns, 1);
    const bool waited = pays.stats().zero_probes == 0 &&
                        pays.stats().plain_ns >= int64_t(double(capture_ns) / HybridTuner::kExploreBudget) - round_ns;
    for (int i = 0; i < 4096; ++i) {
      if (pays.cap()) pays.measured(0, 0, i * round_ns, &share);
      pays.round(round_ns, pays.cap() ? 2 : 1);
    }
    // At its optimum a positive incumbent's trials only lose (any lower cap 4% longer): what they cost stays within the
    // budget of the rounds' time, one trial pair over at most, and the cap stays.
    HybridTuner optimum(255, 255, true, false);
    int64_t elapsed_ns = 0, trial_extra_ns = 0;
    for (int i = 0; i < 4096; ++i) {
      optimum.measured(0, 0, i * round_ns, &share);
      const int64_t ns = optimum.cap() < 255 ? round_ns * 104 / 100 : round_ns;
      elapsed_ns += ns;
      trial_extra_ns += ns - round_ns;
      optimum.round(ns, 1);
    }
    const bool positive_bounded = optimum.stats().cap == 255 && optimum.stats().trials > 1 &&
                                  double(trial_extra_ns) <= HybridTuner::kExploreBudget * double(elapsed_ns) +
                                                                2 * round_ns * 4 / 100;
    check(states && reference_plain && bounded && waited && pays.stats().cap > 0 && positive_bounded,
          "hybrid per token: plain rounds at zero, probes from zero within " +
              std::to_string(HybridTuner::kExploreBudget * 100) + "% of the plain rounds' time (spent " +
              std::to_string(100.0 * double(probe_extra_ns) / double(std::max<int64_t>(plain_ns, 1))) +
              "%), trials at an optimum within it (" +
              std::to_string(100.0 * double(trial_extra_ns) / double(std::max<int64_t>(elapsed_ns, 1))) +
              "%), a share that pays still found");
  }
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
  hybrid_restart_case();
  hybrid_mode_tuner_case();
  hybrid_long_round_case();
  // How many candidates the CPU takes: a table by their count (a share's, or as measured), at most kHybridMaxJobs; a
  // round is recorded with the hybrid only where its table hands the CPU any.
  {
    const HybridTake half = hybrid_share_take(500), none = hybrid_share_take(0), all = hybrid_share_take(1000);
    check(hybrid_take(8, half) == 4 && hybrid_take(3, hybrid_share_take(250)) == 1 && hybrid_take(64, all) == kHybridMaxJobs &&
              hybrid_take(8, none) == 0 && hybrid_take(1000, half) == kHybridMaxJobs && hybrid_take(-1, half) == 0,
          "hybrid_take: a share of the candidates, at most kHybridMaxJobs");
    HybridTake measured;
    measured.k[6] = 1;
    measured.k[12] = 2;
    check(hybrid_take(6, measured) == 1 && hybrid_take(7, measured) == 0 && hybrid_take(12, measured) == 2 &&
              !hybrid_takes_any(measured, 5) && hybrid_takes_any(measured, 6) && hybrid_takes_any(measured, 200) &&
              !hybrid_takes_any(none, 128) && hybrid_takes_any(half, 1),
          "hybrid_take: a measured table, and whether a round can hand over any");
  }
  // The fast path takes Q8_0 and NVFP4 gate|up in whole blocks (K=256: 8 groups; 2304: 72 groups, a last round
  // of 8; 4352: 136; NVFP4's 16-value groups: 16, 144 and 272). Other block types stay on the GPU (covered by the
  // refusal tests in cold_dot_test and the refused modes below).
  // All fast whole-expert gate|up q8 types over aligned blocks (K=256..4352).
  for (int dtype : {FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS}) {
    hybrid_case(dtype, 256, 5, 1, true);
    hybrid_case(dtype, 512, 17, 2, false);
    hybrid_case(dtype, 2304, 35, 4, true);
    hybrid_case(dtype, 4352, 9, 16, true);
  }
  for (int dtype : {FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_NVFP4,
                    FLYX_DT_GGML_NVFP4})
    for (int R : {1, 4})
      for (bool fused : {true, false})
        for (HybridMode mode : {HybridMode::in_time, HybridMode::refused, HybridMode::late, HybridMode::busy,
                                HybridMode::two, HybridMode::wrap, HybridMode::wrap_refused, HybridMode::held})
          hybrid_round_case(dtype, R, fused, mode);
  // Every gate|up type the CPU takes at Inkling-2's shape, rounds of 1 and 4 rows: the CPU's answer in time, and the
  // GPU's own pairs where it is late, both the bits of the GEMM the round runs.
  for (int dtype : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_S,
                    FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_NVFP4, FLYX_DT_GGML_NVFP4})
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
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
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
  hybrid_pool_mode_case();
  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS})
    for (int R : {1, 4}) hybrid_mode_switch_case(dtype, R);
  cold_driver_case();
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

  // Blocking #1: real hybrid_publish + HybridPool + hybrid_wait + hybrid_finish at Q8_0 K=288 and NVFP4/GGML_NVFP4 K=320,
  // plus refusal of dtype-unaligned widths.
  for (int R : {1, 2})
    for (bool fused : {true, false}) {
      hybrid_round_case(FLYX_DT_GGML_Q8_0, R, fused, HybridMode::in_time, HybridRoundShape{8, 2, 288, 64});
      hybrid_round_case(FLYX_DT_GGML_NVFP4, R, fused, HybridMode::in_time, HybridRoundShape{8, 2, 320, 64});
      hybrid_round_case(FLYX_DT_NVFP4, R, fused, HybridMode::in_time, HybridRoundShape{8, 2, 320, 64});
    }

  // Blocking #2: zero-to-positive live share on a real CUDA graph replay without recapture.
  {
    constexpr int E = 8, top_k = 2, K = 288, I = 64, N = 2 * I, R = 1, M = R * top_k;
    seed("hybrid_graph_zero_to_pos", K);
    std::vector<int> ids = {1, 4};
    int* eidx = dev<int>(ids.size());
    CK(cudaMemcpy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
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
    moe_gate_up(x, K, w, eidx, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, want_d, I, &sc, paired, true);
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

    uint8_t* share_host = nullptr;
    void* share_dev = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&share_host), kHybridSlots, cudaHostAllocMapped));
    std::memset(share_host, 0, kHybridSlots);
    CK(cudaHostGetDevicePointer(&share_dev, share_host, 0));
    pool.tune(share_host, 0, 255);
    ColdWorkExecutor exec;
    exec.bind_hybrid_pool(&pool);
    int layer_key = 1;
    exec.bind_layer_hybrid_index(&layer_key, 0);
    exec.init_layer_policy(&layer_key, {ColdExpertPath::gpu_and_cpu, 255});
    // Live share is 0, yet static plan_work keeps hand_to_hybrid == true so the captured graph stays valid.
    const ColdWorkPlan static_plan = exec.plan_work({CpuWorkKind::cold_expert, &layer_key, R});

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
    pub.ids = eidx;
    pub.rows = R;
    pub.top_k = top_k;
    pub.experts = E;
    pub.cpu_ok = cpu_ok;
    pub.take = hybrid_share_take(1000);
    pub.share = static_cast<const volatile uint8_t*>(share_dev);
    pub.slot = 0;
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
    moe_bank_gate_up(x, K, w, pub_ids, R, top_k, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, out_d, I, &sc, L,
                     true, nullptr, BankRange{0, E});
    hybrid_wait(box, visit, 200000, st);
    hybrid_finish(fin, FLYX_DT_GGML_Q8_0, true, M, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec_graph, graph, 0));

    // Replay 1: live share is 0 -> zero handed pairs, bit-identical GPU output.
    CK(cudaMemsetAsync(out_d, 0xff, size_t(M) * I * sizeof(float), st));
    CK(cudaGraphLaunch(exec_graph, st));
    CK(cudaStreamSynchronize(st));
    HybridVisit v0{};
    CK(cudaMemcpy(&v0, visit, sizeof(v0), cudaMemcpyDeviceToHost));
    const auto got0 = fetch(out_d, size_t(M) * I);
    bool match0 = v0.count == 0 && v0.handed == 0;
    for (size_t k = 0; k < want.size(); ++k)
      match0 &= std::memcmp(&got0[k], &want[k], sizeof(float)) == 0;

    // Replay 2 (same captured graph, NO recapture): lift live share 0 -> 255 -> CPU answers in time!
    exec.set_layer_policy(&layer_key, {ColdExpertPath::gpu_and_cpu, 255});
    pool.wake();
    CK(cudaMemsetAsync(out_d, 0xff, size_t(M) * I * sizeof(float), st));
    CK(cudaGraphLaunch(exec_graph, st));
    CK(cudaStreamSynchronize(st));
    HybridVisit v1{};
    CK(cudaMemcpy(&v1, visit, sizeof(v1), cudaMemcpyDeviceToHost));
    const auto got1 = fetch(out_d, size_t(M) * I);
    const auto got1_ids = fetch(pub_ids, ids.size());
    bool match1 = share_host[0] == 255 && v1.count > 0 && v1.handed == 1 && !v1.late && box->active_rows == R;
    for (int p = 0; p < M; ++p) {
      const bool gpu_pair = got1_ids[size_t(p)] >= 0;
      for (int i = 0; i < I; ++i) {
        const size_t k = size_t(p) * size_t(I) + size_t(i);
        const RefVal& rv = gu_ref[k];
        match1 &= (!gpu_pair || got1[k] == want[k]) && std::fabs(double(got1[k]) - rv.val) <= rv.tol;
      }
    }

    CK(cudaGraphExecDestroy(exec_graph));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(st));
    pool.remove(box);
    CK(cudaFreeHost(box_mem));
    CK(cudaFreeHost(share_host));
    for (void* p : std::initializer_list<void*>{eidx, x, rs, sc.pairs, sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.q8_s,
                                                want_d, out_d, visit, pub_ids, cpu_ok})
      CK(cudaFree(p));
    free_experts(experts);
    check(bad_threw && static_plan.hand_to_hybrid && match0 && match1,
          "hybrid CUDA graph replay: 0 -> 255 live share transitions without recapture (K=288 Q8_0)");
  }
}

}  // namespace flyx::optest
