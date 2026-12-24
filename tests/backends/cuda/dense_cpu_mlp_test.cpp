// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CPU-only unit tests for dense Q4_K SwiGLU MLP execution reading the weights in place (dense_cpu_mlp.h),
// Q4_K panel rate calibration & cache serialization (q4k_panel.h, expert_path.h), and dense_q4k_file().
// Verifies 0-ULP bit-exactness across R = 1, 4, 5, 8, 9, 16, stacked vs separate gate/up, all available SIMD ISAs,
// single-threaded vs ColdPool multi-threaded, row-count invariance (Gate 4), and post_norm simulation.
#include "backends/cuda/runtime/offload/dense_cpu_mlp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "ops/dtype/ggml.h"
#include "tests/common/check.h"

namespace {

using namespace flyx::cuda;
using flyx::test::check;

uint16_t f32_to_f16_simple(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t frac = (u >> 13) & 0x03FFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | frac);
}

std::vector<uint8_t> make_random_q4k(int rows, int cols, uint64_t seed) {
  const int n_sb = cols / 256;
  std::vector<uint8_t> raw(size_t(rows) * size_t(n_sb) * sizeof(flyx::ops::ggml::block_q4_K));
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> dist_d(0.01f, 0.25f);
  std::uniform_int_distribution<int> dist_u8(0, 255);
  for (int r = 0; r < rows; ++r) {
    for (int sb = 0; sb < n_sb; ++sb) {
      flyx::ops::ggml::block_q4_K b{};
      b.data.data.d = f32_to_f16_simple(dist_d(rng));
      b.data.data.dmin = f32_to_f16_simple(dist_d(rng) * 0.5f);
      for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(dist_u8(rng));
      for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(dist_u8(rng));
      std::memcpy(raw.data() + (size_t(r) * size_t(n_sb) + size_t(sb)) * sizeof(b), &b, sizeof(b));
    }
  }
  return raw;
}

// Independent scalar oracle matching GPU FQ4_K 32-stream + situ_exact::situ + FQ4_K down bit for bit.
void reference_dense_mlp_scalar(int H, int I, int rows, const float* x_norm, const uint8_t* raw_gate,
                                const uint8_t* raw_up, const uint8_t* raw_down, float* out) {
  const int n_sb_h = H / 256;
  const int n_sb_i = I / 256;
  const size_t h_row_bytes = size_t(n_sb_h) * sizeof(flyx::ops::ggml::block_q4_K);
  const size_t i_row_bytes = size_t(n_sb_i) * sizeof(flyx::ops::ggml::block_q4_K);
  std::vector<Q8CudaSB> in_q8(static_cast<size_t>(n_sb_h));
  std::vector<float> act(static_cast<size_t>(I));
  std::vector<Q8CudaSB> act_q8(static_cast<size_t>(n_sb_i));
  for (int r = 0; r < rows; ++r) {
    quantize_q8_cuda(x_norm + size_t(r) * size_t(H), in_q8.data(), H, CpuIsa::scalar);
    for (int i = 0; i < I; ++i) {
      const float g = q4k_unrepacked_cuda_exact_dot_scalar(raw_gate + size_t(i) * h_row_bytes, in_q8.data(), H);
      const float u = q4k_unrepacked_cuda_exact_dot_scalar(raw_up + size_t(i) * h_row_bytes, in_q8.data(), H);
      act[size_t(i)] = situ_exact::situ(g, u, 0.f, 0.f);
    }
    quantize_q8_cuda(act.data(), act_q8.data(), I, CpuIsa::scalar);
    for (int h = 0; h < H; ++h) {
      out[size_t(r) * size_t(H) + size_t(h)] =
          q4k_unrepacked_cuda_exact_dot_scalar(raw_down + size_t(h) * i_row_bytes, act_q8.data(), I);
    }
  }
}

void test_isa_resolution_and_fallback() {
  const Q4KPanelIsa all[] = {Q4KPanelIsa::scalar, Q4KPanelIsa::avx2, Q4KPanelIsa::avx_vnni,
                             Q4KPanelIsa::avx512, Q4KPanelIsa::avx512_vnni, Q4KPanelIsa::auto_best};
  check(q4k_panel_isa_available(Q4KPanelIsa::scalar), "scalar ISA is always available");
  check(q4k_panel_isa_available(Q4KPanelIsa::auto_best), "auto_best ISA is always available");
  const Q4KPanelIsa auto_isa = q4k_panel_resolve_isa(Q4KPanelIsa::auto_best);
  check(auto_isa != Q4KPanelIsa::auto_best && q4k_panel_isa_available(auto_isa),
        "auto_best resolves to an available concrete ISA");
  for (Q4KPanelIsa isa : all) {
    const Q4KPanelIsa resolved = q4k_panel_resolve_isa(isa);
    check(resolved != Q4KPanelIsa::auto_best && q4k_panel_isa_available(resolved),
          std::string("q4k_panel_resolve_isa(") + q4k_panel_isa_name(isa) + ") returns an available concrete ISA");
    if (isa != Q4KPanelIsa::auto_best && q4k_panel_isa_available(isa)) {
      check(resolved == isa, std::string("available explicit ISA preserved: ") + q4k_panel_isa_name(isa));
    }
  }
  check(q4k_panel_isa_limit(0) == Q4KPanelIsa::scalar && q4k_panel_isa_limit(128) == Q4KPanelIsa::scalar,
        "simd_bits < 256 resolves to scalar");
  const Q4KPanelIsa lim256 = q4k_panel_isa_limit(256);
  check((lim256 == Q4KPanelIsa::scalar || lim256 == Q4KPanelIsa::avx2 || lim256 == Q4KPanelIsa::avx_vnni) &&
            q4k_panel_isa_available(lim256),
        "simd_bits=256 resolves to available <=256-bit ISA");
  check(q4k_panel_isa_limit(512) == auto_isa, "simd_bits=512 resolves to auto_best");
  for (Q4KPanelIsa isa : all) {
    const Q4KPanelIsa resolved = q4k_panel_resolve_isa(isa);
    const bool in_place = resolved == Q4KPanelIsa::avx_vnni;
    check(dense_cpu_mlp_layout(isa) == (in_place ? DenseCpuMlpLayout::in_place : DenseCpuMlpLayout::panels),
          std::string("dense MLPs on ") + q4k_panel_isa_name(resolved) + (in_place ? " read in place" : " run panels"));
  }
}

void test_dense_mlp_bit_exact() {
  struct Shape {
    int H;
    int I;
  };
  const Shape shapes[] = {{256, 512}, {512, 768}};
  const int row_counts[] = {1, 4, 5, 8, 9, 16};  // 4 and 5: either side of kQ4KRowsSideBySide; 9: a second set
  const Q4KPanelIsa isas[] = {Q4KPanelIsa::scalar, Q4KPanelIsa::avx2, Q4KPanelIsa::avx_vnni,
                              Q4KPanelIsa::avx512, Q4KPanelIsa::avx512_vnni, Q4KPanelIsa::auto_best};

  ColdPool pool(4, /*spin_us=*/200);
  DenseCpuMlpScratch scratch;

  for (const Shape& sh : shapes) {
    const int H = sh.H, I = sh.I;
    const auto raw_gate = make_random_q4k(I, H, 0x1001ull + uint64_t(H));
    const auto raw_up = make_random_q4k(I, H, 0x2002ull + uint64_t(I));
    const auto raw_down = make_random_q4k(H, I, 0x3003ull + uint64_t(H + I));
    std::vector<uint8_t> raw_stacked;
    raw_stacked.reserve(raw_gate.size() + raw_up.size());
    raw_stacked.insert(raw_stacked.end(), raw_gate.begin(), raw_gate.end());
    raw_stacked.insert(raw_stacked.end(), raw_up.begin(), raw_up.end());

    std::mt19937_64 rng(0x9999ull + uint64_t(H * 31 + I));
    std::uniform_real_distribution<float> xdist(-2.5f, 2.5f);
    std::vector<float> x16(size_t(16) * size_t(H));
    for (float& v : x16) v = xdist(rng);

    std::vector<float> oracle16(size_t(16) * size_t(H), 0.f);
    reference_dense_mlp_scalar(H, I, 16, x16.data(), raw_gate.data(), raw_up.data(), raw_down.data(), oracle16.data());

    for (const DenseCpuMlpLayout layout : {DenseCpuMlpLayout::in_place, DenseCpuMlpLayout::panels}) {
      const bool panels = layout == DenseCpuMlpLayout::panels;
      const std::string layout_name = panels ? "panels" : "in place";
      const DenseCpuMlpLayer stacked =
          dense_cpu_mlp_layer(H, I, raw_stacked.data(), nullptr, raw_down.data(), layout, &pool);
      const DenseCpuMlpLayer separate =
          dense_cpu_mlp_layer(H, I, raw_gate.data(), raw_up.data(), raw_down.data(), layout, &pool);
      check(stacked.valid() && !stacked.separate_gu() && stacked.repacked() == panels, "stacked layer, " + layout_name);
      check(separate.valid() && separate.separate_gu() && separate.repacked() == panels,
            "separate layer, " + layout_name);
      check((stacked.repacked_bytes() > 0) == panels && (separate.repacked_bytes() > 0) == panels,
            "repacked bytes, " + layout_name);

      // Row-count invariance & 0-ULP vs scalar oracle across R = 1, 4, 8, 16, stacked & separate, single & MT, all
      // ISAs. Exercise every Q4KPanelIsa unconditionally (including ISAs absent on this host) to verify safe fallback
      // with no SIGILL.
      for (Q4KPanelIsa isa : isas) {
        if (!q4k_panel_isa_available(isa)) {
          std::vector<float> out_fb(size_t(4) * size_t(H), -4.f);
          dense_cpu_mlp_run(stacked, x16.data(), H, 4, out_fb.data(), H, scratch, &pool, isa);
          check(std::memcmp(out_fb.data(), oracle16.data(), size_t(4) * size_t(H) * sizeof(float)) == 0,
                std::string("H=") + std::to_string(H) + " unavailable isa=" + q4k_panel_isa_name(isa) + ", " +
                    layout_name + " falls back safely at 0-ULP");
          continue;
        }
        for (int R : row_counts) {
          std::vector<float> out_stacked(size_t(R) * size_t(H), -1.f);
          std::vector<float> out_sep(size_t(R) * size_t(H), -2.f);
          std::vector<float> out_st(size_t(R) * size_t(H), -3.f);
          dense_cpu_mlp_run(stacked, x16.data(), H, R, out_stacked.data(), H, scratch, &pool, isa);
          dense_cpu_mlp_run(separate, x16.data(), H, R, out_sep.data(), H, scratch, &pool, isa);
          dense_cpu_mlp_run(stacked, x16.data(), H, R, out_st.data(), H, scratch, nullptr, isa);
          const size_t nbytes = size_t(R) * size_t(H) * sizeof(float);
          const std::string tag = "H=" + std::to_string(H) + " I=" + std::to_string(I) + " R=" + std::to_string(R) +
                                  " isa=" + q4k_panel_isa_name(isa) + ", " + layout_name;
          check(std::memcmp(out_stacked.data(), oracle16.data(), nbytes) == 0,
                tag + ": stacked MT matches 32-stream scalar oracle 0-ULP");
          check(std::memcmp(out_sep.data(), oracle16.data(), nbytes) == 0,
                tag + ": separate gate/up MT matches 32-stream scalar oracle 0-ULP");
          check(std::memcmp(out_st.data(), oracle16.data(), nbytes) == 0,
                tag + ": single-threaded matches MT 0-ULP");
        }
        // Verify every single row r in R=16 matches running row r alone at R=1 bit for bit.
        std::vector<float> out16(size_t(16) * size_t(H), 0.f);
        dense_cpu_mlp_run(stacked, x16.data(), H, 16, out16.data(), H, scratch, &pool, isa);
        bool all_rows_inv = true;
        for (int r = 0; r < 16; ++r) {
          std::vector<float> out1(size_t(H), 0.f);
          dense_cpu_mlp_run(stacked, x16.data() + size_t(r) * size_t(H), H, 1, out1.data(), H, scratch, &pool, isa);
          all_rows_inv &=
              std::memcmp(out1.data(), out16.data() + size_t(r) * size_t(H), size_t(H) * sizeof(float)) == 0;
        }
        check(all_rows_inv, std::string("row-count invariance (R=16 == 16 x R=1) H=") + std::to_string(H) + " isa=" +
                                q4k_panel_isa_name(isa) + ", " + layout_name);
      }
    }

    // Post-norm + residual add path simulation (Muse Glimmer 1.5 / Gemma 4): CPU produces pre-post-norm float32
    // down output, then post_norm RMSNorm + residual add + optional out_scale reproduces oracle bit-for-bit.
    const DenseCpuMlpLayer stacked = dense_cpu_mlp_layer(H, I, raw_stacked.data(), nullptr, raw_down.data());
    std::vector<float> post_w(size_t(H), 1.0f);
    for (int i = 0; i < H; ++i) post_w[size_t(i)] = 0.75f + 0.01f * float(i % 19);
    std::vector<float> res_cpu = x16;
    std::vector<float> res_ref = x16;
    std::vector<float> down_cpu(size_t(4) * size_t(H), 0.f);
    dense_cpu_mlp_run(stacked, x16.data(), H, 4, down_cpu.data(), H, scratch, &pool, Q4KPanelIsa::auto_best);
    auto apply_post_norm = [&](float* res, const float* down, int rows) {
      const float eps = 1e-6f;
      const float scale = 0.92f;
      for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (int i = 0; i < H; ++i) {
          const float v = down[size_t(r) * size_t(H) + size_t(i)];
          ss += double(v) * double(v);
        }
        const float inv = 1.f / std::sqrt(float(ss / double(H)) + eps);
        for (int i = 0; i < H; ++i) {
          const size_t idx = size_t(r) * size_t(H) + size_t(i);
          res[idx] = (res[idx] + down[idx] * inv * post_w[size_t(i)]) * scale;
        }
      }
    };
    apply_post_norm(res_cpu.data(), down_cpu.data(), 4);
    apply_post_norm(res_ref.data(), oracle16.data(), 4);
    check(std::memcmp(res_cpu.data(), res_ref.data(), size_t(4) * size_t(H) * sizeof(float)) == 0,
          "post_norm + residual + out_scale path matches oracle 0-ULP (H=" + std::to_string(H) + ")");
  }

  // Exercise R > 64 (heap pointer-table path past kStackRows = 64 in dense_cpu_mlp_run).
  {
    const int H = 256, I = 256, R = 65;
    const auto raw_gate = make_random_q4k(I, H, 0x4004ull);
    const auto raw_up = make_random_q4k(I, H, 0x5005ull);
    const auto raw_down = make_random_q4k(H, I, 0x6006ull);
    std::vector<uint8_t> raw_stacked;
    raw_stacked.reserve(raw_gate.size() + raw_up.size());
    raw_stacked.insert(raw_stacked.end(), raw_gate.begin(), raw_gate.end());
    raw_stacked.insert(raw_stacked.end(), raw_up.begin(), raw_up.end());
    std::mt19937_64 rng(0x7007ull);
    std::uniform_real_distribution<float> xdist(-2.5f, 2.5f);
    std::vector<float> x65(size_t(R) * size_t(H));
    for (float& v : x65) v = xdist(rng);
    std::vector<float> oracle65(size_t(R) * size_t(H), 0.f);
    reference_dense_mlp_scalar(H, I, R, x65.data(), raw_gate.data(), raw_up.data(), raw_down.data(), oracle65.data());
    for (const DenseCpuMlpLayout layout : {DenseCpuMlpLayout::in_place, DenseCpuMlpLayout::panels}) {
      const DenseCpuMlpLayer layer =
          dense_cpu_mlp_layer(H, I, raw_stacked.data(), nullptr, raw_down.data(), layout, &pool);
      std::vector<float> out65(size_t(R) * size_t(H), -5.f);
      dense_cpu_mlp_run(layer, x65.data(), H, R, out65.data(), H, scratch, &pool, Q4KPanelIsa::auto_best);
      check(std::memcmp(out65.data(), oracle65.data(), size_t(R) * size_t(H) * sizeof(float)) == 0,
            std::string("R=65 (>kStackRows=64 heap pointer table) matches 32-stream scalar oracle 0-ULP, ") +
                (layout == DenseCpuMlpLayout::panels ? "panels" : "in place"));
    }
  }
}

void test_calibration_and_cache() {
  const Q4KPanelRates rates_sc = measure_q4k_panel_rates(/*threads=*/2, CpuIsa::scalar, size_t(4) << 20);
  check(rates_sc.bw_gbs > 0.01 && rates_sc.gflops > 0.01,
        "measure_q4k_panel_rates(scalar) returns positive rates");
  const Q4KPanelRates rates_av2 = measure_q4k_panel_rates(/*threads=*/2, CpuIsa::avx2, size_t(4) << 20);
  check(rates_av2.bw_gbs > 0.01 && rates_av2.gflops > 0.01,
        "measure_q4k_panel_rates(avx2) returns positive rates");
  const Q4KPanelRates rates = measure_q4k_panel_rates(/*threads=*/2, CpuIsa::avx512, size_t(32) << 20);
  std::printf("  measured Q4_K panel rates (2 threads, %s): %.2f GB/s cold-DRAM, %.2f GFLOP/s L2\n",
              q4k_panel_isa_name(q4k_panel_isa_limit(512)), rates.bw_gbs, rates.gflops);
  check(rates.bw_gbs > 0.1 && rates.gflops > 0.1,
        "measure_q4k_panel_rates returns positive cold-DRAM BW and L2 GFLOP/s");
  const Q4KPanelRates rows_rates = measure_q4k_rows_rates(/*threads=*/2, CpuIsa::avx512, size_t(32) << 20);
  std::printf("  measured Q4_K in-place rows rates (2 threads): %.2f GB/s cold-DRAM, %.2f GFLOP/s cold-DRAM\n",
              rows_rates.bw_gbs, rows_rates.gflops);
  check(rows_rates.bw_gbs > 0.1 && rows_rates.gflops > 0.1,
        "measure_q4k_rows_rates returns positive cold-DRAM BW and GFLOP/s");
  const Q4KPanelRates mlp_rates = measure_dense_cpu_mlp_rates(/*threads=*/2, CpuIsa::avx512, size_t(32) << 20);
  std::printf("  measured dense_cpu_mlp rates (2 threads): %.2f GB/s cold-DRAM, %.2f GFLOP/s cold-DRAM\n",
              mlp_rates.bw_gbs, mlp_rates.gflops);
  check(mlp_rates.bw_gbs > 0.1 && mlp_rates.gflops > 0.1,
        "measure_dense_cpu_mlp_rates returns positive cold-DRAM BW and GFLOP/s");
  bool widths_ok = mlp_rates.widths[0] == 1 && mlp_rates.width_read_gbs[0] == mlp_rates.bw_gbs;
  for (int k = 0; k < Q4KPanelRates::kWidths; ++k)
    widths_ok = widths_ok && mlp_rates.widths[k] == kDenseCpuMlpWidths[k] && mlp_rates.width_read_gbs[k] > 0.0;
  check(widths_ok, "measure_dense_cpu_mlp_rates reads at each width, one row's its BW");
  check((dense_cpu_mlp_layout(q4k_panel_isa_from_cpu_isa(CpuIsa::avx512)) == DenseCpuMlpLayout::panels) ==
            (mlp_rates.repack_gbs > 0.0),
        "measure_dense_cpu_mlp_rates times the panels' layout where the kernel reads panels");

  // Round-trip serialization for dedicated q4k panel rates cache.
  const uint64_t qkey = q4k_panel_rates_key("TestCPU|2|avx2");
  const std::string qenc = encode_q4k_panel_rates(qkey, rates);
  check(!qenc.empty(), "encode_q4k_panel_rates succeeds");
  Q4KPanelRates qdec{};
  check(decode_q4k_panel_rates(qenc, qkey, &qdec), "decode_q4k_panel_rates round-trip ok");
  check(std::fabs(qdec.bw_gbs - rates.bw_gbs) < 1e-3 && std::fabs(qdec.gflops - rates.gflops) < 1e-3,
        "decode_q4k_panel_rates preserves values");
  {
    Q4KPanelRates wdec{};
    const std::string wenc = encode_q4k_panel_rates(qkey, mlp_rates);
    bool same = decode_q4k_panel_rates(wenc, qkey, &wdec);
    for (int k = 0; k < Q4KPanelRates::kWidths; ++k)
      same = same && wdec.widths[k] == mlp_rates.widths[k] &&
             std::fabs(wdec.width_read_gbs[k] - mlp_rates.width_read_gbs[k]) < 1e-3;
    same = same && std::fabs(wdec.repack_gbs - mlp_rates.repack_gbs) < 1e-3;
    check(same, "decode_q4k_panel_rates preserves each width's rate and the layout's");
  }
  check(!decode_q4k_panel_rates(qenc, qkey ^ 1ull, &qdec), "decode_q4k_panel_rates rejects mismatched key");
  std::string tampered = qenc;
  tampered[tampered.find("q4k ") + 4] = '9';
  check(!decode_q4k_panel_rates(tampered, qkey, &qdec), "decode_q4k_panel_rates rejects tampered checksum");

  // dense_q4k_file() detection: positive on dense Q4_K SwiGLU model, negative if MoE present or non-Q4_K.
  flyx_tensor_view t_q4k{};
  t_q4k.dtype = FLYX_DT_GGML_Q4_K;
  flyx_tensor_view t_f32{};
  t_f32.dtype = FLYX_DT_F32;
  flyx_weight weights[4]{};
  weights[0] = {&t_f32, nullptr, nullptr, FLYX_ACT_FORMAT};  // norm
  weights[1] = {&t_q4k, nullptr, nullptr, FLYX_ACT_Q8};      // gate
  weights[2] = {&t_q4k, nullptr, nullptr, FLYX_ACT_Q8};      // up
  weights[3] = {&t_q4k, nullptr, nullptr, FLYX_ACT_Q8};      // down
  flyx_block blks[2]{};
  blks[0].kind = FLYX_BLOCK_MLP;
  blks[0].mlp.hidden = 6656;
  blks[0].mlp.inter = 19968;
  blks[0].mlp.norm.w = 0;
  blks[0].mlp.gate = 1;
  blks[0].mlp.up = 2;
  blks[0].mlp.down = 3;
  blks[0].mlp.act = FLYX_MOE_SWIGLU;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 4;
  d.blocks = blks;
  d.n_blocks = 1;
  check(dense_q4k_file(d, true), "dense_q4k_file recognizes Muse-30B-shaped Q4_K SwiGLU model");
  check(!dense_q4k_file(d, false), "dense_q4k_file returns false when packed_blocks=false");
  blks[1].kind = FLYX_BLOCK_MOE;
  d.n_blocks = 2;
  check(!dense_q4k_file(d, true), "dense_q4k_file returns false when target MoE block is present");
}

}  // namespace

int main() {
  const ColdCpu& cpu = cold_cpu();
  std::printf("dense_cpu_mlp_test: avx2=%d avx_vnni=%d avx512=%d avx512_vnni=%d resolved_auto=%s\n", int(cpu.avx2),
              int(cpu.avx_vnni), int(cpu.avx512), int(cpu.vnni),
              q4k_panel_isa_name(q4k_panel_resolve_isa(Q4KPanelIsa::auto_best)));
  test_isa_resolution_and_fallback();
  test_dense_mlp_bit_exact();
  test_calibration_and_cache();
  return flyx::test::finish("dense_cpu_mlp_test");
}
