// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GPU table's choices between prompt-pass kernels (variants/prefill_shapes.h: rtx5070ti's [[rel_flash_heads]],
// [[route_pass]], [[prefill_tc]] and [[q8_0_tiles]]; rtx5090's [[q5_0_pass]]; rtx5080's [[q4_0_pass]]) give a row the
// bits the kernel without the rule gives, at every band's edges; and an MLP's gate|up pass on the pass tiles with its
// activation in their epilogue (gemm_q8_0_pass_glu) the bits of the tiles then swiglu_split.
#include "backends/cuda/variants/prefill_shapes.h"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

void check(const std::string& what, bool ok) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

template <class T>
std::vector<uint8_t> bytes_of(const T* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> v(n * sizeof(T));
  CK(cuda_copy(v.data(), p, v.size(), cudaMemcpyDeviceToHost));
  return v;
}

// Inkling-2's relative attention (24 query heads, 8 K/V heads x 128, FP8 cache, window 1024 or the full context),
// into float32 rows and into the output projection's 8-bit rows.  Passes of 17..33 rows after 1007..1009 tokens
// (the bias table's extent 1024 reached by the pass's own rows: a pass's last warp holds rows past its end, which
// take no relative bias and read no uninitialized register, under compute-sanitizer too) also run against the
// kernel without attn_full_tiles (a head a block, attn_gqa_block=0: k_rel_flash_prefill), whose bits they must give:
// a head a block with full tiles (k_rel_flash_prefill_hd128_fast), and the pass's other block, a KV head's three
// query heads in one (the grouped kernel, attn_gqa_block=1: 64 rows of each head, 32 in a pass of 32 rows or fewer),
// whose last warp holds such rows too.
void test_rel_flash(int tuned, const KernelOptions& base, const Scratch& scratch) {
  constexpr int nh = 24, nkv = 8, hd = 128, dr = 16, extent = 1024, q_dim = nh * hd, kv_dim = nkv * hd;
  for (const int window : {1024, 0}) {
    for (const int ctx : {0, 1007, 1008, 1009, 1500}) {
      for (const int rows : {17, 18, 31, 33, 64, 65, 128, 129, 256, 257, 384, 561}) {
        seed("rel_flash_heads", window, ctx, rows);
        const size_t pos = size_t(ctx) + rows + 16;
        float* q = up(randv(size_t(rows) * q_dim, 0.3));
        float* r = up(randv(size_t(rows) * nh * dr, 0.3));
        float* bias = up(randv(size_t(extent) * dr, 0.1));
        float* sink = up(randv(size_t(rows) * nh));
        float* gate = up(randv(size_t(rows) * q_dim));
        std::vector<uint8_t> k8(pos * kv_dim), v8(pos * kv_dim);
        for (auto& c : k8) c = uint8_t(rng() % 96u);
        for (auto& c : v8) c = uint8_t(rng() % 96u);
        uint8_t* dk = dev<uint8_t>(k8.size());
        uint8_t* dv = dev<uint8_t>(v8.size());
        CK(cuda_copy(dk, k8.data(), k8.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(dv, v8.data(), v8.size(), cudaMemcpyHostToDevice));
        std::vector<float> s(pos * nkv, 0.015f);
        float* ks = dev<float>(s.size());
        float* vs = dev<float>(s.size());
        CK(cuda_copy(ks, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        CK(cuda_copy(vs, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        const KvRef kv{dk, dv, ks, vs};
        DevParams* P = params(ctx);
        float* out = dev<float>(size_t(rows) * q_dim);
        float* part = dev<float>(attention_partial_floats(FLYX_MAX_ROWS, nh, hd, 8));
        auto run = [&](int tuning, bool q8, bool full_tiles = true, int gqa_block = -1) {
          KernelOptions o = base;
          o.tuning = tuning;
          o.attn_full_tiles = full_tiles;
          o.attn_gqa_block = gqa_block;
          Launch L;
          L.scratch = &scratch;
          L.opt = &o;
          rel_attention(q, r, kv, bias, sink, nh, gate, q_dim, nh, nkv, hd, dr, extent, window, rows, P,
                        q8 ? nullptr : out, q_dim, part, 8, L, 0, {}, q8);
          if (!q8) return bytes_of(out, size_t(rows) * q_dim);
          auto codes = bytes_of(scratch.q8, size_t(rows) * q_dim);
          const auto scales = bytes_of(scratch.q8_scale, size_t(rows) * q_dim / 32);
          codes.insert(codes.end(), scales.begin(), scales.end());
          return codes;
        };
        const std::string tag = std::string(window ? "sliding" : "full") + " ctx " + std::to_string(ctx) + " rows " +
                                std::to_string(rows) +
                                (rel_flash_heads(tuned, nh, nkv, hd, true, dr, extent, window, rows) ? " (a block a head)" : "");
        check("rel_flash_heads, float32 rows, " + tag, run(tuned, false) == run(-1, false));
        check("rel_flash_heads, 8-bit rows, " + tag, run(tuned, true) == run(-1, true));
        // attn_full_tiles only changes a head a block, here by attn_gqa_block=0: k_rel_flash_prefill_hd128_fast with
        // full tiles, k_rel_flash_prefill without them, the same bits (at attn_gqa_block's default, and no table rule,
        // 24:8 x 128 takes the grouped one whatever the toggle says)
        if (rows <= 33 && ctx >= 1007 && ctx <= 1009) {
          const auto none = run(-1, false, false, 0), none8 = run(-1, true, false, 0);
          check("rel_flash_heads, full tiles against none, " + tag, run(-1, false, true, 0) == none);
          check("rel_flash_heads, the grouped kernel against a head a block without full tiles, " + tag,
                run(-1, false, true, 1) == none && run(-1, true, true, 1) == none8);
        }
        for (void* p : {static_cast<void*>(q), static_cast<void*>(r), static_cast<void*>(bias),
                        static_cast<void*>(sink), static_cast<void*>(gate), static_cast<void*>(dk),
                        static_cast<void*>(dv), static_cast<void*>(ks), static_cast<void*>(vs), static_cast<void*>(P),
                        static_cast<void*>(out), static_cast<void*>(part)})
          CK(cudaFree(p));
      }
    }
  }
}

// The one-launch router pass of 128 experts over 2304, the top 8 by a sigmoid and a selection bias.
void test_route_pass(int tuned, const KernelOptions& base, const Scratch& scratch) {
  constexpr int E = 128, K = 2304, top = 8, most = 3361;
  seed("route_pass", E, K);
  float* x = up(randv(size_t(most) * K));
  const Vec weights = randv(size_t(E) * K, 0.02);
  bf16* w = up_bf16(weights);
  float* w32 = up(weights);
  float* bias = up(randv(E, 0.02));
  float* logits = dev<float>(size_t(most) * E);
  int* idx = dev<int>(size_t(most) * top);
  float* ew = dev<float>(size_t(most) * top);
  for (const int rows : {257, 560, 561, 1120, 1121, 1680, 1681, 2240, 2241, 3361}) {
    auto run = [&](int tuning, bool f32 = false) {
      KernelOptions o = base;
      o.tuning = tuning;
      Launch L;
      L.scratch = &scratch;
      L.opt = &o;
      CK(cudaMemset(idx, 0xff, size_t(rows) * top * 4));
      const RoundWeight weight = f32 ? RoundWeight{w32, nullptr} : RoundWeight{nullptr, w};
      const bool took = moe_route_pass(x, K, weight, rows, E, K, top, bias, true, true, 1e-20f, 8.f, idx, ew, logits, L,
                                       nullptr);
      auto v = bytes_of(idx, size_t(rows) * top);
      const auto weights = bytes_of(ew, size_t(rows) * top);
      v.insert(v.end(), weights.begin(), weights.end());
      v.push_back(uint8_t(took));
      return v;
    };
    check("route_pass rows " + std::to_string(rows) + " (" +
              std::to_string(route_pass_rows_a_block(tuned, E, K, true, rows)) + " rows a block by the table)",
          run(tuned) == run(-1));
    // float32 weights were not measured: the table's rule does not apply to them, whatever the rows
    check("route_pass float32 weights rows " + std::to_string(rows) + " (the kernel's own cuts)",
          run(tuned, true) == run(-1, true));
  }
  for (void* p : {static_cast<void*>(x), static_cast<void*>(w), static_cast<void*>(w32), static_cast<void*>(bias), static_cast<void*>(logits),
                  static_cast<void*>(idx), static_cast<void*>(ew)})
    CK(cudaFree(p));
}

// The loop controllers' down projection (bf16, 64 x 4608) on a pass's bf16 rows.
void test_prefill_tc(int tuned, const KernelOptions& base, const Scratch& scratch) {
  constexpr int N = 64, K = 4608, most = 4400;
  seed("prefill_tc", N, K);
  bf16* w = up_bf16(randv(size_t(N) * K, 0.02));
  {
    const Vec rows = randv(size_t(most) * K);
    bf16* x = up_bf16(rows);
    CK(cuda_copy(scratch.abuf, x, rows.size() * sizeof(bf16), cudaMemcpyDeviceToDevice));
    CK(cudaFree(x));
  }
  float* y = dev<float>(size_t(most) * N);
  for (const int rows : {17, 256, 257, 1024, 4096, 4097, 4400}) {
    auto run = [&](int tuning) {
      KernelOptions o = base;
      o.tuning = tuning;
      Launch L;
      L.scratch = &scratch;
      L.opt = &o;
      CK(cudaMemset(y, 0, size_t(rows) * N * 4));
      gemm_presplit(w, N, K, y, N, rows, false, L);
      return bytes_of(y, size_t(rows) * N);
    };
    check("prefill_tc rows " + std::to_string(rows) + " (configuration " +
              std::to_string(prefill_tc_cfg(tuned, N, K, rows)) + " by the table)",
          run(tuned) == run(-1));
  }
  // This GEMM is a controller's own launch.  Where the table names its configuration, a block's controllers take
  // it one after the other (regions/layers.cpp, apply_loop_ctrls through loop_ctrl_down_takes) and not the kernel of
  // all their down projections together (loop_ctrl_down, option loop_ctrl_stack), which no table configures.
  {
    KernelOptions o = base;
    Launch L;
    L.scratch = &scratch;
    L.opt = &o;
    constexpr int H = K / 2;
    bool ruled = true, unruled = true;
    for (const int rows : {257, 512, 1024, 4096, 4097, 32768}) {
      o.tuning = tuned;
      ruled = ruled && loop_ctrl_down_ruled(N, rows, H, L);
      o.tuning = -1;
      unruled = unruled && !loop_ctrl_down_ruled(N, rows, H, L);
    }
    o.tuning = tuned;
    // (rows the table leaves to the kernels' own choice, and another rank or width)
    unruled = unruled && !loop_ctrl_down_ruled(N, 17, H, L) && !loop_ctrl_down_ruled(N, 256, H, L) &&
           !loop_ctrl_down_ruled(32, 1024, H, L) && !loop_ctrl_down_ruled(N, 1024, 256, L);
    LoopDown one;
    one.cur[0] = one.msg[0] = scratch.abuf;
    one.w[0] = w;
    one.gate[0] = y;
    const bool takes_256 = loop_ctrl_down_takes(one, 1, N, 256, H, L);
    const bool takes_257 = loop_ctrl_down_takes(one, 1, N, 257, H, L);
    o.tuning = -1;
    check("prefill_tc: the controllers of a pass the table configures run their own GEMMs, the others together",
          ruled && unruled && takes_256 && !takes_257 && loop_ctrl_down_takes(one, 1, N, 257, H, L));
  }
  CK(cudaFree(w));
  CK(cudaFree(y));
}

// Wide Q8_0 projections: the table's pass tiles against the TMA kernel, with the same table's runs of K (the Q8_0
// kernels: option i8_row 0, else the per-row INT8 GEMM takes these shapes).
void test_q8_tiles(int tuned, const KernelOptions& base, const Scratch& scratch) {
  const std::pair<int, int> shapes[] = {{6528, 2304}, {2304, 3072}};
  for (const auto& [N, K] : shapes) {
    seed("q8_0_tiles", N, K);
    const BlockType& bt = block_type(FLYX_DT_GGML_Q8_0);
    BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(N) * K / 32), N);
    W.q8 = true;
    float* x = up(randv(size_t(1025) * K));
    float* y = dev<float>(size_t(1025) * N);
    const float* start = up(randv(size_t(1025) * N, 0.5));
    for (const int rows : {383, 384, 767, 768, 1025}) {
      for (const bool accumulate : {false, true}) {
        KernelOptions o = base;
        o.tuning = tuned;
        o.i8_row = 0;
        Launch L;
        L.scratch = &scratch;
        L.opt = &o;
        auto run = [&](bool ruled) {
          CK(cuda_copy(y, start, size_t(rows) * N * 4, cudaMemcpyDeviceToDevice));
          blocks_stage(x, K, K, rows, L, true);
          if (ruled) gemm_blocks_staged(W, K, y, N, rows, accumulate, L);
          else gemm_blocks_q8_cfg(gemm_blocks_q8_default(tuned, bt.dtype, N, rows), W, K, y, N, rows, accumulate, L, -1,
                                  0);
          return bytes_of(y, size_t(rows) * N);
        };
        check("q8_0_tiles " + std::to_string(N) + "x" + std::to_string(K) + " rows " + std::to_string(rows) +
                  (accumulate ? " onto y" : "") + (q8_0_tiles(tuned, N, K, rows) ? " (pass tiles)" : ""),
              run(true) == run(false));
      }
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(const_cast<float*>(start)));
  }
}

// Wide Q5_0 and IQ4_NL projections (Nemotron-H 30B-A3B's) and Q4_0 ones (Gemma 4's): a table's pass tiles against
// k_gemm_blocks_q8 in the configuration its blocks_q8 rules give, with the same table's runs of K.
struct PassTileShape {
  int n, k, from;
};
void test_packed_pass(int tuned, int dtype, const char* label, std::initializer_list<PassTileShape> shapes,
                      const KernelOptions& base, const Scratch& scratch) {
  for (const PassTileShape& s : shapes) {
    const int N = s.n, K = s.k, from = s.from;
    seed(label, N, K);
    const BlockType& bt = block_type(dtype);
    BlockMat W = up_blocks(bt.dtype, random_blocks(bt, size_t(N) * K / 32), N);
    W.q8 = true;
    constexpr int most = 589;
    float* x = up(randv(size_t(most) * K));
    float* y = dev<float>(size_t(most) * N);
    const float* start = up(randv(size_t(most) * N, 0.5));
    for (const int rows : {from - 1, from, most}) {
      const std::string tag =
          std::string(label) + " " + std::to_string(N) + "x" + std::to_string(K) + " rows " + std::to_string(rows);
      check(tag + (rows < from ? ": no rule" : ": the pass tiles"),
            gemm_q8_0_pass_takes(tuned, W, K, rows) == (rows >= from) && !gemm_q8_0_pass_takes(-1, W, K, rows));
      for (const bool accumulate : {false, true}) {
        KernelOptions o = base;
        o.tuning = tuned;
        Launch L;
        L.scratch = &scratch;
        L.opt = &o;
        auto run = [&](bool ruled) {
          CK(cuda_copy(y, start, size_t(rows) * N * 4, cudaMemcpyDeviceToDevice));
          blocks_stage(x, K, K, rows, L, true);
          if (ruled) gemm_blocks_staged(W, K, y, N, rows, accumulate, L);
          else gemm_blocks_q8_cfg(gemm_blocks_q8_default(tuned, bt.dtype, N, rows), W, K, y, N, rows, accumulate, L, -1,
                                  0);
          return bytes_of(y, size_t(rows) * N);
        };
        check(tag + (accumulate ? " onto y" : "") + ": the same bits", run(true) == run(false));
      }
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(const_cast<float*>(start)));
    CK(cudaFree(const_cast<uint8_t*>(W.data)));
    CK(cudaFree(const_cast<uint16_t*>(W.scales)));
  }
}

// An MLP's pass with the activation in the gate|up tiles' epilogue, as the fused MLP runs it (the norm's 8-bit rows
// outside the scratch, pass_rows_at, in the gate|up rows' memory), against the tiles then swiglu_split: the activated
// rows in 8 bits, their scales and the down projection of them, bit for bit, for SiLU and GELU (tanh), either
// hand-over of the stages and the tiles in each order.  The gate|up sums are one run of K under `tuned` (more runs
// keep the GEMM and swiglu_split); ruled: its table takes the pass so.  The Q8_0 kernels: option i8_row 0 (a gate|up
// the per-row INT8 GEMM takes keeps the GEMM and swiglu_split).
struct PassGluShape {
  int inter, hidden, rows;
};
void test_pass_glu(int tuned, int dtype, const char* label, bool ruled, std::initializer_list<PassGluShape> shapes,
                   const KernelOptions& base, const Scratch& scratch) {
  for (const PassGluShape& s : shapes) {
    const int I = s.inter, H = s.hidden, rows = s.rows;
    seed(label, I, H);
    const BlockType& bt = block_type(dtype);
    BlockMat gu = up_blocks(bt.dtype, random_blocks(bt, size_t(2 * I) * H / 32), 2 * I);
    BlockMat down = up_blocks(bt.dtype, random_blocks(bt, size_t(H) * I / 32), H);
    gu.q8 = down.q8 = true;
    float* x = up(randv(size_t(rows) * H));
    float* gain = up(randv(size_t(H), 1.0));
    float* proj = dev<float>(size_t(rows) * 2 * I);
    float* y = dev<float>(size_t(rows) * H);
    KernelOptions o = base;
    o.tuning = tuned;
    o.i8_row = 0;
    Launch L;
    L.scratch = &scratch;
    L.opt = &o;
    const std::string tag = std::string(label) + " " + std::to_string(2 * I) + "x" + std::to_string(H) + " rows " +
                            std::to_string(rows);
    check(tag + ": one run of K", gemm_blocks_q8_runs(tuned, 2 * I, H) == 1);
    if (ruled)
      check(tag + ": the tiles take the gate|up pass with its activation, a round's rows do not",
            gemm_blocks_pass_glu_takes(gu, H, I, rows, L) && !gemm_blocks_pass_glu_takes(gu, H, I, 16, L));
    const size_t codes = size_t(rows) * I, groups = codes / 32;
    std::vector<int> handovers{0};
    if (sm90_or_newer()) handovers.push_back(1);
    for (const int act : {int(FLYX_MOE_SWIGLU), int(FLYX_MOE_GELU_TANH)}) {
      rmsnorm_split(x, H, gain, 0.f, 1e-6f, rows, H, L, true);
      gemm_blocks_staged(gu, H, proj, 2 * I, rows, false, L);
      swiglu_split(proj, 2 * I, I, rows, L, true, nullptr, {}, act, false);
      const auto want_q = bytes_of(scratch.q8, codes), want_d = bytes_of(scratch.q8_scale, groups);
      gemm_blocks_staged(down, I, y, H, rows, false, L);
      const auto want_y = bytes_of(y, size_t(rows) * H);
      bool same = true;
      for (const int mbar : handovers)
        for (const int band : {0, 1, 2}) {
          CK(cudaMemset(scratch.q8, 0x55, codes));
          CK(cudaMemset(scratch.q8_scale, 0xFF, groups * sizeof(float)));
          CK(cudaMemset(y, 0xFF, size_t(rows) * H * sizeof(float)));
          const Scratch normed = pass_rows_at(scratch, proj, rows, H);
          Launch in = L;
          in.scratch = &normed;
          rmsnorm_split(x, H, gain, 0.f, 1e-6f, rows, H, in, true);
          gemm_q8_0_pass_glu(gu, H, I, scratch.q8, scratch.q8_scale, rows, act, in, mbar, band);
          same = same && bytes_of(scratch.q8, codes) == want_q && bytes_of(scratch.q8_scale, groups) == want_d;
          gemm_blocks_staged(down, I, y, H, rows, false, L);
          same = same && bytes_of(y, size_t(rows) * H) == want_y;
        }
      check(tag + (act == FLYX_MOE_SWIGLU ? ", SiLU" : ", GELU (tanh)") +
                ": the tiles' and swiglu_split's rows in 8 bits, and down's of them",
            same);
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(gain), static_cast<void*>(proj), static_cast<void*>(y),
                    static_cast<void*>(const_cast<uint8_t*>(gu.data)),
                    static_cast<void*>(const_cast<uint16_t*>(gu.scales)),
                    static_cast<void*>(const_cast<uint8_t*>(down.data)),
                    static_cast<void*>(const_cast<uint16_t*>(down.scales))})
      CK(cudaFree(p));
  }
}

}  // namespace

void test_prefill_shapes() {
  std::printf("the GPU tables' prompt-pass shapes (rtx5070ti, rtx5090, rtx5080), against the kernels without them\n");
  const int tuned = gemm_tuning_named("rtx5070ti");
  check("an rtx5070ti table", tuned >= 0);
  // a rule names the shape it was measured on whole: no other cache dtype, d_rel or window, no float32 router weights
  check("a shape the table did not measure keeps the kernel's own choice",
        !rel_flash_heads(tuned, 24, 8, 128, false, 16, 1024, 1024, 1024) &&  // a binary16 cache
            !rel_flash_heads(tuned, 24, 8, 128, true, 32, 1024, 1024, 1024) &&  // another d_rel
            !rel_flash_heads(tuned, 24, 8, 128, true, 16, 1024, 512, 1024) &&   // another window
            !rel_flash_heads(tuned, 24, 8, 128, true, 16, 1024, 2048, 1024) &&
            !rel_flash_heads(tuned, 24, 8, 128, true, 16, 4096, 1024, 1024) &&  // another rel_extent
            !rel_flash_heads(tuned, 24, 8, 128, true, 16, 512, 0, 1024) &&
            !route_pass_rows_a_block(tuned, 128, 2304, false, 1024) &&  // float32 weights
            !route_pass_rows_a_block(tuned, 128, 2304, false, 2241));
  check("its rules choose, and no table's none",
        rel_flash_heads(tuned, 24, 8, 128, true, 16, 1024, 1024, 1024) &&
            !rel_flash_heads(-1, 24, 8, 128, true, 16, 1024, 1024, 1024) &&
            rel_flash_heads(tuned, 24, 8, 128, true, 16, 1024, 0, 1024) && !rel_flash_heads(tuned, 24, 8, 128, true, 16, 1024, 0, 200) &&
            route_pass_rows_a_block(tuned, 128, 2304, true, 1024) == 16 &&
            route_pass_rows_a_block(-1, 128, 2304, true, 1024) == 0 &&
            prefill_tc_cfg(tuned, 64, 4608, 1024) == 6 && prefill_tc_cfg(-1, 64, 4608, 1024) == -1 &&
            q8_0_tiles(tuned, 6528, 2304, 1024) && !q8_0_tiles(tuned, 1024, 2304, 1024) &&
            !q8_0_tiles(-1, 6528, 2304, 1024));
  // the engine's options: every prompt-pass option as the backend has it
  const KernelOptions engine;
  constexpr int rows = 4400, k_max = 4608;
  const size_t bytes = scratch_bytes(rows, k_max);
  unsigned char* mem = dev<unsigned char>(bytes);
  const Scratch scratch = scratch_in(mem, bytes, rows, k_max);
  test_rel_flash(tuned, engine, scratch);
  test_route_pass(tuned, engine, scratch);
  test_prefill_tc(tuned, engine, scratch);
  test_q8_tiles(tuned, engine, scratch);
  const int rtx5090 = gemm_tuning_named("rtx5090");
  const int rtx4090 = gemm_tuning_named("rtx4090");
  check("an rtx5090 table", rtx5090 >= 0);
  check("q5_0_pass rules choose their own shapes per SKU, and no unruled table takes them",
        q5_0_pass(rtx5090, 10304, 2688, 1024) && !q5_0_pass(rtx5090, 10304, 2560, 1024) &&
            !q5_0_pass(rtx5090, 2048, 2688, 588) && q5_0_pass(tuned, 10304, 2688, 1024) &&
            q5_0_pass(tuned, 2688, 4096, 1024) && !q5_0_pass(rtx4090, 10304, 2688, 1024) &&
            !q5_0_pass(-1, 10304, 2688, 1024));
  check("iq4_nl_pass rules choose their own shapes on rtx5070ti, and no unruled table takes them",
        iq4_nl_pass(tuned, 10304, 2688, 1024) && iq4_nl_pass(tuned, 2688, 4096, 1024) &&
            !iq4_nl_pass(tuned, 10304, 2560, 1024) && !iq4_nl_pass(rtx5090, 10304, 2688, 1024) &&
            !iq4_nl_pass(-1, 10304, 2688, 1024));
  test_packed_pass(rtx5090, FLYX_DT_GGML_Q5_0, "q5_0_pass(5090)",
                   {{10304, 2688, 96}, {3712, 2688, 192}, {2688, 3712, 513}}, engine, scratch);
  test_packed_pass(tuned, FLYX_DT_GGML_Q5_0, "q5_0_pass(5070ti)",
                   {{10304, 2688, 96}, {3712, 2688, 128}, {2688, 4096, 96}}, engine, scratch);
  test_packed_pass(tuned, FLYX_DT_GGML_IQ4_NL, "iq4_nl_pass(5070ti)",
                   {{10304, 2688, 96}, {2688, 4096, 192}, {4608, 2688, 256}}, engine, scratch);
  const int rtx5080 = gemm_tuning_named("rtx5080");
  check("an rtx5080 table", rtx5080 >= 0);
  check("q4_0_pass rules choose their own shapes on rtx5080, and no unruled table takes them",
        q4_0_pass(rtx5080, 30720, 3840, 1024) && q4_0_pass(rtx5080, 2816, 2112, 1024) &&
            q4_0_pass(rtx5080, 1536, 12288, 384) && !q4_0_pass(rtx5080, 1536, 12288, 383) &&
            !q4_0_pass(rtx5080, 30720, 3712, 1024) && !q4_0_pass(rtx5080, 4224, 2816, 127) &&
            !q4_0_pass(rtx5090, 30720, 3840, 1024) && !q4_0_pass(tuned, 30720, 3840, 1024) &&
            !q4_0_pass(-1, 30720, 3840, 1024));
  // (K 2112: a last span of two blocks)
  test_packed_pass(rtx5080, FLYX_DT_GGML_Q4_0, "q4_0_pass(5080)",
                   {{8192, 3840, 96}, {3840, 4096, 96}, {4224, 2816, 128}, {2816, 2112, 128}, {3072, 2560, 128},
                    {1536, 2048, 192}},
                   engine, scratch);
  // Gemma 4 26B-A4B's dense MLP (one tile of rows, and a last one part full; down's last span of two blocks) and a
  // gate|up of 8192 x 3840; the other block types' instances under the defaults' runs, Q8_0's with K no whole
  // windows (the passes option q8_tma leaves to the tiles).
  test_pass_glu(rtx5080, FLYX_DT_GGML_Q4_0, "pass_glu(5080)", true,
                {{2112, 2816, 128}, {2112, 2816, 333}, {4096, 3840, 200}}, engine, scratch);
  test_pass_glu(-1, FLYX_DT_GGML_Q5_0, "pass_glu(Q5_0)", false, {{1856, 2688, 300}}, engine, scratch);
  test_pass_glu(-1, FLYX_DT_GGML_IQ4_NL, "pass_glu(IQ4_NL)", false, {{2304, 2688, 300}}, engine, scratch);
  test_pass_glu(-1, FLYX_DT_GGML_Q8_0, "pass_glu(Q8_0)", false, {{1344, 2944, 600}}, engine, scratch);
  CK(cudaDeviceSynchronize());
  CK(cudaFree(mem));
}

}  // namespace flyx::optest
