// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MoE layers: the experts' projections in rounds and prefill passes, and the router.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// Inkling-2-Mini's MoE layers: a bank of 128 experts, 8 a token (make_moe_routes).
constexpr int kMoeExperts = 128, kMoeTopK = 8;

const char* moe_dtype_name(int dtype) {
  if (dtype == FLYX_DT_GGML_NVFP4) return "NVFP4";
  if (dtype == FLYX_DT_GGML_Q2_0) return "Q2_0";
  const char* name = block_type_name(dtype);
  return name ? name : "unknown";
}

int parse_moe_dtype(const std::string& name) {
  if (name == "NVFP4") return FLYX_DT_GGML_NVFP4;
  if (name == "Q2_0") return FLYX_DT_GGML_Q2_0;
  for (const BlockType& b : kBlockTypes)
    if (name == b.name) return b.dtype;
  return -1;
}

struct MoeShape {
  const char* label;
  int E, top, H, I;
};

int bench_moe_projection(int dtype, bool down, const MoeShape& shape, const std::vector<int>& rows_list) {
  const int E = shape.E, top = shape.top, H = shape.H, I = shape.I;
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  const int max_pairs = max_rows * top;
  const bool nvfp4 = dtype == FLYX_DT_GGML_NVFP4;
  const int N = down ? H : 2 * I;
  const int blk_vals = nvfp4 ? 64 : blocks_layout(dtype).values;
  const int align_k = (!nvfp4 && (dtype == FLYX_DT_GGML_Q4_1 || dtype == FLYX_DT_GGML_Q5_1)) ? 128 : blk_vals;
  const int raw_k = down ? I : H;
  const int K = ((raw_k + align_k - 1) / align_k) * align_k;
  const size_t input_elems = size_t(down ? max_pairs : max_rows) * size_t(K);
  const char* fmt_name = moe_dtype_name(dtype);
  MoeBenchBuffers mem;
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  W.rs = rs;
  size_t expert_bytes = sizeof(float);  // include the per-expert scale
  std::vector<BlockMat> packed;
  if (nvfp4) {
    const size_t values = size_t(E) * N * K;
    uint8_t* q = mem.alloc<uint8_t>(values / 2);
    uint8_t* s = mem.alloc<uint8_t>(values / 16);
    k_fill<<<1024, 256>>>(q, values / 2, 101u, 0, 0);
    k_fill<<<1024, 256>>>(s, values / 16, 103u, 16, 32);
    W.q = q;
    W.s = s;
    expert_bytes += size_t(N) * (K / 2 + K / 16);
  } else {
    packed = block_copies(dtype, E * N, K);
    W.blk = packed.front();
    W.blk.q8 = true;
    const BlockLayout l = blocks_layout(dtype);
    expert_bytes += size_t(N) * (K / l.values) * (l.stride + sizeof(uint16_t) * l.scales);
  }

  MoeScratch sc{};
  sc.chunk_rows = max_rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.pairs = mem.alloc<int>(max_pairs);
  sc.tasks = mem.alloc<MoeTask>(size_t(kMoeTaskClasses) * (size_t(max_pairs) + size_t(E)));
  sc.n_tasks = mem.alloc<int>(kMoeTaskClasses);
  sc.stage_elems = input_elems;
  sc.q8_a = mem.alloc<int8_t>(input_elems);
  sc.q8_d = mem.alloc<float>(input_elems / 32);
  sc.q8_s = mem.alloc<float>(input_elems / 16);
  sc.down_buf = mem.alloc<float>(size_t(max_pairs) * size_t(std::max(H, 2 * I)));
  float* x = mem.alloc<float>(input_elems);
  k_fill_f<<<64, 256>>>(x, input_elems, 31u, -1.f, 2.f);
  bf16* act = mem.alloc<bf16>(std::max(size_t(max_pairs) * size_t(I), nvfp4 ? input_elems : size_t(0)));
  if (nvfp4) {
    k_fill_bf16<<<64, 256>>>(act, input_elems, 31u, -1.f, 2.f);
    sc.bf16_a = act;
  }
  float* y = mem.alloc<float>(size_t(max_rows) * size_t(H));
  float* act_f32 = nvfp4 ? mem.alloc<float>(size_t(max_pairs) * size_t(std::max(I, K))) : nullptr;  // NVFP4's float32 rows
  if (act_f32) k_fill_f<<<64, 256>>>(act_f32, size_t(max_pairs) * size_t(std::max(I, K)), 37u, -1.f, 2.f);
  // gate|up's float32 rows: the fused activations [pairs][I], or a wide round's gate|up [pairs][2 I] and, apart, its
  // activations
  float* gu_out = mem.alloc<float>(size_t(max_pairs) * 2 * size_t(I));
  float* situ_out = mem.alloc<float>(size_t(max_pairs) * size_t(I));
  int* indices = mem.alloc<int>(size_t(kMoeRouteSets) * size_t(max_pairs));
  float* ew = mem.alloc<float>(max_pairs);
  k_fill_f<<<1, 256>>>(ew, max_pairs, 23u, 0.1f, 0.05f);
  CK(cudaDeviceSynchronize());

  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions options = g_bench_opts;
  const Launch launch{st, nullptr, &options};

  auto verify_f32 = [&](const float* dev, size_t n, uint64_t* hash_out) {
    std::vector<float> host(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(host.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
    bool finite = true;
    for (float v : host)
      if (!std::isfinite(v)) {
        finite = false;
        break;
      }
    *hash_out = fnv1a_bytes(host.data(), n * sizeof(float));
    return finite;
  };
  auto verify_bf16 = [&](const bf16* dev, size_t n, uint64_t* hash_out) {
    std::vector<uint16_t> host(n);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(host.data(), dev, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    bool finite = true;
    for (uint16_t b : host)
      if ((b & 0x7F80u) == 0x7F80u) {
        finite = false;
        break;
      }
    *hash_out = fnv1a_bytes(host.data(), n * sizeof(uint16_t));
    return finite;
  };

  int mismatches = 0;
  for (int rows : rows_list) {
    const int distinct = make_moe_routes(indices, rows, E, top);
    const size_t bytes = size_t(distinct) * expert_bytes;
    // A wide round's rows (past 16; Launch::round_rows: the rounds' kernels), every call staging its rows: gate|up
    // and its activations apart, as the generic layer runs them (situ_rows).
    auto run_wide = [&](int rounds_kind, const char* label) {
      if (nvfp4) options.moe_nvfp4_rounds = rounds_kind;
      options.moe_dp4a = -1;
      Launch on = launch;
      on.round_rows = true;
      const float* in = nvfp4 ? act_f32 : x;
      auto call = [&](const int* eidx) {
        if (down) {
          moe_down(in, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc, on);
        } else {
          moe_gate_up(in, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, false, gu_out, 2 * I, &sc,
                      on);
          situ_rows(gu_out, 2 * I, I, 6.f, 8.f, situ_out, I, rows * top, st, moe_situ_exact(on, rows, W));
        }
      };
      if (down) {
        CK(cudaMemsetAsync(y, 0xFF, size_t(rows) * size_t(H) * sizeof(float), st));
      } else {
        CK(cudaMemsetAsync(gu_out, 0xFF, size_t(rows) * size_t(top) * 2 * size_t(I) * sizeof(float), st));
        CK(cudaMemsetAsync(situ_out, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(float), st));
      }
      try {
        call(indices);  // (a launcher that does not take these rows says so here, outside a capture)
      } catch (const std::exception& e) {
        std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s  not run: %s\n", down ? "down" : "gate|up", fmt_name, N, K,
                    rows, distinct, bytes / 1e6, label, e.what());
        return;
      }
      uint64_t hash = 0;
      const bool finite = down ? verify_f32(y, size_t(rows) * size_t(H), &hash)
                               : verify_f32(situ_out, size_t(rows) * size_t(top) * size_t(I), &hash);
      if (!finite) ++mismatches;
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < kMoeRouteSets; ++i) call(indices + size_t(i) * size_t(rows) * size_t(top));
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));
      const double ms = time_ms([&] { CK(cudaGraphLaunch(exec, 0)); }, 5) / kMoeRouteSets;
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(graph));
      std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s %10.2f %9.1f  %016llx  %s\n", down ? "down" : "gate|up",
                  fmt_name, N, K, rows, distinct, bytes / 1e6, label, ms * 1e3, bytes / (ms * 1e6),
                  static_cast<unsigned long long>(hash), finite ? "ok" : "NAN/INF");
    };
    if (rows > 16) {
      const int kind = nvfp4 ? kNvfp4RoundsQ8 : kNvfp4RoundsMma;  // (GGML block experts: the option does not matter)
      run_wide(kind, "wide");
      if (nvfp4) run_wide(kNvfp4RoundsMma, "mma");
      std::fflush(stdout);
      continue;
    }
    std::optional<uint64_t> ref_hash;
    auto run_case = [&](int rounds_kind, int dp4a_cfg, const char* label, bool check_ref) {
      if (nvfp4) options.moe_nvfp4_rounds = rounds_kind;
      options.moe_dp4a = dp4a_cfg;
      const bool q8 = nvfp4 && rounds_kind == kNvfp4RoundsQ8;
      // q8 gate|up reads rows the norm staged (as rounds do); its down stages the activation itself.
      if (!down) {
        if (q8) moe_stage_q8(act_f32, K, K, rows, sc, false, st);
        else if (!nvfp4) moe_stage_q8(x, K, K, rows, sc, moe_q8_mins(W), st);
      }
      auto invoke_one = [&](const int* eidx) {
        if (nvfp4 && down)
          moe_down(rounds_kind == kNvfp4RoundsMma ? x : act_f32, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc,
                   launch, rounds_kind == kNvfp4RoundsMma ? act : nullptr);
        else if (nvfp4)
          moe_gate_up(act_f32, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, gu_out, I, &sc,
                      launch, q8, nullptr);
        else if (down)
          moe_down(x, K, W, eidx, ew, rows, top, H, K, y, H, false, &sc, launch, nullptr);
        else
          moe_gate_up(x, K, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, nullptr, I, &sc, launch,
                      true, act);
      };
      if (down)
        CK(cudaMemsetAsync(y, 0xFF, size_t(rows) * size_t(H) * sizeof(float), st));
      else if (nvfp4)
        CK(cudaMemsetAsync(gu_out, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(float), st));
      else
        CK(cudaMemsetAsync(act, 0xFF, size_t(rows) * size_t(top) * size_t(I) * sizeof(bf16), st));
      invoke_one(indices);
      uint64_t hash = 0;
      const bool finite = down ? verify_f32(y, size_t(rows) * size_t(H), &hash)
                               : (nvfp4 ? verify_f32(gu_out, size_t(rows) * size_t(top) * size_t(I), &hash)
                                        : verify_bf16(act, size_t(rows) * size_t(top) * size_t(I), &hash));
      const char* status = "ok";
      if (!finite) {
        status = "NAN/INF";
        ++mismatches;
      } else if (check_ref) {
        if (!ref_hash) {
          ref_hash = hash;
        } else if (hash != *ref_hash) {
          status = "DIFF!";
          ++mismatches;
        }
      }
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < kMoeRouteSets; ++i) invoke_one(indices + size_t(i) * size_t(rows) * size_t(top));
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));
      const double ms = time_ms([&] { CK(cudaGraphLaunch(exec, 0)); }, 5) / kMoeRouteSets;
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(graph));
      std::printf("%-7s %-8s %4d %4d %4d %7d %12.3f %-11s %10.2f %9.1f  %016llx  %s\n", down ? "down" : "gate|up",
                  fmt_name, N, K, rows, distinct, bytes / 1e6, label, ms * 1e3, bytes / (ms * 1e6),
                  static_cast<unsigned long long>(hash), status);
    };
    if (nvfp4) {
      run_case(kNvfp4RoundsMma, -1, "mma", false);
      run_case(kNvfp4RoundsVec, -1, "vec", false);
      for (int c = -1; c < kMoeDp4aConfigCount; ++c) {
        if (c >= 0 && !moe_dp4a_compiled(dtype, c, !down, rows, down)) continue;
        const std::string name = c < 0 ? "q8" : (std::string("q8:") + moe_dp4a_name(c));
        run_case(kNvfp4RoundsQ8, c, name.c_str(), true);
      }
    } else {
      for (int c = -1; c < kMoeDp4aConfigCount; ++c) {
        if (c >= 0 && !moe_dp4a_compiled(dtype, c, !down, rows, down)) continue;
        run_case(kNvfp4RoundsMma, c, moe_dp4a_name(c), true);
      }
    }
    std::fflush(stdout);
  }
  CK(cudaStreamDestroy(st));
  free_copies(packed);
  return mismatches;
}

void bench_moe(int argc, char** argv) {
  auto usage = [] {
    std::fprintf(stderr,
                 "usage: cuda_bench moe [TYPE[,TYPE...]|all|all_blocks] [gu|down|both] "
                 "[inkling|qwen4|E:top:H:I] [ROWS,...]\n");
  };
  if (argc > 2 && (std::string(argv[2]) == "-h" || std::string(argv[2]) == "--help")) {
    usage();
    std::exit(0);
  }
  const std::string type_arg = argc > 2 ? argv[2] : "all";
  const std::string which = argc > 3 ? argv[3] : "both";
  const std::string shape_arg = argc > 4 ? argv[4] : "inkling";
  if (which != "gu" && which != "down" && which != "both") {
    usage();
    std::exit(2);
  }
  std::vector<int> dtypes;
  if (type_arg == "all" || type_arg == "dp4a") {
    for (int dt : kMoeDp4aTypes)
      if (dt != FLYX_DT_GGML_NVFP4) dtypes.push_back(dt);
    dtypes.push_back(FLYX_DT_GGML_NVFP4);
  } else if (type_arg == "all_blocks") {
    for (const BlockType& b : kBlockTypes) dtypes.push_back(b.dtype);
    dtypes.push_back(FLYX_DT_GGML_Q2_0);
    dtypes.push_back(FLYX_DT_GGML_NVFP4);
  } else {
    for (const std::string& tok : split_csv(type_arg)) {
      const int dt = parse_moe_dtype(tok);
      if (dt < 0) {
        std::fprintf(stderr, "moe: unknown block type \"%s\"\n", tok.c_str());
        std::exit(2);
      }
      dtypes.push_back(dt);
    }
    if (dtypes.empty()) {
      usage();
      std::exit(2);
    }
  }
  MoeShape shape{"Inkling-2-Mini", kMoeExperts, kMoeTopK, 2304, 1152};
  if (shape_arg == "inkling") {
    // default
  } else if (shape_arg == "qwen4") {
    shape = {"Qwen4-35B-A3B", 256, 8, 2048, 512};
  } else {
    int E = 0, top = 0, H = 0, I = 0;
    if (std::sscanf(shape_arg.c_str(), "%d:%d:%d:%d", &E, &top, &H, &I) != 4 || E < 1 || E > kMoeRouteMaxExperts ||
        top < 1 || top > E || top > kMoeRouteMaxTopK || H < 64 || I < 32 || H % 32 != 0 || I % 32 != 0) {
      std::fprintf(stderr, "moe: invalid shape \"%s\" (expected inkling, qwen4, or E:top:H:I with H,I%%32==0)\n",
                   shape_arg.c_str());
      std::exit(2);
    }
    shape = {"custom", E, top, H, I};
  }
  const std::vector<int> rows_list =
      argc > 5 ? parse_rows_csv(argv[5], 1, kWideBenchRows, "moe") : std::vector<int>{1, 2, 4, 6, 8, 16, 24, 32, 40, 48};

  header();
  int driver;
  CK(cudaDriverGetVersion(&driver));
  std::printf("%s, E=%d top=%d H=%d I=%d, CUDA driver API %d\n"
              "32 calls per graph, rotating expert sets, 3 warmup replays and 5 timed replays. "
              "Effective GB/s uses the distinct packed expert bytes per call.\n"
              "Gate|up reads pre-staged Q8 and writes fused SiTU in BF16 (NVFP4: float32). Down includes the weighted "
              "sum and reads staged BF16 (NVFP4 mma) or stages Q8 (packed / NVFP4 q8). Each call builds its grouping "
              "when rows > 1.\n"
              "Rows past 16 are a wide round's (the rounds' kernels as the generic layer runs them: gate|up and its "
              "SiTU apart), every call staging its rows: `wide` 8-bit inputs (NVFP4: moe_nvfp4_rounds=q8), `mma` "
              "NVFP4 on bf16 inputs (moe_nvfp4_rounds=mma).\n"
              "K rounds up to each format's block alignment (256-weight blocks: next multiple of 256; Q4_1/Q5_1: 128; "
              "NVFP4: 64; 32-weight blocks: 32). Every dp4a variant is verified bit-identical on route set 0.\n"
              "op      format      N    K rows experts  distinct_MB variant        us/call  eff_GB/s  checksum          "
              "check\n",
              shape.label, shape.E, shape.top, shape.H, shape.I, driver);
  blocks_init();
  int mismatches = 0;
  if (which == "gu" || which == "both")
    for (int dtype : dtypes) mismatches += bench_moe_projection(dtype, false, shape, rows_list);
  if (which == "down" || which == "both")
    for (int dtype : dtypes) mismatches += bench_moe_projection(dtype, true, shape, rows_list);
  if (mismatches > 0) {
    std::fprintf(stderr, "moe: %d checksum/finiteness mismatch(es) detected\n", mismatches);
    std::exit(1);
  }
}

// The MoE projections of a prefill pass on GGML block and NVFP4 experts:
//   cuda_bench moepf [TYPE|all] [ROWS] [gu|down|both] [mmq|mma16|fp4] [inkling|qwen4] [f32|f16]
// inkling: Inkling-2-Mini, 128 experts, 8 a row, gate|up K = 2304 with fused SiTU, down K = 1152 into its slots and the
// weighted sum; qwen4: Qwen4-35B-A3B, 256 experts, 8 a row, K = 2048 and 512.
// mmq: the prompt passes' kernels; mma16: options moe_mmq=0 and moe_nvfp4=0, the kernels with the rounds' bits
// (whichever launch_mma_q8 picks for the pass, moe_blocks_impl.cuh: often the wide kernel, not the 16-row one); fp4:
// NVFP4 experts with NVFP4 inputs.  f16: the down pairs in binary16 where the kernel writes them so (moe_pairs_f16).
// Rows are routed with a fixed skew (Zipf 0.8 over a shuffled bank), a type whose blocks do not divide K is skipped.
// The FNV-1a hash of the outputs stays the same as long as the bits do.
void bench_moe_prefill(int argc, char** argv) {
  const std::string type = argc > 2 ? argv[2] : "all";
  const int rows = argc > 3 ? std::atoi(argv[3]) : 1024;
  const std::string which = argc > 4 ? argv[4] : "both";
  const std::string kernel = argc > 5 ? argv[5] : "mmq";
  const std::string shape = argc > 6 ? argv[6] : "inkling";
  const std::string pairs_as = argc > 7 ? argv[7] : "f32";
  if (rows < 17 || rows > 8192 || (kernel != "mmq" && kernel != "mma16" && kernel != "fp4") ||
      (shape != "inkling" && shape != "qwen4") || (pairs_as != "f32" && pairs_as != "f16")) {
    std::printf("usage: cuda_bench moepf [TYPE|all] [ROWS 17..8192] [gu|down|both] [mmq|mma16|fp4] [inkling|qwen4] "
                "[f32|f16]\n");
    std::exit(2);
  }
  const bool qwen4 = shape == "qwen4";
  const int H = qwen4 ? 2048 : 2304, I = qwen4 ? 512 : 1152, E = qwen4 ? 256 : kMoeExperts, top = kMoeTopK;
  struct Case {
    int dtype;
    const char* name;
    bool down;
  };
  const Case cases[] = {{FLYX_DT_GGML_IQ2_S, "IQ2_S", false},     {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS", false},
                        {FLYX_DT_GGML_IQ1_S, "IQ1_S", false},     {FLYX_DT_GGML_IQ2_XS, "IQ2_XS", false},
                        {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS", false}, {FLYX_DT_GGML_Q4_K, "Q4_K", false},
                        {FLYX_DT_GGML_Q2_0, "Q2_0", true},        {FLYX_DT_GGML_MXFP4, "MXFP4", true},
                        {FLYX_DT_GGML_IQ4_NL, "IQ4_NL", true},    {FLYX_DT_GGML_Q8_0, "Q8_0", false},
                        {FLYX_DT_GGML_Q8_0, "Q8_0", true},        {FLYX_DT_GGML_NVFP4, "NVFP4", false},
                        {FLYX_DT_GGML_NVFP4, "NVFP4", true},      {FLYX_DT_GGML_IQ4_XS, "IQ4_XS", false},
                        {FLYX_DT_GGML_Q5_K, "Q5_K", false},       {FLYX_DT_GGML_IQ3_S, "IQ3_S", false},
                        {FLYX_DT_GGML_Q3_K, "Q3_K", false},       {FLYX_DT_GGML_Q6_K, "Q6_K", false},
                        {FLYX_DT_GGML_Q4_K, "Q4_K", true},        {FLYX_DT_GGML_Q5_K, "Q5_K", true},
                        {FLYX_DT_GGML_Q6_K, "Q6_K", true},        {FLYX_DT_GGML_IQ4_XS, "IQ4_XS", true},
                        {FLYX_DT_GGML_Q5_0, "Q5_0", false},       {FLYX_DT_GGML_Q5_0, "Q5_0", true}};
  header();
  std::printf("%s prefill experts, H=%d I=%d E=%d top=%d, %d rows, Zipf 0.8 routes, down pairs %s\n"
              "op      format    rows       us   eff_TOPS  checksum\n",
              qwen4 ? "Qwen4-35B-A3B" : "Inkling-2-Mini", H, I, E, top, rows, pairs_as.c_str());
  blocks_init();
  // Routes: each row takes `top` distinct experts drawn with weights 1 / (rank + 1)^0.8 of a shuffled bank.
  std::vector<int> routes(size_t(rows) * top);
  {
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    auto next = [&] {
      seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
      return seed;
    };
    std::vector<int> bank(E);
    std::iota(bank.begin(), bank.end(), 0);
    for (int i = E - 1; i > 0; --i) std::swap(bank[size_t(i)], bank[size_t(next() % uint64_t(i + 1))]);
    std::vector<double> cdf(E);
    double total = 0;
    for (int i = 0; i < E; ++i) cdf[size_t(i)] = total += 1.0 / std::pow(double(i + 1), 0.8);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < top; ++k) {
        int e;
        do {
          const double u = double(next() >> 11) * (1.0 / 9007199254740992.0) * total;
          e = bank[size_t(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin())];
        } while (std::find(routes.begin() + ptrdiff_t(r) * top, routes.begin() + ptrdiff_t(r) * top + k, e) !=
                 routes.begin() + ptrdiff_t(r) * top + k);
        routes[size_t(r) * top + size_t(k)] = e;
      }
  }
  MoeBenchBuffers mem;
  const size_t pairs = size_t(rows) * top;
  int* eidx = mem.alloc<int>(pairs);
  CK(cudaMemcpy(eidx, routes.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
  float* ew = mem.alloc<float>(pairs);
  k_fill_f<<<64, 256>>>(ew, pairs, 23u, 0.05f, 0.1f);
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  MoeScratch sc{};
  sc.chunk_rows = rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.pairs = mem.alloc<int>(pairs);
  sc.tasks = mem.alloc<MoeTask>(pairs + E);
  sc.n_tasks = mem.alloc<int>(1);
  sc.stage_elems = pairs * std::max(H, I);
  sc.q8_a = mem.alloc<int8_t>(sc.stage_elems * sizeof(bf16));
  sc.q8_d = mem.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = mem.alloc<float>(sc.stage_elems / 16);
  sc.down_buf = mem.alloc<float>(pairs * H);
  float* x = mem.alloc<float>(size_t(rows) * H);
  k_fill_f<<<256, 256>>>(x, size_t(rows) * H, 31u, -1.f, 2.f);
  float* act = mem.alloc<float>(pairs * I);
  k_fill_f<<<256, 256>>>(act, pairs * I, 37u, -1.f, 2.f);
  float* gu_out = mem.alloc<float>(pairs * I);
  float* y = mem.alloc<float>(size_t(rows) * H);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions options = g_bench_opts;
  options.moe_mmq = kernel == "mmq";
  options.moe_pairs_f16 = pairs_as == "f16";  // down: the pairs in binary16 where the kernel writes them so
  options.moe_nvfp4 = kernel == "fp4" ? 2 : kernel == "mmq" ? 1 : 0;  // FP4 inputs, bf16 ones, the 16-row kernel
  // A prompt pass's launch scratch (its zero-between-launches counters: the experts' tile queue), the rest unused.
  const size_t scratch_size = scratch_bytes(16, int(std::max(H, I)));
  const Scratch scratch = scratch_in(mem.alloc<uint8_t>(scratch_size), scratch_size, 16, int(std::max(H, I)));
  const Launch launch{st, &scratch, &options};
  auto hash_of = [&](const float* p, size_t n) {
    std::vector<float> host(n);
    CK(cudaMemcpy(host.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    const auto* b = reinterpret_cast<const uint8_t*>(host.data());
    uint64_t h = 14695981039346656037ull;
    for (size_t j = 0; j < n * sizeof(float); ++j) h = (h ^ b[j]) * 1099511628211ull;
    return h;
  };
  for (const Case& c : cases) {
    if (type != "all" && type != c.name) continue;
    const bool down = c.down;
    if ((which == "gu" && down) || (which == "down" && !down)) continue;
    const int N = down ? H : 2 * I, K = down ? I : H;
    const bool nvfp4 = c.dtype == FLYX_DT_GGML_NVFP4;  // the planes NVFP4 experts load into, random codes and scales
    const BlockLayout l = blocks_layout(c.dtype);
    if (!nvfp4 && K % l.values) continue;
    std::vector<BlockMat> packed;
    ExpertMat W{};
    W.n_experts = E;
    W.N = N;
    W.rs = rs;
    uint8_t *fp4_q = nullptr, *fp4_s = nullptr;
    if (nvfp4) {
      const size_t values = size_t(E) * N * K;
      CK(cudaMalloc(&fp4_q, values / 2));
      CK(cudaMalloc(&fp4_s, values / 16));
      k_fill<<<1024, 256>>>(fp4_q, values / 2, 101u, 0, 0);
      k_fill<<<1024, 256>>>(fp4_s, values / 16, 103u, 16, 32);
      W.q = fp4_q;
      W.s = fp4_s;
      sc.bf16_a = reinterpret_cast<bf16*>(sc.q8_a);  // the 16-row kernel's staged rows (stage_elems * 2 bytes)
      if (kernel == "fp4" && !sc.a4 && moe_w4a4_supported()) {  // the FP4 inputs' planes (moe_quant_a4)
        sc.a4_bytes = std::max(moe_a4_bytes(rows, H), moe_a4_bytes(int(pairs), I));
        sc.a4 = mem.alloc<uint8_t>(sc.a4_bytes);
      }
    } else {
      packed = block_copies(c.dtype, E * N, K);
      W.blk = packed.front();
      W.blk.q8 = true;
    }
    const double macs = double(pairs) * N * K;
    {
      // Binary16 pairs (option moe_pairs_f16) as moe_layer takes them: where this pass's down kernel writes them so.
      MoeScratch sc16 = sc;
      const bool pairs16 = down && options.moe_pairs_f16 &&
                           moe_down_pairs16(nvfp4, nvfp4 ? -1 : c.dtype, !nvfp4, rows, top, H, K, &sc, launch);
      if (pairs16) sc16.down16 = reinterpret_cast<__half*>(sc.down_buf);
      if (down && options.moe_pairs_f16 && !pairs16) std::printf("(float32 pairs: this kernel writes no binary16 ones)\n");
      auto call = [&] {
        if (down) moe_down(act, I, W, eidx, ew, rows, top, H, K, y, H, false, pairs16 ? &sc16 : &sc, launch);
        else moe_gate_up(x, H, W, eidx, rows, top, I, K, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, gu_out, I, &sc, launch);
      };
      CK(cudaStreamSynchronize(st));
      double ms = 0;
      {
        for (int i = 0; i < 3; ++i) call();
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < 10; ++i) call();
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        ms = t / 10;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
      }
      const uint64_t h = down ? hash_of(y, size_t(rows) * H) : hash_of(gu_out, pairs * I);
      std::printf("%-7s %-8s %5d %8.1f %9.2f  %016llx\n", down ? "down" : "gate|up", c.name, rows, ms * 1e3,
                  2 * macs / (ms * 1e9), static_cast<unsigned long long>(h));
      std::fflush(stdout);
    }
    if (nvfp4) {
      CK(cudaFree(fp4_q));
      CK(cudaFree(fp4_s));
    } else {
      free_copies(packed);
    }
  }
  CK(cudaStreamDestroy(st));
}

// Experts in prefill passes, gate|up with the model's activation fused:
//   cuda_bench moe_prefill [gptoss|q8_0|mxfp4|bf16] [ROWS...]   (256 1024 4096 rows by default)
// Gemma 4 26B-A4B's (128 experts, 8 a row, H 2816, I 704: gate|up in Q4_K and down in Q5_1, or both in the type named)
// or gpt-oss-20b's (32 experts, 4 a row, H = I = 2880, MXFP4), the rows' experts random; us a call, staging and
// grouping included, and TOPS.  bf16: the GPU table's configuration, then each of kMoeBf16PassConfigs.
void bench_moe_prefill_models(int argc, char** argv) {
  header();
  const std::string shape = argc > 2 && !std::isdigit(static_cast<unsigned char>(argv[2][0])) ? argv[2] : "";
  const bool gptoss = shape == "gptoss";
  const int H = gptoss ? 2880 : 2816, I = gptoss ? 2880 : 704, E = gptoss ? 32 : 128, top = gptoss ? 4 : 8;
  const int one = shape == "q8_0" ? FLYX_DT_GGML_Q8_0 : shape == "mxfp4" || gptoss ? FLYX_DT_GGML_MXFP4 : 0;
  const int gu_type = one ? one : FLYX_DT_GGML_Q4_K, dn_type = one ? one : FLYX_DT_GGML_Q5_1;
  std::vector<int> list;
  for (int i = shape.empty() ? 2 : 3; i < argc; ++i) list.push_back(std::atoi(argv[i]));
  if (list.empty()) list = {256, 1024, 4096};
  const int max_rows = *std::max_element(list.begin(), list.end()), max_pairs = max_rows * top;
  MoeBenchBuffers mem;
  const bool bf = shape == "bf16";
  std::vector<BlockMat> gu, dn;
  if (!bf) gu = block_copies(gu_type, E * 2 * I, H), dn = block_copies(dn_type, E * H, I);
  float* rs = mem.alloc<float>(E);
  k_fill_f<<<1, 256>>>(rs, E, 7u, 0.5f, 0.5f);
  ExpertMat Wgu{}, Wdn{};
  Wgu.n_experts = Wdn.n_experts = E;
  Wgu.N = 2 * I;
  Wdn.N = H;
  Wgu.rs = Wdn.rs = rs;
  if (bf) {
    bf16* wg = mem.alloc<bf16>(size_t(E) * 2 * I * H);
    bf16* wd = mem.alloc<bf16>(size_t(E) * H * I);
    k_fill_bf16<<<1024, 256>>>(wg, size_t(E) * 2 * I * H, 41u, -0.05f, 0.1f);
    k_fill_bf16<<<1024, 256>>>(wd, size_t(E) * H * I, 43u, -0.05f, 0.1f);
    Wgu.w = wg;
    Wdn.w = wd;
  } else {
    Wgu.blk = gu.front();
    Wdn.blk = dn.front();
    Wgu.blk.q8 = Wdn.blk.q8 = true;
  }
  MoeScratch sc{};
  sc.chunk_rows = max_rows;
  sc.max_experts = E;
  sc.max_top_k = top;
  sc.mxfp4_passes = one == FLYX_DT_GGML_MXFP4;  // every expert MXFP4 (state.cpp): its passes' pass kernels
  sc.pairs = mem.alloc<int>(max_pairs);
  sc.tasks = mem.alloc<MoeTask>(max_pairs);
  sc.n_tasks = mem.alloc<int>(1);
  sc.stage_elems = std::max(size_t(max_rows) * H, size_t(max_pairs) * I);
  sc.q8_a = mem.alloc<int8_t>(sc.stage_elems);
  sc.q8_d = mem.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = mem.alloc<float>(sc.stage_elems / 16);
  sc.bf16_a = mem.alloc<bf16>(sc.stage_elems);  // (bf16 experts)
  sc.down_buf = mem.alloc<float>(size_t(max_pairs) * std::max(H, 2 * I));
  float* x = mem.alloc<float>(size_t(max_rows) * H);
  k_fill_f<<<256, 256>>>(x, size_t(max_rows) * H, 31u, -1.f, 2.f);
  float* act = mem.alloc<float>(size_t(max_pairs) * I);
  float* y = mem.alloc<float>(size_t(max_rows) * H);
  float* ew = mem.alloc<float>(max_pairs);
  k_fill_f<<<64, 256>>>(ew, max_pairs, 23u, 0.1f, 0.05f);
  int* eidx = mem.alloc<int>(max_pairs);
  std::vector<int> routes(max_pairs);
  std::mt19937 rng(5);
  for (int r = 0; r < max_rows; ++r) {
    std::vector<int> e(E);
    for (int i = 0; i < E; ++i) e[i] = i;
    for (int k = 0; k < top; ++k) {
      std::swap(e[k], e[k + rng() % (E - k)]);
      routes[size_t(r) * top + k] = e[k];
    }
  }
  CK(cudaMemcpy(eidx, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice));
  const Launch launch{0, nullptr, &g_bench_opts};
  std::printf("%s experts (E %d, top %d, H %d, I %d): gate|up %s fused, down %s\n"
              "   rows   gate|up us  TOPS     down us  TOPS\n", gptoss ? "gpt-oss-20b" : "Gemma 4 26B-A4B", E, top, H, I,
              bf ? "BF16" : block_type_name(gu_type), bf ? "BF16" : block_type_name(dn_type));
  const MoeAct mact = gptoss ? MoeAct{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, nullptr}  // alpha, limit
                             : MoeAct{FLYX_MOE_GELU_TANH, 0.f, 0.f, nullptr};
  std::vector<int> configs = {-1};  // the default; bf16 experts: then every configuration of their GEMMs
  if (bf) configs.insert(configs.end(), std::begin(kMoeBf16PassConfigs), std::end(kMoeBf16PassConfigs));
  for (int rows : list)
    for (const int c : configs) {
      g_bench_opts.moe_tc = c;
      const double pairs = double(rows) * top;
      const double gu_ms = time_ms([&] {
        moe_gate_up(x, H, Wgu, eidx, rows, top, I, H, mact, true, act, I, &sc, launch);
      }, 10);
      const double dn_ms = time_ms([&] { moe_down(act, I, Wdn, eidx, ew, rows, top, H, I, y, H, false, &sc, launch); },
                                   10);
      std::printf("  %5d %11.1f %5.1f %11.1f %5.1f", rows, gu_ms * 1e3, 2 * pairs * 2 * I * H / (gu_ms * 1e9),
                  dn_ms * 1e3, 2 * pairs * H * I / (dn_ms * 1e9));
      std::printf(c >= 0 ? "  (configuration %d)\n" : "\n", c);
    }
  g_bench_opts.moe_tc = -1;
  free_copies(gu);
  free_copies(dn);
}

// MXFP4 experts' exponents as the loader keeps them for the passes: a byte a block on rows of `pitch` (e8), and the
// bf16 scales 2^(e - 128) (scales); either null.  e in 118..123: scales 2^-10 to 2^-5.
__global__ void k_fill_mxfp4_exps(uint8_t* e8, int pitch, uint16_t* scales, size_t rows, int units, uint32_t seed) {
  const size_t n = rows * units;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t e = 118u + weight_hash(i, seed) % 6u;
    if (e8) e8[(i / units) * pitch + i % units] = uint8_t(e);
    if (scales) scales[i] = uint16_t((e - 1u) << 7);
  }
}

// gpt-oss's expert GEMMs in a prefill pass on every tile of a mode's pass kernels, the numbers behind
// moe_mxfp4_mxfp8_pass_rows, moe_mxfp4_bf16_pass_plan and moe_mxfp4_q8_pass_rows:
//   cuda_bench moe_pass mxfp8|bf16|q8 [E [N ...]]
// E experts (32: gpt-oss-20b's, 128: gpt-oss-120b's) of H = I = 2880, N rows an expert on average, each row routed to
// 4 experts by the same random draws every run.  Rows staged and grouped as moe_gate_up does it (bf16: also as the
// table's plan groups them, a launch a class).  Per tile: us a call of the gate|up pass writing the down pass's inputs,
// of the down pass, and their sum; * the tasks the rule picks.
void bench_moe_pass(int argc, char** argv) {
  const std::string mode = argc > 2 ? argv[2] : "";
  const int E = argc > 3 ? std::atoi(argv[3]) : 32;
  std::vector<int> per;
  for (int i = 4; i < argc; ++i) per.push_back(std::atoi(argv[i]));
  if (per.empty()) per = {16, 20, 24, 32, 64, 72, 80, 96, 128, 192, 256};
  constexpr int top_k = 4, H = 2880, I = 2880;
  const bool mx = mode == "mxfp8", b16 = mode == "bf16", q8 = mode == "q8";
  const int most = *std::max_element(per.begin(), per.end());
  bool rows_ok = size_t(most) * E / top_k <= 16384;  // a prefill pass's rows (kMaxPrefillRows), more than 16
  for (int n : per) rows_ok = rows_ok && n * E % top_k == 0 && n * E / top_k > FLYX_MAX_ROWS;
  if ((!mx && !b16 && !q8) || E < top_k || E > 256 || !rows_ok) {
    std::printf("usage: cuda_bench moe_pass mxfp8|bf16|q8 [E [ROWS_AN_EXPERT ...]]  (E 4..256; N E / 4 rows: "
                "17..16384)\n");
    std::exit(2);
  }
  if (mx && !moe_mxfp4_mxfp8_supported()) {
    std::printf("MXFP8 inputs need sm_120's block-scaled tensor cores\n");
    std::exit(2);
  }
  header();
  blocks_init();
  std::vector<void*> mem;
  auto alloc = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    mem.push_back(p);
    return p;
  };
  // the experts: random codes, their exponents in the planes MODE reads (mxfp8: E8M0 alone; bf16, q8: the scales)
  auto experts = [&](int N, int K, uint32_t seed) {
    const size_t rows = size_t(E) * N, units = size_t(K / 32), pitch = size_t(mxfp4_e8_pitch(K));
    ExpertMat W{};
    W.n_experts = E;
    W.N = N;
    auto* data = static_cast<uint8_t*>(alloc(rows * units * 16));
    k_fill<<<1024, 256>>>(data, rows * units * 16, seed, 0, 0);
    auto* e8 = mx ? static_cast<uint8_t*>(alloc(rows * pitch)) : nullptr;
    auto* scales = mx ? nullptr : static_cast<uint16_t*>(alloc(rows * units * 2));
    k_fill_mxfp4_exps<<<1024, 256>>>(e8, int(pitch), scales, rows, int(units), seed + 1);
    W.blk = BlockMat{data, scales, FLYX_DT_GGML_MXFP4, int(rows)};
    W.blk.e8 = e8;
    W.blk.mxfp8 = mx;
    W.blk.bf16 = b16;
    W.blk.q8 = q8;
    return W;
  };
  const ExpertMat w_gu = experts(2 * I, H, 101u), w_dn = experts(H, I, 201u);
  auto* bias = static_cast<float*>(alloc(size_t(E) * 2 * I * 4));
  k_fill_f<<<64, 256>>>(bias, size_t(E) * 2 * I, 7u, -0.5f, 1.f);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, bias};
  const int R_max = most * E / top_k, M_max = R_max * top_k;
  MoeScratch sc{};
  sc.pairs = static_cast<int*>(alloc(size_t(M_max) * 4));
  const int room = moe_task_room(g_bench_opts.tuning, M_max, E, R_max);  // the table's plans' (FLYX_BENCH_TUNING)
  sc.tasks = static_cast<MoeTask*>(alloc(size_t(room) * sizeof(MoeTask)));
  sc.n_tasks = static_cast<int*>(alloc(kMoeTaskClasses * sizeof(int)));
  sc.down_buf = static_cast<float*>(alloc(size_t(M_max) * 2 * I * 4));
  sc.stage_elems = std::max(size_t(R_max) * H, size_t(M_max) * I);
  const size_t q8_a = (sc.stage_elems + 255) / 256 * 256, q8_d = (sc.stage_elems / 32 * 4 + 255) / 256 * 256;
  auto* stage = static_cast<uint8_t*>(alloc(std::max(sc.stage_elems * 2, q8_a + 2 * q8_d)));
  sc.q8_a = reinterpret_cast<int8_t*>(stage);
  sc.q8_d = reinterpret_cast<float*>(stage + q8_a);
  sc.q8_s = reinterpret_cast<float*>(stage + q8_a + q8_d);
  sc.bf16_a = reinterpret_cast<bf16*>(stage);
  sc.chunk_rows = R_max;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.mxfp4_passes = true;  // gpt-oss's scratch (state.cpp): its passes' pass kernels
  auto* x = static_cast<float*>(alloc(size_t(R_max) * H * 4));
  k_fill_f<<<64, 256>>>(x, size_t(R_max) * H, 31u, -1.f, 2.f);
  auto* staged = static_cast<uint8_t*>(alloc(size_t(M_max) * I * 2 + 64));  // the down pass's inputs
  auto* eidx = static_cast<int*>(alloc(size_t(M_max) * 4));
  const Launch L = BL(0);
  const std::vector<int> tiles = mx ? std::vector<int>{16, 64, 128} : std::vector<int>{32, 64, 128};
  std::printf("gpt-oss's experts, E %d, top-4, H = I = 2880, %s passes: us a call, 10 runs after 3\n"
              "rows/expert   rows  tile   gate|up      down       sum\n", E, mode.c_str());
  for (int n : per) {
    const int R = n * E / top_k, M = R * top_k;
    std::vector<int> route(static_cast<size_t>(M));
    uint32_t h = 12345u + uint32_t(n);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < top_k; ++k) {  // 4 experts apart
        int e = 0;
        do {
          h = h * 1664525u + 1013904223u;
          e = int((h >> 8) % uint32_t(E));
        } while (std::find(route.begin() + r * top_k, route.begin() + r * top_k + k, e) != route.begin() + r * top_k + k);
        route[size_t(r) * top_k + k] = e;
      }
    CK(cudaMemcpy(eidx, route.data(), size_t(M) * 4, cudaMemcpyHostToDevice));
    // the rows staged where the passes read them (and a pass as the engine runs it)
    uint8_t* a8 = q8 || mx ? staged : nullptr;
    bf16* a16 = b16 ? reinterpret_cast<bf16*>(staged) : nullptr;
    moe_gate_up(x, H, w_gu, eidx, R, top_k, I, H, act, true, nullptr, I, &sc, L, false, a16, a8);
    const int rule = mx ? moe_mxfp4_mxfp8_pass_rows(M, E) : q8 ? moe_mxfp4_q8_pass_rows(M, E, false) : 0;
    std::vector<int> cnt(static_cast<size_t>(E), 0);
    for (int e : route) ++cnt[size_t(e)];
    // the plan's tasks as moe_gate_up groups them (ascending experts, an expert's pairs in row order), a class's
    // launch at a time
    auto run_plan = [&](const MoeTaskPlan& plan, const std::string& label, bool picked) {
      std::vector<int> pairs;
      std::vector<MoeTask> tasks(size_t(plan.off[plan.n - 1] + plan.cap[plan.n - 1]));
      std::vector<int> n_tasks(static_cast<size_t>(plan.n), 0);
      for (int e = 0; e < E; ++e) {
        const int p0 = int(pairs.size());
        for (int i = 0; i < M; ++i)
          if (route[size_t(i)] == e) pairs.push_back(i);
        const int c = int(pairs.size()) - p0;
        int k = 0;
        while (k + 1 < plan.n && c > plan.hi[k]) ++k;
        for (int off = 0; off < c; off += plan.tok[k])
          tasks[size_t(plan.off[k] + n_tasks[size_t(k)]++)] = MoeTask{e, p0 + off, std::min(plan.tok[k], c - off)};
      }
      CK(cudaMemcpy(sc.pairs, pairs.data(), pairs.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(sc.tasks, tasks.data(), tasks.size() * sizeof(MoeTask), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(sc.n_tasks, n_tasks.data(), n_tasks.size() * 4, cudaMemcpyHostToDevice));
      auto gemms = [&](bool gu) {
        for (int k = 0; k < plan.n; ++k) {
          MoeScratch sk = sc;
          sk.tasks = sc.tasks + plan.off[k];
          sk.n_tasks = sc.n_tasks + k;
          const int tok = plan.tok[k], mt = plan.cap[k];
          if (gu && mx)
            moe_mxfp4_mxfp8_pass(true, false, tok, reinterpret_cast<const uint8_t*>(sc.q8_a),
                                 reinterpret_cast<const uint8_t*>(sc.q8_d), w_gu, I, I, H, sk, mt, top_k, act, nullptr,
                                 I, L, staged, staged + size_t(M) * I);
          else if (gu && q8)
            moe_mxfp4_q8_pass(true, false, tok, sc.q8_a, sc.q8_d, w_gu, I, I, H, sk, mt, top_k, act, nullptr, I, L,
                              reinterpret_cast<int8_t*>(staged), reinterpret_cast<float*>(staged + size_t(M) * I));
          else if (gu)
            moe_mxfp4_bf16_pass(true, false, tok, sc.bf16_a, w_gu, I, I, H, sk, mt, top_k, act, nullptr, I, L, a16);
          else if (mx)
            moe_mxfp4_mxfp8_pass(false, true, tok, staged, staged + size_t(M) * I, w_dn, H, H, I, sk, mt, top_k,
                                 MoeAct{}, sc.down_buf, H, L);
          else if (q8)
            moe_mxfp4_q8_pass(false, true, tok, reinterpret_cast<const int8_t*>(staged),
                              reinterpret_cast<const float*>(staged + size_t(M) * I), w_dn, H, H, I, sk, mt, top_k,
                              MoeAct{}, sc.down_buf, H, L);
          else moe_mxfp4_bf16_pass(false, true, tok, a16, w_dn, H, H, I, sk, mt, top_k, MoeAct{}, sc.down_buf, H, L);
        }
      };
      constexpr int kWarm = 3, kRuns = 10;
      cudaEvent_t ev[3 * kRuns];
      for (cudaEvent_t& e : ev) CK(cudaEventCreate(&e));
      for (int i = 0; i < kWarm + kRuns; ++i) {
        const int t = i - kWarm;
        if (t >= 0) CK(cudaEventRecord(ev[3 * t]));
        gemms(true);
        if (t >= 0) CK(cudaEventRecord(ev[3 * t + 1]));
        gemms(false);
        if (t >= 0) CK(cudaEventRecord(ev[3 * t + 2]));
      }
      CK(cudaDeviceSynchronize());
      double gu = 0, dn = 0;
      for (int t = 0; t < kRuns; ++t) {
        float a = 0, b = 0;
        CK(cudaEventElapsedTime(&a, ev[3 * t], ev[3 * t + 1]));
        CK(cudaEventElapsedTime(&b, ev[3 * t + 1], ev[3 * t + 2]));
        gu += a, dn += b;
      }
      for (cudaEvent_t& e : ev) CK(cudaEventDestroy(e));
      gu *= 1e3 / kRuns, dn *= 1e3 / kRuns;
      std::printf("%11d %6d %5s %9.1f %9.1f %9.1f%s\n", n, R, label.c_str(), gu, dn, gu + dn, picked ? " *" : "");
    };
    for (int tok : tiles) {
      const int k_max = std::min(E, M);
      run_plan(moe_task_plan(tok, k_max + (M - k_max) / tok), std::to_string(tok), tok == rule);
    }
    if (b16) {  // the table's plan: one class, or the experts in classes by their rows, a launch a class
      const MoeTaskPlan plan = moe_mxfp4_bf16_pass_plan(g_bench_opts.tuning, M, E, R);
      std::string label;
      for (int k = 0; k < plan.n; ++k) label += (k ? "/" : "") + std::to_string(plan.tok[k]);
      run_plan(plan, label, true);
    }
    std::fflush(stdout);
  }
  for (void* p : mem) CK(cudaFree(p));
}

// A prefill pass's router on exact weights and its routing, the numbers behind moe_route_pass's shapes:
//   cuda_bench route E K TOP softmax|sigmoid [ROWS ...]
// E experts over K, the TOP best (gpt-oss-120b: 128 2880 4 softmax, with a logit bias; Inkling-2-Mini: 128 2304 8
// sigmoid, with a selection bias), the router's values bf16 values (read 16 bits a value, as both models' are), a
// pass of ROWS rows: moe_route_pass, linear_f32_pass then moe_route (its fusion=0, the same experts and weights,
// checked), and the bf16 GEMM then moe_route (a router moe_route_pass does not take), us a call, 20 runs after 3.
void bench_route(int argc, char** argv) {
  const int E = argc > 2 ? std::atoi(argv[2]) : 128, K = argc > 3 ? std::atoi(argv[3]) : 2880,
            top = argc > 4 ? std::atoi(argv[4]) : 4;
  const bool sigmoid = argc > 5 && std::string(argv[5]) == "sigmoid";
  std::vector<int> rows_list;
  for (int i = 6; i < argc; ++i) rows_list.push_back(std::atoi(argv[i]));
  if (rows_list.empty()) rows_list = {17, 64, 256, 1023, 1024, 2048, 4096, 8192, 16384};
  const int most = *std::max_element(rows_list.begin(), rows_list.end());
  if (E < 1 || E > kMoeRouteMaxExperts || top < 1 || top > E || K < 8 || K % 8 || most > 16384) {
    std::printf("usage: cuda_bench route E K TOP softmax|sigmoid [ROWS ...]  (K %% 8 == 0, rows up to 16384)\n");
    std::exit(2);
  }
  header();
  std::vector<void*> mem;
  auto alloc = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 0, bytes));
    mem.push_back(p);
    return p;
  };
  const size_t sbytes = scratch_bytes(most, K);
  Scratch sc = scratch_in(alloc(sbytes), sbytes, most, K);
  Launch L = BL(0);
  L.scratch = &sc;
  auto* x = static_cast<float*>(alloc(size_t(most) * K * 4));
  k_fill_f<<<256, 256>>>(x, size_t(most) * K, 11u, -2.f, 4.f);
  auto* w16 = static_cast<bf16*>(alloc(size_t(E) * K * 2));
  k_fill_bf16<<<256, 256>>>(w16, size_t(E) * K, 12u, -0.1f, 0.2f);
  auto* lb = static_cast<float*>(alloc(size_t(E) * 4));
  k_fill_f<<<4, 256>>>(lb, size_t(E), 13u, -0.5f, 1.f);
  const float* logit_bias = sigmoid ? nullptr : lb;  // gpt-oss: the router's bias; Inkling-2: a selection bias
  const float* sel_bias = sigmoid ? lb : nullptr;
  const RoundWeight rw{nullptr, w16};
  auto* logits = static_cast<float*>(alloc(size_t(most) * E * 4));
  auto* scratch = static_cast<float*>(alloc(size_t(most) * E * 4));  // moe_route_pass's
  auto* i1 = static_cast<int*>(alloc(size_t(most) * top * 4));
  auto* i2 = static_cast<int*>(alloc(size_t(most) * top * 4));
  auto* w1 = static_cast<float*>(alloc(size_t(most) * top * 4));
  auto* w2 = static_cast<float*>(alloc(size_t(most) * top * 4));
  CK(cudaDeviceSynchronize());
  std::printf("router of %d experts over %d, the %d best (%s), bf16 values: us a call\n"
              "   rows  moe_route_pass  linear_f32_pass+moe_route  bf16 GEMM+moe_route  same\n",
              E, K, top, sigmoid ? "sigmoid" : "softmax");
  for (int R : rows_list) {
    auto route = [&](int* idx, float* w) {
      moe_route(logits, sel_bias, R, E, top, sigmoid, true, 1e-20f, 1.f, idx, w, L, logit_bias);
    };
    const bool takes = moe_route_pass_takes(x, K, rw, R, E, K, top, L);
    const double fused = takes ? 1e3 * time_ms([&] {
      moe_route_pass(x, K, rw, R, E, K, top, sel_bias, sigmoid, true, 1e-20f, 1.f, i2, w2, scratch, L, logit_bias);
    }, 20) : 0.0;
    const double apart = 1e3 * time_ms([&] {
      linear_f32_pass(x, K, rw, E, K, logits, E, R, false, 0);
      route(i1, w1);
    }, 20);
    bool same = false;
    if (takes) {
      std::vector<int> a(size_t(R) * top), b(a.size());
      std::vector<float> c(a.size()), d(a.size());
      CK(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), i2, b.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(c.data(), w1, c.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(d.data(), w2, d.size() * 4, cudaMemcpyDeviceToHost));
      same = a == b && std::memcmp(c.data(), d.data(), c.size() * 4) == 0;
    }
    const double bf16_path = 1e3 * time_ms([&] {
      gemm(x, K, w16, E, K, logits, E, R, false, L);
      route(i1, w1);
    }, 20);
    std::printf("%7d  %14.1f  %25.1f  %19.1f  %s\n", R, fused, apart, bf16_path,
                takes ? (same ? "yes" : "NO") : "-");
    std::fflush(stdout);
  }
  for (void* p : mem) CK(cudaFree(p));
}

}  // namespace

std::vector<Benchmark> moe_benchmarks() {
  return {
      {"moe", "[TYPE[,TYPE...]|all|all_blocks] [gu|down|both] [inkling|qwen4|E:top:H:I] [ROWS,...]",
       "fused gate|up and down projections in rounds by dp4a variant and rows, each variant's bits checked",
       kOwnMemory, [](int c, char** v) { return bench_moe(c, v), 0; }},
      {"moepf", "[TYPE|all] [ROWS] [gu|down|both] [mmq|mma16|fp4] [inkling|qwen4] [f32|f16]",
       "prefill MoE projections by block type and kernel", kOwnMemory,
       [](int c, char** v) { return bench_moe_prefill(c, v), 0; }},
      {"moe_prefill", "[gptoss|q8_0|mxfp4|bf16] [ROWS...]", "prefill experts with the model's activation fused",
       kOwnMemory, [](int c, char** v) { return bench_moe_prefill_models(c, v), 0; }},
      {"moe_pass", "mxfp8|bf16|q8 [E [N ...]]", "gpt-oss's prefill experts on every tile of the pass kernels", kOwnMemory,
       [](int c, char** v) { return bench_moe_pass(c, v), 0; }},
      {"route", "E K TOP softmax|sigmoid [ROWS ...]", "a prefill pass's router and its routing", kOwnMemory,
       [](int c, char** v) { return bench_route(c, v), 0; }},
      {"expert_cache", "",
       "the decode expert cache: a layer's plan in a graph of 28 layers, and its copies' rate against the copy engine's",
       kOwnMemory, [](int, char**) { return bench_expert_cache(), 0; }},
  };
}

}  // namespace flyx::bench
