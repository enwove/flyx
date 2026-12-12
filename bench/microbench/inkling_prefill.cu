// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2-Mini NVFP4's prompt-pass ops, each at its shape and called as the backend's regions call it
// (regions/layers.cpp, runtime/offload/hybrid_moe.cpp), over a sweep of row counts:
//
//   cuda_bench inkling [--ops a,b,...] [--rows r,r,...] [--reps N] [--ctx N] [--list]
//
// CSV on stdout: op,rows,us_median,us_min,us_max,calls_a_sample,samples.  An op of 16 rows or fewer takes what a pass
// that short takes.  A sample is enough calls back to back to last 0.3 ms (one at least), three calls first; dense
// weights come from copies in turn, so a call reads them as a layer visit does.  Ops that read the K/V cache take a
// context of --ctx positions before the pass's rows (16384).  The two rules a series is judged by:
// total time never falls with more rows, and time a row never grows (docs/design/2d-offload.md).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

using namespace flyx::cuda;
using namespace flyx::bench;

namespace {

constexpr int H = 2304, I = 1152, E = 128, K = 8;          // hidden, expert inner, experts, experts a row
constexpr int NH = 24, NKV = 8, HD = 128, DR = 16;         // heads, K/V heads, head dim, relative dim
constexpr int QD = NH * HD, KVD = NKV * HD;                // 3072, 1024
constexpr int QGR = 2 * QD + NH * DR;                      // the stacked q | gate | rel projection: 6528
constexpr int kWindow1024 = 1024, kConv = 4, kRank = 64;   // sliding window, ShortConv taps, loop controller rank
constexpr int kVocab = 201024;
constexpr int kSwCh = 2 * KVD + 2 * H;                     // a layer's ShortConv channels
constexpr float kEps = 1e-6f;

struct Mem {
  std::vector<void*> dev, host;
  template <class T>
  T* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    dev.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* pinned(size_t n) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
    host.push_back(p);
    return static_cast<T*>(p);
  }
  float* floats(size_t n, uint32_t seed, float lo, float span) {
    float* p = alloc<float>(n);
    k_fill_f<<<256, 256>>>(p, n, seed, lo, span);
    return p;
  }
  bf16* bf16s(size_t n, uint32_t seed, float lo, float span) {
    bf16* p = alloc<bf16>(n);
    k_fill_bf16<<<256, 256>>>(p, n, seed, lo, span);
    return p;
  }
  ~Mem() {
    for (void* p : dev) cudaFree(p);
    for (void* p : host) cudaFreeHost(p);
  }
};

// Copies of a Q8_0 matrix [N][K] with 8-bit inputs, enough to leave L2 (48 at most).
std::vector<BlockMat> q8_copies(Mem& mem, int N, int cols) {
  const BlockLayout l = blocks_layout(FLYX_DT_GGML_Q8_0);
  const size_t blocks = size_t(N) * cols / l.values, bytes = blocks * (l.stride + 2 * l.scales);
  const int n = int(std::min<size_t>(48, (128ull << 20) / bytes + 2));
  std::vector<BlockMat> w;
  for (int c = 0; c < n; ++c) {
    uint8_t* data = mem.alloc<uint8_t>(blocks * l.stride);
    uint16_t* scales = mem.alloc<uint16_t>(blocks * l.scales);
    k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + c, 0, 0);
    k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + c);
    BlockMat m{data, scales, FLYX_DT_GGML_Q8_0, N};
    m.q8 = true;
    w.push_back(m);
  }
  return w;
}

struct Sample {
  double med, lo, hi;
  int calls, n;
};

Sample time_op(const std::function<void()>& f, cudaStream_t st, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  auto timed = [&](int calls) {
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < calls; ++i) f();
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return double(ms) * 1e3 / calls;
  };
  for (int i = 0; i < 3; ++i) f();
  CK(cudaStreamSynchronize(st));
  const double once = timed(1);
  const int calls = int(std::clamp(std::ceil(300.0 / std::max(once, 1.0)), 1.0, 128.0));
  std::vector<double> v;
  for (int i = 0; i < reps; ++i) v.push_back(timed(calls));
  std::sort(v.begin(), v.end());
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return {v[v.size() / 2], v.front(), v.back(), calls, reps};
}

struct Args {
  std::vector<std::string> ops;
  std::vector<int> rows;
  int reps = 5, ctx = 16384;
};

// Everything the ops share, sized for the widest sweep.
struct Bench {
  Mem mem;
  KernelOptions opt;
  Scratch scratch;
  cudaStream_t st = nullptr;
  int most = 0, ctx = 0;
  DevParams* P = nullptr;
  Launch launch() const {
    Launch L;
    L.st = st;
    L.scratch = &scratch;
    L.opt = &opt;
    return L;
  }
};

// An op: prepare() makes its buffers once (sized for b.most rows); run(R) is the pass's launches at R rows.
struct Op {
  std::string name, shape;
  std::function<std::function<void(int)>(Bench&)> prepare;
  int max_rows = 32768;
};

// Distinct experts a row, drawn with weights 1 / (rank + 1)^0.8 of a shuffled bank (cuda_bench moepf's routes).
std::vector<int> zipf_routes(int rows) {
  std::vector<int> routes(size_t(rows) * K), bank(E);
  uint64_t seed = 0x9e3779b97f4a7c15ull;
  auto next = [&] {
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    return seed;
  };
  std::iota(bank.begin(), bank.end(), 0);
  for (int i = E - 1; i > 0; --i) std::swap(bank[size_t(i)], bank[size_t(next() % uint64_t(i + 1))]);
  std::vector<double> cdf(E);
  double total = 0;
  for (int i = 0; i < E; ++i) cdf[size_t(i)] = total += 1.0 / std::pow(double(i + 1), 0.8);
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < K; ++k) {
      int e;
      do {
        const double u = double(next() >> 11) * (1.0 / 9007199254740992.0) * total;
        e = bank[size_t(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin())];
      } while (std::find(routes.begin() + ptrdiff_t(r) * K, routes.begin() + ptrdiff_t(r) * K + k, e) !=
               routes.begin() + ptrdiff_t(r) * K + k);
      routes[size_t(r) * K + k] = e;
    }
  return routes;
}

// The experts' scratch of a pass of up to `most` rows, as state.cpp lays it out for a model with NVFP4 experts.
struct Experts {
  MoeScratch sc{};
  float* down_buf = nullptr;
  float* act = nullptr;
  int* eidx = nullptr;
  float* ew = nullptr;
};
Experts expert_scratch(Bench& b) {
  Experts x;
  const size_t pairs = size_t(b.most) * K;
  x.down_buf = b.mem.alloc<float>(pairs * std::max(2 * I, H));
  x.act = b.mem.alloc<float>(pairs * I);
  x.eidx = b.mem.alloc<int>(pairs);
  const std::vector<int> routes = zipf_routes(b.most);
  CK(cudaMemcpy(x.eidx, routes.data(), pairs * sizeof(int), cudaMemcpyHostToDevice));
  x.ew = b.mem.floats(pairs, 23u, 0.4f, 1.2f);
  MoeScratch& sc = x.sc;
  sc.pairs = b.mem.alloc<int>(pairs);
  sc.tasks = b.mem.alloc<MoeTask>(size_t(moe_task_room(b.opt.tuning, int(pairs), E, b.most)));
  sc.n_tasks = b.mem.alloc<int>(kMoeTaskClasses);
  sc.down_buf = x.down_buf;
  const size_t chunk = std::min(b.most, 256);
  sc.stage_elems = std::max(chunk * H, chunk * K * I);
  // the 8-bit views hold a whole pass's packed inputs (RowNeeds::moe_mmq_inputs: the Q8_0 layers' down, K x I a row)
  const size_t q8 = std::max(sc.stage_elems, size_t(b.most) * K * I);
  sc.prompt_q8_elems = q8;
  const size_t a4 = moe_w4a4_supported() ? std::max(moe_a4_bytes(b.most, H), moe_a4_bytes(b.most * K, I)) : 0;
  auto align = [](size_t n) { return (n + 255) / 256 * 256; };
  const size_t q8_a = align(q8), q8_d = align((q8 + 31) / 32 * 4), q8_s = align((q8 + 15) / 16 * 4);
  uint8_t* stage = b.mem.alloc<uint8_t>(std::max({sc.stage_elems * 2, q8_a + q8_d + q8_s, a4}));
  sc.q8_a = reinterpret_cast<int8_t*>(stage);
  sc.q8_d = reinterpret_cast<float*>(stage + q8_a);
  sc.q8_s = reinterpret_cast<float*>(stage + q8_a + q8_d);
  sc.bf16_a = reinterpret_cast<bf16*>(stage);
  sc.chunk_rows = int(chunk);
  sc.group_rows = b.most;
  sc.max_experts = E;
  sc.max_top_k = K;
  if (a4) {
    sc.a4 = stage;
    sc.a4_bytes = a4;
  }
  return x;
}

// Inkling-2's routed experts: 3D NVFP4 (per-expert gains) in 20 layers, Q8_0 blocks in 4.  `ram`: their planes in
// mapped host memory, read over the bus (the cold experts' path where the GPU reads them there).
ExpertMat expert_matrix(Bench& b, bool nvfp4, bool down, bool ram) {
  const int N = down ? H : 2 * I, cols = down ? I : H;
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  W.rs = b.mem.floats(E, 7u, 0.5f, 0.5f);
  const size_t values = size_t(E) * N * cols;
  auto place = [&](uint8_t* dev, size_t bytes) -> uint8_t* {
    if (!ram) return dev;
    uint8_t* h = b.mem.pinned<uint8_t>(bytes);
    CK(cudaMemcpy(h, dev, bytes, cudaMemcpyDeviceToHost));
    return h;
  };
  if (nvfp4) {
    uint8_t* q = b.mem.alloc<uint8_t>(values / 2);
    uint8_t* s = b.mem.alloc<uint8_t>(values / 16);
    k_fill<<<1024, 256>>>(q, values / 2, 101u + down, 0, 0);
    k_fill<<<1024, 256>>>(s, values / 16, 103u + down, 16, 32);
    W.q = place(q, values / 2);
    W.s = place(s, values / 16);
  } else {
    const BlockLayout l = blocks_layout(FLYX_DT_GGML_Q8_0);
    const size_t blocks = values / l.values;
    uint8_t* data = b.mem.alloc<uint8_t>(blocks * l.stride);
    uint16_t* scales = b.mem.alloc<uint16_t>(blocks * l.scales);
    k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + down, 0, 0);
    k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + down);
    W.blk = BlockMat{place(data, blocks * l.stride),
                     reinterpret_cast<uint16_t*>(place(reinterpret_cast<uint8_t*>(scales), blocks * l.scales * 2)),
                     FLYX_DT_GGML_Q8_0, E * N};
    W.blk.q8 = true;
  }
  return W;
}

std::vector<Op> ops() {
  std::vector<Op> list;
  auto add = [&](std::string name, std::string shape, std::function<std::function<void(int)>(Bench&)> f,
                 int max_rows = 32768) { list.push_back({std::move(name), std::move(shape), std::move(f), max_rows}); };

  add("embed", "k_embed_blocks Q8_0 201024x2304", [](Bench& b) {
    auto w = q8_copies(b.mem, kVocab, H);
    w.resize(1);
    int* tok = b.mem.alloc<int>(b.most);
    std::vector<int> ids(b.most);
    std::mt19937 rng(3);
    for (int& t : ids) t = int(rng() % 200058u);
    CK(cudaMemcpy(tok, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    float* x = b.mem.alloc<float>(size_t(b.most) * H);
    return [=, &b](int R) { embed_blocks(tok, w[0], H, x, R, b.st); };
  });
  add("rmsnorm", "k_rmsnorm f32 x 2304", [](Bench& b) {
    float* x = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
    float* w = b.mem.floats(H, 5u, 0.5f, 1.f);
    float* y = b.mem.alloc<float>(size_t(b.most) * H);
    return [=, &b](int R) { rmsnorm(x, H, w, 0.f, kEps, y, H, R, H, b.st); };
  });
  for (const int nq : {1, 3, 4}) {
    // 1: every sublayer's mix; 3: a full-attention layer's q, k, v; 4: a looped visit's messages (the lean kernel)
    const std::string name = nq == 4 ? "loop_msg" : "res_mix" + std::to_string(nq);
    add(name, "k_attn_res_mix" + std::string(nq == 4 ? "_lean4" : "<" + std::to_string(nq) + ">") + " bank 3 x 2304",
        [nq](Bench& b) {
          constexpr int depth = 3;
          float* bank = b.mem.floats(size_t(depth) * b.most * H, 41u, -1.f, 2.f);
          float* cur = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
          float* q = b.mem.floats(size_t(nq) * H, 43u, -0.05f, 0.1f);
          float* out = b.mem.alloc<float>(size_t(nq) * b.most * H);
          return [=, &b](int R) { attn_res_mix(bank, depth, cur, q, nq, R, H, out, b.st, nq == 4); };
        });
  }
  // A controller's own launches: what a pass runs where the GPU's table names the down GEMM's configuration
  // ([[prefill_tc]]: loop_ctrl_down_ruled).  A pass without such a rule runs a block's controllers together (option
  // loop_ctrl_stack), which `cuda_bench loopstack` times against these launches.
  const char* const own_launches = "a controller's own launches: loop_ctrl_prep_bf16 + bf16 64x4608 + "
                                   "k_loop_ctrl_up_apply (<=16 rows: loop_control)";
  add("loop_ctrl", own_launches, [](Bench& b) {
    float* cur = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
    float* msg = b.mem.floats(size_t(b.most) * H, 33u, -1.f, 2.f);
    std::vector<bf16*> down, gf;
    for (int c = 0; c < 96; ++c) {  // 85 MB: from DRAM, as a visit reads them
      down.push_back(b.mem.bf16s(size_t(kRank) * 2 * H, 51u + c, -0.05f, 0.1f));
      gf.push_back(b.mem.bf16s(size_t(2) * H * kRank, 281u + c, -0.05f, 0.1f));
    }
    float* gate = b.mem.alloc<float>(size_t(b.most) * kRank);
    float* out = b.mem.alloc<float>(size_t(b.most) * H);
    float* rs = b.mem.alloc<float>(size_t(kLoopGates) * FLYX_MAX_ROWS * loop_row_floats(kRank));
    auto at = std::make_shared<size_t>(0);
    return [=, &b](int R) {
      const size_t c = (*at)++ % down.size();
      if (R <= FLYX_MAX_ROWS) {  // loop_as_round: the controller as rounds run it
        const LoopGate g{cur,   msg, RoundWeight{nullptr, down[c]}, RoundWeight{nullptr, gf[c]},
                         RoundWeight{nullptr, gf[c] + size_t(H) * kRank}, out};
        loop_control(&g, 1, R, H, kRank, rs, b.launch());
        return;
      }
      loop_ctrl_prep_bf16(cur, msg, R, H, b.scratch.abuf, b.st);
      gemm_presplit(down[c], kRank, 2 * H, gate, kRank, R, false, b.launch());
      loop_ctrl_up_apply(gate, gf[c], kRank, cur, msg, R, H, out, b.st);
    };
  });
  // loop_ctrl's three launches of a pass, one at a time (passes of more than 16 rows)
  for (const int part : {0, 1, 2}) {
    add(part == 0 ? "loop_prep" : part == 1 ? "loop_down" : "loop_up",
        part == 0 ? "k_loop_ctrl_prep_bf16 x 4608" : part == 1 ? "k_gemm_tc bf16 64x4608" : "k_loop_ctrl_up_apply",
        [part](Bench& b) {
          float* cur = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
          float* msg = b.mem.floats(size_t(b.most) * H, 33u, -1.f, 2.f);
          std::vector<bf16*> w;
          for (int c = 0; c < 96; ++c) w.push_back(b.mem.bf16s(size_t(kRank) * 2 * H, 51u + c, -0.05f, 0.1f));
          float* gate = b.mem.floats(size_t(b.most) * kRank, 35u, -1.f, 2.f);
          float* out = b.mem.alloc<float>(size_t(b.most) * H);
          auto at = std::make_shared<size_t>(0);
          return [=, &b](int R) {
            const bf16* W = w[(*at)++ % w.size()];
            if (part == 0) loop_ctrl_prep_bf16(cur, msg, R, H, b.scratch.abuf, b.st);
            else if (part == 1) gemm_presplit(W, kRank, 2 * H, gate, kRank, R, false, b.launch());
            else loop_ctrl_up_apply(gate, W, kRank, cur, msg, R, H, out, b.st);
          };
        });
  }
  add("loop_norm", "k_loop_ctrl_norm_rows x 2304", [](Bench& b) {
    float* v = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
    float* w = b.mem.floats(H, 5u, 0.5f, 1.f);
    float* y = b.mem.alloc<float>(size_t(b.most) * H);
    return [=, &b](int R) { loop_ctrl_norm_rows(v, w, 0.f, kEps, R, H, y, H, b.st); };
  });
  add("stage_q8", "k_stage_q8 x 2304", [](Bench& b) {
    float* x = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
    return [=, &b](int R) { blocks_stage(x, H, H, R, b.launch(), true); };
  });
  struct Proj {
    const char* name;
    int N, cols;
  };
  for (const Proj p : {Proj{"gemm_qgr", QGR, H}, Proj{"gemm_o", H, QD}, Proj{"gemm_kv", KVD, H},
                       Proj{"gemm_conv_proj", NKV * kConv, H}, Proj{"gemm_sink", NH, H}}) {
    add(p.name, "Q8_0 " + std::to_string(p.N) + "x" + std::to_string(p.cols) + " on staged 8-bit rows",
        [p](Bench& b) {
          auto w = q8_copies(b.mem, p.N, p.cols);
          float* x = b.mem.floats(size_t(b.most) * p.cols, 31u, -1.f, 2.f);
          float* y = b.mem.alloc<float>(size_t(b.most) * p.N);
          auto at = std::make_shared<size_t>(0);
          auto staged = std::make_shared<int>(0);
          return [=, &b](int R) {
            if (*staged != R) {
              blocks_stage(x, p.cols, p.cols, R, b.launch(), true);
              *staged = R;
            }
            gemm_blocks_staged(w[(*at)++ % w.size()], p.cols, y, p.N, R, false, b.launch());
          };
        });
  }
  for (const bool post : {false, true}) {
    add(post ? "sconv_post" : "sconv_kv",
        std::string("k_shortconv_pass_conv4_vec4 ") + (post ? "2304 channels, accumulate" : "1024 channels"),
        [post](Bench& b) {
          const int C = post ? H : KVD;
          float* x = b.mem.floats(size_t(b.most) * C, 31u, -1.f, 2.f);
          float* w = b.mem.floats(size_t(C) * kConv, 5u, -0.2f, 0.4f);
          const size_t stride = size_t(kConv - 1) * kSwCh;
          float* win = b.mem.alloc<float>(stride * FLYX_ROUND_SLOTS);
          float* out = b.mem.alloc<float>(size_t(b.most) * C);
          return [=, &b](int R) {
            shortconv_pass(x, C, w, nullptr, win, stride, kSlotCur, kSlotCur, kSkipNever, nullptr, 0, kSlotCur, 0,
                           kSwCh, C, kConv, post ? 0 : NKV, b.P, R, out, C, b.st, post, nullptr, true);
          };
        });
  }
  for (const bool strata : {false, true}) {
    add(strata ? "prep_copy" : "prep_warp",
        strata ? "k_rel_attn_prep<0,0> with the 2-bit K/V copy (32 blocks a row)"
               : "k_rel_attn_prep_warp FP8 K/V (8 blocks a row)",
        [strata](Bench& b) {
          const size_t pos = size_t(b.ctx) + b.most + 16;
          float* q_in = b.mem.floats(size_t(b.most) * QGR, 31u, -1.f, 2.f);
          float* kv_in = b.mem.floats(size_t(b.most) * 2 * KVD, 33u, -1.f, 2.f);
          float* qcw = b.mem.floats(size_t(NH) * HD, 35u, 0.5f, 1.f);
          float* rcw = b.mem.floats(size_t(NH) * DR, 37u, 0.5f, 1.f);
          float* q_out = b.mem.alloc<float>(size_t(b.most) * QD);
          float* r_out = b.mem.alloc<float>(size_t(b.most) * NH * DR);
          KvRef kv{b.mem.alloc<uint8_t>(pos * KVD), b.mem.alloc<uint8_t>(pos * KVD), b.mem.alloc<float>(pos * NKV),
                   b.mem.alloc<float>(pos * NKV)};
          if (strata) {
            kv.bits = 2;
            kv.words = HD * 2 / 32;
            kv.kq = b.mem.alloc<uint32_t>(pos * NKV * kv.words);
            kv.vq = b.mem.alloc<uint32_t>(pos * NKV * kv.words);
            kv.kqs = b.mem.alloc<__half2>(pos * NKV);
            kv.vqs = b.mem.alloc<__half2>(pos * NKV);
          }
          return [=, &b](int R) {
            rel_attn_prep(q_in, QGR, kv_in, KVD, kv_in + size_t(R) * KVD, KVD, q_in + 2 * QD, QGR, qcw, rcw, 22.627f,
                          8.f, kEps, 8192, 0.1f, NH, NKV, HD, DR, R, b.P, kPosPosition, !strata, q_out, r_out, kv, b.st,
                          0, 0, nullptr, true);
          };
        });
  }
  for (const bool full : {false, true}) {
    add(full ? "attn_full" : "attn_swa",
        std::string("k_rel_flash_prefill_gqa3 FP8 24:8x128, ") +
            (full ? "full context" : "sliding window 1024") + " (<=16 rows: k_rel_round_gqa)",
        [full](Bench& b) {
          const size_t pos = size_t(b.ctx) + b.most + 16;
          float* q = b.mem.floats(size_t(b.most) * QD, 31u, -0.5f, 1.f);
          float* r = b.mem.floats(size_t(b.most) * NH * DR, 33u, -0.5f, 1.f);
          float* rel_bias = b.mem.floats(size_t(1024) * DR, 35u, -0.2f, 0.4f);
          float* sink = b.mem.floats(size_t(b.most) * NH, 37u, -1.f, 2.f);
          float* gate = b.mem.floats(size_t(b.most) * QD, 39u, -1.f, 2.f);
          uint8_t* kk = b.mem.alloc<uint8_t>(pos * KVD);
          uint8_t* vv = b.mem.alloc<uint8_t>(pos * KVD);
          k_fill<<<1024, 256>>>(kk, pos * KVD, 61u, 0, 96);
          k_fill<<<1024, 256>>>(vv, pos * KVD, 63u, 0, 96);
          KvRef kv{kk, vv, b.mem.floats(pos * NKV, 65u, 0.01f, 0.02f), b.mem.floats(pos * NKV, 67u, 0.01f, 0.02f)};
          float* out = b.mem.alloc<float>(size_t(b.most) * QD);
          float* part = b.mem.alloc<float>(attention_partial_floats(FLYX_MAX_ROWS, NH, HD, 64));
          return [=, &b](int R) {
            const bool pass = R > FLYX_MAX_ROWS;
            rel_attention(q, r, kv, rel_bias, sink, NH, gate, QD, NH, NKV, HD, DR, 1024, full ? 0 : kWindow1024, R,
                          b.P, pass ? nullptr : out, QD, part, 8 /* kPrefillSplits */, b.launch(), 0, {}, pass);
          };
        },
        full ? 16384 : 32768);
  }
  add("router", "128 experts over 2304 (bf16 values): <=16 linear_f32 + moe_route, else moe_route_pass", [](Bench& b) {
    float* x = b.mem.floats(size_t(b.most) * H, 11u, -2.f, 4.f);
    std::vector<bf16*> w;
    for (int c = 0; c < 128; ++c) w.push_back(b.mem.bf16s(size_t(E) * H, 12u + c, -0.1f, 0.2f));  // 75 MB
    float* bias = b.mem.floats(E, 13u, -0.05f, 0.1f);
    float* logits = b.mem.alloc<float>(size_t(b.most) * E);
    int* idx = b.mem.alloc<int>(size_t(b.most) * K);
    float* ew = b.mem.alloc<float>(size_t(b.most) * K);
    auto at = std::make_shared<size_t>(0);
    return [=, &b](int R) {
      const RoundWeight rw{nullptr, w[(*at)++ % w.size()]};
      const Launch L = b.launch();
      if (moe_route_pass(x, H, rw, R, E, H, K, bias, true, true, 1e-20f, 8.f, idx, ew, logits, L, nullptr)) return;
      linear_f32(x, H, rw, E, H, logits, E, R, false, b.st);
      moe_route(logits, bias, R, E, K, true, true, 1e-20f, 8.f, idx, ew, L, nullptr);
    };
  });
  add("place_ids", "k_moe_place_ids, 8 pairs a row, 128 experts", [](Bench& b) {
    const std::vector<int> routes = zipf_routes(b.most);
    int* src = b.mem.alloc<int>(size_t(b.most) * K);
    CK(cudaMemcpy(src, routes.data(), routes.size() * 4, cudaMemcpyHostToDevice));
    int* slots = b.mem.alloc<int>(E);
    std::vector<int> identity(E);
    std::iota(identity.begin(), identity.end(), 0);
    CK(cudaMemcpy(slots, identity.data(), E * 4, cudaMemcpyHostToDevice));
    uint32_t* counts = b.mem.alloc<uint32_t>(2 * E);
    int* invalid = b.mem.alloc<int>(1);
    return [=, &b](int R) { moe_place_ids(src, R * K, E, slots, counts, invalid, b.st); };
  });
  // The routed experts: gate|up (SiTU fused), then down with its pairs deferred, as a pass's banks run them; their
  // weighted sum is moe_sum.
  for (const bool nvfp4 : {true, false}) {
    for (const bool ram : {false, true}) {
      for (const bool down : {false, true}) {
        const std::string name = std::string(down ? "expert_down_" : "expert_gu_") + (nvfp4 ? "nvfp4" : "q8") +
                                 (ram ? "_ram" : "");
        const std::string shape = std::string(nvfp4 ? "NVFP4 W4A4 tiles" : "Q8_0 MMQ tiles") + " 128 x " +
                                  (down ? "2304x1152" : "2304x2304") + (ram ? " in mapped host memory" : "") +
                                  " (<=16 rows: round kernels)";
        add(name, shape,
            [nvfp4, ram, down](Bench& b) {
              auto x = std::make_shared<Experts>(expert_scratch(b));
              const ExpertMat W = expert_matrix(b, nvfp4, down, ram);
              float* in = b.mem.floats(size_t(b.most) * H, 31u, -1.f, 2.f);
              k_fill_f<<<256, 256>>>(x->act, size_t(b.most) * K * I, 37u, -1.f, 2.f);
              float* y = b.mem.alloc<float>(size_t(b.most) * H);
              return [=, &b](int R) {
                MoeScratch sc = x->sc;
                const Launch L = b.launch();
                if (R > FLYX_MAX_ROWS) sc.down16 = reinterpret_cast<__half*>(sc.down_buf);
                const BankRange bank{0, E};
                if (down)
                  moe_bank_down(x->act, I, W, x->eidx, x->ew, R, K, H, I, y, H, false, &sc, L, nullptr, 0,
                                {bank, true});
                else
                  moe_bank_gate_up(in, H, W, x->eidx, R, K, I, H, MoeAct{FLYX_MOE_SITU, 4.f, 25.f}, true, x->act, I,
                                   &sc, L, false, nullptr, bank);
              };
            },
            ram ? 4096 : 32768);
      }
    }
  }
  for (const bool half : {true, false}) {
    add(half ? "moe_sum16" : "moe_sum32",
        std::string("k_moe_weighted_sum_vec4 8 slots x 2304, ") + (half ? "binary16 pairs" : "float32 pairs"),
        [half](Bench& b) {
          const size_t n = size_t(b.most) * K * H;
          float* pairs = b.mem.alloc<float>(half ? (n + 1) / 2 : n);
          float* ew = b.mem.floats(size_t(b.most) * K, 23u, 0.4f, 1.2f);
          float* y = b.mem.alloc<float>(size_t(b.most) * H);
          return [=, &b](int R) {
            moe_sum_slots(pairs, ew, R, K, H, y, false, b.st, true,
                          half ? reinterpret_cast<const __half*>(pairs) : nullptr);
          };
        });
  }
  return list;
}

std::vector<int> default_rows() {
  return {1,    2,    3,    4,    5,    6,    7,     8,     9,     12,    15,    16,    17,    18,    24,   28,
          31,   32,   33,   37,   48,   63,   64,    65,    95,    96,    97,    127,   128,   129,   160,  161,
          192,  224,  225,  255,  256,  257,  288,   384,   480,   511,   512,   513,   640,   767,   768,  769,
          896,  1023, 1024, 1025, 1280, 1535, 1536,  1537,  2047,  2048,  2049,  3071,  3072,  3073,  4095, 4096,
          4097, 6144, 8191, 8192, 8193, 12288, 16383, 16384, 16385, 24576, 32767, 32768};
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i <= s.size()) {
    const size_t j = std::min(s.find(',', i), s.size());
    if (j > i) out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

}  // namespace

int bench_inkling(int argc, char** argv, const KernelOptions& base) {
  Args a;
  const std::vector<Op> all = ops();
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
    if (k == "--list") {
      for (const Op& op : all) std::printf("%-22s %s\n", op.name.c_str(), op.shape.c_str());
      return 0;
    }
    if (!v) {
      std::fprintf(stderr, "usage: cuda_bench inkling [--ops a,b] [--rows r,r] [--reps N] [--ctx N] [--list]\n");
      return 2;
    }
    ++i;
    if (k == "--ops") a.ops = split(v);
    else if (k == "--rows")
      for (const auto& r : split(v)) a.rows.push_back(std::atoi(r.c_str()));
    else if (k == "--reps") a.reps = std::max(3, std::atoi(v));
    else if (k == "--ctx") a.ctx = std::atoi(v);
  }
  if (a.rows.empty()) a.rows = default_rows();
  std::sort(a.rows.begin(), a.rows.end());
  for (const std::string& want : a.ops)
    if (std::none_of(all.begin(), all.end(), [&](const Op& op) { return op.name == want; })) {
      std::fprintf(stderr, "cuda_bench inkling: no op named %s (--list)\n", want.c_str());
      return 2;
    }
  std::printf("op,rows,us_median,us_min,us_max,calls_a_sample,samples\n");
  blocks_init();
  for (const Op& op : all) {
    if (!a.ops.empty() && std::find(a.ops.begin(), a.ops.end(), op.name) == a.ops.end()) continue;
    Bench b;
    b.opt = base;
    // what the engine resolves for this model on top of the table (its load log; backend.cpp resolve_nvfp4_decode)
    b.opt.moe_nvfp4_rounds = kNvfp4RoundsQ8;
    b.opt.moe_situ = kSituExact;
    b.opt.moe_pairs_f16 = true;
    b.ctx = a.ctx;
    for (int r : a.rows)
      if (r <= op.max_rows) b.most = std::max(b.most, r);
    if (!b.most) continue;
    CK(cudaStreamCreateWithFlags(&b.st, cudaStreamNonBlocking));
    const size_t bytes = scratch_bytes(std::max(b.most, FLYX_MAX_ROWS), 2 * H);
    b.scratch = scratch_in(b.mem.alloc<uint8_t>(bytes), bytes, std::max(b.most, FLYX_MAX_ROWS), 2 * H);
    b.P = b.mem.alloc<DevParams>(1);
    DevParams hp{};
    hp.position = a.ctx;
    CK(cudaMemcpy(b.P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    auto run = op.prepare(b);
    CK(cudaDeviceSynchronize());
    // clocks up before the first row count: the op itself, 200 ms
    for (const auto t0 = std::chrono::steady_clock::now();
         std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(200);) {
      for (int i = 0; i < 4; ++i) run(std::min(b.most, 512));
      CK(cudaStreamSynchronize(b.st));
    }
    for (int R : a.rows) {
      if (R > op.max_rows) continue;
      const Sample s = time_op([&] { run(R); }, b.st, a.reps);
      CK(cudaGetLastError());
      std::printf("%s,%d,%.3f,%.3f,%.3f,%d,%d\n", op.name.c_str(), R, s.med, s.lo, s.hi, s.calls, s.n);
      std::fflush(stdout);
    }
    CK(cudaStreamSynchronize(b.st));
    CK(cudaStreamDestroy(b.st));
  }
  return 0;
}
