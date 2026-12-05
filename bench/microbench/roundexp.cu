// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench roundexp ROUTES [KEY=VALUE ...]: the expert GEMMs of a round of several sequences as the round's graph
// launches them, at Inkling-2-Mini's shape (128 experts, 8 a row, hidden 2304, intermediate 1152).  A graph of VISITS
// MoE visits, each: a filler kernel (the visit's other kernels: it reads no weights), the router (router_f32),
// moe_route and the experts' pair, every launch as the round makes it (the dependent launches of option pdl).  The
// pair of a round of 16 rows or fewer is the fused layer's (fuse=1): the rows staged in 8 bits (the boundary
// kernel's part), moe_gate_up on them (its grouping, the fused gate|up GEMM), moe_down (its staging, the down GEMM,
// the weighted sum).  The pair of a wider round is the generic layer's (fuse=0): moe_gate_up stages its rows and
// writes the raw gate and up columns, situ_rows the activation, moe_down as before; the same bits.  Visits take
// BANKS banks of 128 experts in turn, so that nothing a visit reads is still in L2, and each its own router.
//
// The rows' routes are recorded ones: ROUTES is the file bench/microbench/round_routes.py writes from a server of
// the model (its head: the commands, the file's lines): the experts of w consecutive decode rows of a prompt, by
// MoE layer.  A visit is n sessions' windows of w rows (n=8 w=2: 16 rows), a layer's after another's; the sessions
// of a visit are prompts of one set at one depth, or of several (mix).  The layers a row visits more than once are
// not in the file, so the visits are those of the others.  Or synthetic routes (syn=D,T: D distinct experts of
// which the dp4a tile makes T tasks of four pairs, at n * w rows), to move one term at a time.
//
//   n=8 w=2          sessions, rows a session
//   mix=0            1: each session of a visit a prompt of another set; 2: each at another depth; 3: both
//   layers=nvfp4     the layers whose routes and block type the visits take, as ggml-org's Inkling-2-Mini-NVFP4.gguf
//                    has them: nvfp4 (MoE layers 0-5, 18, 19: NVFP4 experts, their planes in 8 bits) or q8 (layers
//                    20-23: Q8_0 experts); layer=L: that layer's routes alone
//   fuse=-1          the pair as the fused layer launches it (1) or the generic one (0); -1: by the rows, as a round
//   visits=48 banks=6 reps=20 turns=3
//   filler=108       us of the filler kernel a visit (0: none)
//   syn=D,T          synthetic routes instead of the file's
//   expert=-1        KernelOptions::moe_expert_tasks (rows from which a task is a whole expert; 0: the dp4a tile's
//                    tasks of four pairs; -1: the GPU's table's)
//   spread=-1        KernelOptions::moe_expert_spread (pairs from which a whole-expert task takes two task slots; 0:
//                    one slot a task; -1: the GPU's table's)
//   dp4a=-1 pdl=1    KernelOptions::moe_dp4a (a configuration's index; -1: the rules'), KernelOptions::pdl
// expert, spread, dp4a and pdl take lists (expert=0,2): every combination is measured in turns, TURNS times, REPS
// launches of the graph each.  A line a combination: us a visit of the whole visit, of the visit without the
// experts' pair (filler, staging, router, route) and their difference, the experts' segment (grouping, gate|up,
// staging or activation, down, weighted sum), beside the distinct experts' bytes at the bus rate `cuda_bench stream`
// gives; and the FNV-1a hash of the last visit's outputs (a change that keeps the bits keeps it).
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

constexpr int kH = 2304, kI = 1152, kE = 128, kTop = 8;

// The visit's other kernels: `cycles` of the SM's clock, no memory read.
__global__ void k_roundexp_filler(unsigned long long cycles) {
  pdl_trigger();
  pdl_wait();
  const long long t0 = clock64();
  while (static_cast<unsigned long long>(clock64() - t0) < cycles) {
  }
}

struct Args {
  std::map<std::string, std::string> kv;
  std::string str(const char* key, const char* def) const {
    const auto it = kv.find(key);
    return it == kv.end() ? std::string(def) : it->second;
  }
  int num(const char* key, int def) const {
    const auto it = kv.find(key);
    return it == kv.end() ? def : std::atoi(it->second.c_str());
  }
  std::vector<int> list(const char* key, int def) const {
    std::vector<int> out;
    const std::string s = str(key, "");
    for (size_t at = 0; at < s.size();) {
      const size_t end = std::min(s.find(',', at), s.size());
      out.push_back(std::atoi(s.substr(at, end - at).c_str()));
      at = end + 1;
    }
    if (out.empty()) out.push_back(def);
    return out;
  }
};

// (set, depth, prompt, w, layer) -> the window's w rows of 8 experts.
using Windows = std::map<std::array<int, 5>, std::vector<int>>;

Windows read_routes(const char* path) {
  Windows w;
  FILE* f = std::fopen(path, "r");
  if (!f) {
    std::printf("roundexp: cannot read %s\n", path);
    std::exit(2);
  }
  int n = 0, top = 0, experts = 0;
  if (std::fscanf(f, "windows %d top %d experts %d", &n, &top, &experts) != 3 || top != kTop || experts != kE) {
    std::printf("roundexp: %s is not a routes file of %d experts, %d a row\n", path, kE, kTop);
    std::exit(2);
  }
  for (int i = 0; i < n; ++i) {
    std::array<int, 5> key{};
    for (int& k : key)
      if (std::fscanf(f, "%d", &k) != 1) std::exit(2);
    std::vector<int> rows(size_t(key[3]) * kTop);
    for (int& e : rows)
      if (std::fscanf(f, "%d", &e) != 1 || e < 0 || e >= kE) std::exit(2);
    w[key] = std::move(rows);
  }
  std::fclose(f);
  return w;
}

// Rows of 8 distinct experts from an expert's pair counts (each at most `rows`, 8 * rows in all): an expert goes to
// the rows that hold the fewest so far.
std::vector<int> rows_of_counts(const std::vector<int>& count, int rows) {
  std::vector<std::vector<int>> row(static_cast<size_t>(rows));
  std::vector<int> order(count.size());
  for (size_t e = 0; e < order.size(); ++e) order[e] = int(e);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return count[size_t(a)] > count[size_t(b)]; });
  for (int e : order) {
    std::vector<int> by(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) by[size_t(r)] = r;
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return row[size_t(a)].size() < row[size_t(b)].size(); });
    for (int k = 0; k < count[size_t(e)]; ++k) row[size_t(by[size_t(k)])].push_back(e);
  }
  std::vector<int> out;
  for (const auto& r : row) {
    if (int(r.size()) != kTop) {
      std::printf("roundexp: these counts do not make rows of %d experts\n", kTop);
      std::exit(2);
    }
    out.insert(out.end(), r.begin(), r.end());
  }
  return out;
}

struct Visit {
  std::vector<int> eidx;  // rows * 8
  int distinct = 0, tasks4 = 0, most = 0;
};

Visit visit_of(std::vector<int> eidx) {
  Visit v;
  int count[kE] = {};
  for (int e : eidx) ++count[e];
  for (int c : count) {
    v.distinct += c > 0;
    v.tasks4 += (c + 3) / 4;
    v.most = std::max(v.most, c);
  }
  v.eidx = std::move(eidx);
  return v;
}

// A visit of `rows` rows with `distinct` experts that the dp4a tile takes in `tasks` tasks of four pairs; `salt`
// picks which experts.
Visit synthetic_visit(int rows, int distinct, int tasks, uint32_t salt) {
  const int pairs = rows * kTop, quads = tasks - distinct, rest = pairs - distinct - 4 * quads;
  const int per = (rows - 1) / 4;  // the quads an expert can take
  if (distinct < kTop || distinct > std::min(kE, pairs) || quads < 0 || rest < 0 || rest > 3 * distinct ||
      quads > per * distinct) {
    std::printf("roundexp: no routes of %d rows with %d experts in %d tasks\n", rows, distinct, tasks);
    std::exit(2);
  }
  std::vector<int> perm(kE);
  for (int e = 0; e < kE; ++e) perm[size_t(e)] = e;
  uint32_t h = salt * 2654435761u + 12345u;
  for (int e = kE - 1; e > 0; --e) {
    h = h * 1664525u + 1013904223u;
    std::swap(perm[size_t(e)], perm[size_t((h >> 8) % uint32_t(e + 1))]);
  }
  std::vector<int> c(static_cast<size_t>(distinct), 1);
  for (int q = 0; q < quads; ++q) c[size_t(q % distinct)] += 4;
  // the rest where it makes no task: up to three more pairs an expert, the ones with the fewest first
  for (int k = 0, left = rest; left > 0; ++k) {
    const int e = distinct - 1 - (k % distinct);
    if (c[size_t(e)] % 4 != 0 && c[size_t(e)] < rows) ++c[size_t(e)], --left;
    if (k > 8 * distinct) {
      std::printf("roundexp: no routes of %d rows with %d experts in %d tasks\n", rows, distinct, tasks);
      std::exit(2);
    }
  }
  std::vector<int> count(kE, 0);
  for (int i = 0; i < distinct; ++i) count[size_t(perm[size_t(i)])] = c[size_t(i)];
  return visit_of(rows_of_counts(count, rows));
}

uint64_t fnv(const void* p, size_t bytes, uint64_t h) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

}  // namespace

void bench_roundexp(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: cuda_bench roundexp ROUTES|- [n=8] [w=2] [mix=0..3] [layers=nvfp4|q8] [layer=L] [fuse=-1|0|1] "
                "[visits=48] [banks=6] [reps=20] [turns=3] [filler=108] [syn=D,T] [expert=-1[,N...]] "
                "[spread=-1[,N...]] [dp4a=-1[,...]] [pdl=1[,0]]\n");
    std::exit(2);
  }
  Args a;
  for (int i = 3; i < argc; ++i) {
    const std::string s = argv[i];
    const size_t eq = s.find('=');
    if (eq == std::string::npos) {
      std::printf("roundexp: %s is not KEY=VALUE\n", argv[i]);
      std::exit(2);
    }
    a.kv[s.substr(0, eq)] = s.substr(eq + 1);
  }
  const int n = a.num("n", 8), w = a.num("w", 2), R = n * w, P = R * kTop;
  const bool q8_layers = a.str("layers", "nvfp4") == "q8";
  const int visits = a.num("visits", 48), banks = a.num("banks", 6), reps = a.num("reps", 20);
  const int turns = a.num("turns", 3), filler_us = a.num("filler", 108);
  const std::vector<int> syn = a.list("syn", 0);
  const int mix = a.num("mix", 0);
  // The pair as a round of R rows launches it: the fused layer's up to FLYX_MAX_ROWS rows, the generic one's past.
  const bool fuse = a.num("fuse", -1) < 0 ? R <= FLYX_MAX_ROWS : a.num("fuse", -1) != 0;
  if (R < 2 || R > FLYX_MAX_WIDE_ROWS || visits < 1 || banks < 1 || (8 % n) != 0) {
    std::printf("roundexp: n * w rows of 2 to %d, n one of 1, 2, 4, 8\n", FLYX_MAX_WIDE_ROWS);
    std::exit(2);
  }
  header();
  blocks_init();
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));

  // The visits' routes.
  std::vector<Visit> vis;
  if (syn.size() == 2) {
    for (int v = 0; v < visits; ++v) vis.push_back(synthetic_visit(R, syn[0], syn[1], uint32_t(v)));
  } else {
    const Windows win = read_routes(argv[2]);
    std::vector<int> layers = q8_layers ? std::vector<int>{20, 21, 22, 23} : std::vector<int>{0, 1, 2, 3, 4, 5, 18, 19};
    if (a.num("layer", -1) >= 0) layers = {a.num("layer", -1)};  // one layer's routes alone
    int sets = 0, depths = 0;
    for (const auto& kv : win) sets = std::max(sets, kv.first[0] + 1), depths = std::max(depths, kv.first[1] + 1);
    const int groups = 8 / n, combos = sets * depths * groups, nl = int(layers.size());
    for (int v = 0; v < visits; ++v) {
      const int combo = (v / nl) % combos, set = combo % sets, depth = (combo / sets) % depths;
      const int group = combo / (sets * depths);
      std::vector<int> eidx;
      for (int q = group * n; q < group * n + n; ++q) {
        const int of_set = (mix & 1) ? (set + q) % sets : set, at_depth = (mix & 2) ? (depth + q) % depths : depth;
        const auto it = win.find({of_set, at_depth, q, w, layers[size_t(v % nl)]});
        if (it == win.end()) {
          std::printf("roundexp: the file has no window of %d rows\n", w);
          std::exit(2);
        }
        eidx.insert(eidx.end(), it->second.begin(), it->second.end());
      }
      vis.push_back(visit_of(std::move(eidx)));
    }
  }
  double distinct = 0, tasks4 = 0, most = 0;
  for (const Visit& v : vis) distinct += v.distinct, tasks4 += v.tasks4, most += v.most;
  distinct /= visits, tasks4 /= visits, most /= visits;

  // Weights: BANKS banks of gate|up [E][2 I][H] and down [E][H][I].
  MoeBenchBuffers mem;
  const int dtype = q8_layers ? FLYX_DT_GGML_Q8_0 : FLYX_DT_GGML_NVFP4;
  std::vector<ExpertMat> gate_up(static_cast<size_t>(banks)), down(static_cast<size_t>(banks));
  size_t expert_bytes = 0;
  for (int b = 0; b < banks; ++b) {
    float* rs = mem.alloc<float>(2 * kE);
    k_fill_f<<<1, 256>>>(rs, 2 * kE, 7u + uint32_t(b), 0.5f, 0.5f);
    for (int which = 0; which < 2; ++which) {
      ExpertMat& W = which ? down[size_t(b)] : gate_up[size_t(b)];
      const int N = which ? kH : 2 * kI, K = which ? kI : kH;
      W.n_experts = kE, W.N = N, W.rs = rs + which * kE;
      const size_t values = size_t(kE) * N * K;
      if (!q8_layers) {
        uint8_t* q = mem.alloc<uint8_t>(values / 2);
        uint8_t* s = mem.alloc<uint8_t>(values / 16);
        k_fill<<<1024, 256>>>(q, values / 2, 101u + uint32_t(2 * b + which), 0, 0);
        k_fill<<<1024, 256>>>(s, values / 16, 103u + uint32_t(2 * b + which), 16, 32);
        W.q = q, W.s = s;
        if (b == 0) expert_bytes += size_t(N) * (K / 2 + K / 16);
      } else {
        const BlockLayout l = blocks_layout(dtype);
        const size_t blocks = values / l.values;
        uint8_t* data = mem.alloc<uint8_t>(blocks * l.stride);
        uint16_t* scales = mem.alloc<uint16_t>(blocks * l.scales);
        k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + uint32_t(2 * b + which), 0, 0);
        k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + uint32_t(2 * b + which));
        W.blk = BlockMat{data, scales, dtype, kE * N};
        W.blk.q8 = true;
        if (b == 0) expert_bytes += size_t(N) * (K / l.values) * (l.stride + sizeof(uint16_t) * l.scales);
      }
    }
  }
  float* routers = mem.alloc<float>(size_t(visits) * kE * kH);
  k_fill_f<<<1024, 256>>>(routers, size_t(visits) * kE * kH, 41u, -0.05f, 0.1f);

  MoeScratch sc{};
  sc.chunk_rows = R, sc.group_rows = R, sc.max_experts = kE, sc.max_top_k = kTop;
  sc.pairs = mem.alloc<int>(P);
  sc.tasks = mem.alloc<MoeTask>(P);
  sc.n_tasks = mem.alloc<int>(1);
  sc.stage_elems = size_t(P) * kH;
  sc.q8_a = mem.alloc<int8_t>(sc.stage_elems);
  sc.q8_d = mem.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = mem.alloc<float>(sc.stage_elems / 16);
  sc.down_buf = mem.alloc<float>(size_t(P) * std::max(2 * kI, kH));
  float* x = mem.alloc<float>(size_t(R) * kH);
  k_fill_f<<<64, 256>>>(x, size_t(R) * kH, 31u, -1.f, 2.f);
  float* proj = mem.alloc<float>(size_t(R) * kE);
  int* route_idx = mem.alloc<int>(P);
  float* route_w = mem.alloc<float>(P);
  float* act = mem.alloc<float>(size_t(P) * kI);
  float* gate_up_raw = fuse ? nullptr : mem.alloc<float>(size_t(P) * 2 * kI);
  float* y = mem.alloc<float>(size_t(R) * kH);
  float* ew = mem.alloc<float>(P);
  k_fill_f<<<1, 256>>>(ew, P, 23u, 0.1f, 0.05f);
  int* eidx = mem.alloc<int>(size_t(visits) * P);
  for (int v = 0; v < visits; ++v)
    CK(cudaMemcpy(eidx + size_t(v) * P, vis[size_t(v)].eidx.data(), size_t(P) * sizeof(int), cudaMemcpyHostToDevice));

  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions options = g_bench_opts;
  options.moe_nvfp4_rounds = kNvfp4RoundsQ8;  // an NVFP4 expert file's rounds: 8-bit inputs, the exact activation
  options.moe_situ = kSituExact;
  Launch launch{st, nullptr, &options};
  launch.round_rows = true;
  const bool mins = moe_q8_mins(q8_layers ? gate_up[0] : nvfp4_q8_view(gate_up[0]));
  const bool staged_round = fuse && R <= FLYX_MAX_ROWS;  // the boundary kernel's 8-bit rows; else the GEMM stages them

  // A graph of the visits: part 0 the fillers alone, 1 with the staging, the router and the route, 2 the whole visit.
  unsigned long long cycles = 0;
  const dim3 fill_grid(2 * unsigned(prop.multiProcessorCount));
  auto capture = [&](int part) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int v = 0; v < visits; ++v) {
      if (filler_us > 0) launch_dependent(k_roundexp_filler, fill_grid, dim3(64), launch, cycles);
      if (part == 0) continue;
      if (staged_round) moe_stage_q8(x, kH, kH, R, sc, mins, st);
      // (the router as a round launches it: its kE = 128 outputs are linear_f32's, gemm_router's are more)
      linear_f32(x, kH, RoundWeight{routers + size_t(v) * kE * kH, nullptr}, kE, kH, proj, kE, R, false, launch.st);
      moe_route(proj, nullptr, R, kE, kTop, false, true, 1e-6f, 1.f, route_idx, route_w, launch);
      if (part == 1) continue;
      const int* ev = eidx + size_t(v) * P;
      const ExpertMat& gu = gate_up[size_t(v % banks)];
      int grouped = 0;
      if (fuse) {
        grouped = moe_gate_up(x, kH, gu, ev, R, kTop, kI, kH, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, true, act, kI, &sc,
                              launch, staged_round);
      } else {
        grouped = moe_gate_up(x, kH, gu, ev, R, kTop, kI, kH, MoeAct{FLYX_MOE_SITU, 6.f, 8.f}, false, gate_up_raw,
                              2 * kI, &sc, launch);
        situ_rows(gate_up_raw, 2 * kI, kI, 6.f, 8.f, act, kI, P, st, moe_situ_exact(launch, R, gu));
      }
      moe_down(act, kI, down[size_t(v % banks)], ev, ew, R, kTop, kH, kI, y, kH, false, &sc, launch, nullptr, grouped);
    }
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphDestroy(graph));
    return exec;
  };
  auto us_visit = [&](cudaGraphExec_t exec, int launches) {
    return time_ms([&] { CK(cudaGraphLaunch(exec, 0)); }, launches) * 1e3 / visits;
  };

  // The filler's cycles for its microseconds: the clock's rate from two lengths.
  double filler_ms = 0;
  if (filler_us > 0) {
    cycles = 100000;
    cudaGraphExec_t e1 = capture(0);
    const double t1 = us_visit(e1, 5);
    cycles = 400000;
    cudaGraphExec_t e2 = capture(0);
    const double t2 = us_visit(e2, 5);
    const double per_us = 300000.0 / (t2 - t1), fixed = t1 - 100000.0 / per_us;
    cycles = static_cast<unsigned long long>(std::max(0.0, (filler_us - fixed) * per_us));
    CK(cudaGraphExecDestroy(e1));
    CK(cudaGraphExecDestroy(e2));
    std::printf("filler: %.0f cycles a us, %.2f us a launch beside them; %llu cycles for %d us\n", per_us, fixed,
                cycles, filler_us);
  }

  const std::vector<int> experts = a.list("expert", -1), spreads = a.list("spread", -1), dp4as = a.list("dp4a", -1);
  const std::vector<int> pdls = a.list("pdl", g_bench_opts.pdl ? 1 : 0);
  struct Case {
    int expert, spread, dp4a, pdl;
    cudaGraphExec_t fill = nullptr, pre = nullptr, full = nullptr;
    double t_fill = 0, t_pre = 0, t_full = 0, lo = 1e30, hi = 0;
    uint64_t hash = 0;
  };
  std::vector<Case> cases;
  for (int p : pdls)
    for (int d : dp4as)
      for (int e : experts)
        for (int sp : spreads) cases.push_back(Case{e, sp, d, p});
  auto set_options = [&](const Case& c) {
    options.pdl = c.pdl != 0;
    options.moe_dp4a = c.dp4a;
    options.moe_expert_tasks = c.expert;
    options.moe_expert_spread = c.spread;
  };
  for (Case& c : cases) {
    set_options(c);
    c.fill = capture(0), c.pre = capture(1), c.full = capture(2);
  }
  const double mb = distinct * double(expert_bytes) / 1e6;
  std::printf("%s experts, %d x %d rows, %d pairs a visit, the %s layer's pair; a visit's distinct experts %.2f "
              "(%.1f MB), tasks of four pairs %.2f, most pairs of an expert %.2f; %d visits a launch over %d banks, "
              "%d launches x %d turns\n",
              q8_layers ? "Q8_0" : "NVFP4", n, w, P, fuse ? "fused" : "generic", distinct, mb, tasks4, most, visits,
              banks, reps, turns);
  for (int t = 0; t < turns; ++t)
    for (Case& c : cases) {
      set_options(c);
      c.t_fill += us_visit(c.fill, reps) / turns;
      c.t_pre += us_visit(c.pre, reps) / turns;
      const double full = us_visit(c.full, reps);
      c.t_full += full / turns;
      c.lo = std::min(c.lo, full), c.hi = std::max(c.hi, full);
    }
  std::vector<float> host_y(size_t(R) * kH), host_act(size_t(P) * kI);
  std::printf("%-6s %-6s %-9s %-3s | %9s %9s %9s | %9s %14s | %s\n", "expert", "spread", "dp4a", "pdl", "visit_us",
              "filler_us", "before_us", "experts_us", "visit lo..hi", "hash");
  for (Case& c : cases) {
    set_options(c);
    CK(cudaGraphLaunch(c.full, 0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(host_y.data(), y, host_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(host_act.data(), act, host_act.size() * sizeof(float), cudaMemcpyDeviceToHost));
    c.hash = fnv(host_act.data(), host_act.size() * sizeof(float),
                 fnv(host_y.data(), host_y.size() * sizeof(float), 1469598103934665603ull));
    std::printf("%-6d %-6d %-9s %-3d | %9.2f %9.2f %9.2f | %9.2f %6.1f..%-6.1f | %016llx\n", c.expert, c.spread,
                moe_dp4a_name(c.dp4a), c.pdl, c.t_full, c.t_fill, c.t_pre, c.t_full - c.t_pre, c.lo, c.hi,
                static_cast<unsigned long long>(c.hash));
    CK(cudaGraphExecDestroy(c.fill));
    CK(cudaGraphExecDestroy(c.pre));
    CK(cudaGraphExecDestroy(c.full));
  }
  std::fflush(stdout);
  CK(cudaStreamDestroy(st));
}

}  // namespace flyx::bench
