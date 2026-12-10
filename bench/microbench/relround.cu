// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench relround [CTX [FLUSH_MB [REPS [FORMS [KIND [KV [SEQS]]]]]]]: a round's relative-position attention core
// (rel_attn_prep, then rel_attention) at Inkling-2-Mini's head shape (24 query heads over 8 KV heads, head dim 128,
// d_rel 16, bias extent 1024), as a round's graph replays it: the pair's launches of a round's visits one after the
// other, each visit its own cache and K/V ShortConv state, on a session at position CTX (300):
//   40 sliding-window visits (window 1024 over a ring of 5120 slots, the K/V ShortConv fused into the prep),
//   8 global visits (every position before the row, dynamic K/V taps),
// over binary16 and FP8 caches, for rounds of 1, 2, 4, 8 and 16 rows, the output projection's 8-bit rows written by
// the attention: us a visit of the prep alone, of the attention alone and of the pair, and for the global visits
// the GB/s of one row's K/V over the attention's time.
// FLUSH_MB (0): megabytes a kernel reads between two visits, as a round's GEMMs between two attention blocks read
// their weights and push the caches out of L2; its own time, measured apart, is taken off.
// FORMS: other forms of the attention's kernels, a column each, as L<lean>C<blocks>, or L<lean>C<blocks>F<tiles>,
// separated by commas: option attn_round_lean (0, 1), option attn_round_ctas (the blocks a row's splits of a KV head
// are dealt over; 0: the GPU's) and option attn_round_far (the far key tiles from which a row takes them on tensor
// cores; 0: never; without F: as the option is), e.g. L0C48F0,L1C0F0,L1C0F128.  A form's float32 outputs are held to
// those of the options as they are ('=' after its time: the same bytes; '!': not; a form with other far tiles than
// the options' is other bits where rows have far tiles).  KIND: swa, global or all (the default); KV: f16, fp8 or
// all.
// SEQS (1): with 2 to 16, a round of that many sequences instead (rel_attn_prep_seqs, then rel_attention_seqs: one
// launch of each a visit for the rows of every sequence, each sequence its own cache and K/V ShortConv state at
// position CTX), for rounds of SEQS, 2 SEQS, ... rows up to 48 (a sequence 16 at most), the rows dealt evenly: us a
// visit of the prep, of the attention and of the pair, and of the attention as a launch a sequence (rel_attention on
// each sequence's rows, float32 rows out: what a round does where one launch does not take its sequences together).
// A round of more than 16 rows writes float32 rows too (the benchmark's scratch holds a round's 16 rows in 8 bits;
// a session laid out for wide rounds holds a wide round's, and its attention writes those).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

constexpr int kNh = 24, kNkv = 8, kHd = 128, kDr = 16, kExtent = 1024, kWindow = 1024, kRing = 5120;
constexpr int kConv = 4, kHist = kConv - 1, kQDim = kNh * kHd, kKvDim = kNkv * kHd, kChannels = 2 * kKvDim + 2 * 2304;
constexpr int kSplits = 64;  // the splits a round's partials hold (backend.h: kRoundSplits)
constexpr int kMaxRows = kWideBenchRows;  // a wide round's rows

// binary16 values in [lo, lo + span).
__global__ void k_relround_f16(kv16* p, size_t n, uint32_t seed, float lo, float span) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = __float2half_rn(lo + span * float(weight_hash(i, seed) >> 8) * (1.f / 16777216.f));
}
// e4m3 codes, none a NaN.
__global__ void k_relround_e4m3(uint8_t* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint8_t c = uint8_t(weight_hash(i, seed));
    p[i] = (c & 0x7f) == 0x7f ? uint8_t(c ^ 1) : c;
  }
}
// Reads n 16-byte words (the bytes other kernels of a round read between two attention blocks).
__global__ void k_relround_flush(const uint4* p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = ldg_stream(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;  // keeps the reads (practically never stored)
}

template <class T>
T* take(std::vector<void*>& owned, size_t n) {
  T* p;
  CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  owned.push_back(p);
  return p;
}
float* rand_f(std::vector<void*>& owned, size_t n, uint32_t seed, float lo, float span) {
  float* p = take<float>(owned, n);
  k_fill_f<<<256, 256>>>(p, n, seed, lo, span);
  return p;
}

// A visit's state: its cache, K/V ShortConv window and replay rows, and the session's parameters.
struct Visit {
  KvRef kv;
  float *win, *replay;
};

struct Bench {
  std::vector<void*> owned;
  cudaStream_t st = nullptr;
  DevParams* P = nullptr;
  float *q_in, *kv_in, *r_in, *qcw, *rcw, *k_w, *v_w, *k_dyn, *v_dyn, *rel_bias, *sink, *gate, *qbuf, *rel_q, *part;
  float* out_f = nullptr;
  uint4* flush = nullptr;
  uint32_t* flush_out = nullptr;
  size_t flush_words = 0, flush_at = 0;
  static constexpr size_t kFlushPool = size_t(1) << 30;

  Bench(int ctx, int flush_mb) {
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    P = take<DevParams>(owned, 1);
    DevParams p{};
    p.position = ctx;
    CK(cudaMemcpy(P, &p, sizeof p, cudaMemcpyHostToDevice));
    q_in = rand_f(owned, size_t(kMaxRows) * kQDim, 11, -1.f, 2.f);
    kv_in = rand_f(owned, size_t(2) * kMaxRows * kKvDim, 12, -1.f, 2.f);
    r_in = rand_f(owned, size_t(kMaxRows) * kNh * kDr, 13, -1.f, 2.f);
    qcw = rand_f(owned, kQDim, 14, 0.5f, 1.f);
    rcw = rand_f(owned, size_t(kNh) * kDr, 15, 0.5f, 1.f);
    k_w = rand_f(owned, size_t(kKvDim) * kConv, 16, -0.3f, 0.6f);
    v_w = rand_f(owned, size_t(kKvDim) * kConv, 17, -0.3f, 0.6f);
    k_dyn = rand_f(owned, size_t(kMaxRows) * kNkv * kConv, 18, -0.2f, 0.4f);
    v_dyn = rand_f(owned, size_t(kMaxRows) * kNkv * kConv, 19, -0.2f, 0.4f);
    rel_bias = rand_f(owned, size_t(kExtent) * kDr, 20, -0.3f, 0.6f);
    sink = rand_f(owned, size_t(kMaxRows) * kNh, 21, -0.5f, 1.f);
    gate = rand_f(owned, size_t(kMaxRows) * kQDim, 22, -1.f, 2.f);
    qbuf = take<float>(owned, size_t(kMaxRows) * kQDim);
    rel_q = take<float>(owned, size_t(kMaxRows) * kNh * kDr);
    part = take<float>(owned, 2 * attention_partial_floats(kMaxRows, kNh, kHd, kSplits));  // (and the far tiles')
    out_f = take<float>(owned, size_t(kMaxRows) * kQDim);
    if (flush_mb > 0) {
      flush = take<uint4>(owned, kFlushPool / sizeof(uint4));
      flush_out = take<uint32_t>(owned, 1);
      flush_words = (size_t(flush_mb) << 20) / sizeof(uint4);
    }
    CK(cudaDeviceSynchronize());
  }
  ~Bench() {
    for (void* p : owned) cudaFree(p);
    cudaStreamDestroy(st);
  }

  Visit visit(int slots, int ring, bool fp8, uint32_t seed) {
    Visit v{};
    v.kv.ring = ring;
    const size_t e = size_t(slots) * kKvDim;
    if (fp8) {
      uint8_t *k = take<uint8_t>(owned, e), *vv = take<uint8_t>(owned, e);
      k_relround_e4m3<<<1024, 256>>>(k, e, seed);
      k_relround_e4m3<<<1024, 256>>>(vv, e, seed + 1);
      v.kv.k = k, v.kv.v = vv;
      v.kv.ks = rand_f(owned, size_t(slots) * kNkv, seed + 2, 0.001f, 0.002f);
      v.kv.vs = rand_f(owned, size_t(slots) * kNkv, seed + 3, 0.001f, 0.002f);
    } else {
      kv16 *k = take<kv16>(owned, e), *vv = take<kv16>(owned, e);
      k_relround_f16<<<1024, 256>>>(k, e, seed, -0.5f, 1.f);
      k_relround_f16<<<1024, 256>>>(vv, e, seed + 1, -0.5f, 1.f);
      v.kv.k = k, v.kv.v = vv;
    }
    v.win = rand_f(owned, size_t(FLYX_ROUND_SLOTS) * kHist * kChannels, seed + 4, -0.5f, 1.f);
    v.replay = take<float>(owned, size_t(kGdnReplaySlots) * kMaxRows * kChannels);
    return v;
  }

  void flush_bytes() {
    if (!flush_words) return;
    const size_t pool = kFlushPool / sizeof(uint4);
    if (flush_at + flush_words > pool) flush_at = 0;
    k_relround_flush<<<376, 256, 0, st>>>(flush + flush_at, flush_words, flush_out);
    flush_at += flush_words;
  }
  void prep(const Visit& v, int window, int rows) {
    const bool swa = window > 0;
    const KvShortConv sc{k_w,      v_w,        swa ? nullptr : k_dyn, swa ? nullptr : v_dyn, v.win,
                         size_t(kHist) * kChannels, kSlotCur,  rows == 1 ? int(kSlotNext) : -1,
                         rows == 1 ? int(kSkipIfStopped) : int(kSkipNever), v.replay, size_t(kMaxRows) * kChannels,
                         kSlotCur, kChannels,  kConv};
    rel_attn_prep(q_in, kQDim, kv_in, kKvDim, kv_in + size_t(rows) * kKvDim, kKvDim, r_in, kNh * kDr, qcw, rcw, 6.f,
                  4.f, 1e-6f, 1024, 0.25f, kNh, kNkv, kHd, kDr, rows, P, kPosPosition, swa, qbuf, rel_q, v.kv, st, 0, 0,
                  &sc);
  }
  void attend(const Visit& v, int window, int rows) {
    rel_attention(qbuf, rel_q, v.kv, rel_bias, sink, kNh, gate, kQDim, kNh, kNkv, kHd, kDr, kExtent, window, rows, P,
                  nullptr, kQDim, part, kSplits, BL(st), 0, {}, true);
  }

  // A visit of several sequences (cuda_bench relround ... SEQS): the launch's table an entry a row, on the device.
  void prep_seqs(const std::vector<RelSeq>& table, const RelSeq* dev, int window) {
    const bool swa = window > 0;
    const KvShortConv sc{k_w,      v_w,        swa ? nullptr : k_dyn, swa ? nullptr : v_dyn, nullptr,
                         size_t(kHist) * kChannels, kSlotCur,  -1,
                         kSkipNever, nullptr,   size_t(kMaxRows) * kChannels,
                         kSlotCur, kChannels,  kConv};
    const int rows = int(table.size());
    rel_attn_prep_seqs(table.data(), dev, rows, q_in, kQDim, kv_in, kKvDim, kv_in + size_t(rows) * kKvDim, kKvDim,
                       r_in, kNh * kDr, qcw, rcw, 6.f, 4.f, 1e-6f, 1024, 0.25f, kNh, kNkv, kHd, kDr, swa, qbuf, rel_q,
                       st, &sc);
  }
  // The output projection's 8-bit rows out (up to the 16 rows the benchmark's scratch holds), or float32 rows.
  void attend_seqs(const std::vector<RelSeq>& table, const RelSeq* dev, int window) {
    const bool q8 = table.size() <= size_t(FLYX_MAX_ROWS);
    rel_attention_seqs(table.data(), dev, int(table.size()), qbuf, rel_q, rel_bias, sink, kNh, gate, kQDim, kNh, kNkv,
                       kHd, kDr, kExtent, window, q8 ? nullptr : out_f, kQDim, part, kSplits, BL(st), q8);
  }
  // The same rows a launch a sequence, float32 rows out.
  void attend_each(const std::vector<RelSeq>& table, int window) {
    for (size_t r = 0; r < table.size(); r += size_t(table[r].rows)) {
      const RelSeq& e = table[r];
      rel_attention(qbuf + r * kQDim, rel_q + r * kNh * kDr, e.kv, rel_bias, sink + r * kNh, kNh, gate + r * kQDim,
                    kQDim, kNh, kNkv, kHd, kDr, kExtent, window, e.rows, P, out_f + r * kQDim, kQDim, part, kSplits,
                    BL(st));
    }
  }
  std::vector<float> outputs_seqs(const std::vector<RelSeq>& table, const RelSeq* dev, int window) {
    rel_attention_seqs(table.data(), dev, int(table.size()), qbuf, rel_q, rel_bias, sink, kNh, gate, kQDim, kNh, kNkv,
                       kHd, kDr, kExtent, window, out_f, kQDim, part, kSplits, BL(st));
    CK(cudaStreamSynchronize(st));
    std::vector<float> h(table.size() * kQDim);
    CK(cudaMemcpy(h.data(), out_f, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
  }

  // The float32 outputs of a visit's attention (its prep run before).
  std::vector<float> outputs(const Visit& v, int window, int rows) {
    rel_attention(qbuf, rel_q, v.kv, rel_bias, sink, kNh, gate, kQDim, kNh, kNkv, kHd, kDr, kExtent, window, rows, P,
                  out_f, kQDim, part, kSplits, BL(st));
    CK(cudaStreamSynchronize(st));
    std::vector<float> h(size_t(rows) * kQDim);
    CK(cudaMemcpy(h.data(), out_f, h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
  }

  // us a replay of the graph `body` captures: three replays first, then the mean of `reps` in a row.
  template <class F>
  double graph_us(F&& body, int reps) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    body();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    return us;
  }
};

struct Form {
  std::string name;
  int lean, ctas, far_least;
};

// A round of `seqs` sequences: one launch of each kernel a visit for the rows of them all.
void relround_seqs(int ctx, int flush_mb, int reps, const std::vector<Form>& forms, const std::string& kinds,
                   const std::string& kvs, int seqs) {
  const KernelOptions as_set = g_bench_opts;
  std::printf("a round of %d sequences, its relative-position attention core in one launch of each kernel a visit, "
              "%d query heads over %d KV heads of %d, every sequence at position %d; %d MB read between two visits; "
              "us a visit (the mean of %d replays of a graph of the visits)\n",
              seqs, kNh, kNkv, kHd, ctx, flush_mb, reps);
  struct Kind {
    const char* name;
    int window, visits;
  };
  for (const Kind& kind : {Kind{"sliding window", kWindow, 40}, Kind{"global", 0, 8}}) {
    if (kinds != "all" && kinds != (kind.window > 0 ? "swa" : "global")) continue;
    for (bool fp8 : {false, true}) {
      if (kvs != "all" && kvs != (fp8 ? "fp8" : "f16")) continue;
      Bench b(ctx, flush_mb);
      // each visit's sequences, and its table on the device
      std::vector<std::vector<Visit>> visits(static_cast<size_t>(kind.visits));
      std::vector<RelSeq*> dev;
      const int slots = kind.window > 0 ? kRing : ctx + 64;
      for (int i = 0; i < kind.visits; ++i) {
        for (int q = 0; q < seqs; ++q)
          visits[size_t(i)].push_back(
              b.visit(slots, kind.window > 0 ? kRing : 0, fp8, 1000u + 10u * uint32_t(i * seqs + q)));
        dev.push_back(take<RelSeq>(b.owned, kMaxRows));
      }
      CK(cudaDeviceSynchronize());
      const int keys = kind.window > 0 ? std::min(ctx + 1, kind.window) : ctx + 1;
      std::printf("\n%s visits, %s K/V, %d keys a row\n%5s %10s %10s %10s %12s", kind.name,
                  fp8 ? "FP8" : "binary16", keys, "rows", "prep", "attention", "the pair", "a sequence");
      for (const Form& f : forms) std::printf(" %10s", f.name.c_str());
      std::printf("\n");
      for (int rows = seqs; rows <= kMaxRows && rows / seqs <= FLYX_MAX_ROWS; rows += seqs) {
        // the tables: a sequence's rows one after the other; a sequence of one row writes its next window itself
        const int each = rows / seqs;
        std::vector<std::vector<RelSeq>> tables(visits.size());
        for (size_t i = 0; i < visits.size(); ++i) {
          for (int q = 0; q < seqs; ++q) {
            const Visit& v = visits[i][size_t(q)];
            const RelSeq e{v.kv,     b.P,  v.win, v.replay, q * each, each, each == 1 ? int(kSlotNext) : -1,
                           each == 1 ? int(kSkipIfStopped) : int(kSkipNever)};
            for (int r = 0; r < each; ++r) tables[i].push_back(e);
          }
          CK(cudaMemcpy(dev[i], tables[i].data(), tables[i].size() * sizeof(RelSeq), cudaMemcpyHostToDevice));
        }
        const int n = kind.window > 0 || ctx < 8192 ? reps : std::max(8, reps / 16);
        const double base = flush_mb ? b.graph_us([&] { for (size_t i = 0; i < visits.size(); ++i) b.flush_bytes(); }, n)
                                     : 0.0;
        auto per_visit = [&](double us) { return (us - base) / double(visits.size()); };
        auto prep_all = [&] {
          for (size_t i = 0; i < visits.size(); ++i) b.prep_seqs(tables[i], dev[i], kind.window);
        };
        auto attn_us = [&] {
          return per_visit(b.graph_us([&] {
            for (size_t i = 0; i < visits.size(); ++i) b.flush_bytes(), b.attend_seqs(tables[i], dev[i], kind.window);
          }, n));
        };
        prep_all();  // once first, so that the attention alone reads the rows' keys
        const double attn = attn_us();
        const double each_us = per_visit(b.graph_us([&] {
          for (size_t i = 0; i < visits.size(); ++i) b.flush_bytes(), b.attend_each(tables[i], kind.window);
        }, n));
        const double prep = per_visit(b.graph_us([&] {
          for (size_t i = 0; i < visits.size(); ++i) b.flush_bytes(), b.prep_seqs(tables[i], dev[i], kind.window);
        }, n));
        const double pair = per_visit(b.graph_us([&] {
          for (size_t i = 0; i < visits.size(); ++i)
            b.flush_bytes(), b.prep_seqs(tables[i], dev[i], kind.window), b.attend_seqs(tables[i], dev[i], kind.window);
        }, n));
        std::printf("%5d %10.2f %10.2f %10.2f %12.2f", rows, prep, attn, pair, each_us);
        if (!forms.empty()) {
          prep_all();
          const std::vector<float> want = b.outputs_seqs(tables[0], dev[0], kind.window);
          for (const Form& f : forms) {
            g_bench_opts.attn_round_lean = f.lean != 0;
            g_bench_opts.attn_round_ctas = f.ctas;
            if (f.far_least >= 0) g_bench_opts.attn_round_far = f.far_least;
            const double us = attn_us();
            std::printf(" %9.2f%c", us, b.outputs_seqs(tables[0], dev[0], kind.window) == want ? '=' : '!');
            g_bench_opts = as_set;
          }
        }
        std::printf("\n");
        std::fflush(stdout);
      }
    }
  }
}

}  // namespace

void bench_relround(int argc, char** argv) {
  header();
  const int ctx = argc > 2 ? std::atoi(argv[2]) : 300;
  const int flush_mb = argc > 3 ? std::atoi(argv[3]) : 0;
  const int reps = argc > 4 ? std::atoi(argv[4]) : 200;
  std::vector<Form> forms;
  for (const char* c = argc > 5 ? argv[5] : ""; *c;) {
    Form f{};
    const char* end = c;
    while (*end && *end != ',') ++end;
    f.name.assign(c, end);
    f.far_least = -1;
    if (std::sscanf(f.name.c_str(), "L%dC%dF%d", &f.lean, &f.ctas, &f.far_least) < 2 || f.lean < 0 || f.lean > 1 ||
        f.ctas < 0) {
      std::printf("relround: a form is L<0|1>C<blocks> or L<0|1>C<blocks>F<tiles>, not %s\n", f.name.c_str());
      return;
    }
    forms.push_back(f);
    c = *end ? end + 1 : end;
  }
  const std::string kinds = argc > 6 ? argv[6] : "all", kvs = argc > 7 ? argv[7] : "all";
  const int seqs = argc > 8 ? std::atoi(argv[8]) : 1;
  if (seqs < 1 || seqs > FLYX_MAX_ROWS) {
    std::printf("relround: SEQS is 1 to %d sequences, not %s\n", FLYX_MAX_ROWS, argv[8]);
    return;
  }
  if (seqs > 1) {
    relround_seqs(ctx, flush_mb, reps, forms, kinds, kvs, seqs);
    return;
  }
  const KernelOptions as_set = g_bench_opts;
  std::printf("a round's relative-position attention core, %d query heads over %d KV heads of %d, position %d; "
              "%d MB read between two visits; us a visit (the mean of %d replays of a graph of the visits)\n",
              kNh, kNkv, kHd, ctx, flush_mb, reps);
  struct Kind {
    const char* name;
    int window, visits;
  };
  for (const Kind& kind : {Kind{"sliding window", kWindow, 40}, Kind{"global", 0, 8}}) {
    if (kinds != "all" && kinds != (kind.window > 0 ? "swa" : "global")) continue;
    for (bool fp8 : {false, true}) {
      if (kvs != "all" && kvs != (fp8 ? "fp8" : "f16")) continue;
      Bench b(ctx, flush_mb);
      std::vector<Visit> visits;
      const int slots = kind.window > 0 ? kRing : ctx + 64;
      for (int i = 0; i < kind.visits; ++i)
        visits.push_back(b.visit(slots, kind.window > 0 ? kRing : 0, fp8, 1000u + 10u * uint32_t(i)));
      CK(cudaDeviceSynchronize());
      const int keys = kind.window > 0 ? std::min(ctx + 1, kind.window) : ctx + 1;
      std::printf("\n%s visits, %s K/V, %d keys a row\n%5s %10s %10s %10s %12s", kind.name,
                  fp8 ? "FP8" : "binary16", keys, "rows", "prep", "attention", "the pair", "GB/s a row");
      for (const Form& f : forms) std::printf(" %10s", f.name.c_str());
      std::printf("\n");
      for (int rows : {1, 2, 4, 8, 16}) {
        const int n = kind.window > 0 || ctx < 8192 ? reps : std::max(8, reps / 16);
        const double base = flush_mb ? b.graph_us([&] { for (size_t i = 0; i < visits.size(); ++i) b.flush_bytes(); }, n)
                                     : 0.0;
        auto per_visit = [&](double us) { return (us - base) / double(visits.size()); };
        // the prep first, once, so that the attention alone reads the rows' keys
        for (const Visit& v : visits) b.prep(v, kind.window, rows);
        const double attn = per_visit(b.graph_us([&] {
          for (const Visit& v : visits) b.flush_bytes(), b.attend(v, kind.window, rows);
        }, n));
        const double prep = per_visit(b.graph_us([&] {
          for (const Visit& v : visits) b.flush_bytes(), b.prep(v, kind.window, rows);
        }, n));
        const double pair = per_visit(b.graph_us([&] {
          for (const Visit& v : visits) b.flush_bytes(), b.prep(v, kind.window, rows), b.attend(v, kind.window, rows);
        }, n));
        // the bytes one row's attention reads of its keys' K and V
        const double gb = double(keys) * kKvDim * 2 * (fp8 ? 1 : 2) / 1e9;
        std::printf("%5d %10.2f %10.2f %10.2f %12.0f", rows, prep, attn, pair, gb / (attn * 1e-6));
        if (!forms.empty()) {
          for (const Visit& v : visits) b.prep(v, kind.window, rows);
          const std::vector<float> want = b.outputs(visits[0], kind.window, rows);
          for (const Form& f : forms) {
            g_bench_opts.attn_round_lean = f.lean != 0;
            g_bench_opts.attn_round_ctas = f.ctas;
            if (f.far_least >= 0) g_bench_opts.attn_round_far = f.far_least;
            const double us = per_visit(b.graph_us([&] {
              for (const Visit& v : visits) b.flush_bytes(), b.attend(v, kind.window, rows);
            }, n));
            std::printf(" %9.2f%c", us, b.outputs(visits[0], kind.window, rows) == want ? '=' : '!');
            g_bench_opts = as_set;
          }
        }
        std::printf("\n");
        std::fflush(stdout);
      }
    }
  }
}

}  // namespace flyx::bench
