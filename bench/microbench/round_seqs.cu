// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench seqs [SEQS [ROWS [CTX [REPS [KV [MODEL]]]]]]: a round of SEQS sequences (2 to 16; 4) of ROWS rows each
// (1 to 16; 4) on layers of Qwen3.5-4B's shapes (MODEL 4b; 27b: Qwen3.8-27B's), each sequence with its own GDN state,
// conv window and replay rows and its own K/V cache (KV f16, fp8 or nvfp4; f16) at a position of its own from CTX
// (300) on, as a round's graph replays a layer's launches between its projections:
//   the GDN round: gdn_round a sequence, against gdn_round_seqs (one launch for the round's sequences);
//   the attention core: attn_prep, then attention, a sequence, against attn_prep_seqs, then attention_seqs,
// into float32 rows.  For each: the kernels a layer and us a layer either way (graphs of 6 GDN layers and of 2
// attention blocks, the mean of REPS replays (200)), and whether the one launch left the bytes that the launches a
// sequence leave in the output rows ('=', or '!').  A GDN round of more rows than the one kernel takes
// (gdn_round_fits) has no line, nor has an attention that one launch does not take (attention_seqs_takes: FP8 or
// NVFP4 caches under a GPU's table that gives their rows' launch a configuration of its own).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

constexpr int kGdnLayers = 6, kAttnBlocks = 2;  // a graph's layers: three GDN layers to an attention block
constexpr int kRot = 64;                         // a head's rotated dims
constexpr double kTheta = 1e7;
constexpr int kPrefixRows = 64;  // the rows of a pass that writes a cache's keys before the round

struct Model {
  const char* name;
  GdnDims d;
  int nh, nkv, hd;
};

// A sequence of the round: its parameters, its rows of the round's, and each layer's state of its own.
struct Seq {
  DevParams* P;
  int first, rows;
  std::vector<float*> S, W, B;  // a GDN layer's state, conv window and replay rows
  std::vector<KvRef> kv;        // an attention block's cache
};

// The kernel nodes of the graph `body` captures on st.
template <class F>
int graph_kernels(cudaStream_t st, F&& body) {
  cudaGraph_t graph;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  body();
  CK(cudaStreamEndCapture(st, &graph));
  size_t n = 0;
  CK(cudaGraphGetNodes(graph, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n);
  if (n) CK(cudaGraphGetNodes(graph, nodes.data(), &n));
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CK(cudaGraphNodeGetType(node, &type));
    kernels += type == cudaGraphNodeTypeKernel;
  }
  CK(cudaGraphDestroy(graph));
  return kernels;
}

std::vector<unsigned char> host_bytes(const float* p, size_t floats) {
  std::vector<unsigned char> h(floats * sizeof(float));
  CK(cudaMemcpy(h.data(), p, h.size(), cudaMemcpyDeviceToHost));
  return h;
}

}  // namespace

void bench_seqs(int argc, char** argv) {
  using kv_storage::KvFormat;
  const int seqs = argc > 2 ? std::atoi(argv[2]) : 4, rows = argc > 3 ? std::atoi(argv[3]) : 4;
  const int ctx = argc > 4 ? std::atoi(argv[4]) : 300, reps = argc > 5 ? std::atoi(argv[5]) : 200;
  const std::string kvs = argc > 6 ? argv[6] : "f16", model = argc > 7 ? argv[7] : "4b";
  if (seqs < 2 || seqs > kRoundSeqs || rows < 1 || rows > FLYX_MAX_ROWS || ctx < 1 || reps < 1 ||
      (kvs != "f16" && kvs != "fp8" && kvs != "nvfp4") || (model != "4b" && model != "27b")) {
    std::printf("seqs: SEQS is 2 to %d sequences, ROWS 1 to %d rows of each, CTX and REPS 1 or more, KV f16, fp8 or "
                "nvfp4, MODEL 4b or 27b\n", kRoundSeqs, FLYX_MAX_ROWS);
    return;
  }
  header();
  const KvFormat fmt = kvs == "nvfp4" ? KvFormat::nvfp4 : kvs == "fp8" ? KvFormat::fp8 : KvFormat::binary16;
  const Model m = model == "27b" ? Model{"Qwen3.8-27B", GdnDims{16, 48, 128, 128, 4}, 24, 4, 256}
                                 : Model{"Qwen3.5-4B", GdnDims{16, 32, 128, 128, 4}, 16, 4, 256};
  const GdnDims d = m.d;
  const int total = seqs * rows;
  const int C = d.C(), vd = d.nv * d.dv, ld_g = C + vd + 2 * d.nv;  // a GDN row: [mixed | z | b | a]
  const int qd = m.nh * m.hd, kd = m.nkv * m.hd, ld_a = qd + 2 * kd;  // an attention row: [q | k | v]
  const size_t s_stride = size_t(d.nv) * d.dv * d.dk, w_stride = size_t(d.ck - 1) * C;
  const GdnBufs bufs = GdnBufs::round(FLYX_MAX_ROWS, d);
  const int slots = ctx + 3 * seqs + rows;
  const int splits = round_splits(g_bench_opts, m.nh, m.nkv, m.hd);  // a round's key splits of the shape on this GPU
  rope_register(kTheta, kRot);
  Buffers mem;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // The round's rows, which every layer reads, and the float32 rows each way writes.
  const float* proj = mem.floats(size_t(total) * ld_g, 11, -1.f, 2.f);
  const float* cw = mem.floats(size_t(C) * d.ck, 12, -0.3f, 0.6f);
  const float* a_log = mem.floats(d.nv, 13, -1.f, 2.f);
  const float* dt = mem.floats(d.nv, 14, -1.f, 2.f);
  const float* gw = mem.floats(d.dv, 15, 0.5f, 1.f);
  const float* qkv = mem.floats(size_t(total) * ld_a, 16, -1.f, 2.f);
  const float* qn = mem.floats(m.hd, 17, 0.5f, 1.f);
  const float* kn = mem.floats(m.hd, 18, 0.5f, 1.f);
  float* q = mem.zeroed<float>(size_t(total) * qd);
  float* part = mem.zeroed<float>(attention_partial_floats(total, m.nh, m.hd, splits));
  float* const y[2] = {mem.zeroed<float>(size_t(total) * vd), mem.zeroed<float>(size_t(total) * vd)};
  float* const o[2] = {mem.zeroed<float>(size_t(total) * qd), mem.zeroed<float>(size_t(total) * qd)};
  // The rows of the passes that write the caches' keys before the round: sequence i's from row i on.
  const float* pre = mem.floats(size_t(kPrefixRows + kRoundSeqs) * ld_a, 19, -1.f, 2.f);
  float* pre_q = mem.zeroed<float>(size_t(kPrefixRows) * qd);
  DevParams* P0 = mem.zeroed<DevParams>(1);  // position 0
  std::vector<Seq> ss(seqs);
  for (int i = 0; i < seqs; ++i) {
    Seq& s = ss[i];
    s.first = i * rows, s.rows = rows;
    s.P = mem.zeroed<DevParams>(1);
    DevParams p{};
    p.position = ctx + 3 * i;
    CK(cudaMemcpy(s.P, &p, sizeof p, cudaMemcpyHostToDevice));
    for (int l = 0; l < kGdnLayers; ++l) {
      const uint32_t seed = 100u + 4u * uint32_t(i * kGdnLayers + l);
      s.S.push_back(mem.floats(FLYX_ROUND_SLOTS * s_stride, seed, -0.05f, 0.1f));
      s.W.push_back(mem.floats(FLYX_ROUND_SLOTS * w_stride, seed + 1, -0.5f, 1.f));
      s.B.push_back(mem.zeroed<float>(size_t(kGdnReplaySlots) * bufs.slot_stride));
    }
    for (int b = 0; b < kAttnBlocks; ++b) {
      KvRef kv{};
      const size_t bytes = size_t(slots) * size_t(kv_storage::row_bytes(m.nkv, m.hd, fmt));
      kv.k = mem.zeroed<uint8_t>(bytes);
      kv.v = mem.zeroed<uint8_t>(bytes);
      kv.fmt = fmt;
      if (fmt != KvFormat::binary16) {
        kv.ks = mem.zeroed<float>(size_t(slots) * m.nkv);
        kv.vs = mem.zeroed<float>(size_t(slots) * m.nkv);
      }
      for (int at = 0; at < p.position; at += kPrefixRows)
        attn_prep(pre + size_t(i) * ld_a, ld_a, 0, qd, qd + kd, qn, kn, 0.f, 1e-6f, kTheta, kRot, m.nh, m.nkv, m.hd,
                  std::min(kPrefixRows, p.position - at), P0, kPosPosition, false, pre_q, kv, st, at);
      s.kv.push_back(kv);
    }
  }
  CK(cudaStreamSynchronize(st));

  const Launch L = BL(st);
  auto layer_bufs = [&](const Seq& s, int l) {
    GdnBufs b = bufs;
    b.base = s.B[l];
    return b;
  };
  auto gdn_each = [&](float* out) {
    for (int l = 0; l < kGdnLayers; ++l)
      for (const Seq& s : ss)
        gdn_round(proj + size_t(s.first) * ld_g, ld_g, cw, s.W[l], w_stride, s.S[l], s_stride, -1, a_log, dt, gw,
                  1e-6f, layer_bufs(s, l), s.P, s.rows, out + size_t(s.first) * vd, L);
  };
  auto gdn_one = [&](float* out) {
    for (int l = 0; l < kGdnLayers; ++l) {
      std::vector<GdnSeq> t;
      for (const Seq& s : ss) t.push_back(GdnSeq{s.P, s.W[l], s.S[l], layer_bufs(s, l), s.first, s.rows, -1});
      gdn_round_seqs(t.data(), seqs, proj, ld_g, cw, w_stride, s_stride, a_log, dt, gw, 1e-6f, out, L, false, total);
    }
  };
  const float scale = 1.f / std::sqrt(float(m.hd));
  auto attn_each = [&](float* out) {
    for (int b = 0; b < kAttnBlocks; ++b)
      for (const Seq& s : ss) {
        float* sq = q + size_t(s.first) * qd;
        attn_prep(qkv + size_t(s.first) * ld_a, ld_a, 0, qd, qd + kd, qn, kn, 0.f, 1e-6f, kTheta, kRot, m.nh, m.nkv,
                  m.hd, s.rows, s.P, kPosPosition, false, sq, s.kv[b], st, 0, nullptr, 0, MRoPE{}, nullptr, nullptr,
                  0.f, nullptr, &L);
        attention(sq, s.kv[b], m.nh, m.nkv, m.hd, s.rows, true, 0, scale, s.P, nullptr, 0,
                  out + size_t(s.first) * qd, qd, part, splits, L);
      }
  };
  auto attn_table = [&](int b) {  // an attention block's sequences
    std::vector<AttnSeq> t;
    for (const Seq& s : ss) t.push_back(AttnSeq{s.kv[b], s.P, s.first, s.rows});
    return t;
  };
  auto attn_one = [&](float* out) {
    for (int b = 0; b < kAttnBlocks; ++b) {
      const std::vector<AttnSeq> t = attn_table(b);
      attn_prep_seqs(t.data(), seqs, qkv, ld_a, 0, qd, qd + kd, qn, kn, 0.f, 1e-6f, kTheta, kRot, m.nh, m.nkv, m.hd,
                     q, st);
      attention_seqs(t.data(), seqs, q, m.nh, m.nkv, m.hd, scale, nullptr, 0, out, qd, part, splits, L);
    }
  };

  std::printf("a round of %d sequences of %d rows (%d rows) on %s's shapes, positions from %d, %s K/V; a layer's "
              "kernels and us (the mean of %d replays of a graph of the layers' launches)\n",
              seqs, rows, total, m.name, ctx, kvs.c_str(), reps);
  std::printf("%-26s %21s %21s %6s\n%-26s %10s %10s %10s %10s\n", "", "a launch a sequence", "one launch", "bytes", "",
              "kernels", "us", "kernels", "us");
  auto line = [&](const char* name, int layers, auto&& each, auto&& one, float* const* out, size_t floats) {
    const int k_each = graph_kernels(st, [&] { each(out[0]); }), k_one = graph_kernels(st, [&] { one(out[1]); });
    const double us_each = graph_us(st, [&] { each(out[0]); }, reps) / layers;
    const double us_one = graph_us(st, [&] { one(out[1]); }, reps) / layers;
    const bool same = host_bytes(out[0], floats) == host_bytes(out[1], floats);
    std::printf("%-26s %10d %10.2f %10d %10.2f %6c\n", name, k_each / layers, us_each, k_one / layers, us_one,
                same ? '=' : '!');
    std::fflush(stdout);
  };
  if (gdn_round_fits(d, rows, ss[0].S[0], s_stride, L))
    line("GDN round", kGdnLayers, gdn_each, gdn_one, y, size_t(total) * vd);
  if (attention_seqs_takes(attn_table(0).data(), seqs, m.nh, m.nkv, m.hd, 0, L))
    line("attention (prep, attend)", kAttnBlocks, attn_each, attn_one, o, size_t(total) * qd);
  CK(cudaStreamDestroy(st));
}

}  // namespace flyx::bench
