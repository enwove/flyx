// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: gated delta nets: the round kernel, the chunked prefill recurrence, the grouped conv.
#include "tests/backends/cuda/op_test.cuh"
#include "ops/attention/ref.h"
#include "ops/ple/ref.h"
#include "ops/qsa/ref.h"

namespace flyx::optest {

template <class T>
static T* upload_values(const T* values, size_t n) {
  T* result = dev<T>(n);
  CK(cudaMemcpy(result, values, n * sizeof(T), cudaMemcpyHostToDevice));
  return result;
}

void test_sparse_index() {
  constexpr int R = 13, D = 32, G = 4, Q = 2;
  seed("sparse index", R, D);
  Vec packed = randv(R * (Q + 1) * D), q(R * D, 0), values = randv(R * D), expected(R * D);
  round_f16(values);
  auto* ones = up(Vec(D, 1));
  SparseIndex ix{D, Q, G, 2, 0, 10000.0, {}, ones, ones, 1e-6f, 0.f};
  KvRef kv{};
  kv.k = up_f16(q);
  kv.v = up_f16(values);
  float *out = dev<float>(R * D), *raw = dev<float>(R * (D + 3));
  auto* p = params(0);
  indexed_attention(ix, up(packed), raw, dev<float>(kIndexTile * 5), 5, dev<int>(kIndexTile * 2), up(q), kv, 1, 1, D,
                    nullptr, 0, out, R, p, nullptr, 0);
  for (int r = 0; r < R; ++r) {
    const int groups = (r + 1) / G;
    Vec nq(Q * D), pooled(D), scores(groups), weights(D, 1);
    for (int h = 0; h < Q; ++h)
      ops::rmsnorm(&packed[(r * (Q + 1) + h) * D], weights.data(), D, 1e-6, 0, nq.data() + h * D);
    for (int g = 0; g < groups; ++g) {
      std::fill(pooled.begin(), pooled.end(), 0);
      for (int j = 0; j < G; ++j)
        for (int d = 0; d < D; ++d) pooled[d] += packed[((g * G + j) * (Q + 1) + Q) * D + d] / G;
      ops::rmsnorm(pooled.data(), weights.data(), D, 1e-6, 0, pooled.data());
      scores[g] = ops::qsa_score(nq.data(), pooled.data(), Q, D);
    }
    const auto pos = ops::qsa_positions(scores, r + 1, G, 2 * G);
    for (int t : pos)
      for (int d = 0; d < D; ++d) expected[r * D + d] += values[t * D + d] / pos.size();
  }
  expect("sparse selected values", down(out, R * D), expected, 2e-6);
  TreeRows tree{};
  tree.n = 4;
  tree.n_taken = 2;
  tree.taken[1] = 2;
  tree.taken[2] = 3;
  const auto before = down(raw, R * (D + 3));
  compact_index(raw, D + 3, p, upload_values(&tree, 1), 0);
  const auto after = down(raw, R * (D + 3));
  for (int r = 0; r < 3; ++r)
    for (int d = 0; d < D; ++d)
      if (before[tree.taken[r] * (D + 3) + d] != after[r * (D + 3) + d]) {
        ++g_fail;
        return;
      }
}

// Qwen4's widths (indexer heads 4 x 128, attention heads of 256 over 2 K/V heads, groups of 4), 16 groups kept, at
// 20000 positions (5000 groups), or, rotary, with the indexer's rotary at Qwen4's (64 of the 128 dims, interleaved
// sections [11, 11, 10]) at 40000 (10000 groups: more than the scoring grid's warps, which take groups in turn).  Ten
// groups' keys point along the queries and three nearly so (scores above zero), the rest against them (ReLU: exactly
// zero), where the dims the rotary leaves are concerned (the rotary's carry small values), so the kept set is the
// thirteen and the three earliest of the zeros, tied: the groups each row keeps (in order), its scores and its outputs
// against float64.  Binary16 or FP8 K/V.
void test_sparse_index_wide(bool fp8, bool rotary) {
  constexpr int R = 3, D = 128, G = 4, Q = 4, keep = 16, nh = 4, nkv = 2, hd = 256;
  const int base = rotary ? 40000 : 20000, positions = base + R, groups = positions / G;
  const int rot = rotary ? 64 : 0, sec[3] = {11, 11, 10};
  const double theta = 10000000.0;
  seed("sparse index wide", fp8, rotary);
  Vec query = randv(Q * D);
  for (double& x : query) x = double(float(x));  // as the kernel reads it
  Vec nq(Q * D), toward(D, 0.0), weights(D, 1.0);
  for (int h = 0; h < Q; ++h) ops::rmsnorm(&query[h * D], weights.data(), D, 1e-6, 0, nq.data() + h * D);
  for (int h = 0; h < Q; ++h)
    for (int d = rot; d < D; ++d) toward[d] += nq[h * D + d];
  const std::vector<int> high = {3, 777, 1234, 2500, 2501, 3999, 4000, 4500, 4998, 4999}, near = {10, 2222, 4444};
  std::vector<Vec> raw(groups);
  for (int g = 0; g < groups; ++g) {
    raw[g] = toward;
    if (std::find(near.begin(), near.end(), g) != near.end()) {
      const Vec noise = randv(D, 0.05);
      for (int d = 0; d < D; ++d) raw[g][d] += noise[d];
    } else if (std::find(high.begin(), high.end(), g) == high.end()) {
      for (double& x : raw[g]) x = -x;
    }
  }
  Vec keys(size_t(base) * (D + 3), 0.0), packed(size_t(R) * (Q + 1) * D);
  const Vec small = randv(size_t(base) * rot, 0.05);  // the rotary's dims: a little of everything
  for (int t = 0; t < base; ++t) {
    for (int d = 0; d < D; ++d)
      keys[size_t(t) * (D + 3) + d] = float(d < rot ? small[size_t(t) * rot + d] : raw[t / G][d]);
    for (int a = 0; a < 3; ++a) keys[size_t(t) * (D + 3) + D + a] = 0;
  }
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < Q * D; ++i) packed[size_t(r) * (Q + 1) * D + i] = query[i];
    for (int d = 0; d < D; ++d) packed[(size_t(r) * (Q + 1) + Q) * D + d] = toward[d];  // the rows' own keys
  }
  const Vec q = randv(R * nh * hd, 1.0), gate = randv(R * nh * hd);
  Vec kvals = randv(size_t(positions) * nkv * hd), vvals = randv(size_t(positions) * nkv * hd);
  KvRef kv{};
  if (fp8) {
    std::vector<uint8_t> kc(kvals.size()), vc(vvals.size());
    Vec ks(size_t(positions) * nkv), vs(ks.size());
    std::uniform_int_distribution<int> code(0, 0x7e);
    std::uniform_real_distribution<double> scale(0.01, 0.02);
    for (size_t i = 0; i < ks.size(); ++i) ks[i] = float(scale(rng)), vs[i] = float(scale(rng));
    for (size_t i = 0; i < kc.size(); ++i) {
      kc[i] = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
      vc[i] = uint8_t(code(rng) | (rng() & 1 ? 0x80 : 0));
      kvals[i] = ops::e4m3_to_double(kc[i]) * ks[i / hd];
      vvals[i] = ops::e4m3_to_double(vc[i]) * vs[i / hd];
    }
    kv.k = upload_values(kc.data(), kc.size());
    kv.v = upload_values(vc.data(), vc.size());
    kv.ks = up(ks);
    kv.vs = up(vs);
  } else {
    round_f16(kvals);
    round_f16(vvals);
    kv.k = up_f16(kvals);
    kv.v = up_f16(vvals);
  }
  // Keys hold their coordinates as float bits (write_index's layout): every axis the position, as text's.
  std::vector<float> key_floats = as_f32(keys);
  for (int t = 0; t < base; ++t)
    for (int a = 0; a < 3; ++a) std::memcpy(&key_floats[size_t(t) * (D + 3) + D + a], &t, sizeof(float));
  auto* ones = up(Vec(D, 1));
  MRoPE mrope{};
  if (rotary) mrope = MRoPE{{sec[0], sec[1], sec[2]}, 1, nullptr};
  SparseIndex ix{D, Q, G, keep, rot, theta, mrope, ones, ones, 1e-6f, 0.f};
  float *out = dev<float>(R * nh * hd), *key_rows = dev<float>(size_t(positions) * (D + 3));
  CK(cudaMemcpy(key_rows, key_floats.data(), key_floats.size() * 4, cudaMemcpyHostToDevice));
  int* selected = dev<int>(kIndexTile * keep);
  float* scores = dev<float>(size_t(kIndexTile) * (groups + 1));
  indexed_attention(ix, up(packed), key_rows, scores, groups + 1, selected, up(q), kv, nh, nkv, hd, up(gate), nh * hd,
                    out, R, params(base), nullptr, 0);
  const auto got_groups = down_i(selected, R * keep);
  const auto got_scores = down(scores, size_t(R) * (groups + 1));
  Vec expected(R * nh * hd, 0.0), want_scores, kernel_scores;
  bool same_groups = true;
  for (int r = 0; r < R; ++r) {
    const int visible = base + r + 1, seen = visible / G, pos_r = base + r;
    Vec rq(Q * D), pooled(D), scores_r(seen);
    for (int h = 0; h < Q; ++h)
      ops::prep_head_3d(&query[h * D], weights.data(), D, 1e-6, 0, pos_r, pos_r, pos_r, theta, rot, sec, true,
                        rq.data() + h * D);
    for (int g = 0; g < seen; ++g) {
      std::fill(pooled.begin(), pooled.end(), 0.0);
      for (int j = 0; j < G; ++j)
        for (int d = 0; d < D; ++d) pooled[d] += double(key_floats[size_t(g * G + j) * (D + 3) + d]) / G;
      ops::prep_head_3d(pooled.data(), weights.data(), D, 1e-6, 0, g * G, g * G, g * G, theta, rot, sec, true,
                        pooled.data());
      scores_r[g] = ops::qsa_score(rq.data(), pooled.data(), Q, D);
      want_scores.push_back(scores_r[g]);
      kernel_scores.push_back(got_scores[size_t(r) * (groups + 1) + g]);
    }
    const auto pos = ops::qsa_positions(scores_r, visible, G, keep * G);
    for (int i = 0; i < keep; ++i) same_groups = same_groups && got_groups[r * keep + i] == pos[size_t(i) * G] / G;
    for (int h = 0; h < nh; ++h) {
      const int c = h / (nh / nkv);
      Vec z(pos.size());
      double top = -1e300, total = 0;
      for (size_t i = 0; i < pos.size(); ++i) {
        double dot = 0;
        for (int d = 0; d < hd; ++d)
          dot += double(float(q[(r * nh + h) * hd + d])) * kvals[(size_t(pos[i]) * nkv + c) * hd + d];
        z[i] = dot / std::sqrt(double(hd));
        top = std::max(top, z[i]);
      }
      for (size_t i = 0; i < pos.size(); ++i) total += std::exp(z[i] - top);
      for (int d = 0; d < hd; ++d) {
        double o = 0;
        for (size_t i = 0; i < pos.size(); ++i) o += std::exp(z[i] - top) * vvals[(size_t(pos[i]) * nkv + c) * hd + d];
        const double g = double(float(gate[(r * nh + h) * hd + d]));
        expected[(r * nh + h) * hd + d] = o / total / (1 + std::exp(-g));
      }
    }
  }
  const std::string what =
      std::string(rotary ? "rotary, 10000 groups, " : "5000 groups, ") + (fp8 ? "FP8" : "binary16");
  std::printf("  %-4s sparse index, %s: the groups kept, ties to the earliest\n", same_groups ? "ok" : "FAIL",
              what.c_str());
  if (!same_groups) ++g_fail;
  expect("sparse index scores, " + what, kernel_scores, want_scores, 1e-5);
  expect("sparse selected attention, " + what, down(out, R * nh * hd), expected, 2e-6);
}

void test_ple() {
  constexpr int R = 13, H = 32, C = 2, W = H * C, S = W + 1, N = 3;
  uint64_t m[]{3, 5, 7}, of[]{0, 23}, mod[]{23, 29};
  const int ids[R] = {42, 43, 44, 2, 1, 6, 15, 13, 9, 4, 7, 8, 42};
  seed("PLE", R, H, C);
  flyx_ple_block b{};
  b.hidden = H;
  b.streams = C;
  b.ngram = N;
  b.heads_per_order = 1;
  b.row_width = H;
  b.eos = 9;
  b.taps = 4;
  b.dilation = 3;
  b.multipliers = upload_values(m, N);
  b.moduli = upload_values(mod, 2);
  b.offsets = upload_values(of, 2);
  PleWindow w{dev<float>(FLYX_ROUND_SLOTS * 9 * S), dev<float>(kGdnReplaySlots * R * S), 9 * S, R * S};
  auto* tokens = upload_values(ids, R);
  auto* keys = dev<int>(R * 2);
  auto* p = params(0);
  ple_hash(b, w, tokens, keys, R, p, nullptr, 0);
  int hits[R * 2];
  CK(cudaMemcpy(hits, keys, sizeof hits, cudaMemcpyDeviceToHost));
  b.multipliers = m;
  b.moduli = mod;
  b.offsets = of;
  Vec embed = randv(52 * H), gather(R * 2 * H);
  for (int r = 0; r < R; ++r) {
    int prior[2] = {r ? ids[r - 1] : 9, r > 1 ? ids[r - 2] : 9}, want[2];
    ops::ple_indices(ids[r], prior, std::min(r, 2), b, want);
    for (int j = 0; j < 2; ++j) {
      if (want[j] != hits[2 * r + j]) ++g_fail;
      std::copy_n(embed.data() + want[j] * H, H, gather.data() + (2 * r + j) * H);
    }
  }
  auto* emb = dev<float>(gather.size());
  ple_decode(reinterpret_cast<uint8_t*>(up(embed)), H * sizeof(float), FLYX_DT_F32, H, keys, R * 2, emb, 0);
  expect("packed PLE gather", down(emb, gather.size()), gather, 1e-7);
  constexpr int width = 160;
  Vec expected(R * 2 * width);
  auto* decoded = dev<float>(expected.size());
  for (const int dtype : {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F8E4M3, FLYX_DT_GGML_Q8_0,
                          FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL}) {
    const int block = flyx_block_bytes(dtype),
              stride = block ? (width / 32) * block : (dtype == FLYX_DT_F8E4M3 ? width : 2 * width);
    const float scale = dtype == FLYX_DT_F8E4M3 ? 0.375f : 1.f;
    std::vector<uint8_t> payload(52 * stride), staged(2 * R * stride);
    for (int i = 0; i < 52; ++i) {
      uint8_t *row = payload.data() + i * stride;
      for (int j = 0; j < stride; ++j) {
        uint8_t v = uint8_t(17 * i + 31 * j);
        if (dtype == FLYX_DT_F8E4M3 && (v & 0x7fu) == 0x7fu) v ^= 1u;  // avoid E4M3 NaN
        row[j] = v;
      }
      if (dtype != FLYX_DT_F8E4M3) {
        const int step = block ? block : 2;
        for (int j = 0; j < stride; j += step)
          row[j + 1] = uint8_t(0x38 + (j / step + i) % 8);
      }
    }
    flyx_tensor_view source{};
    source.dtype = dtype;
    source.data = payload.data();
    for (int i = 0; i < 2 * R; ++i) {
      std::copy_n(payload.data() + hits[i] * stride, stride,
                  staged.data() + i * stride);
      for (int j = 0; j < width; ++j)
        expected[i * width + j] = float(ops::load(&source, hits[i] * width + j)) * scale;
    }
    ple_decode(upload_values(payload.data(), payload.size()), stride, dtype, width,
               keys, 2 * R, decoded, 0, scale);
    const auto resident = down(decoded, expected.size());
    ple_decode(upload_values(staged.data(), staged.size()), stride, dtype, width,
               nullptr, 2 * R, decoded, 0, scale);
    if (resident != down(decoded, expected.size()) || resident != expected) {
      std::printf("FAIL PLE row decode dtype %d, width %d\n", dtype, width);
      ++g_fail;
    }
  }
  Vec k = randv(R * W), q = randv(R * W), v = randv(R * H), branch(R * W), u = randv(R * S), cw = randv(W * 4),
      wide(R * W);
  auto* y = dev<float>(R * W);
  ple_gates(up(k), up(q), up(v), H, C, R, y, 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c) {
      const int at = (r * C + c) * H;
      const double gate = ops::ple_gate(k.data() + at, q.data() + at, H);
      for (int j = 0; j < H; ++j) branch[at + j] = v[r * H + j] * gate;
    }
  expect("PLE gate", down(y, branch.size()), branch, 2e-6);
  auto* output = dev<float>(wide.size());
  ple_convolve(b, w, up(cw), y, up(u), output, tokens, R, p, nullptr, true, -1, -1, -1, 0);
  for (int r = 0; r < R; ++r)
    for (int d = 0; d < W; ++d) {
      double a = 0;
      for (int j = 0; j < 4; ++j)
        if (r >= 9 - 3 * j) a += cw[4 * d + j] * u[(r - 9 + 3 * j) * S + d];
      wide[r * W + d] = branch[r * W + d] + ops::silu(a);
    }
  expect("PLE convolution", down(output, wide.size()), wide, 3e-6);
  TreeRows tree{};
  tree.n = 4;
  tree.n_taken = 2;
  tree.taken[1] = 2;
  tree.taken[2] = 3;
  ple_compact(w, S, p, upload_values(&tree, 1), 0);
  const auto compacted = down(w.replay, 3 * S);
  for (int r = 0; r < 3; ++r)
    for (int d = 0; d < W; ++d)
      if (float(u[tree.taken[r] * S + d]) != compacted[r * S + d]) {
        ++g_fail;
        return;
      }
}

void test_hc() {
  constexpr int R = 3, C = 4, H = 32;
  seed("hyper connection", R, C, H);
  Vec x = randv(R * H), u = randv(R * C * H), a = randv(R * C * H), j = randv(R * C), router = randv(H);
  auto* dx = up(x);
  auto* dw = dev<float>(u.size());
  auto* du = up(u);
  auto* da = up(a);
  auto* dj = up(j);
  Vec wide(u.size()), mixed(x.size(), 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < H; ++i) {
        const size_t k = (r * C + c) * H + i;
        wide[k] = x[r * H + i];
        mixed[r * H + i] += u[k] * ops::sigmoid(a[k]) / C;
      }
  hc_rows(FLYX_HC_EXPAND, dx, dw, nullptr, nullptr, nullptr, R, C, H, 0);
  expect("expand", down(dw, wide.size()), wide, 1e-7);
  hc_rows(FLYX_HC_MIX, dx, dw, du, dj, da, R, C, H, 0);
  expect("mix", down(dx, x.size()), mixed, 1e-6);
  hc_rows(FLYX_HC_SCATTER, dx, dw, nullptr, dj, nullptr, R, C, H, 0);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < H; ++i) wide[(r * C + c) * H + i] += 2 * ops::sigmoid(j[r * C + c] / C) * mixed[r * H + i];
  expect("scatter", down(dw, wide.size()), wide, 1e-6);
  hc_down_silu(du, u.size(), C, 0);
  for (auto& v : u) v = ops::silu(v / C);
  expect("scaled SiLU", down(du, u.size()), u, 1e-6);
  shared_expert_add(dx, up(x), up(router), da, R, H, 0);
  for (int r = 0; r < R; ++r) {
    double v = 0;
    for (int i = 0; i < H; ++i) v += x[r * H + i] * router[i];
    for (int i = 0; i < H; ++i) mixed[r * H + i] += ops::sigmoid(v) * a[r * H + i];
  }
  expect("shared expert gate", down(dx, mixed.size()), mixed, 1e-6);

  // HC stream-mean tap_copy (FLYX_TAP_HC_MEAN): exact stream mean into tap slot 1 of a 2-slot buffer.
  const int ld_feats = 2 * H, slot = 1;
  auto* d_feats = dev<float>(size_t(R) * ld_feats);
  CK(cudaMemset(d_feats, 0, size_t(R) * ld_feats * sizeof(float)));
  tap_copy(dw, H, d_feats, ld_feats, slot, R, 0, C);
  Vec tap_ref(size_t(R) * ld_feats, 0.0);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < H; ++i) {
      double s = 0;
      for (int c = 0; c < C; ++c) s += wide[(r * C + c) * H + i];
      tap_ref[size_t(r) * ld_feats + size_t(slot) * H + i] = s / C;
    }
  expect("hc mean tap", down(d_feats, tap_ref.size()), tap_ref, 1e-6);

  // Multi-stream HC mtp_gather with chunked row_offset (ring at r=0, hn[r-1] for r>0).
  const int W = C * H;
  Vec ring(size_t(kHring) * W, 0.0), emb = randv(size_t(R) * H), we = randv(H), wh = randv(W);
  const int base_pos = 3;
  Vec h_prev = randv(W);
  std::copy(h_prev.begin(), h_prev.end(), ring.begin() + size_t((base_pos - 1) % kHring) * W);
  DevParams hp{};
  hp.position = base_pos;
  auto* d_P = upload_values(&hp, 1);
  auto* d_ring = up(ring);
  auto* d_emb = up(emb);
  auto* d_we = up(we);
  auto* d_wh = up(wh);
  std::vector<int> toks(R, 0);
  auto* d_toks = upload_values(toks.data(), toks.size());
  const double eps = 1e-6, offset = 1.0;
  for (int chunk = 1; chunk <= R; chunk += 2) {
    auto* d_cat = dev<float>(size_t(R) * C * 2 * H);
    for (int r0 = 0; r0 < R; r0 += chunk) {
      const int cnt = std::min(chunk, R - r0);
      mtp_gather(d_P, kPosPosition, false, nullptr, d_ring, dw, W, d_toks, nullptr, d_emb, d_we, d_wh, float(offset),
                 float(eps), H, cnt, d_cat + size_t(r0) * C * 2 * H, 0, C, r0);
    }
    Vec cat_ref(size_t(R) * C * 2 * H, 0.0);
    for (int r = 0; r < R; ++r) {
      const double* hw = r == 0 ? h_prev.data() : wide.data() + size_t(r - 1) * W;
      Vec en(H);
      ops::rmsnorm(&emb[size_t(r) * H], we.data(), H, eps, offset, en.data());
      for (int c = 0; c < C; ++c) {
        Vec hn(H);
        ops::rmsnorm(hw + size_t(c) * H, wh.data() + size_t(c) * H, H, eps, offset, hn.data());
        double* dst = &cat_ref[(size_t(r) * C + c) * 2 * H];
        std::copy(en.begin(), en.end(), dst);
        std::copy(hn.begin(), hn.end(), dst + H);
      }
    }
    expect("hc mtp_gather", down(d_cat, cat_ref.size()), cat_ref, 1e-5);
    CK(cudaFree(d_cat));
  }

  // Fused HC decode kernels: hc_down_silu_split, hc_rmsnorm, hc_scatter_rmsnorm, hc_up_mix(_q8), wide_copy,
  // shared_expert_add(base).
  {
    auto read_q8 = [](const Scratch& sc, int rows, int K) {
      CK(cudaDeviceSynchronize());
      Q8Rows r;
      r.q.resize(size_t(rows) * K);
      r.d.resize(size_t(rows) * K / 32);
      CK(cudaMemcpy(r.q.data(), sc.q8, r.q.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(r.d.data(), sc.q8_scale, r.d.size() * 4, cudaMemcpyDeviceToHost));
      if (rows <= 16) {
        r.sums.resize(size_t(rows) * K / 16);
        CK(cudaMemcpy(r.sums.data(), sc.q8_sums, r.sums.size() * 4, cudaMemcpyDeviceToHost));
      }
      return r;
    };
    auto same_f32_bits = [](const float* a, const float* b, size_t n) {
      CK(cudaDeviceSynchronize());
      std::vector<float> ha(n), hb(n);
      CK(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
      return std::memcmp(ha.data(), hb.data(), n * sizeof(float)) == 0;
    };
    auto check_flag = [](bool ok, const std::string& label) {
      std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", label.c_str());
      g_fail += !ok;
    };
    auto poison_moe_q8 = [](const MoeScratch& s, int byte, size_t n) {
      CK(cudaMemset(s.q8_a, byte, n));
      CK(cudaMemset(s.q8_d, byte, (n / 32) * sizeof(float)));
      CK(cudaMemset(s.q8_s, byte, (n / 16) * sizeof(float)));
    };
    auto all_bytes = [](const std::vector<uint8_t>& v, uint8_t b) {
      return std::all_of(v.begin(), v.end(), [b](uint8_t x) { return x == b; });
    };
    auto host_moe_sums = [](const std::vector<int8_t>& qa, const std::vector<float>& qd, int rows, int K) {
      const int units = K / 32;
      std::vector<float> sums(size_t(rows) * units * 2);
      for (int r = 0; r < rows; ++r)
        for (int g = 0; g < units; ++g) {
          const float dg = qd[size_t(r) * units + g];
          for (int half = 0; half < 2; ++half) {
            int s16 = 0;
            for (int l = 0; l < 16; ++l) s16 += qa[size_t(r) * K + 32 * g + 16 * half + l];
            sums[(size_t(r) * units + g) * 2 + half] = dg * float(s16);
          }
        }
      return sums;
    };

    auto run_hc_shape = [&](int r_rows, int streams, int hidden, int rank, bool check_f64_up, const std::string& tag) {
      const int wide = streams * hidden;
      const size_t sc_bytes = scratch_bytes(16, wide, true);
      auto* sc_mem = dev<uint8_t>(sc_bytes);
      const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, wide, true);
      const Launch L{0, &sc};

      if (rank > 0) {
        const int ld_di = rank + streams;
        Vec di = randv(size_t(r_rows) * ld_di);
        auto* d_di = up(di);
        auto* d_down = dev<float>(size_t(r_rows) * rank);
        auto* d_inj = dev<float>(size_t(r_rows) * streams);
        hc_down_silu_split(d_di, ld_di, d_down, d_inj, r_rows, rank, streams, 0);
        Vec down_ref(size_t(r_rows) * rank), inj_ref(size_t(r_rows) * streams);
        for (int r = 0; r < r_rows; ++r) {
          for (int i = 0; i < rank; ++i)
            down_ref[size_t(r) * rank + i] = ops::silu(di[size_t(r) * ld_di + i] / streams);
          for (int c = 0; c < streams; ++c) inj_ref[size_t(r) * streams + c] = di[size_t(r) * ld_di + rank + c];
        }
        expect(tag + " hc_down_silu_split down", down(d_down, down_ref.size()), down_ref, 1e-6);
        for (double& v : inj_ref) v = double(float(v));
        expect(tag + " hc_down_silu_split inject", down(d_inj, inj_ref.size()), inj_ref, 0);
        CK(cudaFree(d_di));
        CK(cudaFree(d_down));
        CK(cudaFree(d_inj));
      }

      Vec rms_w = randv(wide), w_in = randv(size_t(r_rows) * wide), body = randv(size_t(r_rows) * hidden),
          inj = randv(size_t(r_rows) * streams);
      auto* d_rmsw = up(rms_w);
      auto* d_win = up(w_in);
      auto* d_body = up(body);
      auto* d_inj_in = up(inj);
      auto* d_rms = dev<float>(size_t(r_rows) * wide);
      auto* d_rms_u = dev<float>(size_t(r_rows) * wide);
      hc_rmsnorm(d_win, wide, d_rmsw, float(offset), float(eps), d_rms, wide, r_rows, streams, hidden, 0);
      for (int c = 0; c < streams; ++c)
        rmsnorm(d_win + size_t(c) * hidden, wide, d_rmsw + size_t(c) * hidden, float(offset), float(eps),
                d_rms_u + size_t(c) * hidden, wide, r_rows, hidden, 0);
      check_flag(same_f32_bits(d_rms, d_rms_u, size_t(r_rows) * wide), tag + " hc_rmsnorm == per-stream rmsnorm");
      Vec rms_ref(size_t(r_rows) * wide);
      for (int r = 0; r < r_rows; ++r)
        for (int c = 0; c < streams; ++c)
          ops::rmsnorm(&w_in[(size_t(r) * streams + c) * hidden], &rms_w[size_t(c) * hidden], hidden, eps, offset,
                       &rms_ref[(size_t(r) * streams + c) * hidden]);
      expect(tag + " hc_rmsnorm", down(d_rms, rms_ref.size()), rms_ref, 1e-5);

      auto* d_wstate = up(w_in);
      auto* d_wcopy = dev<float>(size_t(r_rows) * wide);
      auto* d_srms = dev<float>(size_t(r_rows) * wide);
      hc_scatter_rmsnorm(d_body, d_inj_in, d_wstate, d_wcopy, d_rmsw, float(offset), float(eps), d_srms, r_rows,
                         streams, hidden, L, true, true);
      const Q8Rows got_srms_q8 = read_q8(sc, r_rows, wide);

      // Gate 2: unfused hc_rows(FLYX_HC_SCATTER) + per-stream rmsnorm, bit-for-bit.
      auto* d_wstate_u = up(w_in);
      auto* d_wcopy_u = dev<float>(size_t(r_rows) * wide);
      auto* d_srms_u = dev<float>(size_t(r_rows) * wide);
      hc_rows(FLYX_HC_SCATTER, d_body, d_wstate_u, nullptr, d_inj_in, nullptr, r_rows, streams, hidden, 0, d_wcopy_u);
      for (int c = 0; c < streams; ++c)
        rmsnorm(d_wstate_u + size_t(c) * hidden, wide, d_rmsw + size_t(c) * hidden, float(offset), float(eps),
                d_srms_u + size_t(c) * hidden, wide, r_rows, hidden, 0);
      check_flag(same_f32_bits(d_wstate, d_wstate_u, size_t(r_rows) * wide) &&
                     same_f32_bits(d_wcopy, d_wcopy_u, size_t(r_rows) * wide) &&
                     same_f32_bits(d_srms, d_srms_u, size_t(r_rows) * wide),
                 tag + " hc_scatter_rmsnorm == unfused, bit for bit");

      Vec scat_ref = w_in, srms_ref(size_t(r_rows) * wide);
      for (int r = 0; r < r_rows; ++r)
        for (int c = 0; c < streams; ++c) {
          const double g = 2.0 * ops::sigmoid(inj[size_t(r) * streams + c] / streams);
          for (int i = 0; i < hidden; ++i) scat_ref[(size_t(r) * streams + c) * hidden + i] += g * body[size_t(r) * hidden + i];
          ops::rmsnorm(&scat_ref[(size_t(r) * streams + c) * hidden], &rms_w[size_t(c) * hidden], hidden, eps, offset,
                       &srms_ref[(size_t(r) * streams + c) * hidden]);
        }
      expect(tag + " hc_scatter_rmsnorm state", down(d_wstate, scat_ref.size()), scat_ref, 1e-6);
      expect(tag + " hc_scatter_rmsnorm wide_copy", down(d_wcopy, scat_ref.size()), scat_ref, 1e-6);
      expect(tag + " hc_scatter_rmsnorm norm", down(d_srms, srms_ref.size()), srms_ref, 1e-5);
      blocks_stage(d_srms, wide, wide, r_rows, L, true);
      check_flag(got_srms_q8 == read_q8(sc, r_rows, wide), tag + " hc_scatter_rmsnorm q8 == blocks_stage");

      // hc_scatter_rmsnorm with x_scat == nullptr (multi-CTA spread path): bit-for-bit vs per-stream rmsnorm + Q8.
      {
        auto* d_nsrms = dev<float>(size_t(r_rows) * wide);
        hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_rmsw, float(offset), float(eps), d_nsrms, r_rows,
                           streams, hidden, L, true, true);
        const Q8Rows got_nsrms_q8 = read_q8(sc, r_rows, wide);
        check_flag(same_f32_bits(d_nsrms, d_rms_u, size_t(r_rows) * wide),
                   tag + " hc_scatter_rmsnorm(no-scatter) == per-stream rmsnorm, bit for bit");
        blocks_stage(d_nsrms, wide, wide, r_rows, L, true);
        check_flag(got_nsrms_q8 == read_q8(sc, r_rows, wide),
                   tag + " hc_scatter_rmsnorm(no-scatter) q8 == blocks_stage");
        CK(cudaFree(d_nsrms));
      }

      if (rank > 0) {
        // hc_down_silu_q8: stacked Q8_0, separate Q8_0, separate BF16 inject, and collapse (no inject).
        {
          const int down_n = rank + streams;
          Vec di_w = randv(size_t(down_n) * wide, 0.15);
          round_bf16(di_w);
          auto* d_di_bf16 = up_bf16(di_w);
          auto* d_di_pay = dev<uint8_t>(size_t(down_n) * wide);
          auto* d_di_sc = dev<uint16_t>(size_t(down_n) * (wide / 32));
          quantize_q8_0(d_di_bf16, down_n, wide, d_di_pay, d_di_sc, 0);
          const BlockMat stacked_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, down_n, true};
          const BlockMat down_only_q8{d_di_pay, d_di_sc, FLYX_DT_GGML_Q8_0, rank, true};
          const BlockMat inj_only_q8{d_di_pay + size_t(rank) * wide, d_di_sc + size_t(rank) * (wide / 32),
                                     FLYX_DT_GGML_Q8_0, streams, true};
          const bf16* d_inj_bf16 = d_di_bf16 + size_t(rank) * wide;

          auto* d_act_st = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_st = dev<float>(size_t(r_rows) * streams);
          auto* d_act_sq = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_sq = dev<float>(size_t(r_rows) * streams);
          auto* d_act_bf = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_bf = dev<float>(size_t(r_rows) * streams);
          auto* d_act_col = dev<float>(size_t(r_rows) * rank);
          auto* d_proj_u = dev<float>(size_t(r_rows) * down_n);
          auto* d_act_u = dev<float>(size_t(r_rows) * rank);
          auto* d_inj_u = dev<float>(size_t(r_rows) * streams);
          auto* d_inj_bf_u = dev<float>(size_t(r_rows) * streams);

          // Stage d_srms into sc (same round_q8_at layout as hc_scatter_rmsnorm).
          blocks_stage(d_srms, wide, wide, r_rows, L, true);
          hc_down_silu_q8(stacked_q8, nullptr, nullptr, nullptr, d_act_st, d_inj_st, r_rows, streams, hidden, rank, L);
          hc_down_silu_q8(down_only_q8, &inj_only_q8, nullptr, nullptr, d_act_sq, d_inj_sq, r_rows, streams, hidden,
                          rank, L);
          hc_down_silu_q8(down_only_q8, nullptr, d_inj_bf16, d_srms, d_act_bf, d_inj_bf, r_rows, streams, hidden, rank,
                          L);
          hc_down_silu_q8(down_only_q8, nullptr, nullptr, nullptr, d_act_col, nullptr, r_rows, streams, hidden, rank,
                          L);

          // All 4 modes compute identical act bits; stacked and separate Q8_0 compute identical inject bits.
          check_flag(same_f32_bits(d_act_st, d_act_sq, size_t(r_rows) * rank) &&
                         same_f32_bits(d_act_st, d_act_bf, size_t(r_rows) * rank) &&
                         same_f32_bits(d_act_st, d_act_col, size_t(r_rows) * rank) &&
                         same_f32_bits(d_inj_st, d_inj_sq, size_t(r_rows) * streams),
                     tag + " hc_down_silu_q8 modes bit-identical");

          // Gate 2: unfused blocks_stage + gemm_blocks_staged + hc_down_silu_split, and BF16 gemm for inject.
          gemm_blocks_staged(stacked_q8, wide, d_proj_u, down_n, r_rows, false, L);
          hc_down_silu_split(d_proj_u, down_n, d_act_u, d_inj_u, r_rows, rank, streams, 0);
          gemm(d_srms, wide, d_inj_bf16, streams, wide, d_inj_bf_u, streams, r_rows, false, L);
          expect(tag + " hc_down_silu_q8 act vs unfused", down(d_act_st, size_t(r_rows) * rank),
                 down(d_act_u, size_t(r_rows) * rank), 1e-5);
          expect(tag + " hc_down_silu_q8 inj_q8 vs unfused", down(d_inj_st, size_t(r_rows) * streams),
                 down(d_inj_u, size_t(r_rows) * streams), 1e-5);
          expect(tag + " hc_down_silu_q8 inj_bf16 vs unfused", down(d_inj_bf, size_t(r_rows) * streams),
                 down(d_inj_bf_u, size_t(r_rows) * streams), 1e-5);

          // Gate 1: float64 reference (Q8_0 input-rounded dot + silu(v / streams), BF16 inject dot).
          if (check_f64_up) {
            std::vector<int8_t> h_pay(size_t(down_n) * wide);
            std::vector<uint16_t> h_sc(size_t(down_n) * (wide / 32));
            CK(cudaMemcpy(h_pay.data(), d_di_pay, h_pay.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sc.data(), d_di_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
            const Vec srms_got = down(d_srms, size_t(r_rows) * wide);
            Vec x_q8(size_t(r_rows) * wide, 0.0);
            for (int r = 0; r < r_rows; ++r) {
              std::vector<int8_t> xq(wide);
              std::vector<float> xd(wide / 32);
              ops::round_q8(&srms_got[size_t(r) * wide], wide, xq.data(), xd.data());
              for (int k = 0; k < wide; ++k) x_q8[size_t(r) * wide + k] = double(xq[k]) * double(xd[k / 32]);
            }
            Vec act_ref(size_t(r_rows) * rank, 0.0), inj_q8_ref(size_t(r_rows) * streams, 0.0),
                inj_bf_ref(size_t(r_rows) * streams, 0.0);
            for (int r = 0; r < r_rows; ++r) {
              for (int n = 0; n < rank; ++n) {
                double dot = 0.0;
                for (int k = 0; k < wide; ++k)
                  dot += double(h_pay[size_t(n) * wide + k]) * ops::ggml::half(h_sc[size_t(n) * (wide / 32) + k / 32]) *
                         x_q8[size_t(r) * wide + k];
                act_ref[size_t(r) * rank + n] = ops::silu(dot / streams);
              }
              for (int c = 0; c < streams; ++c) {
                double dq = 0.0, db = 0.0;
                for (int k = 0; k < wide; ++k) {
                  dq += double(h_pay[size_t(rank + c) * wide + k]) *
                        ops::ggml::half(h_sc[size_t(rank + c) * (wide / 32) + k / 32]) * x_q8[size_t(r) * wide + k];
                  db += di_w[size_t(rank + c) * wide + k] * srms_got[size_t(r) * wide + k];
                }
                inj_q8_ref[size_t(r) * streams + c] = dq;
                inj_bf_ref[size_t(r) * streams + c] = db;
              }
            }
            expect(tag + " hc_down_silu_q8 act vs float64", down(d_act_st, act_ref.size()), act_ref, 1e-5);
            expect(tag + " hc_down_silu_q8 inj_q8 vs float64", down(d_inj_st, inj_q8_ref.size()), inj_q8_ref, 1e-5);
            expect(tag + " hc_down_silu_q8 inj_bf16 vs float64", down(d_inj_bf, inj_bf_ref.size()), inj_bf_ref, 1e-5);
          }

          // Gate 4: R=1 row 0 == R=r_rows row 0, bit-for-bit (for both Q8_0 and BF16 inject).
          if (r_rows > 1) {
            auto* d_act_r1 = dev<float>(size_t(rank));
            auto* d_inj_r1 = dev<float>(size_t(streams));
            auto* d_act_sq_r1 = dev<float>(size_t(rank));
            auto* d_inj_sq_r1 = dev<float>(size_t(streams));
            auto* d_act_bf_r1 = dev<float>(size_t(rank));
            auto* d_inj_bf_r1 = dev<float>(size_t(streams));
            auto* d_act_col_r1 = dev<float>(size_t(rank));
            bool all_rows_exact = true;
            for (int r = 0; r < r_rows; ++r) {
              const float* row_srms = d_srms + size_t(r) * wide;
              blocks_stage(row_srms, wide, wide, 1, L, true);
              hc_down_silu_q8(stacked_q8, nullptr, nullptr, nullptr, d_act_r1, d_inj_r1, 1, streams, hidden, rank, L);
              hc_down_silu_q8(down_only_q8, &inj_only_q8, nullptr, nullptr, d_act_sq_r1, d_inj_sq_r1, 1, streams,
                              hidden, rank, L);
              hc_down_silu_q8(down_only_q8, nullptr, d_inj_bf16, row_srms, d_act_bf_r1, d_inj_bf_r1, 1, streams,
                              hidden, rank, L);
              hc_down_silu_q8(down_only_q8, nullptr, nullptr, nullptr, d_act_col_r1, nullptr, 1, streams, hidden, rank,
                              L);
              all_rows_exact =
                  all_rows_exact &&
                  same_f32_bits(d_act_r1, d_act_st + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_r1, d_inj_st + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_sq_r1, d_act_sq + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_sq_r1, d_inj_sq + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_bf_r1, d_act_bf + size_t(r) * rank, size_t(rank)) &&
                  same_f32_bits(d_inj_bf_r1, d_inj_bf + size_t(r) * streams, size_t(streams)) &&
                  same_f32_bits(d_act_col_r1, d_act_col + size_t(r) * rank, size_t(rank));
            }
            check_flag(all_rows_exact,
                       tag + " hc_down_silu_q8 Gate 4 every row == R=1 bit-exact (R=" + std::to_string(r_rows) + ")");
            CK(cudaFree(d_act_r1));
            CK(cudaFree(d_inj_r1));
            CK(cudaFree(d_act_sq_r1));
            CK(cudaFree(d_inj_sq_r1));
            CK(cudaFree(d_act_bf_r1));
            CK(cudaFree(d_inj_bf_r1));
            CK(cudaFree(d_act_col_r1));
          }

          CK(cudaFree(d_di_bf16));
          CK(cudaFree(d_di_pay));
          CK(cudaFree(d_di_sc));
          CK(cudaFree(d_act_st));
          CK(cudaFree(d_inj_st));
          CK(cudaFree(d_act_sq));
          CK(cudaFree(d_inj_sq));
          CK(cudaFree(d_act_bf));
          CK(cudaFree(d_inj_bf));
          CK(cudaFree(d_act_col));
          CK(cudaFree(d_proj_u));
          CK(cudaFree(d_act_u));
          CK(cudaFree(d_inj_u));
          CK(cudaFree(d_inj_bf_u));
        }

        Vec s_act = randv(size_t(r_rows) * rank), up_w = randv(size_t(wide) * rank, 0.25);
        round_bf16(up_w);
        auto* d_sact = up(s_act);
        auto* d_upw = up_bf16(up_w);
        auto* d_mix = dev<float>(size_t(r_rows) * hidden);
        auto* d_alpha_u = dev<float>(size_t(r_rows) * wide);
        auto* d_mix_u = dev<float>(size_t(r_rows) * hidden);
        const size_t stage_elems = size_t(r_rows) * hidden;
        MoeScratch msc{};
        msc.stage_elems = stage_elems;
        msc.q8_a = dev<int8_t>(stage_elems);
        msc.q8_d = dev<float>(stage_elems / 32);
        msc.q8_s = dev<float>(stage_elems / 16);

        auto verify_moe_staging = [&](const float* d_src, const std::vector<int8_t>& got_a,
                                      const std::vector<float>& got_d, const std::vector<uint8_t>& got_s_bytes,
                                      bool mins, const std::string& kname) {
          poison_moe_q8(msc, 0xa5, stage_elems);
          const bool use_gpu_mins = mins && (hidden % 128 == 0);
          moe_stage_q8(d_src, hidden, hidden, r_rows, msc, use_gpu_mins, 0);
          std::vector<int8_t> ref_a(stage_elems);
          std::vector<float> ref_d(stage_elems / 32), ref_s(stage_elems / 16);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(ref_a.data(), msc.q8_a, ref_a.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(ref_d.data(), msc.q8_d, ref_d.size() * 4, cudaMemcpyDeviceToHost));
          bool ok = got_a == ref_a && std::memcmp(got_d.data(), ref_d.data(), ref_d.size() * 4) == 0;
          if (!mins) {
            ok = ok && all_bytes(got_s_bytes, 0x5a);
          } else if (use_gpu_mins) {
            CK(cudaMemcpy(ref_s.data(), msc.q8_s, ref_s.size() * 4, cudaMemcpyDeviceToHost));
            ok = ok && std::memcmp(got_s_bytes.data(), ref_s.data(), ref_s.size() * 4) == 0;
          } else {
            const std::vector<float> host_s = host_moe_sums(ref_a, ref_d, r_rows, hidden);
            ok = ok && std::memcmp(got_s_bytes.data(), host_s.data(), host_s.size() * 4) == 0;
          }
          check_flag(ok, tag + " " + kname + (mins ? " moe_q8 mins=1" : " moe_q8 mins=0 (q8_s untouched)"));
        };

        // BF16 hc_up_mix: mins = false and mins = true, Gate 1 + Gate 2 unfused gemm + hc_rows(FLYX_HC_MIX).
        for (bool mins : {false, true}) {
          poison_moe_q8(msc, 0x5a, stage_elems);
          hc_up_mix(d_sact, d_upw, d_srms, d_mix, r_rows, streams, hidden, rank, L, true, true, &msc, mins);
          const Q8Rows got_mix_q8 = read_q8(sc, r_rows, hidden);
          std::vector<int8_t> got_ma(stage_elems);
          std::vector<float> got_md(stage_elems / 32);
          std::vector<uint8_t> got_ms_bytes((stage_elems / 16) * 4);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
          if (!mins) {
            const Vec got_mix = down(d_mix, size_t(r_rows) * hidden);
            if (check_f64_up) {
              Vec mix_ref(size_t(r_rows) * hidden, 0.0);
              for (int r = 0; r < r_rows; ++r)
                for (int c = 0; c < streams; ++c)
                  for (int i = 0; i < hidden; ++i) {
                    double dot = 0.0;
                    const int row = c * hidden + i;
                    for (int k = 0; k < rank; ++k) dot += up_w[size_t(row) * rank + k] * s_act[size_t(r) * rank + k];
                    mix_ref[size_t(r) * hidden + i] += srms_ref[size_t(r) * wide + row] * ops::sigmoid(dot) / streams;
                  }
              expect(tag + " hc_up_mix bf16 vs float64", got_mix, mix_ref, 1e-5);
            }
            gemm(d_sact, rank, d_upw, wide, rank, d_alpha_u, wide, r_rows, false, L);
            hc_rows(FLYX_HC_MIX, d_mix_u, nullptr, d_srms, nullptr, d_alpha_u, r_rows, streams, hidden, 0);
            expect(tag + " hc_up_mix bf16 vs unfused", got_mix, down(d_mix_u, size_t(r_rows) * hidden), 1e-5);
            blocks_stage(d_mix, hidden, hidden, r_rows, L, true);
            check_flag(got_mix_q8 == read_q8(sc, r_rows, hidden), tag + " hc_up_mix q8 == blocks_stage");
          }
          verify_moe_staging(d_mix, got_ma, got_md, got_ms_bytes, mins, "hc_up_mix");
        }

        // Q8_0 hc_up_mix_q8: mins = false and mins = true, Gate 1 + Gate 2 unfused blocks_stage + gemm_blocks_staged + hc_rows.
        auto* d_up_pay = dev<uint8_t>(size_t(wide) * rank);
        auto* d_up_sc = dev<uint16_t>(size_t(wide) * (rank / 32));
        quantize_q8_0(d_upw, wide, rank, d_up_pay, d_up_sc, 0);
        const BlockMat up_q8{d_up_pay, d_up_sc, FLYX_DT_GGML_Q8_0, wide, true};
        auto* d_mix_q8 = dev<float>(size_t(r_rows) * hidden);
        for (bool mins : {false, true}) {
          poison_moe_q8(msc, 0x5a, stage_elems);
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_q8, r_rows, streams, hidden, rank, L, true, true, &msc, mins);
          const Q8Rows got_q8_staged = read_q8(sc, r_rows, hidden);
          std::vector<int8_t> got_ma(stage_elems);
          std::vector<float> got_md(stage_elems / 32);
          std::vector<uint8_t> got_ms_bytes((stage_elems / 16) * 4);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(got_ma.data(), msc.q8_a, got_ma.size(), cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_md.data(), msc.q8_d, got_md.size() * 4, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_ms_bytes.data(), msc.q8_s, got_ms_bytes.size(), cudaMemcpyDeviceToHost));
          if (!mins) {
            const Vec got_q8_out = down(d_mix_q8, size_t(r_rows) * hidden);
            if (check_f64_up) {
              std::vector<int8_t> h_pay(size_t(wide) * rank);
              std::vector<uint16_t> h_sc(size_t(wide) * (rank / 32));
              CK(cudaMemcpy(h_pay.data(), d_up_pay, h_pay.size(), cudaMemcpyDeviceToHost));
              CK(cudaMemcpy(h_sc.data(), d_up_sc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
              Vec act_q8(size_t(r_rows) * rank, 0.0);
              for (int r = 0; r < r_rows; ++r) {
                std::vector<int8_t> aq(rank);
                std::vector<float> ad(rank / 32);
                ops::round_q8(&s_act[size_t(r) * rank], rank, aq.data(), ad.data());
                for (int k = 0; k < rank; ++k) act_q8[size_t(r) * rank + k] = double(aq[k]) * double(ad[k / 32]);
              }
              Vec mix_q8_ref(size_t(r_rows) * hidden, 0.0);
              for (int r = 0; r < r_rows; ++r)
                for (int c = 0; c < streams; ++c)
                  for (int i = 0; i < hidden; ++i) {
                    double dot = 0.0;
                    const int row = c * hidden + i;
                    for (int k = 0; k < rank; ++k) {
                      const double w = double(h_pay[size_t(row) * rank + k]) *
                                       ops::ggml::half(h_sc[size_t(row) * (rank / 32) + k / 32]);
                      dot += w * act_q8[size_t(r) * rank + k];
                    }
                    mix_q8_ref[size_t(r) * hidden + i] += srms_ref[size_t(r) * wide + row] * ops::sigmoid(dot) / streams;
                  }
              expect(tag + " hc_up_mix_q8 vs float64", got_q8_out, mix_q8_ref, 1e-5);
            }
            blocks_stage(d_sact, rank, rank, r_rows, L, true);
            gemm_blocks_staged(up_q8, rank, d_alpha_u, wide, r_rows, false, L);
            hc_rows(FLYX_HC_MIX, d_mix_u, nullptr, d_srms, nullptr, d_alpha_u, r_rows, streams, hidden, 0);
            expect(tag + " hc_up_mix_q8 vs unfused", got_q8_out, down(d_mix_u, size_t(r_rows) * hidden), 1e-5);
            blocks_stage(d_mix_q8, hidden, hidden, r_rows, L, true);
            check_flag(got_q8_staged == read_q8(sc, r_rows, hidden), tag + " hc_up_mix_q8 q8 == blocks_stage");
          }
          verify_moe_staging(d_mix_q8, got_ma, got_md, got_ms_bytes, mins, "hc_up_mix_q8");
        }
        if (r_rows > 1) {
          auto* d_mix_r1 = dev<float>(size_t(hidden));
          hc_up_mix_q8(d_sact, up_q8, d_srms, d_mix_r1, 1, streams, hidden, rank, L, false, false, nullptr, false);
          check_flag(same_f32_bits(d_mix_r1, d_mix_q8, size_t(hidden)),
                     tag + " hc_up_mix_q8 Gate 4 R=1 == R=" + std::to_string(r_rows) + " bit-exact");
          CK(cudaFree(d_mix_r1));
        }

        CK(cudaFree(d_sact));
        CK(cudaFree(d_upw));
        CK(cudaFree(d_mix));
        CK(cudaFree(d_alpha_u));
        CK(cudaFree(d_mix_u));
        CK(cudaFree(msc.q8_a));
        CK(cudaFree(msc.q8_d));
        CK(cudaFree(msc.q8_s));
        CK(cudaFree(d_up_pay));
        CK(cudaFree(d_up_sc));
        CK(cudaFree(d_mix_q8));
      }

      CK(cudaFree(d_rmsw));
      CK(cudaFree(d_win));
      CK(cudaFree(d_body));
      CK(cudaFree(d_inj_in));
      CK(cudaFree(d_rms));
      CK(cudaFree(d_rms_u));
      CK(cudaFree(d_wstate));
      CK(cudaFree(d_wcopy));
      CK(cudaFree(d_srms));
      CK(cudaFree(d_wstate_u));
      CK(cudaFree(d_wcopy_u));
      CK(cudaFree(d_srms_u));
      CK(cudaFree(sc_mem));
    };

    // Tiny (H=32, C=4, rank=32, R=3) + multi-CTA-Y (R=5 & R=16, exercising blockIdx.y > 0) + real Flash-Next
    // (H=2560, C=4, rank=320, R=1 & R=4) + real qwen4exp (H=2048, C=4, rank=512, R=1 & R=4) + multi-pass streams
    // (C=8) + H > 5120 tail (H=5632).
    run_hc_shape(R, C, H, 32, true, "hc tiny(R=3,H=32)");
    run_hc_shape(5, 4, 256, 64, true, "hc multi-y(R=5,H=256)");
    run_hc_shape(16, 4, 256, 64, true, "hc multi-y(R=16,H=256)");
    run_hc_shape(1, 4, 2560, 320, true, "hc flash-next(R=1,H=2560)");
    run_hc_shape(4, 4, 2560, 320, true, "hc flash-next(R=4,H=2560)");
    run_hc_shape(1, 4, 2048, 512, true, "hc qwen4(R=1,H=2048)");
    run_hc_shape(4, 4, 2048, 512, true, "hc qwen4(R=4,H=2048)");
    run_hc_shape(2, 8, 64, 96, true, "hc streams8(R=2,C=8,H=64)");
    run_hc_shape(2, 2, 5632, 0, false, "hc wide(R=2,H=5632)");

    // hc_scatter_rmsnorm R=16 (spread) vs R=17 (non-spread) boundary bit-identity.
    {
      const int ws = 4, wh = 256, wwide = ws * wh, wmax_r = 17;
      seed("hc_scatter_spread_boundary", ws, wh);
      const size_t wsc_bytes = scratch_bytes(wmax_r, wwide, true);
      auto* wsc_mem = dev<unsigned char>(wsc_bytes);
      Scratch wsc = scratch_in(wsc_mem, wsc_bytes, wmax_r, wwide, true);
      Launch WL = TL;
      WL.scratch = &wsc;

      Vec w_rmsw = randv(wwide, 0.5), w_in = randv(size_t(wmax_r) * wwide);
      auto* d_wrmsw = up(w_rmsw);
      auto* d_win = up(w_in);
      auto* d_wnorm16 = dev<float>(size_t(16) * wwide);
      auto* d_wnorm17 = dev<float>(size_t(17) * wwide);

      // R=16 (k_hc_rmsnorm_spread) vs R=17 (k_hc_scatter_rmsnorm) with x_scat == nullptr: bit-identical rows 0..15.
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm16, 16, ws, wh, WL, true, true);
      std::vector<float> sc16(size_t(16) * (wwide / 32));
      CK(cudaMemcpy(sc16.data(), wsc.q8_scale, sc16.size() * 4, cudaMemcpyDeviceToHost));
      hc_scatter_rmsnorm(nullptr, nullptr, d_win, nullptr, d_wrmsw, 1.f, 1e-6f, d_wnorm17, 17, ws, wh, WL, true, true);
      std::vector<float> sc17(size_t(16) * (wwide / 32));
      CK(cudaMemcpy(sc17.data(), wsc.q8_scale, sc17.size() * 4, cudaMemcpyDeviceToHost));
      check_flag(same_f32_bits(d_wnorm16, d_wnorm17, size_t(16) * wwide) &&
                     std::memcmp(sc16.data(), sc17.data(), sc16.size() * 4) == 0,
                 "hc_scatter_rmsnorm R=16 spread == R=17 non-spread bit-exact");

      CK(cudaFree(d_wrmsw));
      CK(cudaFree(d_win));
      CK(cudaFree(d_wnorm16));
      CK(cudaFree(d_wnorm17));
      CK(cudaFree(wsc_mem));
    }

    // Non-multiple-of-32 hidden (H=48) without Q8 staging: ensures warp shuffles never diverge on tail lanes.
    {
      const int th = 48, tc = 4, trk = 64, tr = 2, tw = tc * th;
      Vec t_act = randv(size_t(tr) * trk), t_norm = randv(size_t(tr) * tw), t_upw = randv(size_t(tw) * trk, 0.25);
      round_bf16(t_upw);
      auto* d_ta = up(t_act);
      auto* d_tn = up(t_norm);
      auto* d_tu = up_bf16(t_upw);
      auto* d_tpay = dev<uint8_t>(size_t(tw) * trk);
      auto* d_tsc = dev<uint16_t>(size_t(tw) * (trk / 32));
      quantize_q8_0(d_tu, tw, trk, d_tpay, d_tsc, 0);
      const BlockMat t_up_q8{d_tpay, d_tsc, FLYX_DT_GGML_Q8_0, tw, true};
      auto* d_tout = dev<float>(size_t(tr) * th);
      hc_up_mix_q8(d_ta, t_up_q8, d_tn, d_tout, tr, tc, th, trk, TL, false, false, nullptr, false);
      std::vector<int8_t> h_pay(size_t(tw) * trk);
      std::vector<uint16_t> h_sc(size_t(tw) * (trk / 32));
      CK(cudaMemcpy(h_pay.data(), d_tpay, h_pay.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_sc.data(), d_tsc, h_sc.size() * 2, cudaMemcpyDeviceToHost));
      Vec ref_tail(size_t(tr) * th, 0.0);
      for (int r = 0; r < tr; ++r) {
        std::vector<int8_t> aq(trk);
        std::vector<float> ad(trk / 32);
        ops::round_q8(&t_act[size_t(r) * trk], trk, aq.data(), ad.data());
        for (int c = 0; c < tc; ++c)
          for (int i = 0; i < th; ++i) {
            double dot = 0.0;
            const int row = c * th + i;
            for (int k = 0; k < trk; ++k)
              dot += double(h_pay[size_t(row) * trk + k]) * ops::ggml::half(h_sc[size_t(row) * (trk / 32) + k / 32]) *
                     double(aq[k]) * double(ad[k / 32]);
            ref_tail[size_t(r) * th + i] += t_norm[size_t(r) * tw + row] * ops::sigmoid(dot) / tc;
          }
      }
      expect("hc_up_mix_q8 tail(H=48) vs float64", down(d_tout, ref_tail.size()), ref_tail, 1e-5);
      CK(cudaFree(d_ta));
      CK(cudaFree(d_tn));
      CK(cudaFree(d_tu));
      CK(cudaFree(d_tpay));
      CK(cudaFree(d_tsc));
      CK(cudaFree(d_tout));
    }

    // Precondition checks: non-multiple-of-32 hidden or rank and invalid Q8/scratch arguments rejected cleanly.
    {
      auto expect_throws = [&](auto fn, const std::string& label) {
        bool threw = false;
        try {
          fn();
        } catch (const std::runtime_error&) {
          threw = true;
        }
        check_flag(threw, label);
      };
      MoeScratch dummy_msc{};
      dummy_msc.q8_a = reinterpret_cast<int8_t*>(1);
      BlockMat dummy_bm{};
      Launch no_sc = TL;
      no_sc.scratch = nullptr;
      expect_throws([&] { hc_scatter_rmsnorm(nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, 1e-6f, nullptr, 1, 4, 48, TL, true, true); },
                    "hc_scatter_rmsnorm rejects hidden%32!=0 for q8");
      expect_throws([&] { hc_up_mix(nullptr, nullptr, nullptr, nullptr, 1, 4, 48, 32, TL, true, true, nullptr, false); },
                    "hc_up_mix rejects hidden%32!=0 for stage_q8");
      expect_throws([&] { hc_up_mix(nullptr, nullptr, nullptr, nullptr, 1, 4, 48, 32, TL, false, false, &dummy_msc, false); },
                    "hc_up_mix rejects hidden%32!=0 for moe_q8");
      expect_throws([&] { hc_up_mix_q8(nullptr, dummy_bm, nullptr, nullptr, 1, 4, 32, 48, TL, false, false, nullptr, false); },
                    "hc_up_mix_q8 rejects rank%32!=0");
      expect_throws([&] { hc_up_mix_q8(nullptr, dummy_bm, nullptr, nullptr, 1, 4, 48, 32, TL, true, true, nullptr, false); },
                    "hc_up_mix_q8 rejects hidden%32!=0 for stage_q8");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 4, 32, 32, TL); },
                    "hc_down_silu_q8 rejects rows <= 0");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 12, 32, TL); },
                    "hc_down_silu_q8 rejects W%32!=0");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 4, 32, 32, no_sc); },
                    "hc_down_silu_q8 rejects missing scratch");
      expect_throws([&] { hc_down_silu_q8(dummy_bm, nullptr, nullptr, nullptr, nullptr, nullptr, FLYX_MAX_ROWS + 1, 4, 32, 32, TL); },
                    "hc_down_silu_q8 rejects rows > FLYX_MAX_ROWS");
    }

    // shared_expert_add with separate base and dst == input (MoE body_only zero-copy path).
    Vec base_v = randv(size_t(R) * H), se_v = randv(size_t(R) * H);
    auto* d_inout = up(x);
    shared_expert_add(d_inout, d_inout, up(router), up(se_v), R, H, 0, up(base_v));
    Vec base_ref(size_t(R) * H);
    for (int r = 0; r < R; ++r) {
      double g = 0.0;
      for (int i = 0; i < H; ++i) g += x[size_t(r) * H + i] * router[i];
      const double sg = ops::sigmoid(g);
      for (int i = 0; i < H; ++i) base_ref[size_t(r) * H + i] = base_v[size_t(r) * H + i] + sg * se_v[size_t(r) * H + i];
    }
    expect("shared_expert_add in-place with base", down(d_inout, base_ref.size()), base_ref, 1e-6);

    // shared_expert_add: real Flash-Next (H=2560), multi-CTA disjoint spread (H=5632), odd scalar fallback (H=139),
    // base == nullptr spread path, unaligned-pointer fallback with hidden % 4 == 0, and Gate 4 R=1 == R=8 bit-exact.
    for (const int sh_h : {2560, 5632, 139}) {
      const int sh_r = 8;
      seed("shared_expert_add_shapes", sh_r, sh_h);
      Vec sx = randv(size_t(sh_r) * sh_h), srot = randv(sh_h, 0.25), sexp = randv(size_t(sh_r) * sh_h),
          sbase = randv(size_t(sh_r) * sh_h);
      Vec sref(size_t(sh_r) * sh_h), sref_nb(size_t(sh_r) * sh_h);
      for (int r = 0; r < sh_r; ++r) {
        double g = 0.0;
        for (int i = 0; i < sh_h; ++i) g += sx[size_t(r) * sh_h + i] * srot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < sh_h; ++i) {
          sref[size_t(r) * sh_h + i] = sbase[size_t(r) * sh_h + i] + sg * sexp[size_t(r) * sh_h + i];
          sref_nb[size_t(r) * sh_h + i] = sx[size_t(r) * sh_h + i] + sg * sexp[size_t(r) * sh_h + i];
        }
      }
      auto* d_sx = up(sx);
      auto* d_srot = up(srot);
      auto* d_sexp = up(sexp);
      auto* d_sbase = up(sbase);
      auto* d_disj = dev<float>(size_t(sh_r) * sh_h);
      auto* d_inpl = up(sx);
      auto* d_r1 = dev<float>(size_t(sh_h));
      shared_expert_add(d_disj, d_sx, d_srot, d_sexp, sh_r, sh_h, 0, d_sbase, &TL);
      shared_expert_add(d_inpl, d_inpl, d_srot, d_sexp, sh_r, sh_h, 0, d_sbase, &TL);
      shared_expert_add(d_r1, d_sx, d_srot, d_sexp, 1, sh_h, 0, d_sbase, &TL);
      const std::string tag = "shared_expert_add(H=" + std::to_string(sh_h) + ")";
      expect(tag + " disjoint vs float64", down(d_disj, sref.size()), sref, 1e-5);
      check_flag(same_f32_bits(d_disj, d_inpl, size_t(sh_r) * sh_h), tag + " disjoint == in-place bit-exact");
      check_flag(same_f32_bits(d_r1, d_disj, size_t(sh_h)), tag + " Gate 4 R=1 == R=8 bit-exact");
      if (sh_h == 2560) {
        auto* d_nb_disj = up(sx);
        auto* d_nb_inpl = up(sx);
        auto* d_nb_r1 = up(Vec(sx.begin(), sx.begin() + sh_h));
        shared_expert_add(d_nb_disj, d_sx, d_srot, d_sexp, sh_r, sh_h, 0, nullptr, &TL);
        shared_expert_add(d_nb_inpl, d_nb_inpl, d_srot, d_sexp, sh_r, sh_h, 0, nullptr, &TL);
        shared_expert_add(d_nb_r1, d_sx, d_srot, d_sexp, 1, sh_h, 0, nullptr, &TL);
        expect(tag + " base==null spread vs float64", down(d_nb_disj, sref_nb.size()), sref_nb, 1e-5);
        check_flag(same_f32_bits(d_nb_disj, d_nb_inpl, size_t(sh_r) * sh_h),
                   tag + " base==null disjoint == in-place bit-exact");
        check_flag(same_f32_bits(d_nb_r1, d_nb_disj, size_t(sh_h)),
                   tag + " base==null Gate 4 R=1 == R=8 bit-exact");
        CK(cudaFree(d_nb_disj));
        CK(cudaFree(d_nb_inpl));
        CK(cudaFree(d_nb_r1));
      }
      CK(cudaFree(d_sx));
      CK(cudaFree(d_srot));
      CK(cudaFree(d_sexp));
      CK(cudaFree(d_sbase));
      CK(cudaFree(d_disj));
      CK(cudaFree(d_inpl));
      CK(cudaFree(d_r1));
    }

    // Unaligned-pointer fallback when hidden % 4 == 0: offset pointers by +1 float (4 bytes) so vec4 alignment fails
    // and k_shared_add_scalar runs cleanly.
    for (const int uh : {64, 2560}) {
      const int ur = 4;
      seed("shared_expert_add_unaligned", ur, uh);
      Vec ux = randv(size_t(ur) * uh), urot = randv(uh, 0.25), uexp = randv(size_t(ur) * uh),
          ubase = randv(size_t(ur) * uh);
      Vec uref(size_t(ur) * uh);
      for (int r = 0; r < ur; ++r) {
        double g = 0.0;
        for (int i = 0; i < uh; ++i) g += ux[size_t(r) * uh + i] * urot[i];
        const double sg = ops::sigmoid(g);
        for (int i = 0; i < uh; ++i)
          uref[size_t(r) * uh + i] = ubase[size_t(r) * uh + i] + sg * uexp[size_t(r) * uh + i];
      }
      auto up_off1 = [](const Vec& v) {
        Vec pad(v.size() + 1, 0.0);
        std::copy(v.begin(), v.end(), pad.begin() + 1);
        return up(pad);
      };
      auto* d_ux_raw = up_off1(ux);
      auto* d_urot_raw = up_off1(urot);
      auto* d_uexp_raw = up_off1(uexp);
      auto* d_ubase_raw = up_off1(ubase);
      auto* d_uout_raw = dev<float>(size_t(ur) * uh + 1);
      auto* d_ur1_raw = dev<float>(size_t(uh) + 1);
      shared_expert_add(d_uout_raw + 1, d_ux_raw + 1, d_urot_raw + 1, d_uexp_raw + 1, ur, uh, 0, d_ubase_raw + 1, &TL);
      shared_expert_add(d_ur1_raw + 1, d_ux_raw + 1, d_urot_raw + 1, d_uexp_raw + 1, 1, uh, 0, d_ubase_raw + 1, &TL);
      const std::string utag = "shared_expert_add unaligned(H=" + std::to_string(uh) + ")";
      expect(utag + " vs float64", down(d_uout_raw + 1, uref.size()), uref, 1e-5);
      check_flag(same_f32_bits(d_ur1_raw + 1, d_uout_raw + 1, size_t(uh)), utag + " Gate 4 R=1 == R=4 bit-exact");
      CK(cudaFree(d_ux_raw));
      CK(cudaFree(d_urot_raw));
      CK(cudaFree(d_uexp_raw));
      CK(cudaFree(d_ubase_raw));
      CK(cudaFree(d_uout_raw));
      CK(cudaFree(d_ur1_raw));
    }
  }
}

void test_gdn(const GdnDims d, const int rows, const double tol) {
  std::printf("gated delta net (dk %d, dv %d, %d rows)\n", d.dk, d.dv, rows);
  seed("gated delta net", d.nk, d.nv, d.dk, d.dv, rows);
  const int C = d.C(), vd = d.nv * d.dv, ld = C + vd + 2 * d.nv;
  // proj rows: [mixed (C) | z (vd) | b (nv) | a (nv)]
  Vec proj = randv(size_t(rows) * ld), convw = randv(size_t(C) * d.ck, 0.5), alog = randv(d.nv, 0.5),
      dtb = randv(d.nv, 0.5), gw = randv(d.dv, 0.3), S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2),
      W0 = randv(size_t(d.ck - 1) * C);
  for (auto& g : gw) g += 1.0;
  // reference: rows in order from (S0, W0)
  Vec S = S0, win = W0, y(size_t(rows) * vd);
  const int kd = d.nk * d.dk, rep = d.nv / d.nk;
  for (int r = 0; r < rows; ++r) {
    const double* mixed = &proj[size_t(r) * ld];
    Vec conv(C);
    ops::conv_row(win.data(), mixed, convw.data(), C, d.ck, conv.data());
    ops::conv_push(win.data(), mixed, C, d.ck);
    for (int kh = 0; kh < d.nk; ++kh) {
      ops::l2norm(&conv[kh * d.dk], d.dk, 1e-6);
      ops::l2norm(&conv[kd + kh * d.dk], d.dk, 1e-6);
      for (int i = 0; i < d.dk; ++i) conv[kh * d.dk + i] /= std::sqrt(double(d.dk));
    }
    for (int h = 0; h < d.nv; ++h) {
      const int kh = h / rep;
      double beta = ops::sigmoid(proj[size_t(r) * ld + C + vd + h]);
      double g = -std::exp(alog[h]) * ops::softplus(proj[size_t(r) * ld + C + vd + d.nv + h] + dtb[h]);
      Vec o(d.dv), on(d.dv);
      ops::gdn_row(&S[size_t(h) * d.dv * d.dk], &conv[kh * d.dk], &conv[kd + kh * d.dk], &conv[2 * kd + h * d.dv], beta, g,
                   d.dk, d.dv, o.data());
      ops::rmsnorm(o.data(), gw.data(), d.dv, 1e-6, 0.0, on.data());
      for (int j = 0; j < d.dv; ++j) {
        const double z = proj[size_t(r) * ld + C + h * d.dv + j];
        y[size_t(r) * vd + h * d.dv + j] = on[j] * (d.sigmoid_output ? ops::sigmoid(z) : ops::silu(z));
      }
    }
  }
  // device: slot 1 holds the start state; rounds read it (round = 1).
  const size_t s_stride = S0.size(), w_stride = W0.size();
  Vec S4(4 * s_stride, 0.0), W4(4 * w_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + s_stride);
  std::copy(W0.begin(), W0.end(), W4.begin() + w_stride);
  float *dS = up(S4), *dW = up(W4), *dproj = up(proj), *dcw = up(convw), *dal = up(alog), *ddt = up(dtb), *dgw = up(gw);
  float *dout = dev<float>(size_t(rows) * vd), *dy = dev<float>(size_t(rows) * vd);
  GdnBufs bf = GdnBufs::round(std::max(16, rows), d);
  bf.base = dev<float>(4 * bf.slot_stride);
  DevParams* P = params(0, 1);
  // verify-style pass: outputs, state untouched
  gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, -1, kSkipNever, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
  gdn_recur(dS, s_stride, kSlotCur, -1, bf, kSlotCur, P, dout, rows, nullptr, false, 0);
  gdn_gated_norm(dout, dproj + C, ld, dgw, 1e-6f, dy, rows, d, 0);
  expect("outputs", down(dy, y.size()), y, tol);
  Vec Sdev = down(dS, 4 * s_stride);
  expect("verify leaves the state alone", Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), S0, 1e-7);
  // The round path in one kernel (rows <= 16): the bits of the four kernels,
  // outputs and replay buffers; with one row and a next slot (plain decoding),
  // also the advanced window and state.
  if (rows <= 16) {
    const Vec y4 = down(dy, y.size()), bufs4 = down(bf.base + bf.slot_stride, bf.floats()), S4dev = Sdev;
    float* dy1 = dev<float>(y.size());
    CK(cudaMemset(bf.base + bf.slot_stride, 0, bf.floats() * 4));
    if (gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, dy1, TL)) {
      expect("one kernel: same output bits", down(dy1, y.size()), y4, 0);
      expect("one kernel: same replay buffer bits", down(bf.base + bf.slot_stride, bf.floats()), bufs4, 0);
      expect("one kernel: state alone", down(dS, 4 * s_stride), S4dev, 0);
      if (d.dv % 32 == 0) {  // its output in 8 bits (block weights that take them): the rows blocks_stage leaves
        blocks_stage(dy1, vd, vd, rows, TL, true);
        const Q8Rows staged = q8_rows(rows, vd);
        gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, TL, true);
        const bool same8 = q8_rows(rows, vd) == staged;
        std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", "one kernel in 8 bits: blocks_stage's rows");
        g_fail += !same8;
      }
      // Into the split (y null), `also` takes the output in float32 beside it, the rows a GDN block's out adapter
      // reads: the bits of y, whether the split holds bf16 parts or 8 bits; for a batch's slice (row_offset) at the
      // slice's rows, those before it untouched.
      const int off = 3, total = rows + off;
      float* dalso = dev<float>(size_t(total) * vd);
      for (const bool q8 : {false, true}) {
        if (q8 && d.dv % 32 != 0) continue;
        for (const int at : {0, off}) {
          CK(cudaMemset(dalso, 0xff, size_t(total) * vd * 4));  // NaN: what is not written stays so
          gdn_round(dproj, ld, dcw, dW, w_stride, dS, s_stride, -1, dal, ddt, dgw, 1e-6f, bf, P, rows, nullptr, TL, q8,
                    rows + at, at, dalso + size_t(at) * vd);
          const std::string how = std::string(q8 ? "8 bits" : "bf16 parts") + (at ? ", a slice" : "");
          expect("one kernel, also beside the split (" + how + "): the output's bits",
                 down(dalso + size_t(at) * vd, y.size()), y4, 0);
          const Vec before = down(dalso, size_t(at) * vd);
          const bool untouched = std::all_of(before.begin(), before.end(), [](double v) { return std::isnan(v); });
          std::printf("  %-4s %-48s\n", untouched ? "ok" : "FAIL", ("also (" + how + "): no row outside it").c_str());
          g_fail += !untouched;
        }
      }
      float *dSa = up(S4), *dWa = up(W4), *dSb = up(S4), *dWb = up(W4);
      float *dya = dev<float>(vd), *dyb = dev<float>(vd);
      gdn_round(dproj, ld, dcw, dWa, w_stride, dSa, s_stride, kSlotNext, dal, ddt, dgw, 1e-6f, bf, P, 1, dya, TL);
      gdn_conv(dproj, ld, dcw, dWb, w_stride, kSlotCur, kSlotNext, kSkipIfStopped, bf, kSlotCur, P, 1, 0);
      gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, 1, 0);
      gdn_recur(dSb, s_stride, kSlotCur, kSlotNext, bf, kSlotCur, P, dout, 1, nullptr, kSkipIfStopped, 0);
      gdn_gated_norm(dout, dproj + C, ld, dgw, 1e-6f, dyb, 1, d, 0);
      expect("one kernel, plain decoding: same output bits", down(dya, vd), down(dyb, vd), 0);
      expect("one kernel, plain decoding: same next state bits", down(dSa, 4 * s_stride), down(dSb, 4 * s_stride), 0);
      expect("one kernel, plain decoding: same next window bits", down(dWa, 4 * w_stride), down(dWb, 4 * w_stride), 0);
    } else {
      std::printf("  (one-kernel round path: not for these shapes)\n");
      const std::vector<float> f(bufs4.begin(), bufs4.end());
      CK(cudaMemcpy(bf.base + bf.slot_stride, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    }
  }
  // fold all rows from slot 1 into slot 3 (explicit slots)
  gdn_recur(dS, s_stride, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, nullptr, rows, nullptr, false, 0);
  gdn_conv_fold(dW, w_stride, kSlotExplicit + 1, kSlotExplicit + 3, bf, kSlotExplicit + 1, P, rows, nullptr, false, 0);
  Sdev = down(dS, 4 * s_stride);
  Vec Wdev = down(dW, 4 * w_stride);
  expect("fold: state", Vec(Sdev.begin() + 3 * s_stride, Sdev.begin() + 4 * s_stride), S, tol);
  expect("fold: conv window", Vec(Wdev.begin() + 3 * w_stride, Wdev.begin() + 4 * w_stride), win, 1e-6);
  // prefill-style pass: in place on slot 1, must give the same state
  gdn_conv(dproj, ld, dcw, dW, w_stride, kSlotCur, kSlotCur, kSkipNever, bf, kSlotCur, P, rows, 0);
  gdn_prep(bf, kSlotCur, dproj + C + vd, dproj + C + vd + d.nv, ld, dal, ddt, P, rows, 0);
  gdn_recur(dS, s_stride, kSlotCur, kSlotCur, bf, kSlotCur, P, dout, rows, nullptr, false, 0);
  Sdev = down(dS, 4 * s_stride);
  Wdev = down(dW, 4 * w_stride);
  expect("in place: state", Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), S, tol);
  // A fold (no outputs) leaves the bits of the pass that wrote outputs: plain
  // decoding folds, speculation keeps the verification's rows.
  expect("fold and in place: same state bits", Vec(Sdev.begin() + 3 * s_stride, Sdev.begin() + 4 * s_stride),
         Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), 0);
  expect("in place: conv window", Vec(Wdev.begin() + w_stride, Wdev.begin() + 2 * w_stride), win, 1e-6);
  // The same rows one at a time (decode) give the bits of all rows at once (prefill).
  const Vec all_out = down(dout, size_t(rows) * vd);
  Vec S4b(4 * s_stride, 0.0), W4b(4 * w_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4b.begin() + 2 * s_stride);
  std::copy(W0.begin(), W0.end(), W4b.begin() + 2 * w_stride);
  float *dS2 = up(S4b), *dW2 = up(W4b), *dout1 = dev<float>(size_t(rows) * vd);
  const int one = kSlotExplicit + 2;
  for (int r = 0; r < rows; ++r) {
    const float* pr = dproj + size_t(r) * ld;
    gdn_conv(pr, ld, dcw, dW2, w_stride, one, one, kSkipNever, bf, one, P, 1, 0);
    gdn_prep(bf, one, pr + C + vd, pr + C + vd + d.nv, ld, dal, ddt, P, 1, 0);
    gdn_recur(dS2, s_stride, one, one, bf, one, P, dout1 + size_t(r) * vd, 1, nullptr, false, 0);
  }
  expect("row by row: same output bits", down(dout1, size_t(rows) * vd), all_out, 0);
  const Vec S2 = down(dS2, 4 * s_stride), W2 = down(dW2, 4 * w_stride);
  expect("row by row: same state bits", Vec(S2.begin() + 2 * s_stride, S2.begin() + 3 * s_stride),
         Vec(Sdev.begin() + s_stride, Sdev.begin() + 2 * s_stride), 0);
  expect("row by row: same window bits", Vec(W2.begin() + 2 * w_stride, W2.begin() + 3 * w_stride),
         Vec(Wdev.begin() + w_stride, Wdev.begin() + 2 * w_stride), 0);
}

// The chunked prefill recurrence (gdn_chunk) against the float64 rows, and the
// bits it promises: a pass that starts at a multiple of the alignment gives the
// bits of one pass over the same positions, and a row's output does not depend
// on where its pass ends.  pos0: the position of the first row.
void test_gdn_chunk(const GdnDims d, const int rows, const int pos0, const double tol) {
  std::printf("chunked gated delta net (nk %d, nv %d, dk %d, dv %d, %d rows from position %d)\n", d.nk, d.nv, d.dk,
              d.dv, rows, pos0);
  if (!gdn_chunk_device()) {
    std::printf("  (not on this GPU: the recurrence stays float32 there, as llama.cpp's)\n");
    return;
  }
  seed("chunked gated delta net", d.nk, d.nv, d.dk, d.dv, rows, pos0);
  const int kd = d.nk * d.dk, rep = d.nv / d.nk, C = d.C(), vd = d.nv * d.dv;
  // per-row inputs: normalised q (with 1/sqrt(dk)) and k per key head, v per value head, beta, g
  Vec q(size_t(rows) * kd), k(size_t(rows) * kd), v = randv(size_t(rows) * vd), beta(size_t(rows) * d.nv),
      g(size_t(rows) * d.nv);
  for (int r = 0; r < rows; ++r)
    for (int kh = 0; kh < d.nk; ++kh) {
      Vec a = randv(d.dk), b = randv(d.dk);
      ops::l2norm(a.data(), d.dk, 1e-6);
      ops::l2norm(b.data(), d.dk, 1e-6);
      for (int i = 0; i < d.dk; ++i) {
        q[(size_t(r) * d.nk + kh) * d.dk + i] = a[i] / std::sqrt(double(d.dk));
        k[(size_t(r) * d.nk + kh) * d.dk + i] = b[i];
      }
    }
  std::uniform_real_distribution<double> ub(0.05, 0.95), ug(-1.5, -0.01);
  for (auto& x : beta) x = ub(rng);
  for (auto& x : g) x = ug(rng);
  const Vec S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2);
  // reference, row by row
  Vec S = S0, o(size_t(rows) * vd);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < d.nv; ++h) {
      const int kh = h / rep;
      ops::gdn_row(&S[size_t(h) * d.dv * d.dk], &q[(size_t(r) * d.nk + kh) * d.dk], &k[(size_t(r) * d.nk + kh) * d.dk],
                   &v[size_t(r) * vd + h * d.dv], beta[size_t(r) * d.nv + h], g[size_t(r) * d.nv + h], d.dk, d.dv,
                   &o[size_t(r) * vd + h * d.dv]);
    }
  // A prefill set holding rows [r0, r1) of the inputs, the state in slot 1 (round 1).
  const size_t s_stride = S0.size();
  struct Pass {
    float *S, *out;
    GdnBufs bf;
  };
  auto pass = [&](int r0, int r1, float* dS) {
    const int n = r1 - r0;
    GdnBufs bf = GdnBufs::prefill(std::max(n, gdn_chunk_rows()), d);  // a prefill set is never smaller
    std::vector<float> host(bf.floats(), 0.f);
    for (int r = 0; r < n; ++r) {
      for (int i = 0; i < kd; ++i) {
        host[bf.o_qn() + size_t(r) * kd + i] = float(q[size_t(r0 + r) * kd + i]);
        host[bf.o_kn() + size_t(r) * kd + i] = float(k[size_t(r0 + r) * kd + i]);
      }
      for (int i = 0; i < vd; ++i) host[bf.o_v() + size_t(r) * vd + i] = float(v[size_t(r0 + r) * vd + i]);
      for (int h = 0; h < d.nv; ++h) {
        host[bf.o_beta() + size_t(r) * d.nv + h] = float(beta[size_t(r0 + r) * d.nv + h]);
        host[bf.o_g() + size_t(r) * d.nv + h] = float(g[size_t(r0 + r) * d.nv + h]);
      }
    }
    bf.base = dev<float>(host.size());
    CK(cudaMemcpy(bf.base, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    float* dout = dev<float>(size_t(n) * vd);
    if (!gdn_chunk(dS, s_stride, kSlotCur, bf, params(pos0 + r0, 1), pos0 + r0, dout, n, 0)) {
      std::printf("  FAIL gdn_chunk does not take these shapes\n");
      ++g_fail;
    }
    return Pass{dS, dout, bf};
  };
  Vec S4(4 * s_stride, 0.0);
  std::copy(S0.begin(), S0.end(), S4.begin() + s_stride);
  const Pass one = pass(0, rows, up(S4));
  const Vec out1 = down(one.out, size_t(rows) * vd), state1 = down(one.S, 4 * s_stride);
  expect("outputs", out1, o, tol);
  expect("state", Vec(state1.begin() + s_stride, state1.begin() + 2 * s_stride), S, tol);
  // Two passes split where an aligned chunk starts: the bits of one pass.
  const int A = gdn_chunk_align();
  const int cut = (pos0 / A + 1) * A - pos0 + A;  // the second aligned position after pos0
  if (cut < rows) {
    float* dS = up(S4);
    const Pass a = pass(0, cut, dS), b = pass(cut, rows, dS);
    Vec out2 = down(a.out, size_t(cut) * vd);
    const Vec tail = down(b.out, size_t(rows - cut) * vd);
    out2.insert(out2.end(), tail.begin(), tail.end());
    expect("passes split at an aligned position: same output bits", out2, out1, 0);
    expect("passes split at an aligned position: same state bits", down(dS, 4 * s_stride), state1, 0);
  }
  // A shorter pass: the same bits for its rows.
  const int n1 = std::max(1, rows / 2 + 7);
  if (n1 < rows) {
    const Pass s = pass(0, n1, up(S4));
    expect("a row's output does not depend on the pass end", down(s.out, size_t(n1) * vd),
           Vec(out1.begin(), out1.begin() + size_t(n1) * vd), 0);
  }
}

void test_grouped_conv() {
  std::printf("grouped conv\n");
  seed("grouped conv");
  const int B = 16, H = 64, taps = 2, group = 16, G = H / group, ld_delta = 2 * taps * G;
  Vec x = randv(size_t(B) * H), delta = randv(size_t(B) * ld_delta, 0.3), base = randv(size_t(taps) * H, 0.5),
      y0 = randv(size_t(B) * H);
  Vec d0(size_t(B) * taps * G);
  for (int r = 0; r < B; ++r)
    for (int i = 0; i < taps * G; ++i) d0[size_t(r) * taps * G + i] = delta[size_t(r) * ld_delta + taps * G + i];
  Vec want(x.size());
  ops::grouped_conv(x.data(), d0.data(), base.data(), B, H, taps, group, B, want.data());
  for (size_t i = 0; i < want.size(); ++i) want[i] += y0[i];
  float *dx = up(x), *dd = up(delta), *db = up(base), *dy = up(y0);
  grouped_conv(dx, H, dd + taps * G, ld_delta, db, H, taps, group, dy, H, B, true, 0);
  expect("side 1, accumulate", down(dy, want.size()), want, 1e-6);
}

}  // namespace flyx::optest
