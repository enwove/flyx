// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafters that take a step for each token: MTP (python/reference/flyx_ref/mtp.py), EAGLE-4 (eagle4.py beside it) and
// the one that shares the target's K/V (flyx_kv_shared_mtp_block: Gemma 4's assistant).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "backends/common/abi_checks.h"
#include "backends/cpu_ref/drafters.h"
#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

// The row of the embedding `tok` reads, or the one the caller gives in its place.
void embed_token(const RefModel* M, const flyx_embed_block& e, int tok, const float* emb_override, double* out) {
  const auto* E = M->w(e.table);
  for (int c = 0; c < e.hidden; ++c)
    out[c] = emb_override ? double(emb_override[c]) : load(E, size_t(tok) * e.hidden + c);
}

// x = fc([norm_emb(embed(tok)), norm_hidden(h)]); the engine's GEMM takes gemm_rows rows at once.
void mtp_input(RefSeq* s, const flyx_mtp_block& B, const double* h, int tok, double* x, int gemm_rows,
               const float* emb_override = nullptr) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const int H = e.hidden;
  Vec emb(H), enorm(H);
  embed_token(M, e, tok, emb_override, emb.data());
  norm(M, B.norm_emb, emb.data(), H, enorm.data());
  if (B.has_hc) {
    const int C = M->block(B.hc_attn).hc.streams;
    Vec hnorm(size_t(C) * H), cat(2 * size_t(H));
    group_norm(M, B.norm_hidden, h, C, H, hnorm.data());
    std::copy_n(enorm.data(), H, cat.data());
    for (int c = 0; c < C; ++c) {
      std::copy_n(hnorm.data() + size_t(c) * H, H, cat.data() + H);
      lin(M, B.fc, cat.data(), 1, 2 * H, H, x + size_t(c) * H, gemm_rows * C);
    }
    return;
  }
  Vec cat(2 * size_t(H));
  std::copy_n(enorm.data(), H, cat.data());
  norm(M, B.norm_hidden, h, H, cat.data() + H);
  lin(M, B.fc, cat.data(), 1, 2 * H, H, x, gemm_rows);
}

// Writes the K/V entry at pos from layer input x, and a DSA indexer's key; q (nh*hd, normed and rotated) and gate if
// given.  The engine's GEMMs take gemm_rows rows at once.
void mtp_qkv(RefSeq* s, const flyx_attn_block& A, const double* x, int pos, double* q, double* gate,
             int gemm_rows, const int32_t* pos_3d = nullptr) {
  const auto* M = s->m;
  const int H = A.hidden, nh = A.n_heads, nkv = A.n_kv, hd = A.head_dim;
  const int qw = (A.gate ? 2 : 1) * nh * hd;
  const int rope_pos = pos + (abi_checks::has_mrope(A) ? s->rope_delta : 0);
  Vec h(H), qg(qw), k(size_t(nkv) * hd), v(size_t(nkv) * hd), tmp(hd);
  Vec& mK = s->K[size_t(A.kv)][0];
  Vec& mV = s->V[size_t(A.kv)][0];
  norm(M, A.norm, x, H, h.data());
  lin(M, A.k, h.data(), 1, H, nkv * hd, k.data(), gemm_rows);
  lin(M, A.v, h.data(), 1, H, nkv * hd, v.data(), gemm_rows);
  for (int j = 0; j < nkv; ++j) {
    prep_head(M, A, A.k_norm, &k[size_t(j) * hd], rope_pos, tmp.data(), pos_3d);
    std::copy(tmp.begin(), tmp.end(), &mK[(size_t(pos) * nkv + j) * hd]);
    std::copy(&v[size_t(j) * hd], &v[size_t(j) * hd] + hd, &mV[(size_t(pos) * nkv + j) * hd]);
  }
  if (M->kv_format == kv_storage::KvFormat::nvfp4 && A.window == 0 &&
      M->states[size_t(A.kv)].layers == 1 && hd <= 256 && hd % 16 == 0) {
    round_kv_nvfp4(nkv, hd, &mK[size_t(pos) * nkv * hd]);
    round_kv_nvfp4(nkv, hd, &mV[size_t(pos) * nkv * hd]);
  }
  if (A.has_indexer && A.index_mode == FLYX_INDEX_DSA) dsa_write_key(s, A, h.data(), pos, gemm_rows);
  if (!q) return;
  q_proj(M, A, h.data(), 1, qg.data(), gemm_rows);
  for (int hh = 0; hh < nh; ++hh) {
    prep_head(M, A, A.q_norm, &qg[size_t(q_at(A, hh))], rope_pos, &q[size_t(hh) * hd], pos_3d);
    if (A.gate) std::copy_n(&qg[size_t(gate_at(A, hh))], hd, gate + size_t(hh) * hd);
  }
}

}  // namespace

void mtp_draft(RefSeq* s, const flyx_mtp_block& B, int width) {
  const auto* M = s->m;
  const auto& A = M->block(B.attn).attn;
  const auto& fblk = M->block(B.mlp);
  const auto& head = M->block(B.head).head;
  const int H = A.hidden, nh = A.n_heads, nkv = A.n_kv, hd = A.head_dim, V = head.vocab;
  const int C = B.has_hc ? M->block(B.hc_attn).hc.streams : 1, W = C * H;
  const int p = s->position;
  const bool dsa = A.has_indexer && A.index_mode == FLYX_INDEX_DSA;
  Vec h(s->hidden_at.begin() + size_t(p - 1) * W, s->hidden_at.begin() + size_t(p) * W);
  Vec x(H), q(size_t(nh) * hd), gate(size_t(nh) * hd), o(size_t(nh) * hd), y(H), tn(H), logits(V);
  Vec res_hc(W), inj(C), head_in(H), side(B.has_side ? H : 0), normed(dsa ? H : 0), beside(H);
  Vec selected_k, selected_v;
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  for (int i = 0; i < width; ++i) {
    const int pos = p - 1 + i;
    if (B.has_hc) {
      mtp_input(s, B, h.data(), tok, res_hc.data(), 1);
      hc_mix_row(M, M->block(B.hc_attn).hc, res_hc.data(), x.data(), inj.data(), 1);
    } else {
      mtp_input(s, B, h.data(), tok, x.data(), 1);  // a draft step: one row
      if (B.has_side) norm(M, B.side_norm, x.data(), H, side.data());
    }
    mtp_qkv(s, A, x.data(), pos, q.data(), gate.data(), 1);
    const Vec& mK = s->K[size_t(A.kv)][0];
    const Vec& mV = s->V[size_t(A.kv)][0];
    std::vector<int> selected;
    if (dsa) {  // the step's key is written (mtp_qkv): it competes
      norm(M, A.norm, x.data(), H, normed.data());
      selected = dsa_select(s, A, normed.data(), pos, 1);
      gather_rows(mK, mV, selected, nkv * hd, &selected_k, &selected_v);
    }
    for (int hh = 0; hh < nh; ++hh)
      if (!selected.empty())
        attend(&q[size_t(hh) * hd], selected_k.data(), selected_v.data(), int(selected.size()), nkv, hd,
               hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
      else
        attend(&q[size_t(hh) * hd], mK.data(), mV.data(), pos + 1, nkv, hd, hh / (nh / nkv),
               1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
    if (A.gate)
      for (int k = 0; k < nh * hd; ++k) o[k] *= sigmoid(gate[k]);
    lin(M, A.o, o.data(), 1, nh * hd, H, y.data(), 1);
    if (B.has_hc) {
      hc_scatter_row(res_hc.data(), y.data(), inj.data(), C, H);
      hc_mix_row(M, M->block(B.hc_ffn).hc, res_hc.data(), x.data(), inj.data(), 1);
    } else {
      for (int c = 0; c < H; ++c) x[c] += y[c];
    }
    if (fblk.kind == FLYX_BLOCK_MOE) {
      const auto& F = fblk.moe;
      if (F.body_only) tn = x;
      else norm(M, F.norm, x.data(), H, tn.data());
      moe_row(M, F, x.data(), tn.data(), y.data(), 1, B.has_side ? side.data() : nullptr);
      if (F.has_mlp) {  // mlp_out norms its own input
        mlp_out(M, M->block(F.mlp).mlp, x.data(), 1, beside.data());
        for (int c = 0; c < H; ++c) y[c] += beside[c];
      }
    } else {
      mlp_out(M, fblk.mlp, x.data(), 1, y.data());
    }
    if (B.has_hc) {
      hc_scatter_row(res_hc.data(), y.data(), inj.data(), C, H);
      h = res_hc;
      hc_mix_row(M, M->block(B.hc_head).hc, res_hc.data(), head_in.data(), nullptr, 1);
      linear(head_in.data(), 1, H, M->w(head.w), V, logits.data());
    } else {
      for (int c = 0; c < H; ++c) x[c] += y[c];
      norm(M, B.norm, x.data(), H, h.data());
      linear(h.data(), 1, H, M->w(head.w), V, logits.data());
    }
    // The head's best kMtpCands (no padding row, at most the vocabulary), the draft from them (choose_draft).
    const int Vc = head.vocab_out > 0 ? head.vocab_out : V, k = std::min(ops::kMtpCands, Vc);
    int32_t cand[ops::kMtpCands];
    double val[ops::kMtpCands];
    float fval[ops::kMtpCands];
    topk(logits.data(), Vc, k, cand, val);
    for (int c = 0; c < k; ++c) fval[c] = float(val[c]);
    s->drafts[i] = choose_draft(s, cand, fval, k, i, Vc);
    tok = s->drafts[i];
  }
}

void mtp_context(RefSeq* s, const flyx_mtp_block& B, int rows) {
  const auto* M = s->m;
  const auto& head = M->block(B.head).head;
  const int H = head.hidden, base = s->start;
  const flyx_hc_block* hc = B.has_hc ? &M->block(B.hc_attn).hc : nullptr;
  const size_t W = size_t(H) * size_t(hc ? hc->streams : 1);
  // What each row leaves the drafter.
  Vec hn;
  if (!hc) {
    hn.resize(size_t(rows) * W);
    for (int r = 0; r < rows; ++r) norm(M, head.norm, &s->x[size_t(r) * W], H, &hn[size_t(r) * W]);
  }
  const double* left = hc ? s->streams.data() : hn.data();
  Vec in(W), mixed(static_cast<size_t>(H));
  for (int r = 0; r < rows; ++r) {
    const int pos = base - 1 + r;
    if (pos < 0) continue;
    const double* h = r == 0 ? &s->hidden_at[size_t(pos) * W] : left + size_t(r - 1) * W;
    auto ov = s->embed_override.find(r);
    const float* emb = ov != s->embed_override.end() ? ov->second : nullptr;
    const int32_t* p3 = nullptr;
    if (s->pos_3d) {
      if (r > 0) p3 = s->pos_3d + size_t(r - 1) * 3;
      else if (s->prev_pos3d_at == pos) p3 = s->prev_pos3d;
    }
    mtp_input(s, B, h, s->tok[r], in.data(), rows, emb);  // the pass's rows, as the engine runs the context
    if (hc) hc_mix_row(M, *hc, in.data(), mixed.data(), nullptr, rows);
    mtp_qkv(s, M->block(B.attn).attn, hc ? mixed.data() : in.data(), pos, nullptr, nullptr, rows, p3);
  }
  std::copy_n(left, size_t(rows) * W, &s->hidden_at[size_t(base) * W]);
}

namespace {

// h = fc([fc_norm_i(tap_i)]_i) of a pass's row r, from the taps the pass wrote; the engine's GEMM takes gemm_rows rows.
void eagle4_h(RefSeq* s, const flyx_eagle4_block& B, int r, double* h, int gemm_rows) {
  const auto* M = s->m;
  const int Ht = B.target_hidden, F = B.n_taps * Ht;
  const int F_row = M->total_taps * M->hidden, F_off = M->dflash_tap_off * M->hidden;
  Vec cat(F);
  for (int i = 0; i < B.n_taps; ++i)
    norm(M, B.fc_norm[i], &s->feats[size_t(r) * size_t(F_row) + size_t(F_off) + size_t(i) * Ht], Ht,
         cat.data() + size_t(i) * Ht);
  lin(M, B.fc, cat.data(), 1, F, B.hidden, h, gemm_rows);
}

// The layer's input [in_norm(embed[tok]) | hidden_norm(h)] and its k and v at pos into the cache; q (rotated) if given.
void eagle4_qkv(RefSeq* s, const flyx_eagle4_block& B, const double* h, int tok, int pos, double* q, int gemm_rows,
                const float* emb_override = nullptr) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim;
  Vec emb(H), x(2 * size_t(H)), k(size_t(nkv) * hd), v(size_t(nkv) * hd), qq(size_t(nh) * hd);
  embed_token(M, e, tok, emb_override, emb.data());
  norm(M, B.in_norm, emb.data(), H, x.data());
  norm(M, B.hidden_norm, h, H, x.data() + H);
  lin(M, B.k, x.data(), 1, 2 * H, nkv * hd, k.data(), gemm_rows);
  lin(M, B.v, x.data(), 1, 2 * H, nkv * hd, v.data(), gemm_rows);
  Vec& K = s->K[size_t(B.kv)][0];
  Vec& V = s->V[size_t(B.kv)][0];
  for (int j = 0; j < nkv; ++j) {
    rope(&k[size_t(j) * hd], pos, B.theta, hd);
    std::copy_n(&k[size_t(j) * hd], hd, &K[(size_t(pos) * nkv + j) * hd]);
    std::copy_n(&v[size_t(j) * hd], hd, &V[(size_t(pos) * nkv + j) * hd]);
  }
  if (!q) return;
  lin(M, B.q, x.data(), 1, 2 * H, nh * hd, q, gemm_rows);
  for (int hh = 0; hh < nh; ++hh) rope(q + size_t(hh) * hd, pos, B.theta, hd);
}

}  // namespace

void eagle4_draft(RefSeq* s, const flyx_eagle4_block& B, int width) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, I = B.inter, V = B.vocab;
  const int R = B.cand_rank, C = std::min(B.n_cands, V);
  const int p = s->position;
  Vec h(s->hidden_at.begin() + size_t(p - 1) * H, s->hidden_at.begin() + size_t(p) * H);
  Vec q(size_t(nh) * hd), o(size_t(nh) * hd), y(H), r(H), tn(H), g(I), u(I), z(R), score(V);
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  const auto* head = M->w(B.head);
  for (int i = 0; i < width; ++i) {
    const int pos = p - 1 + i;
    eagle4_qkv(s, B, h.data(), tok, pos, q.data(), 1);
    const Vec& K = s->K[size_t(B.kv)][0];
    const Vec& Vv = s->V[size_t(B.kv)][0];
    const int lo = B.window > 0 ? std::max(0, pos - B.window + 1) : 0;
    for (int hh = 0; hh < nh; ++hh)
      attend(&q[size_t(hh) * hd], K.data() + size_t(lo) * nkv * hd, Vv.data() + size_t(lo) * nkv * hd, pos + 1 - lo,
             nkv, hd, hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
    lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), 1);
    for (int c = 0; c < H; ++c) r[c] = h[c] + y[c];
    norm(M, B.post_norm, r.data(), H, tn.data());
    lin(M, B.gate, tn.data(), 1, H, I, g.data(), 1);
    lin(M, B.up, tn.data(), 1, H, I, u.data(), 1);
    for (int k = 0; k < I; ++k) g[k] = silu(g[k]) * u[k];
    lin(M, B.down, g.data(), 1, I, H, y.data(), 1);
    for (int c = 0; c < H; ++c) r[c] += y[c];
    norm(M, B.norm, r.data(), H, h.data());
    // The candidate head: its low-rank scores over the vocabulary, their best C (the lower id on ties), each scored
    // exactly by the head; the draft from those (choose_draft), as MTP's from the head's best and as the CUDA
    // backend's.
    lin(M, B.cand_down, h.data(), 1, H, R, z.data(), 1);
    lin(M, B.cand_up, z.data(), 1, R, V, score.data(), 1);
    std::vector<int32_t> cand(C);
    std::vector<double> sval(C);
    std::vector<float> fval(C);
    topk(score.data(), V, C, cand.data(), sval.data());
    for (int c = 0; c < C; ++c) {
      double l = 0;
      for (int k = 0; k < H; ++k) l += load(head, size_t(cand[c]) * H + k) * h[k];
      fval[c] = float(l);
    }
    s->drafts[i] = choose_draft(s, cand.data(), fval.data(), C, i, V);
    tok = s->drafts[i];
  }
}

void eagle4_context(RefSeq* s, const flyx_eagle4_block& B, int rows) {
  const int H = B.hidden, base = s->start;
  Vec hs(size_t(rows) * H);
  for (int r = 0; r < rows; ++r) eagle4_h(s, B, r, &hs[size_t(r) * H], rows);
  for (int r = 0; r < rows; ++r) {
    const int pos = base - 1 + r;
    if (pos < 0) continue;
    const double* h = r == 0 ? &s->hidden_at[size_t(pos) * H] : &hs[size_t(r - 1) * H];
    auto ov = s->embed_override.find(r);
    eagle4_qkv(s, B, h, s->tok[r], pos, nullptr, rows, ov != s->embed_override.end() ? ov->second : nullptr);
  }
  for (int r = 0; r < rows; ++r) std::copy_n(&hs[size_t(r) * H], H, &s->hidden_at[size_t(base + r) * H]);
}

namespace {

// One of its layers' attention on its row x, the query at position p: q only, over the target's K/V before p (a
// sliding layer's from p - window + 1); x += post_norm(o(...)).
void kv_shared_mtp_attention(RefSeq* s, const flyx_attn_block& B, double* x, int p) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim;
  Vec h(H), qa(size_t(nh) * hd), q(hd), o(size_t(nh) * hd), y(H);
  norm(M, B.norm, x, H, h.data());
  lin(M, B.q, h.data(), 1, H, nh * hd, qa.data(), 1);
  const double scale = B.scale > 0.f ? double(B.scale) : 1.0 / std::sqrt(double(hd));
  const Vec& KC = s->K[size_t(B.kv)][0];
  const Vec& VC = s->V[size_t(B.kv)][0];
  const int from = B.window > 0 ? std::max(0, p + 1 - B.window) : 0;
  for (int hh = 0; hh < nh; ++hh) {
    prep_head(M, B, B.q_norm, &qa[size_t(hh) * hd], p, q.data(), nullptr);
    attend_range(q.data(), KC.data(), VC.data(), from, p, nkv, hd, hh / (nh / nkv), scale, &o[size_t(hh) * hd]);
  }
  lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), 1);
  if (B.has_post_norm) norm(M, B.post_norm, y.data(), H, y.data());
  for (int c = 0; c < H; ++c) x[c] += y[c];
}

}  // namespace

void kv_shared_mtp_draft(RefSeq* s, const flyx_kv_shared_mtp_block& B, int width) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const auto& head = M->block(B.head).head;
  const int H = B.hidden, Ht = B.target_hidden, V = B.vocab, p = s->position;
  const auto* E = M->w(e.table);
  const double escale = embed_scale(e);
  Vec h(s->hidden_at.begin() + size_t(p - 1) * Ht, s->hidden_at.begin() + size_t(p) * Ht);
  Vec cat(2 * size_t(Ht)), x(H), g(H);
  const int per = B.centroids >= 0 ? V / B.n_centroids : 0;
  const int C = B.centroids >= 0 ? B.top_k * per : V;  // the tokens scored
  const size_t n_clusters = B.centroids >= 0 ? size_t(B.top_k) : 0;
  Vec cscore(B.centroids >= 0 ? size_t(B.n_centroids) : 0), cval(n_clusters);
  std::vector<float> score(static_cast<size_t>(C));
  std::vector<int32_t> ids(static_cast<size_t>(C)), clusters(n_clusters);
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  for (int i = 0; i < width; ++i) {
    for (int c = 0; c < Ht; ++c) cat[size_t(c)] = load(E, size_t(tok) * Ht + c) * escale;
    std::copy(h.begin(), h.end(), cat.begin() + Ht);
    lin(M, B.pre_proj, cat.data(), 1, 2 * Ht, H, x.data(), 1);
    for (int l = 0; l < B.layers; ++l) {
      kv_shared_mtp_attention(s, M->block(B.first_layer + 2 * l).attn, x.data(), p);
      mlp(M, M->block(B.first_layer + 2 * l + 1).mlp, x.data(), 1);
    }
    norm(M, head.norm, x.data(), H, g.data());
    lin(M, B.post_proj, g.data(), 1, H, Ht, h.data(), 1);
    // its candidates: every token, or the tokens of its top_k clusters (the higher score, the lower index on ties),
    // each scored exactly by the head
    if (B.centroids >= 0) {
      linear(g.data(), 1, H, M->w(B.centroids), B.n_centroids, cscore.data());
      topk(cscore.data(), B.n_centroids, B.top_k, clusters.data(), cval.data());
      ops::cluster_candidates(clusters.data(), B.top_k, M->token_orders.at(B.token_order).data(), per,
                                    ids.data());
    } else {
      for (int t = 0; t < V; ++t) ids[size_t(t)] = t;
    }
    const auto* W = M->w(head.w);
    for (int c = 0; c < C; ++c) {
      double l = 0;
      for (int k = 0; k < H; ++k) l += load(W, size_t(ids[size_t(c)]) * H + k) * g[size_t(k)];
      score[size_t(c)] = float(l);
    }
    s->drafts[i] = choose_draft(s, ids.data(), score.data(), C, i, V);  // as MTP's and as the CUDA backend's
    tok = s->drafts[i];
  }
}

void kv_shared_mtp_context(RefSeq* s, const flyx_kv_shared_mtp_block& B, int rows) {
  const auto* M = s->m;
  const auto& head = M->block(B.target_head).head;
  const int Ht = B.target_hidden;
  for (int r = 0; r < rows; ++r)
    norm(M, head.norm, &s->x[size_t(r) * Ht], Ht, &s->hidden_at[size_t(s->start + r) * Ht]);
}

}  // namespace flyx::backends::cpu_ref
