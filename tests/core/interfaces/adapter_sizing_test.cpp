// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The adapters' uploaded size (core/interfaces/adapter_sizing.h), as the models' trees bill them:
//   * each active linear's rank padded individually to a multiple of 8, rank-0 linears omitted (zero bytes), each
//     non-empty piece on 128 bf16 elements (256 bytes);
//   * an attention block's rank-4 adapter on q and v alone omits k and o completely (2x smaller than zero-filling);
//   * heterogeneous ranks across attn, mlp, gdn, rel_attn, moe and head, including o-only and down-only blocks;
//   * a routed experts' stack: active gate|up a's stacked, down's a widened per expert, active b's widened, rank-0
//     linears omitted;
//   * the head's adapter over the padded vocabulary; each of a looped layer's visits on its own.
// CPU only, headers only.
#include <algorithm>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
namespace as = flyx::interfaces::adapter_sizing;

namespace {

struct Desc {
  std::deque<flyx_tensor_view> tensors;
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;
  int w(std::initializer_list<int64_t> shape, int32_t dtype = FLYX_DT_BF16) {
    flyx_tensor_view t{};
    t.dtype = dtype;
    uint64_t n = 1;
    for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
    if (flyx_dtype_is_lora_packed(dtype) && t.ndim == 2)
      t.nbytes = uint64_t(t.shape[0]) * uint64_t(flyx_lora_packed_row_bytes(dtype, t.shape[1]));
    else
      t.nbytes = (dtype == FLYX_DT_F32 ? 4 : 2) * n;
    tensors.push_back(t);
    weights.push_back({&tensors.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  }
  int add(const flyx_block& b) {
    blocks.push_back(b);
    return int(blocks.size()) - 1;
  }
  flyx_model_desc view() const {
    flyx_model_desc d{};
    d.n_weights = int(weights.size());
    d.n_blocks = int(blocks.size());
    d.weights = weights.data();
    d.blocks = blocks.data();
    return d;
  }
};

constexpr uint64_t round128(uint64_t n) { return (n + 127) / 128 * 128; }

std::vector<as::Piece> block_pieces(const flyx_model_desc& d, int block) {
  return as::pieces(d, as::linears(d.blocks[block]));
}
// A dense block's elements, each piece on 256 bytes.
uint64_t block_elems(const flyx_model_desc& d, int block) {
  uint64_t n = 0;
  for (const as::Piece& p : block_pieces(d, block)) n += round128(p.rows() * p.cols);
  return n;
}
// The ranks of a block's adapters as uploaded: of the linears that read its input together, of the last one.
struct Ranks {
  int in = 0, out = 0;
};
Ranks uploaded_ranks(const flyx_model_desc& d, const as::BlockLinears& x) {
  Ranks r;
  for (int i = 0; i < x.n; ++i)
    for (const as::Directions& at : as::directions(d, x.lora[i])) (i + 1 < x.n ? r.in : r.out) += at.uploaded;
  return r;
}

// A Qwen3-8B-shaped attention block (hidden 4096, 32 q heads and 8 K/V heads of 128), its q and v adapted at `rank`.
int qwen3_attention(Desc& d, int rank, bool adapt) {
  constexpr int H = 4096, Q = 4096, KV = 1024;
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  flyx_attn_block& a = b.attn;
  a.hidden = H, a.n_heads = 32, a.n_kv = 8, a.head_dim = 128, a.gate = FLYX_GATE_NONE;
  a.q = a.k = a.v = a.o = a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
  a.norm.w = a.q_norm.w = a.k_norm.w = -1;
  if (adapt) {
    a.lora[FLYX_LIN_Q] = {d.w({rank, H}), d.w({Q, rank}), rank, 2.0f, -1, -1, 0, 0};
    a.lora[FLYX_LIN_V] = {d.w({rank, H}), d.w({KV, rank}), rank, 2.0f, -1, -1, 0, 0};
    for (int i : {int(FLYX_LIN_K), int(FLYX_LIN_O)}) a.lora[i] = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  } else {
    for (auto& l : a.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  }
  return d.add(b);
}

void attention_rank4_q_v() {
  Desc dd;
  const int blk = qwen3_attention(dd, 4, true);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t H = 4096, Q = 4096, KV = 1024, R = 8;  // rank 4 padded to 8
  const uint64_t expected = round128(2 * R * H)             // q's a and v's a stacked (k omitted)
                            + round128(Q * R) + round128(KV * R);  // q's b and v's b (k and o omitted)
  check(as::padded_rank(0) == 0 && as::padded_rank(4) == 8 && as::padded_rank(8) == 8 && as::padded_rank(9) == 16,
        "the rank padded to 8 (0 stays 0)");
  check(block_pieces(d, blk).size() == 3, "q and v only: 3 non-empty pieces (a_in, q_b, v_b)");
  check(block_elems(d, blk) == expected, "rank 4 on q and v: padded rank, k and o omitted (0 bytes)");
  const uint64_t stored_bytes = 2 * ((4 * H + Q * 4) + (4 * H + KV * 4));
  check(as::block_bytes(d, blk) == 2 * stored_bytes,
        "skipping rank-0 linears cuts partial q,v carve in half (2x stored from 4->8 padding alone)");
}

void unpadded_and_none() {
  Desc dd;
  const int r8 = qwen3_attention(dd, 8, true), none = qwen3_attention(dd, 0, false);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t H = 4096, Q = 4096, KV = 1024, R = 8;
  const uint64_t expected = round128(2 * R * H) + round128(Q * R) + round128(KV * R);
  check(block_elems(d, r8) == expected, "rank 8 on q and v: no padding and k, o omitted");
  check(block_pieces(d, none).empty() && block_elems(d, none) == 0, "no adapter: no pieces, no bytes");
  // A block built zeroed leaves an unadapted linear's a and b at 0 (rank 0): omitted, not weight 0.
  Desc z;
  z.w({1, 1});  // weight 0
  const int zb = qwen3_attention(z, 8, true);
  for (int i : {int(FLYX_LIN_K), int(FLYX_LIN_O)}) z.blocks[size_t(zb)].attn.lora[i] = {0, 0, 0, 0.0f, -1, -1, 0, 0};
  check(block_elems(z.view(), zb) == expected, "a zeroed linear (rank 0, a = b = 0) is omitted");
}

void moe_stack() {
  Desc dd;
  constexpr int H = 512, I = 256, E = 8, rg = 3, rd = 10;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = H, b.moe.inter = I, b.moe.n_experts = E, b.moe.top_k = 2;
  b.moe.lora[0] = {dd.w({rg, H}), dd.w({E, I, rg}, FLYX_DT_F32), rg, 1.0f, -1, -1, 0, 0};  // gate: 3 -> 8
  b.moe.lora[1] = {-1, -1, 0, 0.0f, -1, -1, 0, 0};                                         // up: none (omitted)
  b.moe.lora[2] = {dd.w({E, rd, I}), dd.w({H, rd}), rd, 2.0f, -1, -1, 0, 0};               // down: 10 -> 16
  const int blk = dd.add(b);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t RG = 8, RD = 16;
  const uint64_t expected = round128(RG * H)                 // gate's a alone (up omitted)
                            + round128(uint64_t(E) * RD * I) // down's a widened per expert to 16
                            + round128(uint64_t(E) * I * RG) // gate's b (up omitted)
                            + round128(H * RD);              // down's b
  check(block_elems(d, blk) == expected, "a routed stack: per-linear padded ranks (8, 0, 16), up omitted");
  check(as::block_bytes(d, blk) == 2 * expected, "bf16 whatever the stored type (a float32 b bills as bf16)");
  const Ranks r = uploaded_ranks(d, as::linears(b));
  check(r.in == 8 && r.out == 16, "a routed stack's uploaded ranks: in=8, out=16");
}

void heterogeneous_and_output_only_blocks() {
  Desc dd;
  constexpr int H = 256, Q = 256, KV = 128, I = 384;
  // 1. Attention: o-only (a_in omitted, only a_out + b[3]).
  flyx_block ao{};
  ao.kind = FLYX_BLOCK_ATTN;
  ao.attn.hidden = H, ao.attn.n_heads = 4, ao.attn.n_kv = 2, ao.attn.head_dim = 64;
  for (auto& l : ao.attn.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  ao.attn.lora[FLYX_LIN_O] = {dd.w({5, Q}), dd.w({H, 5}), 5, 1.5f, -1, -1, 0, 0};  // 5 -> 8
  const int ao_blk = dd.add(ao);

  // 2. Attention: heterogeneous q=3 (->8), k=0, v=16 (->16), o=9 (->16).
  flyx_block ah = ao;
  ah.attn.lora[FLYX_LIN_Q] = {dd.w({3, H}), dd.w({Q, 3}), 3, 2.0f, -1, -1, 0, 0};
  ah.attn.lora[FLYX_LIN_K] = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  ah.attn.lora[FLYX_LIN_V] = {dd.w({16, H}), dd.w({KV, 16}), 16, 0.5f, -1, -1, 0, 0};
  ah.attn.lora[FLYX_LIN_O] = {dd.w({9, Q}), dd.w({H, 9}), 9, 1.0f, -1, -1, 0, 0};
  const int ah_blk = dd.add(ah);

  // 3. MLP: down-only (a_in omitted, only a_out + b[2]).
  flyx_block md{};
  md.kind = FLYX_BLOCK_MLP;
  md.mlp.hidden = H, md.mlp.inter = I;
  for (auto& l : md.mlp.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  md.mlp.lora[2] = {dd.w({12, I}), dd.w({H, 12}), 12, 0.75f, -1, -1, 0, 0};  // 12 -> 16
  const int md_blk = dd.add(md);

  // 4. GDN: heterogeneous qkv=4 (->8), z=0, b=16 (->16), a=0, out=3 (->8).
  flyx_block g{};
  g.kind = FLYX_BLOCK_GDN;
  g.gdn.hidden = H, g.gdn.nk = 2, g.gdn.nv = 4, g.gdn.dk = 32, g.gdn.dv = 32;
  const int v = 4 * 32, C = 2 * 2 * 32 + v;
  for (auto& l : g.gdn.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  g.gdn.lora[FLYX_GDN_LIN_QKV] = {dd.w({4, H}), dd.w({C, 4}), 4, 2.0f, -1, -1, 0, 0};
  g.gdn.lora[FLYX_GDN_LIN_B] = {dd.w({16, H}), dd.w({4, 16}), 16, 1.0f, -1, -1, 0, 0};
  g.gdn.lora[FLYX_GDN_LIN_OUT] = {dd.w({3, v}), dd.w({H, 3}), 3, 1.5f, -1, -1, 0, 0};
  const int g_blk = dd.add(g);

  // 5. RelAttn: q=6 (->8), gate=0, rel=12 (->16), k=0, v=4 (->8), o=0.
  flyx_block r{};
  r.kind = FLYX_BLOCK_REL_ATTN;
  r.rel_attn.hidden = H, r.rel_attn.n_heads = 4, r.rel_attn.n_kv = 2, r.rel_attn.head_dim = 64, r.rel_attn.d_rel = 16;
  for (auto& l : r.rel_attn.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  r.rel_attn.lora[FLYX_REL_LIN_Q] = {dd.w({6, H}), dd.w({Q, 6}), 6, 1.0f, -1, -1, 0, 0};
  r.rel_attn.lora[FLYX_REL_LIN_REL] = {dd.w({12, H}), dd.w({4 * 16, 12}), 12, 2.0f, -1, -1, 0, 0};
  r.rel_attn.lora[FLYX_REL_LIN_V] = {dd.w({4, H}), dd.w({KV, 4}), 4, 0.5f, -1, -1, 0, 0};
  const int r_blk = dd.add(r);

  const flyx_model_desc d = dd.view();
  check(block_pieces(d, ao_blk).size() == 2 &&
            block_elems(d, ao_blk) == round128(8ull * Q) + round128(8ull * H),
        "o-only attention omits a_in and all inactive b's");
  check(block_elems(d, ah_blk) ==
            round128((8ull + 16ull) * H) + round128(16ull * Q) + round128(8ull * Q) + round128(16ull * KV) +
                round128(16ull * H),
        "heterogeneous attention (q=8, k=0, v=16, o=16)");
  check(block_pieces(d, md_blk).size() == 2 &&
            block_elems(d, md_blk) == round128(16ull * I) + round128(16ull * H),
        "down-only MLP omits a_in and gate/up b's");
  check(block_elems(d, g_blk) ==
            round128((8ull + 16ull) * H) + round128(8ull * v) + round128(8ull * C) + round128(16ull * 4) +
                round128(8ull * H),
        "heterogeneous GDN (qkv=8, z=0, b=16, a=0, out=8)");
  check(block_elems(d, r_blk) ==
            round128((8ull + 16ull + 8ull) * H) + round128(8ull * Q) + round128(16ull * 64) + round128(8ull * KV),
        "heterogeneous RelAttn (q=8, gate=0, rel=16, k=0, v=8, o=0)");
}

void head_and_visits() {
  Desc dd;
  constexpr int H = 256, Vpad = 1024, r = 16;
  flyx_block h{};
  h.kind = FLYX_BLOCK_HEAD;
  h.head.hidden = H, h.head.vocab = Vpad, h.head.vocab_out = 1000, h.head.w = -1, h.head.norm.w = -1;
  h.head.lora = {dd.w({r, H}), dd.w({Vpad, r}), r, 1.0f, -1, -1, 0, 0};
  const int head = dd.add(h);
  // Two visits of one looped attention layer: the same adapter weights.
  flyx_block a{};
  a.kind = FLYX_BLOCK_ATTN;
  a.attn.hidden = H, a.attn.n_heads = 2, a.attn.n_kv = 1, a.attn.head_dim = 64, a.attn.gate = FLYX_GATE_NONE;
  for (auto& l : a.attn.lora) l = {-1, -1, 0, 0.0f, -1, -1, 0, 0};
  a.attn.lora[FLYX_LIN_Q] = {dd.w({r, H}), dd.w({128, r}), r, 1.0f, -1, -1, 0, 0};
  const int v0 = dd.add(a), v1 = dd.add(a);
  const flyx_model_desc d = dd.view();
  check(block_elems(d, head) == round128(uint64_t(r) * H) + round128(uint64_t(Vpad) * r),
        "the head's adapter: a, then b over the padded vocabulary");
  // Per visit: q's a and q's b only (k, v, o omitted).
  const uint64_t a_in = round128(uint64_t(r) * H), q_b = round128(128ull * r);
  check(block_elems(d, v0) == a_in + q_b, "a visit's pieces (only active q)");
  check(block_elems(d, v1) == block_elems(d, v0), "each visit on its own: the same pieces");
}

void attention_separate_gate() {
  Desc dd;
  constexpr int H = 64, NH = 4, NKV = 2, HD = 32, Q = NH * HD, KV = NKV * HD, r = 4;
  constexpr uint64_t R = 8;  // rank 4 padded to 8
  auto make_sep = [&](bool only_gate) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = b.attn;
    a.hidden = H, a.n_heads = NH, a.n_kv = NKV, a.head_dim = HD, a.gate = FLYX_GATE_SEPARATE;
    a.q = a.gate_w = a.k = a.v = a.o = a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.norm.w = a.q_norm.w = a.k_norm.w = -1;
    if (!only_gate) {
      a.lora[FLYX_LIN_Q] = {dd.w({r, H}), dd.w({Q, r}), r, 2.0f, -1, -1, 0, 0};
      a.lora[FLYX_LIN_K] = {dd.w({r, H}), dd.w({KV, r}), r, 2.0f, -1, -1, 0, 0};
      a.lora[FLYX_LIN_V] = {dd.w({r, H}), dd.w({KV, r}), r, 2.0f, -1, -1, 0, 0};
      a.lora[FLYX_LIN_O] = {dd.w({r, Q}), dd.w({H, r}), r, 2.0f, -1, -1, 0, 0};
    }
    a.gate_lora = {dd.w({r, H}), dd.w({Q, r}), r, 2.0f, -1, -1, 0, 0};
    return dd.add(b);
  };
  const int full = make_sep(false), gate_only = make_sep(true);
  // Heterogeneous separate-gate attention: q=3 (->8), gate=12 (->16), k=0 (omitted), v=4 (->8), o=5 (->8).
  flyx_block mb{};
  mb.kind = FLYX_BLOCK_ATTN;
  mb.attn.hidden = H, mb.attn.n_heads = NH, mb.attn.n_kv = NKV, mb.attn.head_dim = HD;
  mb.attn.gate = FLYX_GATE_SEPARATE;
  mb.attn.q = mb.attn.gate_w = mb.attn.k = mb.attn.v = mb.attn.o = mb.attn.q_b = mb.attn.k_b = mb.attn.v_b =
      mb.attn.o_b = mb.attn.sinks = -1;
  mb.attn.norm.w = mb.attn.q_norm.w = mb.attn.k_norm.w = -1;
  mb.attn.lora[FLYX_LIN_Q] = {dd.w({3, H}), dd.w({Q, 3}), 3, 2.0f, -1, -1, 0, 0};
  mb.attn.gate_lora = {dd.w({12, H}), dd.w({Q, 12}), 12, 1.5f, -1, -1, 0, 0};
  mb.attn.lora[FLYX_LIN_V] = {dd.w({4, H}), dd.w({KV, 4}), 4, 0.5f, -1, -1, 0, 0};
  mb.attn.lora[FLYX_LIN_O] = {dd.w({5, Q}), dd.w({H, 5}), 5, 1.0f, -1, -1, 0, 0};
  const int mixed = dd.add(mb);
  const flyx_model_desc d = dd.view();
  const uint64_t expected_full = round128(4 * R * H)  // q | k | v | gate a's stacked
                                 + round128(R * Q)    // o's a
                                 + round128(Q * R) + round128(KV * R) + round128(KV * R) + round128(Q * R) +
                                 round128(H * R);
  const uint64_t expected_gate_only = round128(R * H) + round128(Q * R);
  const uint64_t expected_mixed = round128((8ull + 8ull + 16ull) * H) + round128(8ull * Q) + round128(8ull * Q) +
                                  round128(8ull * KV) + round128(16ull * Q) + round128(8ull * H);
  const as::BlockLinears lin = as::linears(d.blocks[size_t(mixed)]);
  const flyx_lora* ml = lin.lora;
  const int* mout_d = lin.out;
  const Ranks up = uploaded_ranks(d, lin);
  check(lin.n == 5 && up.in == 32 && up.out == 8, "separate gate mixed: 5 linears, in=32, out=8");
  check(ml[0].rank == 3 && mout_d[0] == Q && ml[1].rank == 0 && mout_d[1] == KV && ml[2].rank == 4 &&
            mout_d[2] == KV && ml[3].rank == 12 && mout_d[3] == Q && ml[4].rank == 5 && mout_d[4] == H,
        "separate gate upload order matches w_in: q, k, v, gate, o");
  check(block_pieces(d, full).size() == 7 && block_elems(d, full) == expected_full,
        "separate gate: 5 active linears (a_in stacks 4, a_out, 5 b's)");
  check(block_pieces(d, gate_only).size() == 2 && block_elems(d, gate_only) == expected_gate_only &&
            as::block_bytes(d, gate_only) == 2 * expected_gate_only,
        "separate gate_lora-only: omits rank-0 q/k/v/o and bills gate_lora a+b only");
  check(block_pieces(d, mixed).size() == 6 && block_elems(d, mixed) == expected_mixed,
        "separate gate heterogeneous: omits rank-0 k and pads q=8, gate=16, v=8, o=8 individually");
}

void packed_split_plane_sizing() {
  Desc dd;
  auto mk_packed = [&](int in, int out, int r4, int r8, float s = 1.0f) -> flyx_lora {
    if (r4 == 0 && r8 == 0) return {-1, -1, 0, 0.0f, -1, -1, 0, 0};
    if (r4 == 0) {
      return {dd.w({r8, in}, FLYX_DT_LORA_Q8_64), dd.w({r8, out}, FLYX_DT_LORA_Q8_64), r8, s, -1, -1, 0, 0};
    }
    const int a4 = dd.w({r4, in}, FLYX_DT_LORA_Q4_64), b4 = dd.w({r4, out}, FLYX_DT_LORA_Q4_64);
    if (r8 == 0) return {a4, b4, r4, s, -1, -1, 0, 0};
    return {a4, b4, r4, s, dd.w({r8, in}, FLYX_DT_LORA_Q8_64), dd.w({r8, out}, FLYX_DT_LORA_Q8_64), r8, 0};
  };
  auto plane_bytes = [](int rows, int32_t dt, int cols) -> uint64_t {
    if (rows <= 0) return 0;
    const uint64_t cb = uint64_t(rows) * uint64_t(flyx_lora_packed_code_bytes(dt, cols));
    const uint64_t sb = uint64_t(rows) * 2ull * uint64_t(flyx_lora_packed_scale_blocks(cols));
    return as::align256(cb) + as::align256(sb);
  };

  // Qwen3.5-shaped GDN block: H=5120, nk=16, nv=32, dk=128, dv=128 (C=8192, v=4096, out_a=out_b=32).
  // qkv: r4=29, r8=1; z: r4=7, r8=0; b: r4=0, r8=3 (8-bit-only, out=32); a: inactive; out: r4=19, r8=1.
  constexpr int H = 5120, NK = 16, NV = 32, DK = 128, DV = 128, V = NV * DV, C = 2 * NK * DK + V;
  flyx_block g{};
  g.kind = FLYX_BLOCK_GDN;
  g.gdn.hidden = H, g.gdn.nk = NK, g.gdn.nv = NV, g.gdn.dk = DK, g.gdn.dv = DV;
  g.gdn.lora[FLYX_GDN_LIN_QKV] = mk_packed(H, C, 29, 1);
  g.gdn.lora[FLYX_GDN_LIN_Z] = mk_packed(H, V, 7, 0);
  g.gdn.lora[FLYX_GDN_LIN_B] = mk_packed(H, NV, 0, 3);
  g.gdn.lora[FLYX_GDN_LIN_A] = mk_packed(H, NV, 0, 0);
  g.gdn.lora[FLYX_GDN_LIN_OUT] = mk_packed(V, H, 19, 1);
  const int g_blk = dd.add(g);

  // MLP with large unpadded rank: gate r4=200, r8=1; up r4=1, r8=0; down r4=13, r8=1.
  constexpr int I = 17408;
  flyx_block m{};
  m.kind = FLYX_BLOCK_MLP;
  m.mlp.hidden = H, m.mlp.inter = I;
  m.mlp.lora[0] = mk_packed(H, I, 200, 1);
  m.mlp.lora[1] = mk_packed(H, I, 1, 0);
  m.mlp.lora[2] = mk_packed(I, H, 13, 1);
  const int m_blk = dd.add(m);

  const flyx_model_desc d = dd.view();
  const std::vector<as::Piece> g_pieces = block_pieces(d, g_blk);
  const bool all_packed = std::all_of(g_pieces.begin(), g_pieces.end(), [](const as::Piece& p) { return p.packed(); });
  check(g_pieces.size() == 10 && all_packed,
        "a packed GDN's pieces: the a's of 4 and of 8 bits, out's, and each b's");
  const Ranks g_ranks = uploaded_ranks(d, as::linears(d.blocks[size_t(g_blk)]));
  const Ranks m_ranks = uploaded_ranks(d, as::linears(d.blocks[size_t(m_blk)]));
  check(g_ranks.in == 40 && g_ranks.out == 20, "packed GDN exact unpadded ranks: in=30+7+3=40, out=20");
  const uint64_t want_g = plane_bytes(29 + 7, FLYX_DT_LORA_Q4_64, H) + plane_bytes(1 + 3, FLYX_DT_LORA_Q8_64, H) +
                          plane_bytes(19, FLYX_DT_LORA_Q4_64, V) + plane_bytes(1, FLYX_DT_LORA_Q8_64, V) +
                          plane_bytes(29, FLYX_DT_LORA_Q4_64, C) + plane_bytes(1, FLYX_DT_LORA_Q8_64, C) +
                          plane_bytes(7, FLYX_DT_LORA_Q4_64, V) + plane_bytes(3, FLYX_DT_LORA_Q8_64, NV) +
                          plane_bytes(19, FLYX_DT_LORA_Q4_64, H) + plane_bytes(1, FLYX_DT_LORA_Q8_64, H);
  check(as::block_bytes(d, g_blk) == want_g, "packed GDN split-plane 256B-aligned VRAM bytes exact");

  const uint64_t want_m = plane_bytes(201, FLYX_DT_LORA_Q4_64, H) + plane_bytes(1, FLYX_DT_LORA_Q8_64, H) +
                          plane_bytes(13, FLYX_DT_LORA_Q4_64, I) + plane_bytes(1, FLYX_DT_LORA_Q8_64, I) +
                          plane_bytes(200, FLYX_DT_LORA_Q4_64, I) + plane_bytes(1, FLYX_DT_LORA_Q8_64, I) +
                          plane_bytes(1, FLYX_DT_LORA_Q4_64, I) + plane_bytes(13, FLYX_DT_LORA_Q4_64, H) +
                          plane_bytes(1, FLYX_DT_LORA_Q8_64, H);
  check(m_ranks.in == 202 && m_ranks.out == 14 && as::block_bytes(d, m_blk) == want_m,
        "packed MLP (r4=200+1, r4=1, r4=13+1): exact unpadded split-plane bytes (~4x smaller than BF16)");
}

}  // namespace

int main() {
  attention_rank4_q_v();
  unpadded_and_none();
  moe_stack();
  heterogeneous_and_output_only_blocks();
  head_and_visits();
  attention_separate_gate();
  packed_split_plane_sizing();
  return flyx::test::finish("adapter_sizing_test");
}
