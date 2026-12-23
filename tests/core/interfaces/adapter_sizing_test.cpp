// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The adapters' uploaded size (core/interfaces/adapter_sizing.h), as the models' trees bill them:
//   * an attention block's rank-4 adapter on q and v alone: the rank padded to 8, k's and o's linears as zeros, each
//     piece on 128 elements -- four times the stored a/b bytes a stored-size count gives (the estimate's old 3.66 MiB
//     against the carve's 14.62 MiB for 36 Qwen3-8B-shaped layers);
//   * a rank that is a multiple of 8 unpadded; a zeroed linear (rank 0, a = b = 0) zeros; no adapter, no bytes;
//   * a routed experts' stack: gate|up a's stacked, down's a widened per expert, the b's widened, a missing linear zeros;
//   * the head's adapter over the padded vocabulary; each of a looped layer's visits on its own.
// CPU only, headers only.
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
    a.lora[FLYX_LIN_Q] = {d.w({rank, H}), d.w({Q, rank}), rank, 2.0f};
    a.lora[FLYX_LIN_V] = {d.w({rank, H}), d.w({KV, rank}), rank, 2.0f};
    for (int i : {int(FLYX_LIN_K), int(FLYX_LIN_O)}) a.lora[i] = {-1, -1, 0, 0.0f};
  } else {
    for (auto& l : a.lora) l = {-1, -1, 0, 0.0f};
  }
  return d.add(b);
}

void attention_rank4_q_v() {
  Desc dd;
  const int blk = qwen3_attention(dd, 4, true);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t H = 4096, Q = 4096, KV = 1024, R = 8;  // rank 4 padded to 8
  const uint64_t expected = round128(3 * R * H)       // q's a (4 rows + 4 zero rows), k's zeros, v's a, stacked
                            + round128(R * Q)         // o's a: zeros
                            + round128(Q * R) + round128(KV * R) + round128(KV * R) + round128(H * R);  // b's
  check(as::padded_rank(4) == 8 && as::padded_rank(8) == 8 && as::padded_rank(9) == 16, "the rank padded to 8");
  check(!as::block_pieces(d, blk).empty(), "an adapted block has pieces");
  check(as::block_elems(d, blk) == expected, "rank 4 on q and v: padded rank, zeros for k and o, 128-element pieces");
  const uint64_t stored_bytes = 2 * ((4 * H + Q * 4) + (4 * H + KV * 4));
  check(as::block_bytes(d, blk) == 4 * stored_bytes,
        "the carve is 4x the stored a/b bytes a stored-size estimate bills (it billed a quarter)");
  // 36 such layers: 14.62 MiB carved, where a stored-size count gave 3.66 MiB.
  const double mib = 36.0 * double(as::block_bytes(d, blk)) / double(1 << 20);
  check(mib > 14.6 && mib < 14.65, "36 Qwen3-8B-shaped layers: 14.62 MiB of adapters");
}

void unpadded_and_none() {
  Desc dd;
  const int r8 = qwen3_attention(dd, 8, true), none = qwen3_attention(dd, 0, false);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t H = 4096, Q = 4096, KV = 1024, R = 8;
  const uint64_t expected =
      round128(3 * R * H) + round128(R * Q) + round128(Q * R) + round128(KV * R) + round128(KV * R) + round128(H * R);
  check(as::block_elems(d, r8) == expected, "rank 8: no padding, zeros for the unadapted linears still");
  check(as::block_pieces(d, none).empty() && as::block_elems(d, none) == 0, "no adapter: no pieces, no bytes");
  // A block built zeroed leaves an unadapted linear's a and b at 0 (rank 0): none, not weight 0.
  Desc z;
  z.w({1, 1});  // weight 0
  const int zb = qwen3_attention(z, 8, true);
  for (int i : {int(FLYX_LIN_K), int(FLYX_LIN_O)}) z.blocks[size_t(zb)].attn.lora[i] = {0, 0, 0, 0.0f};
  check(as::block_elems(z.view(), zb) == expected, "a zeroed linear (rank 0, a = b = 0) is carved as zeros");
}

void moe_stack() {
  Desc dd;
  constexpr int H = 512, I = 256, E = 8, r = 3;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = H, b.moe.inter = I, b.moe.n_experts = E, b.moe.top_k = 2;
  b.moe.lora[0] = {dd.w({r, H}), dd.w({E, I, r}, FLYX_DT_F32), r, 1.0f};  // gate
  b.moe.lora[1] = {-1, -1, 0, 0.0f};                                    // up: none
  b.moe.lora[2] = {dd.w({E, r, I}), dd.w({H, r}), r, 1.0f};              // down
  const int blk = dd.add(b);
  const flyx_model_desc d = dd.view();
  constexpr uint64_t R = 8;
  const uint64_t expected = round128(uint64_t(r) * H + (R - r) * H + R * H)  // gate's a, its zero rows, up's zeros
                            + round128(uint64_t(E) * R * I)                 // down's a, each expert's rows widened
                            + round128(uint64_t(E) * I * R) + round128(uint64_t(E) * I * R) + round128(H * R);
  check(as::block_elems(d, blk) == expected, "a routed stack: padded, widened, zeros for up");
  check(as::block_bytes(d, blk) == 2 * expected, "bf16 whatever the stored type (a float32 b bills as bf16)");
}

void head_and_visits() {
  Desc dd;
  constexpr int H = 256, Vpad = 1024, r = 16;
  flyx_block h{};
  h.kind = FLYX_BLOCK_HEAD;
  h.head.hidden = H, h.head.vocab = Vpad, h.head.vocab_out = 1000, h.head.w = -1, h.head.norm.w = -1;
  h.head.lora = {dd.w({r, H}), dd.w({Vpad, r}), r, 1.0f};
  const int head = dd.add(h);
  // Two visits of one looped attention layer: the same adapter weights.
  flyx_block a{};
  a.kind = FLYX_BLOCK_ATTN;
  a.attn.hidden = H, a.attn.n_heads = 2, a.attn.n_kv = 1, a.attn.head_dim = 64, a.attn.gate = FLYX_GATE_NONE;
  for (auto& l : a.attn.lora) l = {-1, -1, 0, 0.0f};
  a.attn.lora[FLYX_LIN_Q] = {dd.w({r, H}), dd.w({128, r}), r, 1.0f};
  const int v0 = dd.add(a), v1 = dd.add(a);
  const flyx_model_desc d = dd.view();
  check(as::block_elems(d, head) == round128(uint64_t(r) * H) + round128(uint64_t(Vpad) * r),
        "the head's adapter: a, then b over the padded vocabulary");
  // Per visit: the q|k|v a's (q's weights, k's and v's zeros) and o's zeros, q's b, then k's, v's and o's b (zeros).
  const uint64_t a_in = round128(3ull * r * H), o_a = round128(uint64_t(r) * 128), q_b = round128(128ull * r),
                 k_b = round128(64ull * r), v_b = k_b, o_b = round128(uint64_t(H) * r);
  check(as::block_elems(d, v0) == a_in + o_a + q_b + k_b + v_b + o_b, "a visit's pieces");
  check(as::block_elems(d, v1) == as::block_elems(d, v0), "each visit on its own: the same pieces");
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
      a.lora[FLYX_LIN_Q] = {dd.w({r, H}), dd.w({Q, r}), r, 2.0f};
      a.lora[FLYX_LIN_K] = {dd.w({r, H}), dd.w({KV, r}), r, 2.0f};
      a.lora[FLYX_LIN_V] = {dd.w({r, H}), dd.w({KV, r}), r, 2.0f};
      a.lora[FLYX_LIN_O] = {dd.w({r, Q}), dd.w({H, r}), r, 2.0f};
    }
    a.gate_lora = {dd.w({r, H}), dd.w({Q, r}), r, 2.0f};
    return dd.add(b);
  };
  const int full = make_sep(false), gate_only = make_sep(true);
  const flyx_model_desc d = dd.view();
  const uint64_t expected = round128(4 * R * H)  // q | gate | k | v a's stacked
                            + round128(R * Q)    // o's a
                            + round128(Q * R) + round128(Q * R) + round128(KV * R) + round128(KV * R) +
                            round128(H * R);
  check(as::attn_max_rank(d.blocks[size_t(full)].attn) == r &&
            as::attn_max_rank(d.blocks[size_t(gate_only)].attn) == r,
        "separate gate: attn_max_rank includes gate_lora (full and gate_lora-only)");
  check(as::block_pieces(d, full).size() == 7 && as::block_elems(d, full) == expected,
        "separate gate: 5 linears (a_in stacks 4, a_out, 5 b's)");
  check(as::block_pieces(d, gate_only).size() == 7 && as::block_elems(d, gate_only) == expected &&
            as::block_bytes(d, gate_only) == 2 * expected,
        "separate gate_lora-only: non-empty pieces and exact padded carve bytes");
}

}  // namespace

int main() {
  attention_rank4_q_v();
  unpadded_and_none();
  moe_stack();
  head_and_visits();
  attention_separate_gate();
  return flyx::test::finish("adapter_sizing_test");
}
