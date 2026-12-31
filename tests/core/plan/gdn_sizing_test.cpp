// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU tests: core's sizing of a gated delta product (u = updates delta steps a token).  A prefill pass's
// GDN scratch (gdn_prefill_floats) at one update (0 or 1) is the gated delta net's: the chunked prefill's scratch, then
// a token's value, q, key, beta and g.  At multiple updates it covers the packed scan. The generic workspace's slot a
// grows by exactly that difference, and ExactStepWorkModel prices a block with q, k and v projected apart (qkv -1) by
// their bytes, its convolution's channels at u and its round's launches: the fused round's at one update, the split
// ones' at more, or with the gate before the norm or a norm per head (which the fused round declines).
#include "core/interfaces/op_sizing.h"
#include "core/plan/step_work.h"
#include "tests/common/check.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace {

namespace op_sizing = flyx::interfaces::op_sizing;
using flyx::plan::ExactStepWorkModel;

// The scratch a gated delta net's (one update) prefill pass holds, written out: the chunked prefill's T and A, then a
// token's value, q, key, beta and g.
uint64_t gdn_net_prefill_floats(int rows, int nk, int nv, int dk, int dv) {
  const uint64_t c = uint64_t(op_sizing::kGdnChunkSize);
  const uint64_t rg = uint64_t(std::max(rows, 2 * op_sizing::kGdnChunkSize));
  const uint64_t chunks = (rg + 2 * c - 2) / c;
  const uint64_t o_v = chunks * uint64_t(nv) * (c * c + 2 * c);
  return o_v + rg * (uint64_t(nv) * dv + 2ull * uint64_t(nk) * dk + 2ull * uint64_t(nv));
}

void test_prefill_floats() {
  const int rows_set[] = {1, 16, 63, 64, 65, 512, 4096};
  for (int rows : rows_set) {
    const int nk = 4, nv = 4, dk = 128, dv = 64;
    const uint64_t one = op_sizing::gdn_prefill_floats(rows, nk, nv, dk, dv, 1);
    check(one == gdn_net_prefill_floats(rows, nk, nv, dk, dv), "one update: the gated delta net's scratch");
    check(op_sizing::gdn_prefill_floats(rows, nk, nv, dk, dv) == one, "updates defaults to one");
    check(op_sizing::gdn_prefill_floats(rows, nk, nv, dk, dv, 0) == one, "updates 0 is one update");
    // The fused pass writes a single output per token to slot b at either update count.
    const int rg = std::max(rows, 2 * op_sizing::kGdnChunkSize);
    const uint64_t three = op_sizing::gdn_prefill_floats(rows, nk, nv, dk, dv, 3);
    const uint64_t kd = nk * dk;
    const uint64_t full = gdn_net_prefill_floats(3 * rg, nk, nv, dk, dv);
    const uint64_t packed = full - rg * (4 * kd + 2 * nv);
    const auto p = op_sizing::gdp_packed_layout(rg, nk, nv, dk, dv, 3);
    check(p.k - p.q == rg * kd / 2 && p.beta - p.k == 3 * rg * kd / 2 && p.floats == packed,
          "one bf16 query and three bf16 keys per token");
    check(three == packed && three < full, "cover the scan without full float pseudo-rows");
  }
  check(op_sizing::gdn_prefill_floats(0, 4, 4, 128, 64, 3) == 0, "no rows, no scratch");
  check(op_sizing::gdn_prefill_floats(16, 0, 4, 128, 64, 3) == 0, "no GDN layer, no scratch");
}

// GDN layers alone (no MoE, no attention): slot a is the GDN scratch wherever it is wider than the activations.
void test_workspace_slots() {
  op_sizing::GenericWorkspaceDims d;
  d.hidden = 256;
  d.k_max = 256;
  d.act = 64;
  d.gdn_nk = 4;
  d.gdn_nv = 4;
  d.gdn_dk = 128;
  d.gdn_dv = 64;
  d.gdn_o = 256;
  d.proj = 4 * 128 + 3 * (4 * 128 + 4 * 64) + 4 * 64 + 4 * 4;
  const auto a = [](uint64_t floats) {
    return op_sizing::align_up(floats * sizeof(float), op_sizing::kBufferAlignBytes);
  };
  const int rows_set[] = {1, 16, 17, 64, 1024};
  for (bool prefill : {false, true}) {
    for (int rows : rows_set) {
      op_sizing::GenericWorkspaceDims d1 = d, d3 = d;
      d1.gdn_updates = 1;
      d3.gdn_updates = 3;
      const auto p1 = op_sizing::generic_workspace_parts(rows, d1, prefill);
      const auto p3 = op_sizing::generic_workspace_parts(rows, d3, prefill);
      const uint64_t pre1 = op_sizing::gdn_prefill_floats(rows, 4, 4, 128, 64, 1);
      const uint64_t pre3 = op_sizing::gdn_prefill_floats(rows, 4, 4, 128, 64, 3);
      check(uint64_t(rows) * d.act < pre1, "the GDN scratch is slot a's widest part");
      check(p3.prefix == p1.prefix, "the GEMM staging does not depend on updates");
      check(p3.slots - p1.slots == a(pre3) - a(pre1), "slot a grows by the scratch's growth");
      check(p3.total() - p1.total() == a(pre3) - a(pre1), "the workspace grows by slot a's growth");
    }
  }
}

// A model of one GDN block, every weight a tensor of the given bytes.
struct GdnModel {
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_block block{};
  flyx_model_desc desc{};

  int weight(uint64_t nbytes) {
    flyx_tensor_view v{};
    v.name = "w";
    v.dtype = FLYX_DT_BF16;
    v.ndim = 1;
    v.shape[0] = int64_t(nbytes / 2);
    v.nbytes = nbytes;
    views.push_back(v);
    return int(views.size()) - 1;
  }

  // updates u at hidden 64, nk = nv = 2, dk 16, dv 8, conv 4, bf16 weights; q, k and v apart where `split`.
  GdnModel(int updates, bool split) {
    views.reserve(16);
    flyx_gdn_block& g = block.gdn;
    block.kind = FLYX_BLOCK_GDN;
    g.hidden = 64;
    g.nk = 2;
    g.nv = 2;
    g.dk = 16;
    g.dv = 8;
    g.conv = 4;
    g.updates = updates;
    const int u = std::max(updates, 1);
    const uint64_t kd = uint64_t(g.nk) * g.dk, vd = uint64_t(g.nv) * g.dv, h = uint64_t(g.hidden);
    const uint64_t channels = kd + uint64_t(u) * (kd + vd);
    g.qkv = g.q = g.k = g.v = -1;
    if (split) {
      g.q = weight(kd * h * 2);
      g.k = weight(uint64_t(u) * kd * h * 2);
      g.v = weight(uint64_t(u) * vd * h * 2);
    } else {
      g.qkv = weight(channels * h * 2);
    }
    g.z = weight(vd * h * 2);
    g.b = weight(uint64_t(u) * g.nv * h * 2);
    g.a = weight(uint64_t(g.nv) * h * 2);
    g.out = weight(h * vd * 2);
    g.conv_w = weight(channels * g.conv * 2);
    g.norm.w = weight(h * 2);
    g.out_norm.w = weight(uint64_t(g.dv) * 2);
    g.A_log = weight(uint64_t(g.nv) * 4);
    g.dt_bias = weight(uint64_t(g.nv) * 4);
    g.state = -1;
    g.decay = FLYX_GDN_DECAY_LOG;
    g.decay_min = updates > 1 ? -20.0 : 0.0;
    for (const flyx_tensor_view& v : views) {
      flyx_weight w{};
      w.t = &v;
      weights.push_back(w);
    }
    desc.hidden = g.hidden;
    desc.n_weights = int32_t(weights.size());
    desc.weights = weights.data();
    desc.n_blocks = 1;
    desc.blocks = &block;
  }

  // What the round reads: every projection, the convolution and the norms (A_log and dt_bias are not counted).
  double read_bytes() const {
    double sum = 0;
    for (size_t i = 0; i + 2 < views.size(); ++i) sum += double(views[i].nbytes);
    return sum;
  }
};

void test_step_work() {
  for (int updates : {0, 1, 3}) {
    for (bool split : {false, true}) {
      // the gate before the norm and a norm per head (gate_first, out_norm_heads): flags 1 and 2
      for (int flags = 0; flags < 4; ++flags) {
        GdnModel m(updates, split);
        m.block.gdn.gate_first = flags & 1;
        m.block.gdn.out_norm_heads = flags >> 1;
        const auto work = ExactStepWorkModel::from_desc(m.desc, std::span<const flyx_node>{});
        check(work && work->visit_count() == 1, "the GDN block is one visit");
        if (!work || work->visit_count() != 1) continue;
        const auto& v = work->visits()[0];
        const int u = std::max(updates, 1);
        const double channels = double(flyx_gdn_channels(&m.block.gdn));
        check(channels == 32.0 + u * (32.0 + 16.0), "the convolution's channels at u updates");
        check(v.dense_weight_bytes == m.read_bytes(), "q, k and v apart or together, every weight the round reads");
        check(v.dense_flops_per_row == 2.0 * 64.0 * (channels + 2.0 * 16.0), "the projections' flops at u updates");
        // the fused round takes one update with the norm before the gate and one norm weight alone
        const bool split_round = u > 1 || flags != 0;
        check(v.dense_launches == (split_round ? 7 : 4),
              "a round launches its convolution, gates, recurrence and gated norm apart wherever the fused round "
              "declines the block (" + std::to_string(u) + " updates, gate_first " + std::to_string(flags & 1) +
                  ", out_norm_heads " + std::to_string(flags >> 1) + "): " + std::to_string(v.dense_launches));
        check(!v.has_attn && !v.has_moe, "a recurrent mixer alone");
      }
    }
  }
}

}  // namespace

int main() {
  test_prefill_floats();
  test_workspace_slots();
  test_step_work();
  return flyx::test::finish("gdn_sizing_test");
}
