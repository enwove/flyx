// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's joint fit of expert residency and the session's K/V (core/plan/joint_fit.h), on Inkling-2-Mini NVFP4's
// shape: 128 experts a layer, eight a token, 48 MoE visits a round, an expert's 4.9 MB a visit, a 2-bit copy of
// 576 B a position in each of 8 full-attention states, 16,896 B of exact K/V a position; the weights grow by 118 MB an
// expert a layer from 15.19 GB at 105 experts, 0.18 GB of runtime, 15.82 GB of room (an RTX 5070 Ti's budget).
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr uint64_t kMB = 1000000ull;

plan::JointShape nvfp4() {
  plan::JointShape s;
  s.moe_visits = 48;
  s.topk = 8;
  s.experts = 128;
  s.expert_bytes = 4.9e6;
  s.copy_bytes = 576;
  s.states = 8;
  s.kv_bytes = 16896;
  return s;
}

// Weights at n experts a layer: 15.19 GB at 105, 118 MB an expert; the runtime 0.18 GB; the device's room 15.82 GB.
constexpr uint64_t kRoom = 15820 * kMB, kRuntime = 180 * kMB;
std::optional<plan::JointWeights> weights_at(int n) {
  if (n < 0 || n > 128) return std::nullopt;
  const int64_t w = 15190 * int64_t(kMB) + (int64_t(n) - 105) * 118 * int64_t(kMB);
  return plan::JointWeights{uint64_t(w), kRuntime};
}

plan::JointRequest request(int ctx, int rows) {
  plan::JointRequest r;
  r.ctx = ctx;
  r.rows = rows;
  r.room = kRoom;
  return r;
}

// The most experts whose weights fit beside the runtime (the elastic fit's split).
int most_fit() {
  int n = 128;
  while (n > 0 && weights_at(n)->weights + kRuntime > kRoom) --n;
  return n;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const plan::JointShape shape = nvfp4();
  const int fit = most_fit();  // the elastic fit's split: 108 here

  {
    plan::JointShape qsa;
    qsa.qsa_layers = 1;
    qsa.qsa_keep = 8;
    qsa.qsa_group = 128;
    qsa.qsa_group_bytes = 32768;
    qsa.qsa_host = plan::JointShape::QsaHost::on;
    check(plan::qsa_prior_row_bytes(qsa, 2048, 2048) == 4 * qsa.qsa_group_bytes,
          "forced QSA hosting with full device positions retains eight of sixteen groups");
    qsa.qsa_host = plan::JointShape::QsaHost::off;
    check(plan::qsa_prior_row_bytes(qsa, 1024, 8192) == 0,
          "disabled QSA hosting fetches no groups at a partial ordinary K/V split");
  }

  {
    flyx_state state{};
    state.kind = FLYX_STATE_KV;
    state.layers = 1;
    state.n_kv = 2;
    state.head_dim = 64;
    flyx_block block{};
    block.kind = FLYX_BLOCK_ATTN;
    block.attn.has_indexer = 1;
    block.attn.index_state = -1;
    block.attn.group_size = 4;
    block.attn.token_budget = 8;
    block.attn.n_kv = 2;
    block.attn.head_dim = 64;
    flyx_model_desc desc{};
    desc.n_states = desc.n_blocks = 1;
    desc.states = &state;
    desc.blocks = &block;
    flyx_load_estimate estimate{};
    estimate.target_kv_bytes_per_position = estimate.qsa_host_bytes_per_position = 512;
    auto req = request(128, 1);
    req.max_device_copies = 0;
    const auto sparse = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "qsa_host=0");
    const auto candidate = plan::joint_candidate(sparse, req, 0, {});
    check(candidate.fits && candidate.copies_gpu == 0 && candidate.copies_host == 0 &&
              plan::joint_host_bill(sparse, estimate, req.ctx, candidate).copies == 0,
          "a sparse target cache has no Strata copy, even with all copies forced to host");

    const auto hosted = plan::joint_cache_shape(desc, estimate, FLYX_KV_READ_ALL, 0, false,
                                                 "qsa_host=1,qsa_host_store=exact");
    const auto full = plan::joint_candidate(hosted, req, 0, {});
    check(full.fits && plan::joint_host_bill(hosted, estimate, req.ctx, full).qsa == 80 * 1024,
          "binary16 QSA bills the two host planes at the padded minimum capacity");

    const auto wide = plan::joint_cache_shape(desc, estimate, FLYX_KV_READ_ALL, 0, false,
                                               "wide=1,qsa_host=1,qsa_host_store=exact");
    check(full.fits && plan::joint_host_bill(wide, estimate, req.ctx, full).qsa == 96 * 1024,
          "wide binary16 QSA bills both host planes for 192 positions at context 128");
  }

  {
    flyx_state states[2]{};
    for (auto& state : states) {
      state.kind = FLYX_STATE_KV;
      state.layers = 1;
      state.n_kv = 2;
      state.head_dim = 64;
    }
    flyx_model_desc desc{};
    desc.n_states = 2;
    desc.states = states;
    flyx_load_estimate estimate{};
    const uint64_t scale_row = 2 * 2 * sizeof(float);  // K and V, each for two heads
    estimate.target_kv_bytes_per_position = 2 * (2 * 2 * 64 + scale_row);
    const auto fp8 = plan::joint_cache_shape(desc, estimate, FLYX_KV_READ_ALL, 0, true, "pageable_kv=off");
    plan::JointCandidate placement;
    placement.device_positions = 65536;
    const int ctx = 131072;
    const auto bill = plan::joint_host_bill(fp8, estimate, ctx, placement);
    const uint64_t expected = 2 * ((uint64_t(ctx - placement.device_positions) + fp8.capacity_padding) * 2 * 2 * 64 +
                                   (uint64_t(ctx) + fp8.capacity_padding) * scale_row);
    const uint64_t scales = 2 * (uint64_t(ctx) + fp8.capacity_padding) * scale_row;
    check(bill.ordinary == expected && bill.ordinary_mapped == expected - scales,
          "mapped FP8 ordinary caches bill both full host scale arrays outside the driver pool");
  }

  {
    flyx_state states[2]{};
    for (auto& state : states) {
      state.kind = FLYX_STATE_KV;
      state.layers = 1;
      state.n_kv = 2;
      state.head_dim = 128;
    }
    flyx_model_desc desc{};
    desc.n_states = 2;
    desc.states = states;
    flyx_load_estimate estimate{};
    estimate.target_kv_bytes_per_position = 2048;
    estimate.kv_mapping_granularity = 2 << 20;
    plan::JointCandidate placement;
    placement.device_positions = 1024;
    placement.copies_gpu = 2;
    const auto shape = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "pageable_kv=on");
    const auto bill = plan::joint_host_bill(shape, estimate, 8192, placement);
    check(bill.ordinary == (8192 + 2 * FLYX_MAX_ROWS) * 2048ull && bill.ordinary_mapped == 0,
          "pageable planes charge padded rows after rounding the device split down to a mapping boundary");
    const auto uncapped = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false,
                                                   "pageable_kv=on,strata_denom=1,strata_most=0");
    const auto mapped = plan::joint_host_bill(uncapped, estimate, 131072, placement);
    check(mapped.ordinary_mapped > 0 && mapped.ordinary_mapped == mapped.ordinary,
          "a Strata gather exceeding the bounce limit leaves ordinary K/V in the driver pool");
  }

  // Short contexts: every copy fits beside the most experts (4K), or hosting a few saves less than a tenth (32K): the
  // joint fit keeps the most experts (no regression).
  for (int ctx : {4096, 32768}) {
    for (int rows : {1, 4}) {
      std::vector<plan::JointCandidate> all;
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at, &all);
      check(best && best->experts == fit && (ctx > 4096 || best->copies_host == 0),
            "at " + std::to_string(ctx) + " tokens (" + std::to_string(rows) + " rows) the joint fit keeps the " +
                "elastic fit's " + std::to_string(fit) + " experts: " + (best ? std::to_string(best->experts) : "none"));
    }
  }

  // By its own count the joint fit's rounds never move more bytes than the elastic fit's split, at any context.
  for (int ctx : {4096, 32768, 262144, 524288, 1048576})
    for (int rows : {1, 4}) {
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at);
      const plan::JointCandidate at_fit = plan::joint_candidate(shape, request(ctx, rows), fit, *weights_at(fit));
      check(best && best->experts <= fit && best->mean_bytes <= at_fit.mean_bytes,
            "at " + std::to_string(ctx) + " (" + std::to_string(rows) + " rows): " +
                (best ? std::to_string(best->experts) : std::string("none")) + " experts, no more bytes than " +
                std::to_string(fit) + "'s");
    }

  // Long contexts: at the elastic fit's split every copy is hosted and every round past the switch scans them; the
  // joint fit keeps fewer experts, the copies on the GPU, and its rounds move fewer bytes at every length past 4K.
  for (int ctx : {524288, 1048576}) {
    for (int rows : {1}) {
      std::vector<plan::JointCandidate> all;
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at, &all);
      const plan::JointCandidate at_fit = plan::joint_candidate(shape, request(ctx, rows), fit, *weights_at(fit));
      check(at_fit.fits && at_fit.copies_host == 8, "at the elastic fit's split every copy is hosted at " +
                                                        std::to_string(ctx) + " (" +
                                                        std::to_string(at_fit.copies_host) + ")");
      check(best && best->experts < fit && best->copies_host < at_fit.copies_host &&
                best->mean_bytes < at_fit.mean_bytes && best->bytes[2] < at_fit.bytes[2],
            "at " + std::to_string(ctx) + " tokens (" + std::to_string(rows) + " rows) the joint fit trades experts " +
                "for copies: " + (best ? std::to_string(best->experts) + " experts, " +
                                             std::to_string(best->copies_host) + " hosted, " +
                                             std::to_string(best->mean_bytes / 1e6) + " MB a round against " +
                                             std::to_string(at_fit.mean_bytes / 1e6)
                                       : "none"));
      // Priced at four independent rows a round, the cold experts weigh 3.6 times as much and the trade saves less than a
      // tenth: why the engine prices a drafter's rounds at one row (consecutive tokens route much alike, RFC 1.5).
      const auto four = plan::joint_fit(shape, request(ctx, 4), 0, 128, weights_at);
      check(four && four->experts == fit, "four independent rows a round keep every expert at " + std::to_string(ctx));
    }
  }

  // The cost: cold bytes grow by one expert's touched share for each expert a layer left in host memory; a hosted copy
  // past the switch adds 576 B a position a round; the candidate's placement is account()'s (copies first).
  {
    const auto req = request(1048576, 1);
    const plan::JointCandidate a = plan::joint_candidate(shape, req, 80, *weights_at(80));
    const plan::JointCandidate b = plan::joint_candidate(shape, req, 79, *weights_at(79));
    const double touch = 8.0 / 128;
    const double one = 48 * touch * 4.9e6;
    check(a.fits && b.fits && b.copies_host <= a.copies_host, "one expert less never hosts more copies");
    if (a.copies_host == b.copies_host)
      check(std::abs((b.bytes[0] - a.bytes[0]) - one) < 1, "an expert a layer in host memory costs its touched share");
    int lengths[3];
    plan::joint_lengths(req.ctx, lengths);
    check(lengths[0] == 4096 && lengths[1] == 524288 && lengths[2] == 1048576, "the lengths: 4K, half, the context");
    const plan::JointCandidate none = plan::joint_candidate(shape, req, 129, plan::JointWeights{kRoom, kRuntime});
    check(!none.fits, "weights past the room do not fit");
  }

  // Exact K/V (no copy): the fit weighs exact positions read from host memory every round instead.
  {
    plan::JointShape exact = shape;
    exact.copy_bytes = 0;
    const auto best = plan::joint_fit(exact, request(65536, 1), 0, 128, weights_at);
    check(best && best->copies_gpu == 0 && best->copies_host == 0 && best->experts <= fit,
          "exact K/V: no copies, the exact positions weighed against the experts");
  }

  // Fewer experts only for a tenth fewer bytes: at 32K one expert less keeps every copy on the GPU and saves a few
  // percent, which the fit leaves to the split with the most experts.
  {
    const auto req = request(32768, 1);
    const plan::JointCandidate most = plan::joint_candidate(shape, req, fit, *weights_at(fit));
    const plan::JointCandidate less = plan::joint_candidate(shape, req, fit - 1, *weights_at(fit - 1));
    check(less.mean_bytes < most.mean_bytes && less.mean_bytes > most.mean_bytes * (1 - plan::kJointGain),
          "at 32K one expert less saves less than a tenth (" + std::to_string(less.mean_bytes / most.mean_bytes) + ")");
    const auto best = plan::joint_fit(shape, req, 0, 128, weights_at);
    check(best && best->experts == fit, "so the joint fit keeps the most experts at 32K");
  }

  // Ties keep experts, and equal inputs give the same split.
  {
    plan::JointShape no_cold = shape;
    no_cold.topk = 0;  // a round touching no cold expert: every split moves the same bytes at a short context
    const auto best = plan::joint_fit(no_cold, request(4096, 1), 0, 128, weights_at);
    check(best && best->experts == fit, "equal bytes keep the most experts");
    const auto x = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    const auto y = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    check(x && y && x->experts == y->experts, "the same inputs give the same split");
  }

  // Prior-weighted cold-tail reclaim fraction: falls back to nullopt without priors, equals uniform ratio on flat
  // priors, weights the promoted slice higher on skewed priors, deduplicates looped block visits, and hits 1.0 at full.
  {
    flyx_block blk{};
    blk.kind = FLYX_BLOCK_MOE;
    blk.moe.n_experts = 8;
    blk.moe.top_k = 2;
    blk.moe.gate_up = -1;
    blk.moe.down = -1;
    blk.moe.gate = -1;
    blk.moe.up = -1;
    flyx_model_desc desc{};
    desc.n_blocks = 1;
    desc.blocks = &blk;
    const std::vector<flyx_node> prog = {{FLYX_NODE_RUN, 0, 0, 0}};

    check(!plan::prior_cold_reclaim_fraction(desc, prog, 4, 6).has_value(),
          "prior_cold_reclaim_fraction returns nullopt when expert_prior is null");

    const uint16_t flat[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    blk.moe.expert_prior = flat;
    const auto f_flat = plan::prior_cold_reclaim_fraction(desc, prog, 4, 6);
    check(f_flat && std::abs(*f_flat - 0.5) < 1e-9, "flat expert_prior matches uniform cold-tail ratio 2/4 = 0.5");

    // Cold tail after top 4 (scores 100, 90, 80, 70) is {40, 30, 10, 0}; promoting 2 removes (40+30)/(40+30+10+0)=7/8.
    const uint16_t skewed[8] = {0, 100, 10, 90, 30, 80, 40, 70};
    blk.moe.expert_prior = skewed;
    const auto f_skew = plan::prior_cold_reclaim_fraction(desc, prog, 4, 6);
    check(f_skew && std::abs(*f_skew - 0.875) < 1e-9,
          "skewed expert_prior weights promoted cold-tail slice accurately (7/8 = 0.875)");

    // Looped visits to the same physical MoE block preserve 1 slot per physical expert and exact ratio; non-RUN nodes
    // referencing the block are ignored.
    const std::vector<flyx_node> looped = {
        {FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_TAP, 0, 0, 0}, {FLYX_NODE_RUN, 0, 1, 0}, {FLYX_NODE_RUN, 0, 2, 0}};
    const auto f_loop = plan::prior_cold_reclaim_fraction(desc, looped, 4, 6);
    check(f_loop && std::abs(*f_loop - 0.875) < 1e-9,
          "looped FLYX_NODE_RUN visits to one physical MoE block keep exact 0.875 reclaim fraction");

    // Full promotion hits 1.0 even when remaining cold tail includes zeros.
    const auto f_full = plan::prior_cold_reclaim_fraction(desc, prog, 4, 8);
    check(f_full && std::abs(*f_full - 1.0) < 1e-9, "promoting to all experts reclaims 100% of cold tail");

    // Non-RUN nodes alone must not produce visits.
    const std::vector<flyx_node> non_run = {{FLYX_NODE_TAP, 0, 0, 0}, {FLYX_NODE_ACCEPT, 0, 0, 0}};
    check(!plan::prior_cold_reclaim_fraction(desc, non_run, 4, 6).has_value(),
          "non-RUN nodes referencing MoE block are ignored");

    // Aliased physical bank (two logical MoE blocks sharing (gate_up, down) with different priors) beside an
    // independent physical bank with 2x per-expert byte stride (payload + NVFP4 scale bytes): verifies physical bank
    // deduplication, density = routes / stride ranking, and byte-budget greedy packing matching rank_experts().
    // Bank A (blocks 0 & 1 alias weights 0, 1): 4 experts, total = 320 + 80 = 400 B -> stride = 100 B/expert.
    //   block 0 (2 visits, top_k=1, prior {60,20,15,5} sum 100) + block 1 (1 visit, top_k=1, prior {40,30,20,10} sum 100)
    //   -> routes A = {1.6, 0.7, 0.5, 0.2}, densities A = {16, 7, 5, 2} * 1e-3, traffic A = {160, 70, 50, 20}.
    // Bank B (block 2, weights 2, 3): 4 experts, total = 640 + 160 = 800 B -> stride = 200 B/expert.
    //   block 2 (1 visit, top_k=2, prior {50,30,15,5} sum 100)
    //   -> routes B = {1.0, 0.6, 0.3, 0.1}, densities B = {5, 3, 1.5, 0.5} * 1e-3, traffic B = {200, 120, 60, 20}.
    // Sorted by density descending (ties stable): A0(16e-3,100B,160), A1(7e-3,100B,70), A2(5e-3,100B,50),
    //   B0(5e-3,200B,200), B1(3e-3,200B,120), A3(2e-3,100B,20), B2(1.5e-3,200B,60), B3(0.5e-3,200B,20).
    // At resident=1 (budget 100+200=300 B): packs A0(100), A1(100), A2(100) -> cold_before = 200+120+20+60+20 = 420.
    // At cand=2 (budget 200+400=600 B): packs A0(100), A1(100), A2(100), B0(200), skips B1(200 > 100 rem), packs A3(100)
    //   -> cold_after = B1(120) + B2(60) + B3(20) = 200 -> reclaim = (420 - 200) / 420 = 220 / 420 = 11 / 21.
    flyx_tensor_view t_a_gu{}, s_a_gu{}, t_a_dn{}, t_b_gu{}, s_b_gu{}, t_b_dn{};
    t_a_gu.nbytes = 240;
    s_a_gu.nbytes = 40;
    t_a_dn.nbytes = 120;
    t_b_gu.nbytes = 480;
    s_b_gu.nbytes = 80;
    t_b_dn.nbytes = 240;
    flyx_weight weights[4]{};
    weights[0].t = &t_a_gu;
    weights[0].scale = &s_a_gu;
    weights[1].t = &t_a_dn;
    weights[2].t = &t_b_gu;
    weights[2].scale = &s_b_gu;
    weights[3].t = &t_b_dn;
    const uint16_t pa0[4] = {60, 20, 15, 5};
    const uint16_t pa1[4] = {40, 30, 20, 10};
    const uint16_t pb[4] = {50, 30, 15, 5};
    flyx_block blks[3]{};
    for (int i = 0; i < 3; ++i) {
      blks[i].kind = FLYX_BLOCK_MOE;
      blks[i].moe.n_experts = 4;
      blks[i].moe.gate = blks[i].moe.up = -1;
    }
    blks[0].moe.top_k = 1;
    blks[0].moe.gate_up = 0;
    blks[0].moe.down = 1;
    blks[0].moe.expert_prior = pa0;
    blks[1].moe.top_k = 1;
    blks[1].moe.gate_up = 0;
    blks[1].moe.down = 1;
    blks[1].moe.expert_prior = pa1;
    blks[2].moe.top_k = 2;
    blks[2].moe.gate_up = 2;
    blks[2].moe.down = 3;
    blks[2].moe.expert_prior = pb;
    flyx_model_desc mdesc{};
    mdesc.n_weights = 4;
    mdesc.weights = weights;
    mdesc.n_blocks = 3;
    mdesc.blocks = blks;
    const std::vector<flyx_node> mprog = {
        {FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 0, 1, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
        {FLYX_NODE_TAP, 2, 0, 0}};
    const auto f_mixed = plan::prior_cold_reclaim_fraction(mdesc, mprog, 1, 2);
    const double want_mixed = 220.0 / 420.0;
    check(f_mixed && std::abs(*f_mixed - want_mixed) < 1e-9,
          "aliased bank + unequal byte strides with scale bytes matches byte-budget greedy packing (" +
              (f_mixed ? std::to_string(*f_mixed) : "nullopt") + " vs " + std::to_string(want_mixed) + ")");
  }

  return flyx::test::finish("joint_fit_test");
}
