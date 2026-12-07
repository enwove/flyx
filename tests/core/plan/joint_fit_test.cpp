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
#include "flyx/kv_storage.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr uint64_t kMB = 1000000ull;

// The rule the CUDA backend places a cache by and the core prices it by (the joint fit below, the shadow planner):
// one layer of the target's, no window, no index, heads no wider than 256.
using kv_storage::tier_candidate;
static_assert(tier_candidate(1, false, 0, false, 256) && tier_candidate(1, false, 0, false, 64));
static_assert(!tier_candidate(1, false, 0, false, 512), "512-wide heads stay whole on the device");
static_assert(!tier_candidate(2, false, 0, false, 64) && !tier_candidate(1, true, 0, false, 64) &&
              !tier_candidate(1, false, 8, false, 64) && !tier_candidate(1, false, 0, true, 64));

plan::MemorySizeCalculator nvfp4() {
  plan::MemorySizeCalculator s;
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
  const plan::MemorySizeCalculator shape = nvfp4();
  const int fit = most_fit();  // the elastic fit's split: 108 here

  {
    plan::MemorySizeCalculator qsa;
    qsa.qsa_layers = 1;
    qsa.qsa_keep = 8;
    qsa.qsa_group = 128;
    qsa.qsa_group_bytes = 32768;
    qsa.qsa_host = plan::MemorySizeCalculator::QsaHost::on;
    check(plan::qsa_prior_row_bytes(qsa, 2048, 2048) == 4 * qsa.qsa_group_bytes,
          "forced QSA hosting with full device positions retains eight of sixteen groups");
    qsa.qsa_host = plan::MemorySizeCalculator::QsaHost::off;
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

  // Heads wider than a cache in tiers takes (kv_storage::kTierHeadDimMost: an attention block's 512) stay whole on the
  // device, as the CUDA backend places them: such caches are no tierable rows and take no low-bit copy, and they are
  // no partner of a row size to a narrower cache (one head of 512 holds the bytes of two of 256).
  {
    flyx_state states[3]{};
    for (auto& state : states) {
      state.kind = FLYX_STATE_KV;
      state.layers = 1;
      state.n_kv = 1;
      state.head_dim = 512;
    }
    flyx_model_desc desc{};
    desc.n_states = 2;
    desc.states = states;
    flyx_load_estimate estimate{};
    const auto wide = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "pageable_kv=off");
    check(wide.tiered_rows.empty() && wide.states == 0 && wide.copy_bytes == 0,
          "caches of 512-wide heads are not in tiers and have no low-bit copy");
    states[2].n_kv = 2;
    states[2].head_dim = 256;
    desc.n_states = 3;
    const auto mixed = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "pageable_kv=off");
    check(mixed.tiered_rows.empty() && mixed.states == 0,
          "a cache alone of its row size among the tierable ones stays on the device beside 512-wide ones");
    states[0] = states[1] = states[2];
    const auto narrow = plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "pageable_kv=off");
    check(narrow.tiered_rows.size() == 3 && narrow.states == 3,
          "three caches of 256-wide heads are in tiers, each with its copy");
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
    plan::MemorySizeCalculator exact = shape;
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
    plan::MemorySizeCalculator no_cold = shape;
    no_cold.topk = 0;  // a round touching no cold expert: every split moves the same bytes at a short context
    const auto best = plan::joint_fit(no_cold, request(4096, 1), 0, 128, weights_at);
    check(best && best->experts == fit, "equal bytes keep the most experts");
    const auto x = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    const auto y = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    check(x && y && x->experts == y->experts, "the same inputs give the same split");
  }

  return flyx::test::finish("joint_fit_test");
}
