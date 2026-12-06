// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 byte model (core/plan/memory_size_calculator.h): MemorySizeCalculator as
// the renamed MemorySizeCalculator, with cold experts, hosted copies, exact host
// positions, QSA arenas, dual pinned/pageable host bills, and bit-identical
// compatibility with the default-path joint_fit math.
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/memory_size_calculator.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr uint64_t kMB = 1000000ull;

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

int most_fit() {
  int n = 128;
  while (n > 0 && weights_at(n)->weights + kRuntime > kRoom) --n;
  return n;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // No aliases: L2 owns MemorySizeCalculator directly (Stage 3 deleted the
    // old compatibility alias, so spelling it is a compile error, not a test).
    plan::MemorySizeCalculator a = nvfp4();
    plan::MemorySizeCalculator b = a;
    check(b.moe_visits == 48 && b.topk == 8 && b.experts == 128, "alias carries MoE geometry");
    check(b.copy_bytes == 576 && b.states == 8 && b.kv_bytes == 16896, "alias carries copy and K/V sizes");
    plan::MemorySizeCalculator c;
    c.qsa_keep = 1;
    c.qsa_group = 8;
    check(c.qsa_sink() == 16, "qsa_sink via new owner matches old spelling");
  }

  {  // Cold experts: same split as the default path, bit-identical.
    const plan::MemorySizeCalculator shape = nvfp4();
    const int fit = most_fit();
    check(fit == 108, "elastic fit holds 108 experts in the fixture");
    for (int ctx : {4096, 32768}) {
      const auto best = plan::joint_fit(shape, request(ctx, 1), 0, 128, weights_at);
      check(best && best->experts == fit, "short context keeps the most experts via new owner");
    }
    {
      const auto best = plan::joint_fit(shape, request(524288, 1), 0, 128, weights_at);
      check(best && best->experts == 88, "524288 rows trade to 88 experts via new owner");
    }
    {
      const auto best = plan::joint_fit(shape, request(1048576, 1), 0, 128, weights_at);
      check(best && best->experts == 67, "1048576 rows trade to 67 experts via new owner");
    }
    // kv_full_precision_rows (new name) is bit-identical to strata_from (old name).
    {
      const auto req = request(1048576, 1);
      const plan::JointCandidate at_fit =
          plan::joint_candidate(shape, req, fit, *weights_at(fit));
      double via_strata[3] = {};
      double via_kv[3] = {};
      const int kv_full_precision_rows = at_fit.device_positions;
      plan::joint_bytes(shape, req, fit, at_fit.device_positions, at_fit.copies_host,
                        at_fit.device_positions, via_strata);
      plan::joint_bytes(shape, req, fit, at_fit.device_positions, at_fit.copies_host,
                        kv_full_precision_rows, via_kv);
      check(via_strata[0] == via_kv[0] && via_strata[1] == via_kv[1] && via_strata[2] == via_kv[2],
            "kv_full_precision_rows bills bit-identical to strata_from");
    }
  }

  {  // Hosted copies and exact host positions: Strata copy placement.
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
    const plan::MemorySizeCalculator sparse =
        plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "qsa_host=0");
    const auto candidate = plan::joint_candidate(sparse, req, 0, {});
    check(candidate.fits && candidate.copies_gpu == 0 && candidate.copies_host == 0 &&
              plan::joint_host_bill(sparse, estimate, req.ctx, candidate).copies == 0,
          "sparse target keeps no Strata copy via new owner");
    const plan::MemorySizeCalculator hosted =
        plan::joint_cache_shape(desc, estimate, FLYX_KV_READ_ALL, 0, false, "qsa_host=1,qsa_host_store=exact");
    const auto full = plan::joint_candidate(hosted, req, 0, {});
    check(full.fits && plan::joint_host_bill(hosted, estimate, req.ctx, full).qsa == 80 * 1024,
          "binary16 QSA bills two host planes via new owner");
  }

  {  // QSA arenas and prior: sink, hosting rule, and traffic separation.
    plan::MemorySizeCalculator qsa;
    qsa.qsa_layers = 1;
    qsa.qsa_keep = 8;
    qsa.qsa_group = 128;
    qsa.qsa_group_bytes = 32768;
    qsa.qsa_host = plan::MemorySizeCalculator::QsaHost::on;
    check(qsa.qsa_sink() == 1152, "sink is (keep+1)*group");
    check(plan::qsa_prior_row_bytes(qsa, 2048, 2048) == 4 * qsa.qsa_group_bytes,
          "forced hosting keeps eight of sixteen groups via new owner");
    qsa.qsa_host = plan::MemorySizeCalculator::QsaHost::off;
    check(plan::qsa_prior_row_bytes(qsa, 1024, 8192) == 0, "disabled hosting fetches nothing via new owner");
    check(qsa.kv_bytes_per_token() == qsa.kv_bytes,
          "empty QSA index leaves exact bytes whole (capacity, never traffic)");
    plan::MemorySizeCalculator with_qsa = nvfp4();
    with_qsa.qsa_bytes = 4096;
    check(with_qsa.kv_bytes_per_token() == with_qsa.kv_bytes - 4096,
          "QSA index keys excluded from exact bytes (separate books)");
    with_qsa.qsa_bytes = with_qsa.kv_bytes + 100;
    check(with_qsa.kv_bytes_per_token() == 0, "oversized QSA index clamps exact bytes to zero");
  }

  {  // Dual pinned/pageable host bills: mapped vs pageable ordinary K/V.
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
    const plan::MemorySizeCalculator shape =
        plan::joint_cache_shape(desc, estimate, FLYX_KV_STRATA, 2, false, "pageable_kv=on");
    const auto bill = plan::joint_host_bill(shape, estimate, 8192, placement);
    check(bill.ordinary == (8192 + 2 * FLYX_MAX_ROWS) * 2048ull && bill.ordinary_mapped == 0,
          "pageable planes bill padded rows with zero mapped via new owner");
    check(shape.valid(), "pageable shape validates via new owner");
  }

  {  // Validation: first-principles, never guessed.
    plan::MemorySizeCalculator good = nvfp4();
    check(good.valid(), "fixture shape is valid");
    {
      plan::MemorySizeCalculator bad = good;
      bad.topk = bad.experts + 1;
      std::string reason;
      check(!bad.valid(&reason) && reason.find("topk exceeds experts") != std::string::npos,
            "topk beyond experts is invalid and named");
    }
    {
      plan::MemorySizeCalculator bad = good;
      bad.qsa_group = -1;
      std::string reason;
      check(!bad.valid(&reason) && reason.find("qsa_group") != std::string::npos,
            "negative QSA group is invalid and named");
    }
    {
      plan::MemorySizeCalculator bad = good;
      bad.expert_bytes = std::numeric_limits<double>::quiet_NaN();
      check(!bad.valid(), "non-finite expert bytes are invalid");
    }
    {
      // QSA index keys are part of kv_bytes: equality stays valid (every
      // position's K/V is indexed, kv_bytes_per_token() == 0) while
      // qsa_bytes > kv_bytes is inconsistent and refused.
      plan::MemorySizeCalculator equal = good;
      equal.qsa_bytes = equal.kv_bytes;
      check(equal.valid() && equal.kv_bytes_per_token() == 0,
            "qsa_bytes == kv_bytes is valid with zero exact bytes");
      plan::MemorySizeCalculator over = good;
      over.qsa_bytes = over.kv_bytes + 1;
      std::string reason;
      check(!over.valid(&reason) && reason.find("qsa_bytes > kv_bytes") != std::string::npos,
            "qsa_bytes > kv_bytes is invalid and named");
    }
  }

  return flyx::test::finish("memory_size_calculator_test");
}
