// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a prompt pass's MoE layer sums binary16 down pairs and in which down format the kernel predicate is asked
// (backends/cuda/runtime/moe_pairs16.h): shared by the pass (layers.cpp) and the startup probe's moe_merge.
#include "backends/cuda/runtime/moe_pairs16.h"
#include "tests/common/check.h"

namespace {

using flyx::cuda::down_pairs_format;
using flyx::cuda::DownPairsLayer;
using flyx::test::check;

constexpr int kRound = 16;  // FLYX_MAX_ROWS
constexpr int kQ8Dtype = 8;
constexpr int kOtherDtype = 12;

DownPairsLayer resident_nvfp4() {
  DownPairsLayer l;
  l.resident_down = true;
  l.resident_nvfp4 = true;
  return l;
}

DownPairsLayer resident_q8() {
  DownPairsLayer l;
  l.resident_down = true;
  l.resident_packed = true;
  l.resident_dtype = kQ8Dtype;
  l.resident_q8 = true;
  return l;
}

void only_a_prompt_pass_with_the_option_and_no_down_biases() {
  const auto l = resident_nvfp4();
  check(down_pairs_format(true, false, 4096, kRound, l).has_value(), "a prompt pass of 4096 rows asks");
  check(down_pairs_format(true, false, kRound + 1, kRound, l).has_value(), "17 rows is a prompt pass");
  check(!down_pairs_format(true, false, kRound, kRound, l), "16 rows is a round's width: float32 pairs");
  check(!down_pairs_format(true, true, 4096, kRound, l), "a round keeps float32 pairs");
  check(!down_pairs_format(false, false, 4096, kRound, l), "option moe_pairs_f16 off keeps float32 pairs");
  auto biased = l;
  biased.down_biases = true;
  check(!down_pairs_format(true, false, 4096, kRound, biased), "a layer with down biases keeps float32 pairs");
}

void the_format_is_the_resident_experts() {
  auto f = down_pairs_format(true, false, 512, kRound, resident_nvfp4());
  check(f && f->nvfp4 && f->dtype == -1 && !f->q8, "resident NVFP4 experts: nvfp4, no block dtype");
  f = down_pairs_format(true, false, 512, kRound, resident_q8());
  check(f && !f->nvfp4 && f->dtype == kQ8Dtype && f->q8, "resident Q8_0 blocks with 8-bit inputs");
  auto packed_f32_inputs = resident_q8();
  packed_f32_inputs.resident_q8 = false;
  f = down_pairs_format(true, false, 512, kRound, packed_f32_inputs);
  check(f && f->dtype == kQ8Dtype && !f->q8, "packed blocks without 8-bit inputs keep their dtype, q8 false");
  DownPairsLayer unpacked;
  unpacked.resident_down = true;
  unpacked.resident_dtype = kOtherDtype;
  unpacked.resident_q8 = true;  // only meaningful for packed blocks
  f = down_pairs_format(true, false, 512, kRound, unpacked);
  check(f && f->dtype == -1 && !f->q8, "an unpacked matrix has no block dtype and no q8");
}

void a_layer_without_resident_down_experts_takes_the_cold_format() {
  DownPairsLayer l = resident_nvfp4();  // its resident matrix is not what the pass runs
  l.resident_down = false;
  l.has_cold_down = true;
  l.cold_nvfp4 = false;
  l.cold_q8 = true;
  l.cold_dtype = kQ8Dtype;
  auto f = down_pairs_format(true, false, 512, kRound, l);
  check(f && !f->nvfp4 && f->dtype == kQ8Dtype && f->q8, "no resident down experts: the cold Q8 format");
  l.cold_q8 = false;
  l.cold_nvfp4 = true;
  f = down_pairs_format(true, false, 512, kRound, l);
  check(f && f->nvfp4 && f->dtype == -1 && !f->q8, "no resident down experts: the cold NVFP4 format");
  l.resident_down = true;  // resident experts win over a cold matrix beside them
  l.resident_nvfp4 = true;
  l.cold_nvfp4 = false;
  l.cold_q8 = true;
  f = down_pairs_format(true, false, 512, kRound, l);
  check(f && f->nvfp4 && !f->q8, "resident down experts: the resident format, not the cold one");
}

void no_cold_matrix_means_resident() {
  DownPairsLayer l;
  l.resident_nvfp4 = true;  // n_experts == 0 and no cold matrix: the resident matrix is all there is
  const auto f = down_pairs_format(true, false, 512, kRound, l);
  check(f && f->nvfp4, "no cold matrix: the resident format");
}

}  // namespace

int main() {
  only_a_prompt_pass_with_the_option_and_no_down_biases();
  the_format_is_the_resident_experts();
  a_layer_without_resident_down_experts_takes_the_cold_format();
  no_cold_matrix_means_resident();
  return flyx::test::finish("moe_pairs16_test");
}
