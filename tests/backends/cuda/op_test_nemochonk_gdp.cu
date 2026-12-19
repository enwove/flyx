// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's gated delta product (ABI 142 GDN updates) against ops/gdn/ref.h: its rounds, trees and folds, its gated
// norm, and its prefill on gdn_chunk's pseudo-rows.  Empty until the gated delta product's CUDA commits (the design's
// U2, C15 and C16).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_gdp_recur() { std::printf("gdp_recur\n"); }
void test_gdp_tree_fold() { std::printf("gdp_tree_fold\n"); }
void test_gdp_gated_norm() { std::printf("gdp_gated_norm\n"); }
void test_gdp_prefill() { std::printf("gdp_prefill\n"); }
void test_gdp_chunk_extreme() { std::printf("gdp_chunk_extreme\n"); }

}  // namespace flyx::optest
