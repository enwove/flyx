// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's attention (ABI 142 DSA indexer, one K/V head of 256) against ops/qsa/ref.h and ops/attention: the dense
// MQA at head dim 256, the DSA key write and scores, the token selection, and the selected attention.  Empty until the
// DSA CUDA commit (the design's U3, C17).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_attention_mqa256() { std::printf("attention_mqa256\n"); }
void test_dsa_index() { std::printf("dsa_index\n"); }
void test_dsa_select() { std::printf("dsa_select\n"); }
void test_dsa_attention() { std::printf("dsa_attention\n"); }

}  // namespace flyx::optest
