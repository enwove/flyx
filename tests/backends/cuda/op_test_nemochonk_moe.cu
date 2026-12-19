// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's FFNs (ABI 142 FLYX_ACT_F32, router bias on the logits, squared ReLU, latent experts) against
// ops/activation/ref.h and ops/moe/ref.h.  Empty until their CUDA commits (the design's U4, C18 and C19).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_linear_f32_act() { std::printf("linear_f32_act\n"); }
void test_moe_route_logit_bias() { std::printf("moe_route_logit_bias\n"); }
void test_relu2() { std::printf("relu2\n"); }
void test_mlp_relu2() { std::printf("mlp_relu2\n"); }
void test_relu2_experts() { std::printf("relu2_experts\n"); }
void test_moe_latent() { std::printf("moe_latent\n"); }

}  // namespace flyx::optest
