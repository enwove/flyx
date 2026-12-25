// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pointwise activations.
#pragma once

#include <algorithm>
#include <cmath>

#include "flyx/backend_types.h"

namespace flyx::ops {

inline double silu(double v) { return v / (1.0 + std::exp(-v)); }
inline double sigmoid(double v) { return 1.0 / (1.0 + std::exp(-v)); }
inline double softplus(double v) { return v > 20 ? v : std::log1p(std::exp(v)); }
inline double softcap(double v, double cap) { return cap > 0.0 ? cap * std::tanh(v / cap) : v; }
// SiTU gated activation (Inkling-2): beta * tanh(gate / beta) * sigmoid(gate) * (lb * tanh(up / lb)).
inline double situ(double gate, double up, double beta, double linear_beta) {
  const double act = beta * std::tanh(gate / beta) * sigmoid(gate);
  const double lin = linear_beta > 0.0 ? linear_beta * std::tanh(up / linear_beta) : up;
  return act * lin;
}

// gpt-oss's expert activation (flyx_moe_act FLYX_MOE_SWIGLU_OAI): g = min(gate, limit), u = clamp(up, -limit,
// limit), (u + 1) * g * sigmoid(alpha * g).  A NaN gate or up stays NaN here (std::min and std::clamp, as HF's
// torch.clamp); the CUDA kernels clamp with fminf and fmaxf, as llama.cpp's kernel does, so a NaN input gives a finite
// value there (docs/design/numerics.md, moe_act_rows).  NaN inputs are outside the op tests.
inline double swiglu_oai(double gate, double up, double alpha, double limit) {
  const double g = std::min(gate, limit), u = std::clamp(up, -limit, limit);
  return (u + 1.0) * g * sigmoid(alpha * g);
}

// Exact Gaussian Error Linear Unit (PyTorch nn.GELU(approximate='none')).
inline double gelu(double v) { return 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752440)); }

// Tanh-approximated GELU (PyTorch nn.GELU(approximate='tanh') / gelu_pytorch_tanh).
inline double gelu_tanh(double v) {
  constexpr double kSqrt2OverPi = 0.79788456080286535588;
  return 0.5 * v * (1.0 + std::tanh(kSqrt2OverPi * (v + 0.044715 * v * v * v)));
}

// Squared ReLU, a gateless expert's or MLP's activation (flyx_moe_act FLYX_MOE_RELU2; it reads the up rows alone).
// limit 0 (act_limit 0, Nemotron-H's): relu(v)^2.  A limit above 0 (NemoChonk's) clamps it smoothly:
// (limit tanh(max(v, 0) / limit))^2, 0 for v <= 0, about v^2 for small v, at most limit^2.  A NaN input stays NaN in
// both (std::max(v, 0.0) is v then, as numpy's maximum keeps the NaN).
inline double relu2(double v, double limit = 0.0) {
  if (limit == 0.0) return v < 0.0 ? 0.0 : v * v;
  const double t = limit * std::tanh(std::max(v, 0.0) / limit);
  return t * t;
}

inline double quick_gelu(double v) { return v * sigmoid(1.702 * v); }

inline double vact(double v, int kind) {
  switch (kind) {
    case FLYX_VACT_GELU_TANH: return gelu_tanh(v);
    case FLYX_VACT_GELU: return gelu(v);
    case FLYX_VACT_SILU: return silu(v);
    case FLYX_VACT_QUICK_GELU: return quick_gelu(v);
    default: return v;
  }
}

// An MLP block's gate activation (flyx_mlp_block.act, a flyx_moe_act): GELU's tanh form for FLYX_MOE_GELU_TANH, else
// SiLU (FLYX_MOE_SWIGLU; the backends refuse SiTU and SWIGLU_OAI on an MLP block, and FLYX_MOE_RELU2 has no gate: its
// block is down(relu2(up(h)))).  The block's output is glu_act(gate) up.
inline double glu_act(int act, double gate) { return act == FLYX_MOE_GELU_TANH ? gelu_tanh(gate) : silu(gate); }

}  // namespace flyx::ops
