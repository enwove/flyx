// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a prompt pass's MoE layer sums binary16 down pairs (option moe_pairs_f16), and in which down format the
// kernel predicate (moe_down_pairs16) is then asked.  One decision for the layer's pass (layers.cpp moe_pairs16_view)
// and for the startup probe's moe_merge, so the probe times the sum the pass runs: k_moe_weighted_sum_vec4<true> on
// binary16 pairs, not the float32 pairs' kernel.  Host only (tests/backends/cuda/moe_pairs16_test.cpp).
#pragma once

#include <optional>

namespace flyx::cuda {

// A layer's down projection as its pass sees it: the resident experts' matrix (n_experts > 0), else the cold one.
struct DownPairsLayer {
  bool down_biases = false;       // a down bias keeps float32 pairs (the sum of binary16 pairs adds none)
  bool resident_down = false;     // the resident down matrix holds experts
  bool has_cold_down = false;     // a cold (mapped or archived) down matrix exists
  bool resident_nvfp4 = false;    // resident: NVFP4 weights
  bool resident_packed = false;   // resident: packed blocks of resident_dtype
  int resident_dtype = -1;
  bool resident_q8 = false;       // resident: 8-bit inputs
  bool cold_nvfp4 = false;
  bool cold_q8 = false;           // cold: Q8 blocks of cold_dtype
  int cold_dtype = -1;
};

// The format moe_down_pairs16 is asked about, where the layer's pass may write binary16 pairs: the option is on, it is
// a prompt pass (not a round) of more than max_rows rows, and the layer has no down biases.  The format is the layer's
// (its resident experts', else its cold ones'), not the path's.
struct DownPairsFormat {
  bool nvfp4 = false;
  int dtype = -1;
  bool q8 = false;
};

inline std::optional<DownPairsFormat> down_pairs_format(bool option_on, bool round, int rows, int max_rows,
                                                        const DownPairsLayer& l) {
  if (!option_on || round || rows <= max_rows || l.down_biases) return std::nullopt;
  const bool resident = l.resident_down || !l.has_cold_down;
  DownPairsFormat f;
  f.nvfp4 = resident ? l.resident_nvfp4 : l.cold_nvfp4;
  f.dtype = resident ? (l.resident_packed ? l.resident_dtype : -1) : (l.cold_q8 ? l.cold_dtype : -1);
  f.q8 = resident ? l.resident_packed && l.resident_q8 : l.cold_q8;
  return f;
}

}  // namespace flyx::cuda
