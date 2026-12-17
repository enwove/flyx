// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Draft-only routed experts in a 4-bit block type (BackendOptions::draft_experts).  An MTP layer's experts are read
// only by drafts, which the target verifies, so holding them in fewer bits changes how many drafts are accepted and
// never a token (gate 4).  The backend then works from a description whose views of those experts say the new type:
// the offload plan, the load estimates and bind split, size and upload them as if the file held it, so a load that
// sheds target experts for the drafter sheds fewer.  The file's bytes stay where they are (its mapping); the new blocks
// live in host memory only until bind has copied them (to the GPU, and to the offload's own host pages, which the
// estimate's host bytes count): open_model then releases them.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "backends/cuda/backend.h"

namespace flyx::cuda {

// While it lives, its views stand for the file's in the experts' fingerprints (hold_view_source): it must outlive
// every fingerprint taken through them, which a model keeping it (flyx_bmodel::draft_experts) ensures.
struct DraftExperts {
  DraftExperts() = default;
  DraftExperts(const DraftExperts&) = delete;
  DraftExperts& operator=(const DraftExperts&) = delete;
  ~DraftExperts();
  flyx_model_desc desc{};                   // the description to load: weights below, the rest the file's
  std::vector<flyx_weight> weights;         // desc.weights
  std::vector<flyx_tensor_view> views;      // the requantized weights' views (weights[i].t points here)
  std::vector<std::vector<uint8_t>> bytes;  // their blocks; empty for an estimate's (sized only)
  int dtype = 0;                            // the block type they hold
  int tensors = 0;
  uint64_t file_bytes = 0, held_bytes = 0;  // those tensors as stored and as held
  // After bind, which copied the blocks and reads none later: frees them and clears the views' data (a read would
  // fail as a missing payload, never read freed memory); the views and their fingerprints stay.  The bytes freed.
  uint64_t release_blocks();
};

// draft_experts=auto's type where the load sheds target experts: Q4_K drafted faster than IQ4_XS on both of unsloth's
// Qwen4-35B-A3B UD files on a 16 GB card (docs/server.md, draft_experts), and re-quantizes in half the time.
inline constexpr int kDraftExpertsAutoType = FLYX_DT_GGML_Q4_K;

// The block type draft-only experts are held in under o (0: as stored): draft_experts=q4_k|iq4_xs names one, exact
// none, and auto the measured choice (BackendOptions::draft_experts) where the load sheds target experts
// (sheds_experts: the device short of room for the raw weights and 2 GiB beside them), else as stored.
int draft_expert_dtype(const flyx_model_desc& d, const BackendOptions& o, bool sheds_experts);

// The weights only an MTP layer's MoE block reads (its routed experts) that draft_expert_dtype would hold in fewer
// bits than stored.
std::vector<int> draft_expert_weights(const flyx_model_desc& d, int dtype);

// Row values of a GGML block type as float: the float64 reference's (ops/dtype/ggml.h) rounded once, the K-quants'
// and Q8_0's a block at a time.
void decode_row(int dtype, const uint8_t* row, size_t K, float* out);

// src's rows (a GGML block type) as blocks of dtype (ops::quantize_supported) at out, on up to `threads` threads.  The
// rows are shared out by a counter, so a thread that fails to start leaves its share to the others and the calling
// thread, and a row's blocks depend on its values alone: the same bits on any number of threads.  An error in any
// row is rethrown here after every thread has joined.
void requantize(const flyx_tensor_view& src, int dtype, uint8_t* out, size_t threads);

// *out (a fresh one) for d under o when it has such weights (false: none, *out untouched).  fill: quantize them (an open);
// without, the views only size them (an estimate: their data is still the file's and never read as the new type).
bool draft_experts(const flyx_model_desc& d, const BackendOptions& o, bool sheds_experts, bool fill,
                   DraftExperts* out);

}  // namespace flyx::cuda
