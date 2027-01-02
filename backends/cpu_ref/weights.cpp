// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What cpu_ref computes with for each weight: its values in float64, as the CUDA backend holds them once it has loaded
// them (a stack of several formats in one of them, a vision linear quantized), and how a linear rounds its inputs.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backends/common/target_stacks.h"
#include "backends/cpu_ref/model.h"
#include "core/interfaces/target_blocks.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
namespace {

using Values = std::vector<double>;

bool is_float(int dtype) {
  return dtype == FLYX_DT_BF16 || dtype == FLYX_DT_F16 || dtype == FLYX_DT_F32 || dtype == FLYX_DT_F64 ||
         dtype == FLYX_DT_F8E4M3;  // a GGUF's FP8 matrices, their scale apart
}
bool is_nvfp4(int dtype) { return dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4; }

// How a load holds a matrix in another format than the file's.
struct Hold {
  enum class As { kBf16, kQ8, kNvfp4 } as = As::kBf16;
  bool from_bf16 = true;  // quantized from its bf16 values; else from its float32 ones
  Inputs inputs = Inputs::kExact;
};

void round_to_bf16(Values* values) {
  for (double& x : *values) x = ops::round_bf16(x);
}

// The [N, K] values as `hold` holds them, in groups of 32 (Q8_0) or 64 (NVFP4); a row's last one is filled with zeros.
void hold_as(const Hold& hold, int N, int K, Values* values) {
  if (hold.from_bf16 || hold.as == Hold::As::kBf16) round_to_bf16(values);
  if (hold.as == Hold::As::kBf16) return;
  const bool q8 = hold.as == Hold::As::kQ8;
  const int group = q8 ? 32 : 64, padded = (K + group - 1) / group * group;
  std::vector<float> row(static_cast<size_t>(K));
  std::vector<uint8_t> codes(static_cast<size_t>(padded)), fp8_scales(static_cast<size_t>(padded / 16));
  std::vector<uint16_t> half_scales(static_cast<size_t>(padded / 32));
  for (int r = 0; r < N; ++r) {
    double* out = values->data() + size_t(r) * size_t(K);
    for (int k = 0; k < K; ++k) row[size_t(k)] = static_cast<float>(out[k]);
    if (q8) {
      ops::quantize_row_q8_0(row.data(), K, padded, codes.data(), half_scales.data());
      for (int k = 0; k < K; ++k)
        out[k] = ops::ggml::half(half_scales[size_t(k / 32)]) * double(static_cast<int8_t>(codes[size_t(k)]));
      continue;
    }
    float row_scale = 1.f;
    ops::quantize_row_nvfp4(row.data(), K, padded, codes.data(), fp8_scales.data(), &row_scale);
    for (int k = 0; k < K; ++k) {
      const uint8_t two = codes[size_t(k / 2)];
      out[k] = ops::e2m1_to_double(k & 1 ? two >> 4 : two & 0xF) * ops::e4m3_to_double(fp8_scales[size_t(k / 16)]) *
               double(row_scale);
    }
  }
}

// A matrix's or an expert stack's scale: one of the whole tensor, or one an expert.
void apply_scale(const flyx_tensor_view& t, const flyx_tensor_view& scale, Values* values) {
  const int64_t n = scale.shape[0];
  if (n != 1 && (t.ndim != 3 || n != t.shape[0])) return;
  const size_t each = values->size() / size_t(n);
  for (size_t e = 0; e < size_t(n); ++e) {
    const double g = ops::load(&scale, e);
    for (size_t j = 0; j < each; ++j) (*values)[e * each + j] *= g;
  }
}

// How a linear of `w`, held as the file has it, rounds its inputs.
Inputs inputs_of(const flyx_weight& w) {
  if (is_nvfp4(w.t->dtype)) return w.activations == FLYX_ACT_NVFP4_BF16 ? Inputs::kNvfp4Bf16 : Inputs::kBf16;
  if (!flyx_block_values(w.t->dtype)) return Inputs::kExact;
  switch (w.activations) {
    case FLYX_ACT_Q8: return Inputs::kQ8;
    case FLYX_ACT_BF16: return Inputs::kBf16;  // an MXFP4 weight's, asked for
    case FLYX_ACT_MXFP8: return Inputs::kMxfp8;
    case FLYX_ACT_MXFP8_Q8: return Inputs::kMxfp8Q8;
    default: return Inputs::kBinary16;
  }
}

class WeightReader {
 public:
  WeightReader(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m)
      : desc_(desc), options_(options), m_(*m) {
    for (int i = 0; i < desc.n_blocks; ++i) note_block(desc.blocks[i]);
    const std::vector<char> drafting = interfaces::drafter_layer_blocks(desc);
    // A drafter's layers' weights stay exact: the MTP layer's and Gemma 4's assistant's.
    for (int i = 0; i < desc.n_blocks; ++i)
      if (!drafting[size_t(i)])
        for_each_target_stack(desc.blocks[i], [&](std::initializer_list<int> members) { note_stack(members); });
    if (m->i8_block_passes) note_i8_blocks();
  }

  void read_all() {
    m_.W.assign(size_t(desc_.n_weights), nullptr);
    m_.inputs.assign(size_t(desc_.n_weights), Inputs::kExact);
    for (int i = 0; i < desc_.n_weights; ++i) read(i);
  }

 private:
  bool is_matrix(int w) const {
    return w >= 0 && w < desc_.n_weights && desc_.weights[w].t && desc_.weights[w].t->ndim == 2;
  }

  void note_block(const flyx_block& b) {
    if (b.kind == FLYX_BLOCK_PLE) lookup_tables_.insert(b.ple.table);
    // The vision stem's matrices that the CUDA backend reads as float32: patch embedding and position table.
    if (b.kind == FLYX_BLOCK_VISION_STEM)
      kept_f32_.insert({b.vision_stem.patch_w, b.vision_stem.patch_w2, b.vision_stem.pos_w});
    if (b.kind == FLYX_BLOCK_VIT_ATTN)
      for (const int w : {b.vit_attn.qkv, b.vit_attn.q, b.vit_attn.k, b.vit_attn.v, b.vit_attn.o})
        note_vision(w, false);
    if (b.kind == FLYX_BLOCK_VIT_MLP)
      for (const int w : {b.vit_mlp.fc1, b.vit_mlp.gate, b.vit_mlp.fc2}) note_vision(w, false);
    if (b.kind == FLYX_BLOCK_VISION_MERGE) {
      const flyx_vision_merge_block& v = b.vision_merge;
      for (const int w : {v.fc1, v.fc2, v.fc2_out > 0 ? v.fc3 : -1}) note_vision(w, v.exact_weights != 0);
    }
  }

  // A vision linear that the file has in floats is quantized at load as vision_quant asks, but a merge block's that
  // holds its own exact.  Held exact, it is bf16, as the CUDA backend's exact path holds it.
  void note_vision(int w, bool exact) {
    if (!is_matrix(w) || !is_float(desc_.weights[w].t->dtype)) return;
    Hold hold;
    if (!exact && options_.vision_quant == FLYX_VISION_QUANT_Q8) hold = {Hold::As::kQ8, false, Inputs::kQ8};
    if (!exact && options_.vision_quant == FLYX_VISION_QUANT_NVFP4) hold = {Hold::As::kNvfp4, false, Inputs::kBf16};
    holds_.emplace(w, hold);
  }

  // The CUDA backend's WeightLoader::lin_stack holds a target's stack (backends/common/target_stacks.h) of several
  // formats in the format of most of its weights and quantizes the others into it at load: Q8_0 from their bf16 values
  // beside GGML blocks (taking the stack's 8-bit or binary16 inputs), NVFP4 planes of their own rows' scales beside
  // NVFP4 ones (bf16 inputs, NVFP4 in long passes as the model's NVFP4 weights take them), all of it bf16 beside
  // floats.
  void note_stack(std::initializer_list<int> members) {
    std::vector<int> ws;  // those the block has (Gemma 4's attention, its v k's projection: q|k)
    for (const int w : members)
      if (w >= 0) ws.push_back(w);
    if (!std::all_of(ws.begin(), ws.end(), [&](int w) { return is_matrix(w); })) return;
    const StackForm form = stack_form(desc_, ws);
    const auto kept = [&](int w) { return weight_form(desc_.weights[w]) == form; };
    const auto first = std::find_if(ws.begin(), ws.end(), kept);
    if (std::all_of(ws.begin(), ws.end(), kept)) return;
    Hold hold;
    if (form == StackForm::blocks)
      hold = {Hold::As::kQ8, true, desc_.weights[*first].activations == FLYX_ACT_Q8 ? Inputs::kQ8 : Inputs::kBinary16};
    if (form == StackForm::fp4)
      hold = {Hold::As::kNvfp4, true, takes_nvfp4_inputs(desc_, ws) ? Inputs::kNvfp4Bf16 : Inputs::kBf16};
    for (const int w : ws)
      if (form == StackForm::dense || !kept(w)) holds_[w] = hold;
  }

  // Option i8_block: the k- and i-quants whose prompt passes the CUDA backend's int8 GEMM takes, a stack whole or not.
  void note_i8_blocks() {
    for (int i = 0; i < desc_.n_weights; ++i)
      if (const flyx_weight& w = desc_.weights[i]; is_matrix(i) && w.activations == FLYX_ACT_Q8 &&
                                                   flyx_block_values(w.t->dtype) == 256 && w.t->shape[1] % 256 == 0)
        i8_block_.insert(i);
    for (int i = 0; i < desc_.n_blocks; ++i)
      for_each_target_stack(desc_.blocks[i], [&](std::initializer_list<int> members) {
        if (!std::all_of(members.begin(), members.end(), [&](int w) { return w < 0 || i8_block_.count(w); }))
          for (const int w : members) i8_block_.erase(w);
      });
  }

  void read(int i) {
    const flyx_weight& w = desc_.weights[i];
    if (!w.t) throw std::runtime_error("weight " + std::to_string(i) + " has no tensor");
    const int dtype = w.t->dtype;
    if (lookup_tables_.count(i)) {
      read_lookup_table(i, w);
    } else if (flyx_dtype_is_lora_packed(dtype)) {
      keep(i, ops::dequant_lora_packed(w.t));
      m_.packed_lora.insert(i);
    } else if (is_float(dtype) || is_nvfp4(dtype) || flyx_block_values(dtype)) {
      keep(i, values_of(i, w));
      if (i8_block_.count(i))
        m_.i8_block[i] = own(i, ops::i8_block_weights(dtype, static_cast<const uint8_t*>(w.t->data),
                                                      int(w.t->shape[0]), int(w.t->shape[1])));
    } else {
      m_.W[size_t(i)] = w.t;  // integers: read as they are
    }
  }

  // Only the rows a pass selects are decoded.
  void read_lookup_table(int i, const flyx_weight& w) {
    PackedRows::Options rows{};
    rows.io_threads = 0;  // a page is read where it is asked for
    m_.packed[i] = std::make_unique<PackedRows>(*w.t, options_.ple_placement, options_.ple_hot_bytes,
                                                options_.ple_host_room, rows);
    if (w.t->dtype == FLYX_DT_F8E4M3 && w.scale2) m_.packed_scale[i] = ops::load(w.scale2, 0);
    m_.W[size_t(i)] = w.t;
  }

  Values values_of(int i, const flyx_weight& w) {
    const bool scales_apart = w.t->dtype == FLYX_DT_NVFP4;  // GGML's holds them in its blocks
    if (scales_apart && (!w.scale || !w.scale2))
      throw std::runtime_error(std::string(w.t->name) + ": NVFP4 without its scales");
    Values values = scales_apart ? ops::dequant_nvfp4(w.t, w.scale, w.scale2) : ops::to_vec(w.t);
    if (!scales_apart && w.scale2) apply_scale(*w.t, *w.scale2, &values);
    m_.inputs[size_t(i)] = inputs_of(w);
    if (const auto hold = holds_.find(i); hold != holds_.end()) {
      const int N = int(w.t->shape[0]), K = int(w.t->shape[1]);
      if (hold->second.from_bf16 && ((hold->second.as == Hold::As::kQ8 && K % 32) ||
                                     (hold->second.as == Hold::As::kNvfp4 && K % 64)))
        throw std::runtime_error(std::string(w.t->name) + ": a stack member its stack's groups do not divide");
      hold_as(hold->second, N, K, &values);
      m_.inputs[size_t(i)] = hold->second.inputs;
    } else if (w.t->dtype == FLYX_DT_F8E4M3 && w.t->ndim == 2 && !kept_f32_.count(i)) {
      // An F8_E4M3 matrix is held as bf16 there, each value times its scale rounded once.  An expert stack keeps its
      // codes exact in bf16, its scale applied after the float32 product (moe_bf16.cu).
      round_to_bf16(&values);
    }
    return values;
  }

  // Weight i's tensor in the model: these values, in float64.
  void keep(int i, Values values) { m_.W[size_t(i)] = own(i, std::move(values)); }

  // A tensor as weight i's, of these values.
  const flyx_tensor_view* own(int i, Values values) {
    auto data = std::make_unique<Values>(std::move(values));
    auto view = std::make_unique<flyx_tensor_view>(*desc_.weights[i].t);
    view->dtype = FLYX_DT_F64;
    view->data = data->data();
    view->nbytes = data->size() * sizeof(double);
    m_.owned.push_back(std::move(data));
    m_.owned_views.push_back(std::move(view));
    return m_.owned_views.back().get();
  }

  const flyx_model_desc& desc_;
  const flyx_open_options& options_;
  RefModel& m_;
  std::unordered_set<int> lookup_tables_, kept_f32_, i8_block_;
  std::unordered_map<int, Hold> holds_;
};

}  // namespace

void read_weights(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m) {
  WeightReader(desc, options, m).read_all();
}

}  // namespace flyx::backends::cpu_ref
