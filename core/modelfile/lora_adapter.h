// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the readers of a LoRA adapter share (peft_dir.cpp, packed_lora.cpp): which of the model's linears a module's
// name stands for, the ranks and scales the engine runs, and the companion the adapter's tensors make.  They throw
// std::runtime_error with the reason where an adapter holds what the engine cannot run.
#pragma once

#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/modelfile.h"

namespace flyx::modelfile {

constexpr int kMaxLoraRank = 4096;
// Whether a float32 holds a scale: one of 0 adds nothing.
bool usable_scale(double scale);

// A linear an adapter sits beside, as a .flyx file names it.
struct AdaptedLinear {
  int layer = -1;      // -1: the head
  std::string linear;  // "attn.q", "gdn.qkv", "moe.gate", ..., "head"
  bool expert_stack() const { return linear.starts_with("moe."); }
  std::string place() const { return layer < 0 ? linear : "L" + std::to_string(layer) + "." + linear; }
};
// The linear of a module of the Hugging Face model; `name` is what the file calls the tensor or the module, and says
// what it is where the engine adapts none there.
//   base_model.model.model.layers.3.self_attn.q_proj                      (Qwen3, Llama)
//   base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv (Qwen3.5 / 3.8)
//   language_model.layers.3.attn.wq_du, ...mlp.experts.w1                  (Inkling-2 as Tinker names its linears)
//   base_model.model.lm_head, language_model.lm_head                       (the head)
AdaptedLinear adapted_linear(std::string_view module, const std::string& name);

// The linears an adapter was read for.
struct AdaptedLinears {
  struct Module {
    int rank = 0;
    int rank8 = 0;  // of its 8-bit part, beside a 4-bit one
    double scale = 0.0;
  };
  std::map<std::string, Module> modules;  // by place
  std::set<std::string> kinds;            // "attn.q", "head", ...
  int layers = 0;                         // one past the last decoder layer
  int min_rank = 0, max_rank = 0;         // both parts together

  void add(const AdaptedLinear& at, const Module& m);
  // Writes the header of the companion `out`: `lora` (the adapter's own rank and scale) with these linears, each one's
  // rank and scale too where `each`, and where it came from.
  void describe(nlohmann::json lora, bool each, nlohmann::json source, ModelFile::Contents* out) const;
};

// An integer of [lo, hi]; false for anything else.
template <class Json>
bool read_bounded_int(const Json& v, int64_t lo, int64_t hi, int64_t* out) {
  if (!v.is_number_integer()) return false;
  if (v.is_number_unsigned() && v.template get<uint64_t>() > uint64_t(INT64_MAX)) return false;
  *out = v.template get<int64_t>();
  return lo <= *out && *out <= hi;
}
// A safetensors header's tensor: its dtype's name and its shape.
std::string dtype_name(const nlohmann::json& entry);
std::vector<int64_t> tensor_shape(const nlohmann::json& entry);

// A string of a file as an error message or a listing shows it: at most its first 117 bytes and "...", cut between
// two UTF-8 characters (JSON's strings are UTF-8: a character cut in two would not dump).
std::string shown(const std::string& s);
std::string shown(const std::vector<int64_t>& shape);  // "[8, 64]"

// Runs `read`; a refusal in it says what was being read first.
template <class Read>
auto reading(const std::string& what, Read&& read) {
  try {
    return read();
  } catch (const std::exception& e) {
    throw std::runtime_error(what + ": " + e.what());
  }
}

}  // namespace flyx::modelfile
