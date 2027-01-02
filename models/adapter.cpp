// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/adapter.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "models/model.h"
#include "nlohmann/json.hpp"

namespace flyx::models {
namespace {

using nlohmann::json;
namespace sizing = interfaces::adapter_sizing;

constexpr flyx_lora kNoAdapter{-1, -1, 0, 1.f, -1, -1, 0, 0};

Adapter::Part read_part(const json& j) {
  return {j.at("rank").get<int>(), j.value("rank8", 0), j.at("scale").get<float>()};
}

// The file's own (ABI 43), which it names among the parts a reader must not ignore ("requires", .flyx format 2), so
// that a build that would read the target without it refuses the file instead.
Adapter read_own(const json& header) {
  const json required = header.value("requires", json::array());
  if (std::find(required.begin(), required.end(), "lora") == required.end())
    throw std::runtime_error("lora: adapters the file does not require (\"requires\": [\"lora\"], .flyx format 2), "
                             "which a build without them would read as the plain model: convert the file again");
  Adapter a;
  a.kind = Adapter::Kind::kOwn;
  a.whole = read_part(header.at("lora"));
  return a;
}

Adapter read_beside(const ModelFile& file, int companion) {
  const json& d = file.header().at("companions").at(size_t(companion)).at("lora");
  if (d.value("layout", "") != "hf") throw std::runtime_error("lora: an adapter in a row order other than hf's");
  Adapter a;
  a.kind = Adapter::Kind::kBeside;
  a.companion = companion;
  a.packed = d.value("packed", false);
  a.whole = read_part(d);
  if (d.contains("modules") && !d.at("modules").is_null())
    for (const auto& [linear, part] : d.at("modules").items()) a.parts.emplace(linear, read_part(part));
  return a;
}

}  // namespace

Adapter Adapter::find(const ModelFile& file) {
  const json& header = file.header();
  Adapter found;
  if (header.is_object() && header.contains("lora") && !header.at("lora").is_null()) found = read_own(header);
  for (int i = 0; i < file.companions(); ++i) {
    if (!is_companion(file, i)) continue;
    if (found.kind == Kind::kOwn)
      throw std::runtime_error("a LoRA adapter (--lora) beside a file with adapters of its own");
    if (found.kind == Kind::kBeside) throw std::runtime_error("more than one LoRA adapter (--lora): one is run");
    found = read_beside(file, i);
  }
  return found;
}

void Tables::adapt(int block, const std::string& prefix) {
  flyx_block& b = at(block);
  const int64_t experts = b.kind == FLYX_BLOCK_MOE ? b.moe.n_experts : 0;
  sizing::each_linear(b, [&](const char* name, flyx_lora& adapter, int64_t in, int64_t out) {
    const std::string linear = prefix + name;
    const int64_t rank = adapter_.part(linear).rank;
    std::vector<int64_t> lora_a{rank, in}, lora_b{out, rank};
    if (adapter_.packed) lora_b = {rank, out};
    if (experts) {  // a stack, whose experts share the side at the block's own width: gate's and up's a, down's b
      std::vector<int64_t>& each = &adapter == &b.moe.lora[2] ? lora_a : lora_b;
      each.insert(each.begin(), experts);
    }
    adapter = adapter_of(linear, std::move(lora_a), std::move(lora_b));
  });
  if (adapter_.kind == Adapter::Kind::kNone) return;
  // Hugging Face's rows, which the block says for the backend to read as it reads the weights: each head's gate rows
  // after its q rows, a key head's value heads side by side.
  if (b.kind == FLYX_BLOCK_ATTN && b.attn.gate != FLYX_GATE_NONE && b.attn.gate != FLYX_GATE_SEPARATE)
    b.attn.lora_gate = FLYX_GATE_PER_HEAD;
  if (b.kind == FLYX_BLOCK_GDN) b.gdn.lora_head_order = FLYX_GDN_HEADS_GROUPED;
}

flyx_lora Tables::adapter_of(const std::string& linear, std::vector<int64_t> lora_a, std::vector<int64_t> lora_b) {
  if (adapter_.kind == Adapter::Kind::kNone) return kNoAdapter;
  const std::string at = adapter_.tensors_of(linear);
  if (adapter_.kind == Adapter::Kind::kBeside && !has(at + ".lora_a")) return kNoAdapter;
  const auto [rank, rank8, scale] = adapter_.part(linear);
  if (rank < 1 || rank8 < 0 || int64_t(rank) + rank8 > kMaxHeadDim || !std::isfinite(scale) || scale == 0.f)
    throw std::runtime_error(linear + ": an adapter of rank " + std::to_string(rank) +
                             (rank8 ? " + " + std::to_string(rank8) : "") + ", scale " + std::to_string(scale) +
                             " (a rank of 1 to " + std::to_string(kMaxHeadDim) + ", a finite scale other than 0)");
  auto read = [&](const char* name, std::vector<int64_t> shape, std::initializer_list<int> types, const char* want) {
    const int w = weight(at + name, std::move(shape));
    if (std::find(types.begin(), types.end(), weights[size_t(w)].t->dtype) == types.end())
      throw std::runtime_error(at + name + ": an adapter that is not " + want);
    return w;
  };
  flyx_lora l = kNoAdapter;
  l.rank = rank;
  l.scale = scale;
  if (!adapter_.packed) {
    if (rank8) throw std::runtime_error(linear + ": an 8-bit part beside an adapter that is not packed");
    l.a = read(".lora_a", std::move(lora_a), {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F32}, "bf16, f16 or f32");
    l.b = read(".lora_b", std::move(lora_b), {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F32}, "bf16, f16 or f32");
    return l;
  }
  // 4 bits with an 8-bit part beside them or none, or 8 bits alone.
  if (lora_a.size() != 2 || lora_b.size() != 2)
    throw std::runtime_error(linear + ": a packed adapter on a stack of experts");
  const int64_t in = lora_a[1], out = lora_b[1];
  l.a = read(".lora_a", std::move(lora_a), {FLYX_DT_LORA_Q4_64, FLYX_DT_LORA_Q8_64}, "4 or 8 bits");
  const int type = weights[size_t(l.a)].t->dtype;
  l.b = read(".lora_b", std::move(lora_b), {type}, "its lora_a's type");
  if (!rank8) return l;
  if (type != FLYX_DT_LORA_Q4_64) throw std::runtime_error(linear + ": an 8-bit part beside an adapter of 8 bits");
  l.rank8 = rank8;
  l.a8 = read(".lora_a8", {rank8, in}, {FLYX_DT_LORA_Q8_64}, "8 bits");
  l.b8 = read(".lora_b8", {rank8, out}, {FLYX_DT_LORA_Q8_64}, "8 bits");
  return l;
}

void Tables::check_adapters_read() const {
  auto refuse = [](const std::string& tensor, const char* why) {
    throw std::runtime_error(tensor.substr(0, tensor.rfind(".lora_")) + ": " + why);
  };
  for (const std::string& name : file_->tensor_names())
    if (name.find(".lora_") != std::string::npos && !index_.count(name))
      refuse(name, adapter_.kind == Adapter::Kind::kOwn ? "an adapter on a linear that this model runs none on"
                                                        : "adapters without the header's lora section");
  if (adapter_.kind != Adapter::Kind::kBeside) return;
  for (const std::string& name : file_->companion(adapter_.companion).names)
    if (!index_.count(adapter_.tensors_of(name)))
      refuse(name, "an adapter (--lora) on a linear that this model does not have, or runs none on");
}

}  // namespace flyx::models
