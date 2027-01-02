// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The LoRA adapter a model runs: y = W x + scale b (a x) on the linears of its blocks that have one.  It is the one
// given beside the model (--lora; core/modelfile/{peft_dir,packed_lora}.cpp) or the file's own (python/convert --lora).
// Either names its tensors after the linear they sit on ("target.L3.attn.q.lora_a" [rank, in] and ".lora_b"
// [out, rank]; core/interfaces/adapter_sizing.h has the names), and its rows are in Hugging Face's order.
#pragma once

#include <string>
#include <unordered_map>

#include "core/modelfile/modelfile.h"

namespace flyx::models {

struct Adapter {
  struct Part {
    int rank = 0;
    int rank8 = 0;  // of a packed adapter's 8-bit part, beside its 4-bit one
    float scale = 1.f;
  };
  enum class Kind {
    kNone,
    kBeside,  // on the linears it has tensors for
    kOwn,     // the file's: on every linear of every layer
  };

  // The one of `file`.  Throws for more than one.
  static Adapter find(const ModelFile& file);
  // Whether companion i is an adapter, which the architectures' own companion readers pass by.
  static bool is_companion(const ModelFile& file, int i) {
    return file.companion_role(i) == ModelFile::CompanionRole::Lora;
  }

  const Part& part(const std::string& linear) const {
    const auto own = parts.find(linear);
    return own == parts.end() ? whole : own->second;
  }
  // What the file calls a linear's tensors, without ".lora_a" and ".lora_b".
  std::string tensors_of(const std::string& linear) const {
    return kind == Kind::kBeside ? ModelFile::companion_name(companion, linear) : linear;
  }

  Kind kind = Kind::kNone;
  int companion = -1;   // kBeside: which of the file's
  bool packed = false;  // patch-packed-1: 64-element blocks of 4 and 8 bits, b transposed
  Part whole;
  std::unordered_map<std::string, Part> parts;  // of the linears that have their own, by name
};

}  // namespace flyx::models
