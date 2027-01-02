// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The LoRA adapter a model runs (models/adapter.h), opened beside the tiny models without a backend: each linear gets
// its own tensors, rank and scale, and the blocks say that the rows are Hugging Face's.  An adapter on a linear that
// the model does not have is refused by name, and so is a second adapter.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <string>

#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using nlohmann::json;
namespace fs = std::filesystem;

namespace {

struct Opened {
  ModelFile file;
  std::unique_ptr<interfaces::Model> model;
  std::string error;
};

std::unique_ptr<Opened> open(const std::string& model, std::initializer_list<std::string> adapters) {
  auto o = std::make_unique<Opened>();
  if (!o->file.open(model, &o->error)) return o;
  for (const std::string& a : adapters)
    if (!o->file.add(a, &o->error, {}, ModelFile::CompanionRole::Lora)) return o;
  o->model = interfaces::open_model(o->file, {}, &o->error);
  return o;
}

void refused(const std::string& what, const Opened& o, const std::string& because) {
  check(!o.model && o.error.find(because) != std::string::npos, what + ": refused (" + o.error + ")");
}

// Every linear of the model has the tensors the adapter names after it, or none; returns how many have some.
int attached(const std::string& what, const Opened& o, int rank, float scale) {
  if (!o.model) return check(false, what + ": " + o.error), 0;
  const flyx_model_desc& d = o.model->desc();
  int found = 0;
  bool named = true, sized = true;
  for (int i = 0; i < d.n_blocks; ++i)
    interfaces::adapter_sizing::each_linear(d.blocks[i], [&](const char* name, const flyx_lora& l, int in, int out) {
      if (l.rank == 0) return;
      const flyx_tensor_view &a = *d.weights[l.a].t, &b = *d.weights[l.b].t;
      const std::string is_a = a.name, is_b = b.name;
      named = named && is_a.ends_with(std::string(".") + name + ".lora_a") &&
              is_b == is_a.substr(0, is_a.size() - 1) + "b";
      sized = sized && l.rank == rank && l.scale == scale && a.shape[0] == rank && a.shape[1] == in &&
              b.shape[0] == out && b.shape[1] == rank;
      ++found;
    });
  check(named, what + ": each linear has the tensors named after it");
  check(sized, what + ": of its widths, with the adapter's rank and scale");
  return found;
}

// A copy of the adapter in `from`, which sits on the head alone, moved to `module`.
std::string moved(const fs::path& from, const fs::path& to, const std::string& module) {
  fs::create_directories(to);
  auto read = [&](const char* name) {
    std::ifstream f(from / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
  };
  auto rename = [&](std::string s) {
    const std::string head = "lm_head";
    for (size_t at = 0; (at = s.find(head, at)) != std::string::npos; at += module.size())
      s.replace(at, head.size(), module);
    return s;
  };
  const std::string tensors = read("adapter_model.safetensors");
  uint64_t size = 0;
  std::memcpy(&size, tensors.data(), sizeof size);
  const std::string header = rename(tensors.substr(sizeof size, size));
  const uint64_t renamed = header.size();
  std::ofstream(to / "adapter_config.json", std::ios::binary) << rename(read("adapter_config.json"));
  std::ofstream(to / "adapter_model.safetensors", std::ios::binary)
      << std::string(reinterpret_cast<const char*>(&renamed), sizeof renamed) << header
      << tensors.substr(sizeof size + size);
  return to.string();
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) return std::fprintf(stderr, "usage: adapter_test ASSET_DIR WORK_DIR\n"), 2;
  const std::string dir = argv[1];
  const fs::path work = argv[2];
  const std::string qwen3 = dir + "/tiny_qwen3.flyx", qwen35 = dir + "/tiny.flyx", head = dir + "/peft_qwen35_head";

  {
    const auto o = open(qwen3, {dir + "/peft_qwen3"});
    const int found = attached("Qwen3's adapter", *o, 6, 2.f);
    check(2 * found == int(o->file.companion(0).names.size()), "Qwen3's adapter: every tensor is a linear's");
  }
  {
    const auto o = open(qwen35, {dir + "/peft_qwen35"});
    const json& beside = o->file.header().at("companions").back().at("lora");
    attached("Qwen3.5's adapter", *o, 8, beside.at("scale").get<float>());
    bool rows = o->model != nullptr;
    for (int i = 0; rows && i < o->model->desc().n_blocks; ++i) {
      const flyx_block& b = o->model->desc().blocks[i];
      if (!interfaces::adapter_sizing::linears(b).adapted()) continue;
      if (b.kind == FLYX_BLOCK_ATTN) rows = b.attn.lora_gate == FLYX_GATE_PER_HEAD;
      if (b.kind == FLYX_BLOCK_GDN) rows = b.gdn.lora_head_order == FLYX_GDN_HEADS_GROUPED;
    }
    check(rows, "Qwen3.5's adapter: its rows are Hugging Face's");
  }
  check(attached("no adapter", *open(qwen35, {}), 0, 0) == 0, "no adapter: no linear has one");
  check(attached("the head's alone", *open(qwen35, {head}), 1, 2.f) == 1, "the head's alone: one linear has one");

  refused("the head's, beside a model that runs none there", *open(qwen3, {head}), "target.head: an adapter (--lora)");
  refused("an attention layer's, on a gated delta net's",
          *open(qwen35, {moved(head, work / "on_gdn", "model.language_model.layers.0.self_attn.o_proj")}),
          "target.L0.attn.o: an adapter (--lora)");
  refused("one past the last layer",
          *open(qwen35, {moved(head, work / "past_last", "model.language_model.layers.99.mlp.up_proj")}),
          "target.L99.mlp.up: an adapter (--lora)");
  refused("two adapters", *open(qwen35, {head, dir + "/peft_qwen35"}), "more than one LoRA adapter");
  refused("one beside a file with its own", *open(dir + "/tiny_llama_lora.flyx", {dir + "/peft_qwen3"}),
          "beside a file with adapters of its own");
  return flyx::test::finish("adapter_test");
}
