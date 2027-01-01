// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A layer's projections by name: as flyx calls them and as the checkpoints on the Hub do.
#include "core/interfaces/projections.h"
#include "core/interfaces/model.h"

#include <string>
#include <string_view>
#include <utility>

namespace flyx::interfaces {

namespace {

struct ProjectionName {
  std::string_view name, on_hub;
  flyx_proj_kind proj;
};

constexpr ProjectionName kProjectionNames[] = {
    {"gdn.out", "linear_attn.out_proj", FLYX_PROJ_GDN_OUT},
    {"gdn.qkv", "linear_attn.in_proj_qkv", FLYX_PROJ_GDN_QKV},
    {"gdn.z", "linear_attn.in_proj_z", FLYX_PROJ_GDN_Z},
    {"gdn.b", "linear_attn.in_proj_b", FLYX_PROJ_GDN_B},
    {"gdn.a", "linear_attn.in_proj_a", FLYX_PROJ_GDN_A},
    {"attn.o", "self_attn.o_proj", FLYX_PROJ_ATTN_O},
    {"attn.q", "self_attn.q_proj", FLYX_PROJ_ATTN_Q},
    {"attn.k", "self_attn.k_proj", FLYX_PROJ_ATTN_K},
    {"attn.v", "self_attn.v_proj", FLYX_PROJ_ATTN_V},
    {"attn.gate", "self_attn.gate_proj", FLYX_PROJ_ATTN_GATE},
    {"mlp.down", "mlp.down_proj", FLYX_PROJ_MLP_DOWN},
    {"mlp.gate", "mlp.gate_proj", FLYX_PROJ_MLP_GATE},
    {"mlp.up", "mlp.up_proj", FLYX_PROJ_MLP_UP},
};

const ProjectionName* find_projection(std::string_view name) {
  for (const ProjectionName& p : kProjectionNames)
    if (name == p.name || name == p.on_hub) return &p;
  return nullptr;
}

bool of_ffn(flyx_proj_kind proj) {
  return proj == FLYX_PROJ_MLP_GATE || proj == FLYX_PROJ_MLP_UP || proj == FLYX_PROJ_MLP_DOWN;
}

}  // namespace

bool Model::resolve_projection(int layer, std::string_view name, ResolvedHook* out, std::string* err,
                               ProjectionResolveStatus* status) const {
  const auto fail = [&](ProjectionResolveStatus st, std::string why) {
    if (status) *status = st;
    if (err) *err = std::move(why);
    return false;
  };
  const int layers = target_layers();
  if (layer < 0 || layer >= layers)
    return fail(ProjectionResolveStatus::kInvalidLayer,
                "layer " + std::to_string(layer) + " out of range [0, " + std::to_string(layers) + ")");
  const ProjectionName* const named = find_projection(name);
  if (!named)
    return fail(ProjectionResolveStatus::kUnknownProjection, "unknown projection '" + std::string(name) + "'");

  const LayerBlocks of_layer = layer_blocks(layer);
  const int32_t block = of_ffn(named->proj) ? of_layer.ffn : of_layer.mixer;
  const flyx_model_desc& d = desc();
  const bool has_block = d.blocks && block >= 0 && block < d.n_blocks;
  const Projection p = has_block ? projection(d.blocks[block], named->proj) : no_projection("it has no such block");
  if (p.missing)
    return fail(ProjectionResolveStatus::kNotOnLayer,
                "layer " + std::to_string(layer) + " has no '" + std::string(name) + "' projection: " + p.missing);

  if (out) *out = {block, named->proj, p.in, p.out, std::string(named->name)};
  if (status) *status = ProjectionResolveStatus::kOk;
  return true;
}

}  // namespace flyx::interfaces
