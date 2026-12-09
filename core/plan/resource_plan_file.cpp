// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/resource_plan_file.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;

bool parse_keep(const std::string& s, Keep* out) {
  if (s == "resident") return *out = Keep::resident, true;
  if (s == "streamed") return *out = Keep::streamed, true;
  if (s == "lent") return *out = Keep::lent, true;
  if (s == "host_read") return *out = Keep::host_read, true;
  return false;
}

bool parse_kind(const std::string& s, ObjectKind* out) {
  if (s == "dense_weights") return *out = ObjectKind::dense_weights, true;
  if (s == "expert_group") return *out = ObjectKind::expert_group, true;
  if (s == "embed_weights") return *out = ObjectKind::embed_weights, true;
  if (s == "head_weights") return *out = ObjectKind::head_weights, true;
  if (s == "drafter_weights") return *out = ObjectKind::drafter_weights, true;
  if (s == "kv_exact") return *out = ObjectKind::kv_exact, true;
  if (s == "kv_draft") return *out = ObjectKind::kv_draft, true;
  if (s == "recurrent_state") return *out = ObjectKind::recurrent_state, true;
  if (s == "row_result") return *out = ObjectKind::row_result, true;
  if (s == "feature_tap") return *out = ObjectKind::feature_tap, true;
  if (s == "staging") return *out = ObjectKind::staging, true;
  if (s == "graph") return *out = ObjectKind::graph, true;
  return false;
}

bool parse_int_key(const std::string& key, int* out) {
  if (key.empty()) return false;
  char* end = nullptr;
  const long long v = std::strtoll(key.c_str(), &end, 10);
  if (*end != '\0' || v < 0 || v > 1000000) return false;
  *out = int(v);
  return true;
}

std::string format_mib(uint64_t bytes) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.1f MiB", double(bytes) / double(1ull << 20));
  return buf;
}

}  // namespace

bool parse_resource_plan_json(const std::string& json_text, ResourcePlanFile* out, std::string* err) {
  if (!out) return false;
  *out = {};
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_text);
  } catch (const std::exception& e) {
    if (err) *err = std::string("resource plan JSON parse error: ") + e.what();
    return false;
  }
  if (!j.is_object()) {
    if (err) *err = "resource plan root must be a JSON object";
    return false;
  }

  for (const auto& [k, v] : j.items()) {
    if (k == "comment" || k == "description" || k == "name") {
      continue;
    } else if (k == "shape") {
      if (!v.is_object()) {
        if (err) *err = "resource plan 'shape' must be an object";
        return false;
      }
      for (const auto& [sk, sv] : v.items()) {
        if (sk == "width") {
          if (!sv.is_number_integer() || sv.get<int>() < 1) {
            if (err) *err = "resource plan shape.width must be a positive integer";
            return false;
          }
          out->width = sv.get<int>();
        } else if (sk == "order") {
          if (!sv.is_string()) {
            if (err) *err = "resource plan shape.order must be a string";
            return false;
          }
          out->order = sv.get<std::string>();
          if (out->order != "pass_by_pass" && out->order != "layer_by_layer") {
            if (err) *err = "resource plan shape.order must be 'pass_by_pass' or 'layer_by_layer'";
            return false;
          }
        } else if (sk == "sub_rows") {
          if (!sv.is_number_integer() || sv.get<int>() < 0) {
            if (err) *err = "resource plan shape.sub_rows must be a non-negative integer";
            return false;
          }
          out->sub_rows = sv.get<int>();
        } else {
          if (err) *err = "resource plan unknown shape key '" + sk + "'";
          return false;
        }
      }
      if (out->order == "layer_by_layer" && out->sub_rows < 1) {
        if (err) *err = "resource plan shape.order 'layer_by_layer' requires positive shape.sub_rows";
        return false;
      }
    } else if (k == "pull_ahead") {
      if (!v.is_number_integer() || v.get<int>() < 1) {
        if (err) *err = "resource plan 'pull_ahead' must be an integer >= 1";
        return false;
      }
      out->pull_ahead = v.get<int>();
      out->ring_visits = out->pull_ahead + 1;
    } else if (k == "ring_visits") {
      if (!v.is_number_integer() || v.get<int>() < 2) {
        if (err) *err = "resource plan 'ring_visits' (x) must be an integer >= 2";
        return false;
      }
      out->ring_visits = v.get<int>();
      out->pull_ahead = out->ring_visits - 1;
    } else if (k == "decode_preload") {
      if (!v.is_object()) {
        if (err) *err = "resource plan 'decode_preload' must be an object";
        return false;
      }
      for (const auto& [pk, pv] : v.items()) {
        if (pk == "from_visit") {
          if (!pv.is_number_integer() || pv.get<int>() < 0) {
            if (err) *err = "resource plan decode_preload.from_visit must be a non-negative integer";
            return false;
          }
          out->decode_preload_from_visit = pv.get<int>();
        } else if (pk == "expert_groups") {
          if (!pv.is_object()) {
            if (err) *err = "resource plan decode_preload.expert_groups must be an object";
            return false;
          }
          for (const auto& [lk, lv] : pv.items()) {
            int layer = -1;
            if (!parse_int_key(lk, &layer) || !lv.is_array()) {
              if (err) *err = "resource plan decode_preload.expert_groups invalid entry '" + lk + "'";
              return false;
            }
            auto& grp_set = out->decode_preload_expert_groups[layer];
            for (const auto& g : lv) {
              if (!g.is_number_integer() || g.get<int>() < 0) {
                if (err) *err = "resource plan decode_preload.expert_groups indices must be non-negative integers";
                return false;
              }
              grp_set.insert(g.get<int>());
            }
          }
        } else {
          if (err) *err = "resource plan unknown decode_preload key '" + pk + "'";
          return false;
        }
      }
    } else if (k == "default") {
      if (!v.is_string() || !parse_keep(v.get<std::string>(), &out->default_keep)) {
        if (err) *err = "resource plan 'default' must be resident|streamed|lent|host_read";
        return false;
      }
    } else if (k == "dense") {
      if (!v.is_object()) {
        if (err) *err = "resource plan 'dense' must be an object";
        return false;
      }
      for (const auto& [dk, dv] : v.items()) {
        if (dk == "default") {
          if (!dv.is_string() || !parse_keep(dv.get<std::string>(), &out->dense_default)) {
            if (err) *err = "resource plan dense.default must be resident|streamed|lent|host_read";
            return false;
          }
          out->has_dense_default = true;
        } else if (dk == "resident_layers") {
          if (!dv.is_array()) {
            if (err) *err = "resource plan dense.resident_layers must be an array of layer indices";
            return false;
          }
          for (const auto& item : dv) {
            if (!item.is_number_integer() || item.get<int>() < 0) {
              if (err) *err = "resource plan dense.resident_layers entries must be non-negative integers";
              return false;
            }
            out->resident_dense_layers.insert(item.get<int>());
          }
        } else if (dk == "layers") {
          if (!dv.is_object()) {
            if (err) *err = "resource plan dense.layers must be an object mapping layer index -> placement";
            return false;
          }
          for (const auto& [lk, lv] : dv.items()) {
            int layer = -1;
            Keep keep = Keep::streamed;
            if (!parse_int_key(lk, &layer) || !lv.is_string() || !parse_keep(lv.get<std::string>(), &keep)) {
              if (err) *err = "resource plan dense.layers invalid entry '" + lk + "'";
              return false;
            }
            out->dense_layer_keep[layer] = keep;
          }
        } else {
          if (err) *err = "resource plan unknown dense key '" + dk + "'";
          return false;
        }
      }
    } else if (k == "experts") {
      if (!v.is_object()) {
        if (err) *err = "resource plan 'experts' must be an object";
        return false;
      }
      for (const auto& [ek, ev] : v.items()) {
        if (ek == "default") {
          if (!ev.is_string() || !parse_keep(ev.get<std::string>(), &out->expert_default)) {
            if (err) *err = "resource plan experts.default must be resident|streamed|lent|host_read";
            return false;
          }
          out->has_expert_default = true;
        } else if (ek == "resident_groups") {
          if (!ev.is_object()) {
            if (err) *err = "resource plan experts.resident_groups must be an object mapping layer -> group list|'all'";
            return false;
          }
          for (const auto& [lk, lv] : ev.items()) {
            int layer = -1;
            if (!parse_int_key(lk, &layer)) {
              if (err) *err = "resource plan experts.resident_groups invalid layer key '" + lk + "'";
              return false;
            }
            if (lv.is_string() && lv.get<std::string>() == "all") {
              out->all_experts_resident_layers.insert(layer);
            } else if (lv.is_array()) {
              auto& grp_set = out->resident_expert_groups[layer];
              for (const auto& g : lv) {
                if (!g.is_number_integer() || g.get<int>() < 0) {
                  if (err) *err = "resource plan experts.resident_groups group indices must be non-negative integers";
                  return false;
                }
                grp_set.insert(g.get<int>());
              }
            } else {
              if (err) *err = "resource plan experts.resident_groups['" + lk + "'] must be an array or 'all'";
              return false;
            }
          }
        } else {
          if (err) *err = "resource plan unknown experts key '" + ek + "'";
          return false;
        }
      }
    } else if (k == "classes") {
      if (!v.is_object()) {
        if (err) *err = "resource plan 'classes' must be an object";
        return false;
      }
      for (const auto& [ck, cv] : v.items()) {
        ObjectKind kind{};
        Keep keep{};
        if (!parse_kind(ck, &kind)) {
          if (err) *err = "resource plan unknown object class '" + ck + "'";
          return false;
        }
        if (!cv.is_string() || !parse_keep(cv.get<std::string>(), &keep)) {
          if (err) *err = "resource plan invalid placement for class '" + ck + "'";
          return false;
        }
        out->class_keep[kind] = keep;
      }
    } else if (k == "hold_between_uses") {
      if (!v.is_array()) {
        if (err) *err = "resource plan 'hold_between_uses' must be an array of object class names";
        return false;
      }
      for (const auto& item : v) {
        ObjectKind kind{};
        if (!item.is_string() || !parse_kind(item.get<std::string>(), &kind)) {
          if (err) *err = "resource plan 'hold_between_uses' contains unknown object class";
          return false;
        }
        out->hold_between_uses_classes.insert(kind);
      }
    } else {
      if (err) *err = "resource plan unknown top-level key '" + k + "'";
      return false;
    }
  }
  return true;
}

bool load_resource_plan_file(const std::string& path, ResourcePlanFile* out, std::string* err) {
  std::ifstream in(path);
  if (!in) {
    if (err) *err = "cannot open resource plan file '" + path + "'";
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse_resource_plan_json(ss.str(), out, err);
}

bool build_walk_plan_from_file(const ResourcePlanFile& pf, const interfaces::ResourceManifest& manifest, WalkPlan* out,
                               std::string* err) {
  if (!out) return false;
  if (pf.pull_ahead < 1) {
    if (err) *err = "resource plan pull_ahead must be >= 1";
    return false;
  }

  // Collect valid physical layer indices and per-layer expert group indices from the manifest.
  std::set<int> valid_dense_layers;
  std::map<int, std::set<int>> valid_expert_groups;
  for (const auto& o : manifest.objects) {
    if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer) {
      valid_dense_layers.insert(o.owner.index);
    } else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
      valid_expert_groups[o.owner.index].insert(o.part);
    }
  }

  // Validate all referenced layer and expert group indices before producing the WalkPlan.
  for (int l : pf.resident_dense_layers) {
    if (valid_dense_layers.find(l) == valid_dense_layers.end()) {
      if (err) *err = "resource plan dense.resident_layers references missing layer " + std::to_string(l);
      return false;
    }
  }
  for (const auto& [l, keep] : pf.dense_layer_keep) {
    (void)keep;
    if (valid_dense_layers.find(l) == valid_dense_layers.end()) {
      if (err) *err = "resource plan dense.layers references missing layer " + std::to_string(l);
      return false;
    }
  }
  for (int l : pf.all_experts_resident_layers) {
    if (valid_expert_groups.find(l) == valid_expert_groups.end()) {
      if (err) *err = "resource plan experts.resident_groups references layer " + std::to_string(l) +
                      " which has no expert groups";
      return false;
    }
  }
  for (const auto& [l, groups] : pf.resident_expert_groups) {
    const auto it = valid_expert_groups.find(l);
    if (it == valid_expert_groups.end()) {
      if (err) *err = "resource plan experts.resident_groups references layer " + std::to_string(l) +
                      " which has no expert groups";
      return false;
    }
    for (int g : groups) {
      if (it->second.find(g) == it->second.end()) {
        if (err) *err = "resource plan experts.resident_groups layer " + std::to_string(l) +
                        " references missing expert group " + std::to_string(g);
        return false;
      }
    }
  }

  WalkPlan wp = floor_plan(manifest);
  wp.pull_ahead = pf.pull_ahead;
  if (!pf.hold_between_uses_classes.empty()) {
    wp.hold_between_uses.assign(manifest.objects.size(), 0);
  }

  for (size_t i = 0; i < manifest.objects.size(); ++i) {
    const auto& o = manifest.objects[i];
    if (o.kind == ObjectKind::graph) {
      wp.keep[i] = Keep::resident;
    } else if (o.kind == ObjectKind::staging) {
      wp.keep[i] = Keep::lent;
    } else {
      wp.keep[i] = pf.default_keep;
    }

    if (const auto cit = pf.class_keep.find(o.kind); cit != pf.class_keep.end()) {
      wp.keep[i] = cit->second;
    }

    if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer) {
      if (pf.has_dense_default) wp.keep[i] = pf.dense_default;
      if (pf.resident_dense_layers.count(o.owner.index)) wp.keep[i] = Keep::resident;
      if (const auto lit = pf.dense_layer_keep.find(o.owner.index); lit != pf.dense_layer_keep.end()) {
        wp.keep[i] = lit->second;
      }
    } else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
      if (pf.has_expert_default) wp.keep[i] = pf.expert_default;
      if (pf.all_experts_resident_layers.count(o.owner.index)) {
        wp.keep[i] = Keep::resident;
      } else if (const auto git = pf.resident_expert_groups.find(o.owner.index);
                 git != pf.resident_expert_groups.end() && git->second.count(o.part)) {
        wp.keep[i] = Keep::resident;
      }
    }

    if (!wp.hold_between_uses.empty() && pf.hold_between_uses_classes.count(o.kind)) {
      wp.hold_between_uses[i] = 1;
    }
  }

  *out = std::move(wp);
  return true;
}

bool check_resource_plan_fit(const WalkResult& wr, uint64_t vram_budget_bytes, uint64_t pinned_budget_bytes,
                             std::string* err) {
  if (!wr.valid) {
    if (err) *err = std::string("resource plan walk failed: ") + (wr.error ? wr.error : "invalid manifest");
    return false;
  }
  if (vram_budget_bytes > 0 && wr.peak_bytes > vram_budget_bytes) {
    if (err) {
      *err = "resource plan does not fit VRAM: walk peak " + format_mib(wr.peak_bytes) + " (step " +
             std::to_string(wr.peak_step) + ") exceeds budget " + format_mib(vram_budget_bytes);
    }
    return false;
  }
  if (pinned_budget_bytes > 0 && wr.host_bytes_needed > pinned_budget_bytes) {
    if (err) {
      *err = "resource plan does not fit pinned host memory: walk needs " + format_mib(wr.host_bytes_needed) +
             " which exceeds budget " + format_mib(pinned_budget_bytes);
    }
    return false;
  }
  return true;
}

}  // namespace flyx::plan
