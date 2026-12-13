// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hand_plan.h"
#include "core/plan/pageable_stage.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <tuple>

#include <nlohmann/json.hpp>

#include "core/plan/budget.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;

const char* order_name(ManifestOrder o) {
  return o == ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass";
}

bool parse_host(const std::string& s, HostTier* out) {
  if (s == "pinned") return *out = HostTier::pinned, true;
  if (s == "pageable") return *out = HostTier::pageable, true;
  return false;
}

bool parse_keep(const std::string& s, Keep* out) {
  if (s == "resident") return *out = Keep::resident, true;
  if (s == "streamed") return *out = Keep::streamed, true;
  if (s == "lent") return *out = Keep::lent, true;
  if (s == "host_read") return *out = Keep::host_read, true;
  return false;
}

std::string keep_name(Keep k) {
  switch (k) {
    case Keep::resident: return "resident";
    case Keep::streamed: return "streamed";
    case Keep::lent: return "lent";
    case Keep::host_read: return "host_read";
  }
  return "?";
}

bool parse_ownership(const std::string& s, OwnershipPolicy* out) {
  if (s == "single_copy") return *out = OwnershipPolicy::single_copy, true;
  if (s == "keep_host_for_streaming") return *out = OwnershipPolicy::keep_host_for_streaming, true;
  return false;
}

// A single copy lives in one tier for the pass: on the device (resident) or in pinned host memory read in place
// (host_read).  A streamed object is pulled from its host copy, and a lent one has no host copy to give up.
bool single_copy_allowed(Keep k) { return k == Keep::resident || k == Keep::host_read; }

bool parse_kind(const std::string& s, ObjectKind* out) {
  // The canonical names are the manifest kinds' own (hand_plan_object_kind_name).  Two words the owner wrote in
  // the plan sketch are aliases: "dense" is dense_weights and "workspace" is staging (the mover's buffers; a
  // step's workspace is not an object and the walk always counts it, lent from the pool for that step).
  if (s == "dense_weights" || s == "dense") return *out = ObjectKind::dense_weights, true;
  if (s == "expert_group") return *out = ObjectKind::expert_group, true;
  if (s == "embed_weights") return *out = ObjectKind::embed_weights, true;
  if (s == "head_weights") return *out = ObjectKind::head_weights, true;
  if (s == "drafter_weights") return *out = ObjectKind::drafter_weights, true;
  if (s == "kv_exact") return *out = ObjectKind::kv_exact, true;
  if (s == "kv_draft") return *out = ObjectKind::kv_draft, true;
  if (s == "recurrent_state") return *out = ObjectKind::recurrent_state, true;
  if (s == "row_result") return *out = ObjectKind::row_result, true;
  if (s == "feature_tap") return *out = ObjectKind::feature_tap, true;
  if (s == "staging" || s == "workspace") return *out = ObjectKind::staging, true;
  if (s == "graph") return *out = ObjectKind::graph, true;
  return false;
}

std::string fmt_bytes(uint64_t bytes) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "%llu bytes (%.1f MiB)", static_cast<unsigned long long>(bytes),
                double(bytes) / double(1ull << 20));
  return buf;
}

bool fail(std::string* err, const std::string& why) {
  if (err) *err = why;
  return false;
}

// An integer field of `j[s]`; false (naming the field) when it is not an integer in [lo, hi].
bool int_field(const nlohmann::json& j, const char* key, int lo, int hi, int* out, std::string* err,
               const char* where) {
  const auto it = j.find(key);
  if (it == j.end()) return true;  // absent: the caller defaults it
  if (!it->is_number_integer() || it->get<int64_t>() < lo || it->get<int64_t>() > hi)
    return fail(err, std::string(where) + " '" + key + "' must be an integer between " + std::to_string(lo) +
                         " and " + std::to_string(hi));
  *out = int(it->get<int64_t>());
  return true;
}

// A selector field: "all" (any) or a non-empty array of non-negative integers.
bool parse_selector(const nlohmann::json& j, const char* key, const char* rule_where, bool* has,
                    std::vector<int>* out, std::string* err) {
  const auto it = j.find(key);
  if (it == j.end()) return true;
  if (it->is_string() && it->get<std::string>() == "all") return true;  // has stays false: any
  if (!it->is_array() || it->empty())
    return fail(err, std::string(rule_where) + " '" + key + "' must be \"all\" or a non-empty array of integers");
  for (const auto& v : *it) {
    if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > 1000000)
      return fail(err, std::string(rule_where) + " '" + key + "' entries must be non-negative integers");
    out->push_back(int(v.get<int64_t>()));
  }
  *has = true;
  return true;
}

bool contains(const std::vector<int>& xs, int x) { return std::find(xs.begin(), xs.end(), x) != xs.end(); }

// Whether `rule` (kind and selectors) matches `o`; build_hand_plan_walk and hand_plan_rules_from_walk share it.
bool rule_matches(const HandPlanRule& rule, const interfaces::ResourceObject& o) {
  if (o.kind != rule.kind) return false;
  if (rule.has_layers && !(o.owner.kind == OwnerKind::layer && contains(rule.layers, o.owner.index))) return false;
  if (rule.has_visits && !(o.owner.kind == OwnerKind::visit && contains(rule.visits, o.owner.index))) return false;
  if (rule.has_parts && !contains(rule.parts, o.part)) return false;
  return true;
}

// Effective sub-batch rows of a shape: sub_rows 0 (or >= rows) is one sub-batch a visit of `rows` rows.
int effective_sub_rows(int rows, int sub_rows) { return sub_rows > 0 ? sub_rows : rows; }

struct EffectiveShape {
  int rows = 0;
  int pass_rows = 0;
  ManifestOrder order = ManifestOrder::pass_by_pass;
  int sub_rows = 0;  // effective
};

EffectiveShape effective_shape(int rows, int pass_rows, ManifestOrder order, int sub_rows) {
  EffectiveShape e;
  e.rows = rows;
  e.pass_rows = (pass_rows > 0 && pass_rows < rows) ? pass_rows : rows;
  e.order = order;
  e.sub_rows = effective_sub_rows(e.pass_rows, sub_rows);
  // One sub-batch a visit runs the same steps in either order; name that one shape pass_by_pass so the two
  // spellings compare equal (the engine's prefill publish already collapses them onto one manifest).
  if (e.sub_rows >= e.pass_rows) e.order = ManifestOrder::pass_by_pass;
  return e;
}

std::string describe_shape(const EffectiveShape& e) {
  std::ostringstream ss;
  ss << "rows=" << e.rows << " pass_rows=" << e.pass_rows << " order=" << order_name(e.order)
     << " sub_rows=" << e.sub_rows;
  return ss.str();
}

// What is live at the given step (defaulting to the walk's held peak step), by kind (detail) or by placement
// category, for a refusal message.
std::string live_at_step(const WalkResult& wr, const ResourceManifest& m, int step) {
  std::ostringstream head;
  if (step < 0 || size_t(step) >= wr.steps.size()) return "no steps";
  if (size_t(step) < m.steps.size() && !m.steps[size_t(step)].name.empty())
    head << "step " << step << " ('" << m.steps[size_t(step)].name << "')";
  else
    head << "step " << step;
  const StepWalk& w = wr.steps[size_t(step)];
  std::ostringstream ss;
  ss << head.str() << ": resident " << fmt_bytes(w.resident_bytes) << ", lent " << fmt_bytes(w.lent_bytes)
     << ", streamed " << fmt_bytes(w.streamed_bytes) << ", prefetch (pulled for a later step) "
     << fmt_bytes(w.prefetch_bytes) << ", workspace " << fmt_bytes(w.workspace_bytes);
  if (wr.stream_arena_bytes > 0) ss << ", transient arena " << fmt_bytes(wr.stream_arena_bytes);
  if (!w.live.empty()) {
    std::map<std::string, uint64_t> by_kind;
    for (const auto& item : w.live)
      by_kind[item.object < 0 ? "workspace" : hand_plan_object_kind_name(item.kind)] += item.bytes;
    ss << "; by kind:";
    for (const auto& [kind, bytes] : by_kind) ss << " " << kind << " " << fmt_bytes(bytes) << ";";
  }
  return ss.str();
}

}  // namespace

const char* hand_plan_object_kind_name(ObjectKind kind) {
  switch (kind) {
    case ObjectKind::dense_weights: return "dense_weights";
    case ObjectKind::expert_group: return "expert_group";
    case ObjectKind::embed_weights: return "embed_weights";
    case ObjectKind::head_weights: return "head_weights";
    case ObjectKind::drafter_weights: return "drafter_weights";
    case ObjectKind::kv_exact: return "kv_exact";
    case ObjectKind::kv_draft: return "kv_draft";
    case ObjectKind::recurrent_state: return "recurrent_state";
    case ObjectKind::row_result: return "row_result";
    case ObjectKind::feature_tap: return "feature_tap";
    case ObjectKind::staging: return "staging";
    case ObjectKind::graph: return "graph";
  }
  return "?";
}

const char* hand_plan_ownership_name(OwnershipPolicy ownership) {
  return ownership == OwnershipPolicy::single_copy ? "single_copy" : "keep_host_for_streaming";
}

bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err) {
  if (!out) return fail(err, "hand plan: no output");
  *out = {};
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(text);
  } catch (const std::exception& e) {
    return fail(err, std::string("hand plan JSON parse error: ") + e.what());
  }
  if (!j.is_object()) return fail(err, "hand plan root must be a JSON object");

  static const char* const kTopKeys[] = {"name",         "model",       "description", "comment",
                                         "shape",        "pull_ahead",  "ring_visits", "stage_ahead",
                                         "default_keep", "default",     "expert_group_size", "rules"};
  for (const auto& [k, v] : j.items()) {
    bool known = false;
    for (const char* key : kTopKeys) known |= k == key;
    if (!known) return fail(err, "hand plan unknown top-level key '" + k + "'");
    (void)v;
  }

  if (const auto it = j.find("name"); it != j.end()) {
    if (!it->is_string()) return fail(err, "hand plan 'name' must be a string");
    out->name = it->get<std::string>();
  }
  if (const auto it = j.find("model"); it != j.end()) {
    if (!it->is_string()) return fail(err, "hand plan 'model' must be a string");
    out->model = it->get<std::string>();
  }
  for (const char* key : {"description", "comment"}) {
    if (const auto it = j.find(key); it != j.end() && !it->is_string())
      return fail(err, std::string("hand plan '") + key + "' must be a string");
  }

  // shape (required: a plan file names the shape its request runs as)
  const auto shape_it = j.find("shape");
  if (shape_it == j.end() || !shape_it->is_object()) return fail(err, "hand plan 'shape' must be an object");
  const nlohmann::json& shape = *shape_it;
  for (const auto& [k, v] : shape.items()) {
    if (k != "rows" && k != "width" && k != "pass_rows" && k != "order" && k != "sub_rows")
      return fail(err, "hand plan unknown shape key '" + k + "'");
    (void)v;
  }
  int rows = 0;
  if (!int_field(shape, "rows", 1, 1 << 30, &rows, err, "hand plan shape")) return false;
  int width = 0;
  if (!int_field(shape, "width", 1, 1 << 30, &width, err, "hand plan shape")) return false;
  if (rows == 0 && width == 0) return fail(err, "hand plan shape.rows must be a positive integer");
  if (rows != 0 && width != 0 && rows != width)
    return fail(err, "hand plan shape.rows (" + std::to_string(rows) + ") and shape.width (" +
                         std::to_string(width) + ") disagree");
  out->shape.rows = rows != 0 ? rows : width;
  int pass_rows = 0;
  if (!int_field(shape, "pass_rows", 0, 1 << 30, &pass_rows, err, "hand plan shape")) return false;
  out->shape.pass_rows = (pass_rows > 0 && pass_rows < out->shape.rows) ? pass_rows : 0;
  const int eff_pass = out->shape.pass_rows > 0 ? out->shape.pass_rows : out->shape.rows;
  if (const auto it = shape.find("order"); it != shape.end()) {
    if (!it->is_string()) return fail(err, "hand plan shape.order must be a string");
    const std::string order = it->get<std::string>();
    if (order == "layer_by_layer")
      out->shape.order = ManifestOrder::layer_by_layer;
    else if (order == "pass_by_pass")
      out->shape.order = ManifestOrder::pass_by_pass;
    else
      return fail(err, "hand plan shape.order '" + order + "' must be 'pass_by_pass' or 'layer_by_layer'");
  }
  int sub_rows = 0;
  if (!int_field(shape, "sub_rows", 0, 1 << 30, &sub_rows, err, "hand plan shape")) return false;
  if (out->shape.order == ManifestOrder::layer_by_layer)
    out->shape.sub_rows = sub_rows > 0 ? std::min(sub_rows, eff_pass) : eff_pass;
  else
    out->shape.sub_rows = 0;  // pass_by_pass: one pass a visit, whatever sub_rows spelled (0 or pass_rows)

  // pull_ahead (canonical), or ring_visits x with pull_ahead = x - 1 ("keep x visits" is a ring of x)
  int pull_ahead = 0, ring_visits = 0;
  if (!int_field(j, "pull_ahead", 1, 1000000, &pull_ahead, err, "hand plan")) return false;
  if (!int_field(j, "ring_visits", 2, 1000001, &ring_visits, err, "hand plan")) return false;
  if (pull_ahead != 0 && ring_visits != 0 && pull_ahead != ring_visits - 1)
    return fail(err, "hand plan pull_ahead (" + std::to_string(pull_ahead) + ") and ring_visits (" +
                         std::to_string(ring_visits) + ") disagree: pull_ahead is ring_visits - 1");
  out->pull_ahead = pull_ahead != 0 ? pull_ahead : (ring_visits != 0 ? ring_visits - 1 : 1);
  if (!int_field(j, "stage_ahead", 0, 1000000, &out->stage_ahead, err, "hand plan")) return false;
  if (!int_field(j, "expert_group_size", 1, 1000000, &out->expert_group_size, err, "hand plan")) return false;
  // Deeper pull-ahead is fine: the executor waits on a ring of pull_ahead + 1 event slots, indexed by the step
  // that issued each pull. (The runtime still refuses a depth beyond the step count at load.)

  // default_keep (canonical), or "default"
  std::optional<Keep> default_keep;
  for (const char* key : {"default_keep", "default"}) {
    const auto it = j.find(key);
    if (it == j.end()) continue;
    Keep keep{};
    if (!it->is_string() || !parse_keep(it->get<std::string>(), &keep))
      return fail(err, std::string("hand plan '") + key + "' must be resident|streamed|lent|host_read");
    if (default_keep.has_value() && *default_keep != keep)
      return fail(err, "hand plan default_keep and default disagree");
    default_keep = keep;
  }
  if (default_keep.has_value()) out->default_keep = *default_keep;

  // rules, in file order
  if (const auto it = j.find("rules"); it != j.end()) {
    if (!it->is_array()) return fail(err, "hand plan 'rules' must be an array");
    int index = 0;
    for (const auto& rj : *it) {
      const std::string where = "hand plan rule " + std::to_string(index);
      ++index;
      if (!rj.is_object()) return fail(err, where + " must be an object");
      for (const auto& [k, v] : rj.items()) {
        if (k != "kind" && k != "keep" && k != "hold_between_uses" && k != "host" && k != "ownership" &&
            k != "layers" && k != "visits" && k != "parts")
          return fail(err, where + " unknown key '" + k + "'");
        (void)v;
      }
      HandPlanRule rule;
      const auto kind_it = rj.find("kind");
      if (kind_it == rj.end() || !kind_it->is_string())
        return fail(err, where + " 'kind' must be a string naming an object kind");
      const std::string kind_word = kind_it->get<std::string>();
      if (!parse_kind(kind_word, &rule.kind))
        return fail(err, where + " names unknown object kind '" + kind_word + "'");
      const auto keep_it = rj.find("keep");
      if (keep_it == rj.end() || !keep_it->is_string() || !parse_keep(keep_it->get<std::string>(), &rule.keep))
        return fail(err, where + " 'keep' must be resident|streamed|lent|host_read");
      if (const auto host_it = rj.find("host"); host_it != rj.end()) {
        rule.has_host = true;
        if (!host_it->is_string() || !parse_host(host_it->get<std::string>(), &rule.host))
          return fail(err, where + " 'host' must be pinned|pageable");
      }
      if (const auto hold_it = rj.find("hold_between_uses"); hold_it != rj.end()) {
        rule.has_hold_between_uses = true;
        if (hold_it->is_boolean())
          rule.hold_between_uses = hold_it->get<bool>() ? 1 : 0;
        else if (hold_it->is_number_integer() && (hold_it->get<int64_t>() == 0 || hold_it->get<int64_t>() == 1))
          rule.hold_between_uses = uint8_t(hold_it->get<int64_t>());
        else
          return fail(err, where + " 'hold_between_uses' must be 0, 1, true or false");
      }
      if (const auto own_it = rj.find("ownership"); own_it != rj.end()) {
        rule.has_ownership = true;
        if (!own_it->is_string() || !parse_ownership(own_it->get<std::string>(), &rule.ownership))
          return fail(err, where + " 'ownership' must be single_copy|keep_host_for_streaming");
        if (rule.ownership == OwnershipPolicy::single_copy && !single_copy_allowed(rule.keep))
          return fail(err, where + " keeps its objects " + keep_name(rule.keep) +
                               " with ownership single_copy, but a single copy lives in one tier for the pass: "
                               "resident on the device or read in place (host_read) from pinned memory");
        if (rule.ownership == OwnershipPolicy::single_copy && rule.keep == Keep::resident && rule.has_host)
          return fail(err, where + " sets 'host' on a single-copy resident, which keeps no host copy during the "
                                   "pass (where its copy goes when it leaves is the runtime's)");
      }
      if (!parse_selector(rj, "layers", where.c_str(), &rule.has_layers, &rule.layers, err)) return false;
      if (!parse_selector(rj, "visits", where.c_str(), &rule.has_visits, &rule.visits, err)) return false;
      if (!parse_selector(rj, "parts", where.c_str(), &rule.has_parts, &rule.parts, err)) return false;
      out->rules.push_back(std::move(rule));
    }
  }
  return true;
}

bool load_hand_plan_file(const std::string& path, HandPlan* out, std::string* err) {
  std::ifstream in(path);
  if (!in) return fail(err, "cannot open hand plan file '" + path + "'");
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse_hand_plan_json(ss.str(), out, err);
}

bool build_hand_plan_walk(const HandPlan& plan, const ResourceManifest& manifest, WalkPlan* out,
                          std::string* err) {
  if (!out) return fail(err, "hand plan: no output walk plan");
  if (plan.pull_ahead < 1) return fail(err, "hand plan pull_ahead must be at least 1");

  // Every selector must name objects the manifest has, of the rule's kind.  A kind-only rule over a kind this
  // manifest (this phase, this shape) does not carry matches nothing and is allowed: e.g. a workspace/staging
  // rule on a prefill manifest with no mover buffers, or a graph rule where no graph is declared.
  for (size_t i = 0; i < plan.rules.size(); ++i) {
    const HandPlanRule& rule = plan.rules[i];
    const std::string where =
        "hand plan rule " + std::to_string(i) + " for kind '" + hand_plan_object_kind_name(rule.kind) + "'";
    const auto has_object = [&](auto&& pred) {
      for (const auto& o : manifest.objects)
        if (o.kind == rule.kind && pred(o)) return true;
      return false;
    };
    if (rule.has_layers) {
      for (int layer : rule.layers) {
        if (!has_object([&](const interfaces::ResourceObject& o) {
              return o.owner.kind == OwnerKind::layer && o.owner.index == layer;
            }))
          return fail(err, where + " names layer " + std::to_string(layer) +
                               ", but the manifest has no object of that kind for layer " +
                               std::to_string(layer));
      }
    }
    if (rule.has_visits) {
      for (int visit : rule.visits) {
        if (!has_object([&](const interfaces::ResourceObject& o) {
              return o.owner.kind == OwnerKind::visit && o.owner.index == visit;
            }))
          return fail(err, where + " names visit " + std::to_string(visit) +
                               ", but the manifest has no object of that kind for visit " +
                               std::to_string(visit));
      }
    }
    if (rule.has_parts) {
      for (int part : rule.parts) {
        if (!has_object([&](const interfaces::ResourceObject& o) { return o.part == part; }))
          return fail(err, where + " names part " + std::to_string(part) +
                               ", but the manifest has no object of that kind with part " +
                               std::to_string(part));
      }
    }
  }

  WalkPlan wp;
  wp.keep.assign(manifest.objects.size(), plan.default_keep);
  wp.hold_between_uses.assign(manifest.objects.size(), 0);
  wp.host_pageable.assign(manifest.objects.size(), 0);
  wp.pull_ahead = plan.pull_ahead;
  wp.stage_ahead = plan.stage_ahead;
  // Ownership only where a rule states it: a file without it keeps the empty vector (legacy keep-host behavior).
  const bool any_ownership =
      std::any_of(plan.rules.begin(), plan.rules.end(), [](const HandPlanRule& r) { return r.has_ownership; });
  if (any_ownership) wp.ownership.assign(manifest.objects.size(), OwnershipPolicy::keep_host_for_streaming);
  for (const HandPlanRule& rule : plan.rules) {
    for (const auto& o : manifest.objects) {
      if (!rule_matches(rule, o)) continue;
      wp.keep[size_t(o.id)] = rule.keep;
      if (rule.has_hold_between_uses) wp.hold_between_uses[size_t(o.id)] = rule.hold_between_uses;
      if (rule.has_host) wp.host_pageable[size_t(o.id)] = rule.host == HostTier::pageable ? 1 : 0;
      if (rule.has_ownership) wp.ownership[size_t(o.id)] = rule.ownership;
    }
  }

  // A graph exists only on the device (floor_plan's reason); streaming or lending one would price host bytes for
  // an object with no host copy.  Refuse, naming the object, rather than silently keeping it resident.
  for (const auto& o : manifest.objects) {
    if (o.kind == ObjectKind::graph && wp.keep[size_t(o.id)] != Keep::resident)
      return fail(err, "hand plan leaves graph object '" + o.name + "' (id " + std::to_string(o.id) + ") " +
                           keep_name(wp.keep[size_t(o.id)]) +
                           ", but a CUDA graph exists only on the device: a rule must keep it resident");
    if (wp.keep[size_t(o.id)] == Keep::host_read && !wp.host_pageable.empty() && wp.host_pageable[size_t(o.id)] != 0)
      return fail(err, "hand plan places '" + o.name + "' (id " + std::to_string(o.id) +
                           ") at host_read with host=pageable, but host_read requires pinned, GPU-accessible memory");
    // A later rule may change keep without restating ownership: the result must still be a legal pair.
    if (any_ownership && wp.ownership[size_t(o.id)] == OwnershipPolicy::single_copy &&
        !single_copy_allowed(wp.keep[size_t(o.id)]))
      return fail(err, "hand plan leaves '" + o.name + "' (id " + std::to_string(o.id) + ") " +
                           keep_name(wp.keep[size_t(o.id)]) +
                           " with ownership single_copy: a single copy is resident or host_read, so the rule that "
                           "changes its keep must also set ownership keep_host_for_streaming");
  }

  *out = std::move(wp);
  return true;
}

void apply_pinned_object_keys(const ResourceManifest& manifest, const std::unordered_set<uint64_t>& pinned_keys,
                              WalkPlan* wp) {
  if (!wp || wp->host_pageable.empty() || pinned_keys.empty()) return;
  for (const auto& o : manifest.objects) {
    if (size_t(o.id) >= wp->host_pageable.size()) continue;
    const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
    if (pinned_keys.count(k) > 0) wp->host_pageable[size_t(o.id)] = 0;
  }
}

namespace {

constexpr int kNotStated = -1;

// What a plan file states of one object (same_hand_plan_decisions).  kNotStated marks a field no reader of the
// placement reads, left to whatever an earlier rule (or, for a host tier, the runtime) put there.
struct FileDecision {
  Keep keep = Keep::streamed;
  int hold = 0;      // 0, 1 or kNotStated
  int pageable = 0;  // 0, 1 or kNotStated
  OwnershipPolicy ownership = OwnershipPolicy::keep_host_for_streaming;
  std::tuple<int, int, int, int> key() const { return {int(keep), hold, pageable, int(ownership)}; }
  bool operator==(const FileDecision& o) const { return key() == o.key(); }
};
using DecisionKey = std::tuple<int, int, int, int>;

uint8_t flag_at(const std::vector<uint8_t>& v, size_t id) { return id < v.size() ? v[id] : 0; }

FileDecision file_decision(const WalkPlan& wp, size_t id) {
  FileDecision d;
  d.keep = wp.keep[id];
  d.ownership = id < wp.ownership.size() ? wp.ownership[id] : OwnershipPolicy::keep_host_for_streaming;
  d.hold = d.keep == Keep::streamed ? int(flag_at(wp.hold_between_uses, id) != 0) : kNotStated;
  d.pageable = (d.keep == Keep::resident && d.ownership == OwnershipPolicy::single_copy)
                   ? kNotStated
                   : int(flag_at(wp.host_pageable, id) != 0);
  return d;
}

// Whether `c` already is `w` in every field `w` states.
bool settled(const FileDecision& c, const FileDecision& w) {
  return c.keep == w.keep && c.ownership == w.ownership && (w.hold == kNotStated || c.hold == w.hold) &&
         (w.pageable == kNotStated || c.pageable == w.pageable);
}

std::string describe_decision(const FileDecision& d) {
  std::string s = keep_name(d.keep);
  if (d.hold != kNotStated) s += d.hold ? " hold_between_uses=1" : " hold_between_uses=0";
  if (d.pageable != kNotStated) s += d.pageable ? " host=pageable" : " host=pinned";
  return s + " ownership=" + hand_plan_ownership_name(d.ownership);
}

const char* owner_word(OwnerKind k) {
  switch (k) {
    case OwnerKind::model: return "model";
    case OwnerKind::layer: return "layer";
    case OwnerKind::visit: return "visit";
    case OwnerKind::region: return "region";
    case OwnerKind::mover: return "mover";
  }
  return "owner";
}

std::string object_label(const interfaces::ResourceObject& o) {
  return "'" + o.name + "' (id " + std::to_string(o.id) + ": " + hand_plan_object_kind_name(o.kind) + ", " +
         owner_word(o.owner.kind) + " " + std::to_string(o.owner.index) + ", part " + std::to_string(o.part) + ")";
}

// Refuses (false, *err) a walk plan holding a decision no plan file can state (hand_plan_rules_from_walk).
bool plan_file_can_state(const ResourceManifest& m, const WalkPlan& wp, std::string* err) {
  const size_t n = m.objects.size();
  if (wp.keep.size() != n)
    return fail(err, "the walk plan places " + std::to_string(wp.keep.size()) + " objects, the manifest has " +
                         std::to_string(n));
  for (size_t i = 0; i < n; ++i)
    if (m.objects[i].id != int(i)) return fail(err, "manifest object ids must equal their index");
  const std::pair<const char*, size_t> sized[] = {{"hold_between_uses", wp.hold_between_uses.size()},
                                                  {"host_pageable", wp.host_pageable.size()},
                                                  {"ownership", wp.ownership.size()},
                                                  {"compute_target", wp.compute_target.size()}};
  for (const auto& [name, size] : sized)
    if (size != 0 && size != n) return fail(err, std::string("the walk plan's ") + name + " does not match the objects");
  if (wp.pull_ahead < 1) return fail(err, "pull_ahead must be at least 1");
  if (wp.stage_ahead < 0) return fail(err, "stage_ahead must be at least 0");
  if (!wp.host_tier.empty())
    return fail(err, "the walk plan fixes explicit host tiers (WalkPlan::host_tier), which a plan file does not "
                     "state: its 'host' is the open tier WalkPlan::host_pageable");
  for (size_t id = 0; id < n; ++id) {
    const auto& o = m.objects[id];
    const Keep k = wp.keep[id];
    if (!wp.compute_target.empty()) {
      const uint8_t own = k == Keep::host_read ? uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ) : uint8_t(FLYX_RES_COMPUTE_GPU);
      if (wp.compute_target[id] != own)
        return fail(err, object_label(o) + " runs on compute target " + std::to_string(int(wp.compute_target[id])) +
                             ", which a plan file cannot state (it states only the target its keep implies)");
    }
    if (id < wp.ownership.size() && wp.ownership[id] == OwnershipPolicy::single_copy && !single_copy_allowed(k))
      return fail(err, object_label(o) + " is " + keep_name(k) +
                           " with ownership single_copy, which a plan file refuses (single copies are resident or "
                           "host_read)");
    if (k == Keep::host_read && flag_at(wp.host_pageable, id) != 0)
      return fail(err, object_label(o) + " is host_read from pageable memory, which a plan file refuses");
    if (o.kind == ObjectKind::graph && k != Keep::resident)
      return fail(err, object_label(o) + " is a graph left " + keep_name(k) + ", which a plan file refuses");
  }
  return true;
}

}  // namespace

bool same_hand_plan_decisions(const ResourceManifest& m, const WalkPlan& want, const WalkPlan& got,
                              std::string* why) {
  if (!plan_file_can_state(m, want, why)) return false;
  std::string got_err;
  if (!plan_file_can_state(m, got, &got_err)) return fail(why, "the plan read back: " + got_err);
  if (want.pull_ahead != got.pull_ahead)
    return fail(why, "pull_ahead " + std::to_string(want.pull_ahead) + " reads back as " +
                         std::to_string(got.pull_ahead));
  if (want.stage_ahead != got.stage_ahead)
    return fail(why, "stage_ahead " + std::to_string(want.stage_ahead) + " reads back as " +
                         std::to_string(got.stage_ahead));
  for (size_t id = 0; id < m.objects.size(); ++id) {
    const FileDecision a = file_decision(want, id), b = file_decision(got, id);
    if (!(a == b))
      return fail(why, object_label(m.objects[id]) + " is " + describe_decision(a) + " but reads back " +
                           describe_decision(b));
  }
  return true;
}

bool hand_plan_rules_from_walk(const ResourceManifest& m, const WalkPlan& wp, HandPlan* out, std::string* err) {
  if (!out) return fail(err, "hand plan: no output");
  if (!plan_file_can_state(m, wp, err)) return false;
  out->pull_ahead = wp.pull_ahead;
  out->stage_ahead = wp.stage_ahead;
  out->default_keep = Keep::streamed;
  out->rules.clear();

  const size_t n = m.objects.size();
  std::vector<FileDecision> want(n), cur(n);  // cur: what the rules so far build (default_keep, pinned, keep-host)
  for (size_t id = 0; id < n; ++id) {
    want[id] = file_decision(wp, id);
    cur[id].keep = out->default_keep;
  }

  // Appends `rule` (kind and selectors given) stating `t`: keep, plus only the fields that change a matched object.
  // A rule that changes nothing is dropped unless `always`.
  auto emit = [&](HandPlanRule rule, const FileDecision& t, bool always) {
    bool changes = false, set_hold = false, set_host = false, set_own = false;
    for (const auto& o : m.objects) {
      if (!rule_matches(rule, o)) continue;
      const FileDecision& c = cur[size_t(o.id)];
      changes |= c.keep != t.keep;
      set_hold |= t.hold != kNotStated && c.hold != t.hold;
      set_host |= t.pageable != kNotStated && c.pageable != t.pageable;
      set_own |= c.ownership != t.ownership;
    }
    if (!(changes || set_hold || set_host || set_own || always)) return;
    rule.keep = t.keep;
    rule.has_hold_between_uses = set_hold;
    rule.hold_between_uses = set_hold ? uint8_t(t.hold) : 0;
    rule.has_host = set_host;
    rule.host = set_host && t.pageable ? HostTier::pageable : HostTier::pinned;
    rule.has_ownership = set_own;
    rule.ownership = t.ownership;
    for (const auto& o : m.objects) {
      if (!rule_matches(rule, o)) continue;
      FileDecision& c = cur[size_t(o.id)];
      c.keep = t.keep;
      if (set_hold) c.hold = t.hold;
      if (set_host) c.pageable = t.pageable;
      if (set_own) c.ownership = t.ownership;
    }
    out->rules.push_back(std::move(rule));
  };
  auto unsettled = [&](size_t id) { return !settled(cur[id], want[id]); };
  auto same_part_conflict = [&](size_t a, size_t b, const char* why_alike) {
    return fail(err, object_label(m.objects[a]) + " is " + describe_decision(want[a]) + " and " +
                         object_label(m.objects[b]) + " is " + describe_decision(want[b]) +
                         ", but no plan-file selector tells them apart (" + why_alike + ")");
  };

  static const ObjectKind kKinds[] = {ObjectKind::staging,        ObjectKind::graph,         ObjectKind::embed_weights,
                                      ObjectKind::head_weights,   ObjectKind::dense_weights, ObjectKind::expert_group,
                                      ObjectKind::drafter_weights, ObjectKind::kv_exact,     ObjectKind::kv_draft,
                                      ObjectKind::recurrent_state, ObjectKind::row_result,   ObjectKind::feature_tap};
  for (const ObjectKind kind : kKinds) {
    std::vector<size_t> ids;
    for (const auto& o : m.objects)
      if (o.kind == kind) ids.push_back(size_t(o.id));
    // The floor's device-only conventions stay in every file (staging lent, graph resident), so the file means the
    // same on a pass whose manifest carries such objects.
    const bool convention = kind == ObjectKind::staging || kind == ObjectKind::graph;
    HandPlanRule kind_rule;
    kind_rule.kind = kind;
    if (ids.empty()) {
      if (convention) {
        FileDecision t;
        t.keep = kind == ObjectKind::staging ? Keep::lent : Keep::resident;
        emit(kind_rule, t, true);
      }
      continue;
    }

    // 1. The kind's most common decision (ties: one its objects already have, then the lowest).
    std::map<DecisionKey, std::pair<int, FileDecision>> counts;
    for (size_t id : ids) {
      auto& e = counts[want[id].key()];
      ++e.first;
      e.second = want[id];
    }
    const FileDecision* base = nullptr;
    int base_count = -1;
    bool base_settled = false;
    for (const auto& [key, e] : counts) {
      const bool s = settled(cur[ids.front()], e.second);  // every object of the kind is still at the default
      if (e.first > base_count || (e.first == base_count && s && !base_settled)) {
        base = &e.second;
        base_count = e.first;
        base_settled = s;
      }
    }
    emit(kind_rule, *base, convention);

    // 2. Objects no layer or visit owns are told apart only by part (a parts rule also reaches layer- and
    //    visit-owned objects of those parts: steps 3 and 4 restate those).
    std::map<int, size_t> other_by_part;
    for (size_t id : ids) {
      const auto& o = m.objects[id];
      if (o.owner.kind == OwnerKind::layer || o.owner.kind == OwnerKind::visit) continue;
      const auto [it, fresh] = other_by_part.emplace(o.part, id);
      if (!fresh && !(want[it->second] == want[id]))
        return same_part_conflict(it->second, id, "neither is owned by a layer or a visit, and they share the part");
    }
    std::map<DecisionKey, std::pair<FileDecision, std::vector<int>>> part_rules;
    for (const auto& [part, first] : other_by_part) {
      bool need = false;
      for (size_t id : ids) {
        const auto& o = m.objects[id];
        need |= o.owner.kind != OwnerKind::layer && o.owner.kind != OwnerKind::visit && o.part == part && unsettled(id);
      }
      if (!need) continue;
      auto& g = part_rules[want[first].key()];
      g.first = want[first];
      g.second.push_back(part);
    }
    for (auto& [key, g] : part_rules) {
      HandPlanRule r = kind_rule;
      r.has_parts = true;
      r.parts = g.second;
      emit(r, g.first, false);
    }

    // 3-4. Each visit, then each layer: a whole-owner rule where its objects agree, else one rule per decision over
    //      the parts that need it; owners needing the same rule share one.
    for (const OwnerKind owner_kind : {OwnerKind::visit, OwnerKind::layer}) {
      std::map<int, std::vector<size_t>> owned;
      for (size_t id : ids)
        if (m.objects[id].owner.kind == owner_kind) owned[m.objects[id].owner.index].push_back(id);
      std::map<DecisionKey, std::pair<FileDecision, std::vector<int>>> whole;
      std::map<std::pair<DecisionKey, std::vector<int>>, std::pair<FileDecision, std::vector<int>>> split;
      for (const auto& [index, members] : owned) {
        bool uniform = true, need = false;
        for (size_t id : members) {
          uniform = uniform && want[id] == want[members.front()];
          need = need || unsettled(id);
        }
        if (!need) continue;
        if (uniform) {
          auto& g = whole[want[members.front()].key()];
          g.first = want[members.front()];
          g.second.push_back(index);
          continue;
        }
        std::map<int, size_t> by_part;
        for (size_t id : members) {
          const auto [it, fresh] = by_part.emplace(m.objects[id].part, id);
          if (!fresh && !(want[it->second] == want[id]))
            return same_part_conflict(it->second, id, "they share kind, owner and part");
        }
        std::map<DecisionKey, std::pair<FileDecision, std::vector<int>>> parts_of;
        for (const auto& [part, first] : by_part) {
          bool part_need = false;
          for (size_t id : members) part_need = part_need || (m.objects[id].part == part && unsettled(id));
          if (!part_need) continue;
          auto& g = parts_of[want[first].key()];
          g.first = want[first];
          g.second.push_back(part);
        }
        for (const auto& [key, g] : parts_of) {
          auto& s = split[{key, g.second}];
          s.first = g.first;
          s.second.push_back(index);
        }
      }
      auto owner_rule = [&](const std::vector<int>& owners) {
        HandPlanRule r = kind_rule;
        if (owner_kind == OwnerKind::visit) {
          r.has_visits = true;
          r.visits = owners;
        } else {
          r.has_layers = true;
          r.layers = owners;
        }
        return r;
      };
      for (const auto& [key, g] : whole) emit(owner_rule(g.second), g.first, false);
      for (const auto& [kp, g] : split) {
        HandPlanRule r = owner_rule(g.second);
        r.has_parts = true;
        r.parts = kp.second;
        emit(r, g.first, false);
      }
    }
  }

  for (size_t id = 0; id < n; ++id)
    if (unsettled(id))
      return fail(err, "the rules leave " + object_label(m.objects[id]) + " " + describe_decision(cur[id]) +
                           " instead of " + describe_decision(want[id]));
  return true;
}

ManifestRequest hand_plan_request(const HandPlan& plan, const ManifestRequest& base) {
  ManifestRequest req = base;
  req.phase = ManifestPhase::prefill;
  req.rows = plan.shape.rows;
  req.pass_rows =
      (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) ? plan.shape.pass_rows : plan.shape.rows;
  req.order = plan.shape.order;
  req.sub_rows = plan.shape.order == ManifestOrder::layer_by_layer
                     ? effective_sub_rows(req.pass_rows, plan.shape.sub_rows)
                     : 0;
  return req;
}

bool check_hand_plan_shape(const HandPlan& plan, const ManifestRequest& actual, std::string* err) {
  const int want_pass =
      (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) ? plan.shape.pass_rows : plan.shape.rows;
  const EffectiveShape want = effective_shape(plan.shape.rows, want_pass, plan.shape.order, plan.shape.sub_rows);
  if (actual.phase != ManifestPhase::prefill)
    return fail(err, "hand plan shape mismatch: plan names a prefill shape (" + describe_shape(want) +
                         "), but the request runs phase " +
                         (actual.phase == ManifestPhase::decode ? "decode" : "unknown"));
  const int actual_rows = actual.rows > 0 ? actual.rows : actual.pass_rows;
  const EffectiveShape got = effective_shape(actual_rows, actual.pass_rows, actual.order, actual.sub_rows);
  if (got.rows != want.rows || got.pass_rows != want.pass_rows || got.order != want.order ||
      got.sub_rows != want.sub_rows)
    return fail(err, "hand plan shape mismatch: plan names (" + describe_shape(want) +
                         "), but the request actually runs (" + describe_shape(got) + ")");
  return true;
}

uint64_t paged_prefill_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                      uint64_t live_reserve_floor, uint64_t granularity) {
  if (granularity > 0 && live_reserve_floor > 0) {
    return override_bytes >= 0 ? std::max(uint64_t(override_bytes), live_reserve_floor) : live_reserve_floor;
  }
  return effective_device_reserve(total_vram, gpu_paged, override_bytes, live_reserve_floor);
}

uint64_t synced_steady_decode_device_bytes(uint64_t frozen_device_bytes, uint64_t post_device_bytes) {
  return post_device_bytes > 0 ? post_device_bytes : frozen_device_bytes;
}

PrefillBudgets compute_prefill_budgets(const PrefillBudgetInputs& in) {
  // Every sum saturates at UINT64_MAX: an ordinary addition wraps a saturated need (or credit) pool back to a
  // small value and would read as room. Saturating both sides can only understate the difference, never allow
  // past a need that exhausted the pool; normal inputs are far below the cap and unchanged.
  const auto saturating_add = [](uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
  };
  PrefillBudgets out;
  if (in.device_total_bytes > 0) {
    const uint64_t reserve = paged_prefill_device_reserve(
        in.device_total_bytes, in.gpu_memory_paged, in.device_reserve_override_bytes,
        in.device_reserve_floor_bytes, in.device_granularity_bytes);
    const uint64_t usable_base = saturating_add(
        saturating_add(in.device_free_bytes, in.live_paged_pool_device_bytes), in.reclaimable_device_bytes);
    const uint64_t non_pool_need = saturating_add(
        saturating_add(reserve, in.pending_unpaged_session_device_bytes),
        in.pending_prefill_carried_device_bytes);
    out.device_bytes = usable_base > non_pool_need ? std::max<uint64_t>(1, usable_base - non_pool_need) : 1;
  }
  if (in.pinned_cap_bytes > 0) {
    const uint64_t reusable = std::min(
        in.pinned_usage_bytes,
        saturating_add(in.live_paged_pinned_bytes, in.reclaimable_pinned_bytes));
    const uint64_t non_weight_pinned =
        saturating_add(in.pinned_usage_bytes - reusable, in.pending_session_pinned_host_bytes);
    out.pinned_bytes = in.pinned_cap_bytes > non_weight_pinned
                           ? std::max<uint64_t>(1, in.pinned_cap_bytes - non_weight_pinned)
                           : 1;
  }
  if (in.ram_available_bytes > 0) {
    const uint64_t total_ram_pool = saturating_add(
        saturating_add(in.ram_available_bytes, in.legacy_freed_host_bytes), in.live_paged_host_bytes);
    out.ram_bytes = total_ram_pool > in.pending_session_pinned_host_bytes
                        ? std::max<uint64_t>(1, total_ram_pool - in.pending_session_pinned_host_bytes)
                        : 1;
  }
  return out;
}

namespace {
bool check_device_and_pinned_fit(const WalkResult& wr, const ResourceManifest& m, uint64_t device_budget_bytes,
                                 uint64_t pinned_budget_bytes, std::string* err) {
  if (!wr.valid) {
    if (err) *err = std::string("hand plan walk failed: ") + (wr.error ? wr.error : "invalid manifest");
    return false;
  }
  // Fit against what the physical VRAM pool actually holds (granule-rounded resident + lent + pre-mapped
  // transient arena), not the unrounded logical sum: the pool maps 2 MiB granules and holds the transient arena
  // for the whole pass.  A decode plan's pageable expert stage sits beside the pool (pageable_stage.h).
  const uint64_t device_need = walk_device_need(wr);
  const int need_step =
      wr.held_peak_bytes > 0 && wr.held_peak_step >= 0 ? wr.held_peak_step : wr.peak_step;
  if (device_budget_bytes > 0 && device_need > device_budget_bytes) {
    if (!err) return false;
    const std::string stage =
        wr.pageable_stage_bytes > 0 ? " with a pageable expert stage of " + fmt_bytes(wr.pageable_stage_bytes) : "";
    return fail(err, "hand plan does not fit the device budget at " + live_at_step(wr, m, need_step) +
                         ": peak held " + fmt_bytes(device_need) + stage + " (logical peak " +
                         fmt_bytes(wr.peak_bytes) + ") exceeds budget " + fmt_bytes(device_budget_bytes) +
                         " by shortfall " + fmt_bytes(device_need - device_budget_bytes));
  }
  if (pinned_budget_bytes > 0 && wr.host_peak_bytes > pinned_budget_bytes) {
    if (!err) return false;
    return fail(err, "hand plan does not fit the pinned host budget at step " +
                         std::to_string(wr.host_peak_step) + ": live host-backed peak " +
                         fmt_bytes(wr.host_peak_bytes) + ", budget " + fmt_bytes(pinned_budget_bytes) +
                         ", shortfall " + fmt_bytes(wr.host_peak_bytes - pinned_budget_bytes));
  }
  return true;
}
}  // namespace

bool check_hand_plan_fit(const WalkResult& wr, const ResourceManifest& m, uint64_t device_budget_bytes,
                         uint64_t pinned_budget_bytes, std::string* err, uint64_t ram_budget_bytes,
                         uint64_t legacy_freed_host_bytes) {
  if (!check_device_and_pinned_fit(wr, m, device_budget_bytes, pinned_budget_bytes, err)) return false;
  // Net private pageable RAM fit:
  // `ram_budget_bytes` (`os::system_memory().available`) is observed after backend open(), so it already excludes
  // `legacy_freed_host_bytes` held by legacy LayerRing / MappedExperts weight caches. Paged migration frees those
  // legacy host buffers layer-by-layer as it fills the paged slabs (peak = final + 1 layer), so the net new
  // private RAM that migration adds beyond what open() already holds is:
  //   net_private_bytes = max(0, wr.private_pageable_bytes - legacy_freed_host_bytes).
  // (Equivalently: wr.private_pageable_bytes <= ram_budget_bytes + legacy_freed_host_bytes; standalone callers
  // after migration or without legacy caches pass legacy_freed_host_bytes = 0.)
  if (ram_budget_bytes > 0) {
    const uint64_t credited = std::min(wr.private_pageable_bytes, legacy_freed_host_bytes);
    const uint64_t net_private_bytes = wr.private_pageable_bytes - credited;
    if (net_private_bytes > ram_budget_bytes) {
      if (!err) return false;
      return fail(err, "hand plan does not fit available RAM for its private pageable host copies: final private " +
                           fmt_bytes(wr.private_pageable_bytes) + ", legacy freed " +
                           fmt_bytes(legacy_freed_host_bytes) + ", net need " + fmt_bytes(net_private_bytes) +
                           ", available " + fmt_bytes(ram_budget_bytes) + ", shortfall " +
                           fmt_bytes(net_private_bytes - ram_budget_bytes));
    }
  }
  return true;
}

bool check_hand_plan_fit(const WalkResult& wr, const ResourceManifest& m, const PrefillBudgets& budgets,
                         std::string* err) {
  if (!check_device_and_pinned_fit(wr, m, budgets.device_bytes, budgets.pinned_bytes, err)) return false;
  if (budgets.ram_bytes > 0) {
    const uint64_t total_private = wr.host_peak_bytes + wr.private_pageable_bytes;
    if (total_private > budgets.ram_bytes) {
      if (!err) return false;
      return fail(err, "hand plan does not fit private host RAM budget: pinned peak " +
                           fmt_bytes(wr.host_peak_bytes) + " + private pageable " +
                           fmt_bytes(wr.private_pageable_bytes) + " = " + fmt_bytes(total_private) +
                           ", budget " + fmt_bytes(budgets.ram_bytes) + ", shortfall " +
                           fmt_bytes(total_private - budgets.ram_bytes));
    }
  }
  return true;
}

}  // namespace flyx::plan
