// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hand_plan.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pageable_stage.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <sstream>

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
  for (const Keep k : {Keep::resident, Keep::streamed, Keep::lent, Keep::host_read})
    if (s == hand_plan_keep_name(k)) return *out = k, true;
  return false;
}

bool parse_ownership(const std::string& s, OwnershipPolicy* out) {
  for (const OwnershipPolicy o : {OwnershipPolicy::single_copy, OwnershipPolicy::keep_host_for_streaming})
    if (s == hand_plan_ownership_name(o)) return *out = o, true;
  return false;
}

bool parse_kind(const std::string& s, ObjectKind* out) {
  // The names are the kinds' own (object_kind_name).  Two words the owner wrote in the plan sketch are aliases: "dense"
  // is dense_weights and "workspace" is staging (the mover's buffers; a step's workspace is not an object and the walk
  // always counts it, lent from the pool for that step).
  if (s == "dense") return *out = ObjectKind::dense_weights, true;
  if (s == "workspace") return *out = ObjectKind::staging, true;
  for (int k = 0; k < int(ObjectKind::workspace); ++k)
    if (s == object_kind_name(ObjectKind(k))) return *out = ObjectKind(k), true;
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
      by_kind[item.object < 0 ? "workspace" : object_kind_name(item.kind)] += item.bytes;
    ss << "; by kind:";
    for (const auto& [kind, bytes] : by_kind) ss << " " << kind << " " << fmt_bytes(bytes) << ";";
  }
  return ss.str();
}

}  // namespace

bool HandPlanRule::matches(const interfaces::ResourceObject& o) const {
  const auto named = [](const std::vector<int>& xs, int x) { return std::find(xs.begin(), xs.end(), x) != xs.end(); };
  return o.kind == kind && (!has_layers || (o.owner.kind == OwnerKind::layer && named(layers, o.owner.index))) &&
         (!has_visits || (o.owner.kind == OwnerKind::visit && named(visits, o.owner.index))) &&
         (!has_parts || named(parts, o.part));
}

const char* hand_plan_keep_name(Keep keep) {
  switch (keep) {
    case Keep::resident: return "resident";
    case Keep::streamed: return "streamed";
    case Keep::lent: return "lent";
    case Keep::host_read: return "host_read";
  }
  return "?";
}

const char* hand_plan_ownership_name(OwnershipPolicy ownership) {
  return ownership == OwnershipPolicy::single_copy ? "single_copy" : "keep_host_for_streaming";
}

namespace {

// Reads a plan file's JSON, one function for each part of it.  What it refuses it throws as a BadPlan.
struct BadPlan {
  std::string why;
};
[[noreturn]] void refuse(std::string why) { throw BadPlan{std::move(why)}; }

using Json = nlohmann::json;

const Json* field(const Json& j, const char* key) {
  const auto it = j.find(key);
  return it == j.end() ? nullptr : &*it;
}

void check_keys(const Json& j, std::initializer_list<const char*> known, const std::string& unknown) {
  for (const auto& item : j.items())
    if (std::none_of(known.begin(), known.end(), [&](const char* key) { return item.key() == key; }))
      refuse(unknown + " key '" + item.key() + "'");
}

// The integer field `key`, `absent` where there is none.
int read_int(const Json& j, const char* key, int lo, int hi, int absent, const std::string& where) {
  const Json* const v = field(j, key);
  if (!v) return absent;
  if (!v->is_number_integer() || v->get<int64_t>() < lo || v->get<int64_t>() > hi)
    refuse(where + " '" + key + "' must be an integer between " + std::to_string(lo) + " and " + std::to_string(hi));
  return int(v->get<int64_t>());
}

std::string read_text(const Json& j, const char* key) {
  const Json* const v = field(j, key);
  if (v && !v->is_string()) refuse(std::string("hand plan '") + key + "' must be a string");
  return v ? v->get<std::string>() : std::string();
}

// A field that holds one of a few words, which `parse` knows.  False where there is none.
template <class T>
bool read_word(const Json& j, const char* key, bool (*parse)(const std::string&, T*), const char* words,
               const std::string& where, T* out) {
  const Json* const v = field(j, key);
  if (v && (!v->is_string() || !parse(v->get<std::string>(), out)))
    refuse(where + " '" + key + "' must be " + words);
  return v != nullptr;
}

constexpr const char* kKeepWords = "resident|streamed|lent|host_read";

HandPlanShape read_shape(const Json& j) {
  check_keys(j, {"rows", "width", "pass_rows", "order", "sub_rows"}, "hand plan unknown shape");
  constexpr int kMost = 1 << 30;
  const std::string where = "hand plan shape";
  const int rows = read_int(j, "rows", 1, kMost, 0, where), width = read_int(j, "width", 1, kMost, 0, where);
  if (rows == 0 && width == 0) refuse("hand plan shape.rows must be a positive integer");
  if (rows != 0 && width != 0 && rows != width)
    refuse("hand plan shape.rows (" + std::to_string(rows) + ") and shape.width (" + std::to_string(width) +
           ") disagree");
  HandPlanShape shape;
  shape.rows = rows != 0 ? rows : width;
  const int pass_rows = read_int(j, "pass_rows", 0, kMost, 0, where);
  shape.pass_rows = pass_rows < shape.rows ? pass_rows : 0;
  if (const Json* const v = field(j, "order")) {
    if (!v->is_string()) refuse("hand plan shape.order must be a string");
    const std::string order = v->get<std::string>();
    for (const ManifestOrder o : {ManifestOrder::pass_by_pass, ManifestOrder::layer_by_layer})
      if (order == order_name(o)) shape.order = o;
    if (order != order_name(shape.order))
      refuse("hand plan shape.order '" + order + "' must be 'pass_by_pass' or 'layer_by_layer'");
  }
  const int sub_rows = read_int(j, "sub_rows", 0, kMost, 0, where);
  // pass_by_pass: one pass a visit, whatever sub_rows spelled (0 or pass_rows)
  if (shape.order == ManifestOrder::layer_by_layer) {
    const int pass = shape.pass_rows > 0 ? shape.pass_rows : shape.rows;
    shape.sub_rows = sub_rows > 0 ? std::min(sub_rows, pass) : pass;
  }
  return shape;
}

// pull_ahead (canonical), or ring_visits x with pull_ahead = x - 1 ("keep x visits" is a ring of x).  Any depth is
// fine: the executor waits on a ring of pull_ahead + 1 event slots, indexed by the step that issued each pull.  (The
// runtime still refuses a depth beyond the step count at load.)
int read_pull_ahead(const Json& j) {
  const int pull_ahead = read_int(j, "pull_ahead", 1, 1000000, 0, "hand plan");
  const int ring_visits = read_int(j, "ring_visits", 2, 1000001, 0, "hand plan");
  if (pull_ahead != 0 && ring_visits != 0 && pull_ahead != ring_visits - 1)
    refuse("hand plan pull_ahead (" + std::to_string(pull_ahead) + ") and ring_visits (" +
           std::to_string(ring_visits) + ") disagree: pull_ahead is ring_visits - 1");
  return pull_ahead != 0 ? pull_ahead : ring_visits != 0 ? ring_visits - 1 : 1;
}

// default_keep (canonical), or "default".
Keep read_default_keep(const Json& j) {
  Keep named = HandPlan{}.default_keep, other = named;
  const bool has = read_word(j, "default_keep", parse_keep, kKeepWords, "hand plan", &named);
  const bool has_other = read_word(j, "default", parse_keep, kKeepWords, "hand plan", &other);
  if (has && has_other && named != other) refuse("hand plan default_keep and default disagree");
  return has ? named : other;
}

bool read_hold(const Json& v, const std::string& where) {
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer() && (v.get<int64_t>() == 0 || v.get<int64_t>() == 1)) return v.get<int64_t>() == 1;
  refuse(where + " 'hold_between_uses' must be 0, 1, true or false");
}

// A selector: "all" (any, as where there is none) or a non-empty array of non-negative integers.
bool read_selector(const Json& j, const char* key, const std::string& where, std::vector<int>* out) {
  const Json* const v = field(j, key);
  if (!v || (v->is_string() && v->get<std::string>() == "all")) return false;
  if (!v->is_array() || v->empty())
    refuse(where + " '" + key + "' must be \"all\" or a non-empty array of integers");
  for (const Json& x : *v) {
    if (!x.is_number_integer() || x.get<int64_t>() < 0 || x.get<int64_t>() > 1000000)
      refuse(where + " '" + key + "' entries must be non-negative integers");
    out->push_back(int(x.get<int64_t>()));
  }
  return true;
}

HandPlanRule read_rule(const Json& j, const std::string& where) {
  if (!j.is_object()) refuse(where + " must be an object");
  check_keys(j, {"kind", "keep", "hold_between_uses", "host", "ownership", "layers", "visits", "parts"},
             where + " unknown");
  HandPlanRule rule;
  const Json* const kind = field(j, "kind");
  if (!kind || !kind->is_string()) refuse(where + " 'kind' must be a string naming an object kind");
  if (!parse_kind(kind->get<std::string>(), &rule.kind))
    refuse(where + " names unknown object kind '" + kind->get<std::string>() + "'");
  if (!read_word(j, "keep", parse_keep, kKeepWords, where, &rule.keep))
    refuse(where + " 'keep' must be " + kKeepWords);
  rule.has_host = read_word(j, "host", parse_host, "pinned|pageable", where, &rule.host);
  if (const Json* const hold = field(j, "hold_between_uses")) {
    rule.has_hold_between_uses = true;
    rule.hold_between_uses = read_hold(*hold, where);
  }
  rule.has_ownership =
      read_word(j, "ownership", parse_ownership, "single_copy|keep_host_for_streaming", where, &rule.ownership);
  if (rule.has_ownership && rule.ownership == OwnershipPolicy::single_copy) {
    if (!single_copy_allowed(rule.keep))
      refuse(where + " keeps its objects " + hand_plan_keep_name(rule.keep) +
             " with ownership single_copy, but a single copy lives in one tier for the pass: resident on the device "
             "or read in place (host_read) from pinned memory");
    if (rule.keep == Keep::resident && rule.has_host)
      refuse(where + " sets 'host' on a single-copy resident, which keeps no host copy during the pass (where its "
                     "copy goes when it leaves is the runtime's)");
  }
  rule.has_layers = read_selector(j, "layers", where, &rule.layers);
  rule.has_visits = read_selector(j, "visits", where, &rule.visits);
  rule.has_parts = read_selector(j, "parts", where, &rule.parts);
  return rule;
}

HandPlan read_plan(const Json& j) {
  if (!j.is_object()) refuse("hand plan root must be a JSON object");
  check_keys(j, {"name", "model", "description", "comment", "shape", "pull_ahead", "ring_visits", "stage_ahead",
                 "default_keep", "default", "expert_group_size", "rules"},
             "hand plan unknown top-level");
  HandPlan plan;
  plan.name = read_text(j, "name");
  plan.model = read_text(j, "model");
  (void)read_text(j, "description");
  (void)read_text(j, "comment");
  // Required: a plan file names the shape its request runs as.
  const Json* const shape = field(j, "shape");
  if (!shape || !shape->is_object()) refuse("hand plan 'shape' must be an object");
  plan.shape = read_shape(*shape);
  plan.pull_ahead = read_pull_ahead(j);
  plan.stage_ahead = read_int(j, "stage_ahead", 0, 1000000, plan.stage_ahead, "hand plan");
  plan.expert_group_size = read_int(j, "expert_group_size", 1, 1000000, plan.expert_group_size, "hand plan");
  plan.default_keep = read_default_keep(j);
  if (const Json* const rules = field(j, "rules")) {
    if (!rules->is_array()) refuse("hand plan 'rules' must be an array");
    for (const Json& rule : *rules)
      plan.rules.push_back(read_rule(rule, "hand plan rule " + std::to_string(plan.rules.size())));
  }
  return plan;
}

}  // namespace

bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err) {
  if (!out) return fail(err, "hand plan: no output");
  *out = {};
  try {
    *out = read_plan(Json::parse(text));
    return true;
  } catch (const BadPlan& bad) {
    return fail(err, bad.why);
  } catch (const std::exception& e) {
    return fail(err, std::string("hand plan JSON parse error: ") + e.what());
  }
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
        "hand plan rule " + std::to_string(i) + " for kind '" + object_kind_name(rule.kind) + "'";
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
      if (!rule.matches(o)) continue;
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
                           hand_plan_keep_name(wp.keep[size_t(o.id)]) +
                           ", but a CUDA graph exists only on the device: a rule must keep it resident");
    if (wp.keep[size_t(o.id)] == Keep::host_read && !wp.host_pageable.empty() && wp.host_pageable[size_t(o.id)] != 0)
      return fail(err, "hand plan places '" + o.name + "' (id " + std::to_string(o.id) +
                           ") at host_read with host=pageable, but host_read requires pinned, GPU-accessible memory");
    // A later rule may change keep without restating ownership: the result must still be a legal pair.
    if (any_ownership && wp.ownership[size_t(o.id)] == OwnershipPolicy::single_copy &&
        !single_copy_allowed(wp.keep[size_t(o.id)]))
      return fail(err, "hand plan leaves '" + o.name + "' (id " + std::to_string(o.id) + ") " +
                           hand_plan_keep_name(wp.keep[size_t(o.id)]) +
                           " with ownership single_copy: a single copy is resident or host_read, so the rule that "
                           "changes its keep must also set ownership keep_host_for_streaming");
  }

  *out = std::move(wp);
  return true;
}

void apply_pinned_object_keys(const ResourceManifest& manifest, const KeySet& pinned_keys,
                              WalkPlan* wp) {
  if (!wp || wp->host_pageable.empty() || pinned_keys.empty()) return;
  for (const auto& o : manifest.objects) {
    if (size_t(o.id) >= wp->host_pageable.size()) continue;
    if (pinned_keys.count(unscoped_object_key_of(o)) > 0) wp->host_pageable[size_t(o.id)] = 0;
  }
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

uint64_t kept_pinned_bytes(uint64_t own_pinned_peak, uint64_t own_private_pageable, uint64_t session_pinned_peak,
                           const PrefillBudgets& budgets) {
  if (session_pinned_peak <= own_pinned_peak) return 0;
  uint64_t kept = session_pinned_peak - own_pinned_peak;
  const auto room = [](uint64_t budget, uint64_t used) { return budget > used ? budget - used : uint64_t{0}; };
  if (const PinnedCap pin = budgets.pinned_cap(); pin.capped())
    kept = std::min(kept, pin.less(own_pinned_peak).bytes());
  if (budgets.ram_bytes > 0) {
    const uint64_t own_ram = own_private_pageable > std::numeric_limits<uint64_t>::max() - own_pinned_peak
                                 ? std::numeric_limits<uint64_t>::max()
                                 : own_pinned_peak + own_private_pageable;
    kept = std::min(kept, room(budgets.ram_bytes, own_ram));
  }
  return kept;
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
    const uint64_t non_pool_need = saturating_add(reserve, in.pending_unpaged_session_device_bytes);
    out.device_bytes = usable_base > non_pool_need ? std::max<uint64_t>(1, usable_base - non_pool_need) : 1;
  }
  if (in.pinned_cap_bytes > 0) {
    const uint64_t reusable = std::min(in.pinned_usage_bytes, in.live_paged_pinned_bytes);
    const uint64_t non_weight_pinned =
        saturating_add(in.pinned_usage_bytes - reusable, in.pending_session_pinned_host_bytes);
    out.pinned_bytes = in.pinned_cap_bytes > non_weight_pinned
                           ? std::max<uint64_t>(1, in.pinned_cap_bytes - non_weight_pinned)
                           : 1;
  }
  if (in.ram_available_bytes > 0) {
    const uint64_t total_ram_pool = saturating_add(in.ram_available_bytes, in.live_paged_host_bytes);
    // What the host keeps free (the kernel's watermark, the executable's pages, the runtime's growth past its plan,
    // or --ram-reserve) is no weight's, as the K/V tier and the PLE table leave it (host_room_for).
    const uint64_t ram_need = saturating_add(in.pending_session_pinned_host_bytes, in.ram_keep_bytes);
    out.ram_bytes = total_ram_pool > ram_need ? std::max<uint64_t>(1, total_ram_pool - ram_need) : 1;
  }
  return out;
}

bool check_hand_plan_fit(const WalkResult& wr, const ResourceManifest& m, const PrefillBudgets& budgets,
                         std::string* err) {
  if (!wr.valid) {
    if (err) *err = std::string("hand plan walk failed: ") + (wr.error ? wr.error : "invalid manifest");
    return false;
  }
  // Against what the pool holds for the whole pass, not the logical sum of its fullest step.  A decode plan's pageable
  // expert stage sits beside the pool (pageable_stage.h).
  const uint64_t device_need = walk_device_need(wr);
  if (budgets.device_bytes > 0 && device_need > budgets.device_bytes) {
    if (!err) return false;
    const std::string stage =
        wr.pageable_stage_bytes > 0 ? " with a pageable expert stage of " + fmt_bytes(wr.pageable_stage_bytes) : "";
    return fail(err, "hand plan does not fit the device budget at " + live_at_step(wr, m, wr.peak_step) +
                         ": peak held " + fmt_bytes(device_need) + stage + " (logical peak " +
                         fmt_bytes(wr.peak_bytes) + ") exceeds budget " + fmt_bytes(budgets.device_bytes) +
                         " by shortfall " + fmt_bytes(device_need - budgets.device_bytes));
  }
  if (!budgets.pinned_cap().holds(wr.host_peak_bytes)) {
    if (!err) return false;
    return fail(err, "hand plan does not fit the pinned host budget at step " +
                         std::to_string(wr.host_peak_step) + ": live host-backed peak " +
                         fmt_bytes(wr.host_peak_bytes) + ", budget " + fmt_bytes(budgets.pinned_bytes) +
                         ", shortfall " + fmt_bytes(wr.host_peak_bytes - budgets.pinned_bytes));
  }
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
