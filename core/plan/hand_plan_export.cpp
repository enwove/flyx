// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hand_plan_export.h"

#include <algorithm>
#include <compare>
#include <exception>
#include <map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

bool fail(std::string* err, const std::string& why) {
  if (err) *err = why;
  return false;
}

constexpr int kNotStated = -1;

// What a plan file states of one object (same_hand_plan_decisions).  kNotStated marks a field no reader of the
// placement reads, left to whatever an earlier rule (or, for a host tier, the runtime) put there.
struct FileDecision {
  Keep keep = Keep::streamed;
  int hold = 0;      // 0, 1 or kNotStated
  int pageable = 0;  // 0, 1 or kNotStated
  OwnershipPolicy ownership = OwnershipPolicy::keep_host_for_streaming;
  auto operator<=>(const FileDecision&) const = default;
};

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
  std::string s = hand_plan_keep_name(d.keep);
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
    case OwnerKind::drafter: return "drafter";
  }
  return "owner";
}

std::string object_label(const ResourceObject& o) {
  return "'" + o.name + "' (id " + std::to_string(o.id) + ": " + object_kind_name(o.kind) + ", " +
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
    if (size != 0 && size != n)
      return fail(err, std::string("the walk plan's ") + name + " does not match the objects");
  if (wp.pull_ahead < 1) return fail(err, "pull_ahead must be at least 1");
  if (wp.stage_ahead < 0) return fail(err, "stage_ahead must be at least 0");
  if (!wp.host_tier.empty())
    return fail(err, "the walk plan fixes explicit host tiers (WalkPlan::host_tier), which a plan file does not "
                     "state: its 'host' is the open tier WalkPlan::host_pageable");
  for (size_t id = 0; id < n; ++id) {
    const auto& o = m.objects[id];
    const Keep k = wp.keep[id];
    if (!wp.compute_target.empty()) {
      const auto own = uint8_t(k == Keep::host_read ? FLYX_RES_COMPUTE_GPU_HOST_READ : FLYX_RES_COMPUTE_GPU);
      if (wp.compute_target[id] != own)
        return fail(err, object_label(o) + " runs on compute target " + std::to_string(int(wp.compute_target[id])) +
                             ", which a plan file cannot state (it states only the target its keep implies)");
    }
    if (id < wp.ownership.size() && wp.ownership[id] == OwnershipPolicy::single_copy && !single_copy_allowed(k))
      return fail(err, object_label(o) + " is " + hand_plan_keep_name(k) +
                           " with ownership single_copy, which a plan file refuses (single copies are resident or "
                           "host_read)");
    if (k == Keep::host_read && flag_at(wp.host_pageable, id) != 0)
      return fail(err, object_label(o) + " is host_read from pageable memory, which a plan file refuses");
    if (o.kind == ObjectKind::graph && k != Keep::resident)
      return fail(err, object_label(o) + " is a graph left " + hand_plan_keep_name(k) + ", which a plan file refuses");
  }
  return true;
}

// Writes a walk plan's rules one by one, with what the rules so far make of every object.
class RuleWriter {
 public:
  RuleWriter(const ResourceManifest& m, const WalkPlan& wp, HandPlan* out, std::string* err)
      : m_(m), out_(out), err_(err), made_(m.objects.size()) {
    for (size_t id = 0; id < m.objects.size(); ++id) {
      want_.push_back(file_decision(wp, id));
      made_[id].keep = out->default_keep;
    }
  }

  bool write() {
    for (const ObjectKind kind :
         {ObjectKind::staging, ObjectKind::graph, ObjectKind::embed_weights, ObjectKind::head_weights,
          ObjectKind::dense_weights, ObjectKind::expert_group, ObjectKind::drafter_weights, ObjectKind::kv_exact,
          ObjectKind::kv_draft, ObjectKind::recurrent_state, ObjectKind::row_result, ObjectKind::feature_tap})
      if (!write_kind(kind)) return false;
    for (size_t id = 0; id < want_.size(); ++id)
      if (unsettled(id))
        return fail(err_, "the rules leave " + object_label(m_.objects[id]) + " " + describe_decision(made_[id]) +
                              " instead of " + describe_decision(want_[id]));
    return true;
  }

 private:
  using Ids = std::vector<size_t>;
  using ByDecision = std::map<FileDecision, std::vector<int>>;  // the layers, visits or parts that want it

  bool unsettled(size_t id) const { return !settled(made_[id], want_[id]); }

  // Appends `rule` (kind and selectors given) stating `t`: keep, plus only the fields that change a matched object.
  // A rule that changes nothing is dropped unless `always`.
  void emit(HandPlanRule rule, const FileDecision& t, bool always = false) {
    std::vector<FileDecision*> matched;
    for (const ResourceObject& o : m_.objects)
      if (rule.matches(o)) matched.push_back(&made_[size_t(o.id)]);
    const auto changes = [&](auto FileDecision::*field) {
      return std::any_of(matched.begin(), matched.end(), [&](const FileDecision* d) { return d->*field != t.*field; });
    };
    rule.has_hold_between_uses = t.hold != kNotStated && changes(&FileDecision::hold);
    rule.has_host = t.pageable != kNotStated && changes(&FileDecision::pageable);
    rule.has_ownership = changes(&FileDecision::ownership);
    if (!always && !changes(&FileDecision::keep) && !rule.has_hold_between_uses && !rule.has_host &&
        !rule.has_ownership)
      return;
    rule.keep = t.keep;
    rule.hold_between_uses = rule.has_hold_between_uses ? uint8_t(t.hold) : 0;
    rule.host = rule.has_host && t.pageable ? HostTier::pageable : HostTier::pinned;
    rule.ownership = t.ownership;
    for (FileDecision* d : matched) {
      d->keep = t.keep;
      d->ownership = t.ownership;
      if (rule.has_hold_between_uses) d->hold = t.hold;
      if (rule.has_host) d->pageable = t.pageable;
    }
    out_->rules.push_back(std::move(rule));
  }

  bool write_kind(ObjectKind kind) {
    Ids ids, unowned;
    std::map<int, Ids> by_visit, by_layer;
    for (const ResourceObject& o : m_.objects) {
      if (o.kind != kind) continue;
      ids.push_back(size_t(o.id));
      (o.owner.kind == OwnerKind::visit   ? by_visit[o.owner.index]
       : o.owner.kind == OwnerKind::layer ? by_layer[o.owner.index]
                                          : unowned)
          .push_back(size_t(o.id));
    }
    HandPlanRule rule;
    rule.kind = kind;
    // The floor's device-only conventions stay in every file (staging lent, graph resident), so the file means the
    // same on a pass whose manifest carries such objects.
    const bool convention = kind == ObjectKind::staging || kind == ObjectKind::graph;
    if (ids.empty()) {
      FileDecision t;
      t.keep = kind == ObjectKind::staging ? Keep::lent : Keep::resident;
      if (convention) emit(rule, t, true);
      return true;
    }
    emit(rule, most_common(ids), convention);
    // A rule by part also reaches the objects of those parts that a visit or a layer owns: their own rules, which
    // follow, state those again.
    return write_unowned(rule, unowned) &&
           write_owned(rule, &HandPlanRule::has_visits, &HandPlanRule::visits, by_visit) &&
           write_owned(rule, &HandPlanRule::has_layers, &HandPlanRule::layers, by_layer);
  }

  // The decision most objects of a kind want; of several, one its objects already have, then the lowest.
  FileDecision most_common(const Ids& ids) const {
    std::map<FileDecision, int> counts;
    for (size_t id : ids) ++counts[want_[id]];
    const FileDecision& now = made_[ids.front()];  // every object of the kind is still at the default
    return std::max_element(counts.begin(), counts.end(), [&](const auto& a, const auto& b) {
             return std::pair(a.second, settled(now, a.first)) < std::pair(b.second, settled(now, b.first));
           })->first;
  }

  // The parts of `ids`, one owner's objects, that the rules so far leave wrong, by the decision they want.  False where
  // two objects of a part want different ones: no selector tells those apart.
  bool parts_to_state(const Ids& ids, const char* why_alike, ByDecision* parts) {
    std::map<int, size_t> first;
    std::map<int, bool> wrong;
    for (size_t id : ids) {
      const int part = m_.objects[id].part;
      const size_t other = first.emplace(part, id).first->second;
      if (want_[other] != want_[id])
        return fail(err_, object_label(m_.objects[other]) + " is " + describe_decision(want_[other]) + " and " +
                              object_label(m_.objects[id]) + " is " + describe_decision(want_[id]) +
                              ", but no plan-file selector tells them apart (" + why_alike + ")");
      wrong[part] |= unsettled(id);
    }
    for (const auto& [part, is_wrong] : wrong)
      if (is_wrong) (*parts)[want_[first[part]]].push_back(part);
    return true;
  }

  // Objects that no layer or visit owns are told apart only by part.
  bool write_unowned(const HandPlanRule& kind, const Ids& ids) {
    ByDecision parts;
    if (!parts_to_state(ids, "neither is owned by a layer or a visit, and they share the part", &parts)) return false;
    for (const auto& [decision, of] : parts) {
      HandPlanRule rule = kind;
      rule.has_parts = true;
      rule.parts = of;
      emit(std::move(rule), decision);
    }
    return true;
  }

  // Each visit or each layer: one rule where all its objects agree, else one for each decision over the parts that
  // want it.  Owners that need the same rule share one.
  bool write_owned(const HandPlanRule& kind, bool HandPlanRule::*has, std::vector<int> HandPlanRule::*owners,
                   const std::map<int, Ids>& owned) {
    ByDecision whole;
    std::map<std::pair<FileDecision, std::vector<int>>, std::vector<int>> by_parts;
    for (const auto& [owner, ids] : owned) {
      if (std::none_of(ids.begin(), ids.end(), [&](size_t id) { return unsettled(id); })) continue;
      const FileDecision& want = want_[ids.front()];
      if (std::all_of(ids.begin(), ids.end(), [&](size_t id) { return want_[id] == want; })) {
        whole[want].push_back(owner);
        continue;
      }
      ByDecision parts;
      if (!parts_to_state(ids, "they share kind, owner and part", &parts)) return false;
      for (const auto& of : parts) by_parts[of].push_back(owner);
    }
    HandPlanRule rule = kind;
    rule.*has = true;
    for (const auto& [decision, of] : whole) {
      rule.*owners = of;
      emit(rule, decision);
    }
    rule.has_parts = true;
    for (const auto& [what, of] : by_parts) {
      rule.*owners = of;
      rule.parts = what.second;
      emit(rule, what.first);
    }
    return true;
  }

  const ResourceManifest& m_;
  HandPlan* out_;
  std::string* err_;
  std::vector<FileDecision> want_, made_;  // by object: what the walk plan says, what the rules so far build
};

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
  return RuleWriter(m, wp, out, err).write();
}

bool export_hand_plan(const ResourceManifest& m, const WalkPlan& walk, const HandPlanShape& shape,
                      const std::string& name, const std::string& model, const std::string& description,
                      HandPlan* plan, std::string* text, std::string* err) {
  auto refuse = [err](const std::string& reason) {
    if (err) *err = reason;
    return false;
  };
  HandPlan hp;
  std::string why;
  if (!hand_plan_rules_from_walk(m, walk, &hp, &why)) return refuse(why);
  hp.name = name;
  hp.model = model;
  hp.shape = shape;
  int group_size = 0;
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::expert_group && o.expert_count > 0) {
      group_size = std::max(group_size, int(o.expert_count));
    }
  }
  hp.expert_group_size = group_size;
  std::string json;
  try {
    json = format_hand_plan_json(hp, description);
  } catch (const std::exception& e) {
    return refuse(std::string("its JSON cannot be written (") + e.what() + ")");
  }
  HandPlan back;
  WalkPlan rebuilt;
  if (!parse_hand_plan_json(json, &back, &why)) return refuse("the written JSON does not parse back: " + why);
  if (back.expert_group_size != hp.expert_group_size)
    return refuse("the written expert_group_size does not read back identically");
  if (!check_hand_plan_shape(back, hand_plan_request(hp, interfaces::ManifestRequest{}), &why))
    return refuse("the written shape reads back as another: " + why);
  if (!build_hand_plan_walk(back, m, &rebuilt, &why))
    return refuse("the written rules do not build on the solved manifest: " + why);
  if (!same_hand_plan_decisions(m, walk, rebuilt, &why))
    return refuse("the written file reads back as another plan: " + why);
  *plan = std::move(hp);
  *text = std::move(json);
  return true;
}

std::string format_hand_plan_json(const HandPlan& plan, const std::string& description) {
  nlohmann::json j = nlohmann::json::object();
  if (!plan.name.empty()) j["name"] = plan.name;
  if (!plan.model.empty()) j["model"] = plan.model;
  if (!description.empty()) j["description"] = description;
  nlohmann::json shape = nlohmann::json::object();
  shape["rows"] = plan.shape.rows;
  if (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) {
    shape["pass_rows"] = plan.shape.pass_rows;
  }
  shape["order"] = plan.shape.order == ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass";
  if (plan.shape.order == ManifestOrder::layer_by_layer) {
    const int eff_pass =
        (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) ? plan.shape.pass_rows : plan.shape.rows;
    shape["sub_rows"] = plan.shape.sub_rows > 0 ? std::min(plan.shape.sub_rows, eff_pass) : eff_pass;
  }
  j["shape"] = std::move(shape);
  j["pull_ahead"] = plan.pull_ahead;
  if (plan.stage_ahead > 0) j["stage_ahead"] = plan.stage_ahead;
  if (plan.expert_group_size > 0) j["expert_group_size"] = plan.expert_group_size;
  j["default_keep"] = hand_plan_keep_name(plan.default_keep);

  nlohmann::json rules = nlohmann::json::array();
  for (const HandPlanRule& rule : plan.rules) {
    nlohmann::json rj = nlohmann::json::object();
    rj["kind"] = object_kind_name(rule.kind);
    if (rule.has_layers) rj["layers"] = rule.layers;
    if (rule.has_visits) rj["visits"] = rule.visits;
    if (rule.has_parts) rj["parts"] = rule.parts;
    rj["keep"] = hand_plan_keep_name(rule.keep);
    if (rule.has_host) rj["host"] = (rule.host == HostTier::pageable ? "pageable" : "pinned");
    if (rule.has_hold_between_uses) rj["hold_between_uses"] = int(rule.hold_between_uses);
    if (rule.has_ownership) rj["ownership"] = hand_plan_ownership_name(rule.ownership);
    rules.push_back(std::move(rj));
  }
  j["rules"] = std::move(rules);
  return j.dump(2) + "\n";
}

}  // namespace flyx::plan
