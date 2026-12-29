// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/hand_plan_export.h"

#include <algorithm>
#include <exception>
#include <utility>

#include <nlohmann/json.hpp>

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ResourceManifest;

namespace {

const char* keep_word(Keep k) {
  switch (k) {
    case Keep::resident: return "resident";
    case Keep::streamed: return "streamed";
    case Keep::lent: return "lent";
    case Keep::host_read: return "host_read";
  }
  return "streamed";
}

}  // namespace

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
    if (o.kind == interfaces::ObjectKind::expert_group && o.expert_count > 0) {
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
  j["default_keep"] = keep_word(plan.default_keep);

  nlohmann::json rules = nlohmann::json::array();
  for (const HandPlanRule& rule : plan.rules) {
    nlohmann::json rj = nlohmann::json::object();
    rj["kind"] = hand_plan_object_kind_name(rule.kind);
    if (rule.has_layers) rj["layers"] = rule.layers;
    if (rule.has_visits) rj["visits"] = rule.visits;
    if (rule.has_parts) rj["parts"] = rule.parts;
    rj["keep"] = keep_word(rule.keep);
    if (rule.has_host) rj["host"] = (rule.host == HostTier::pageable ? "pageable" : "pinned");
    if (rule.has_hold_between_uses) rj["hold_between_uses"] = int(rule.hold_between_uses);
    if (rule.has_ownership) rj["ownership"] = hand_plan_ownership_name(rule.ownership);
    rules.push_back(std::move(rj));
  }
  j["rules"] = std::move(rules);
  return j.dump(2) + "\n";
}

}  // namespace flyx::plan
