// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include "nlohmann/json.hpp"
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace flyx::plan {
using namespace interfaces;
ManifestRequest manifest_request(const WorkBatch& w, const Shape& s, const BoundModelTree* tree, int64_t end,
                                 bool indexed) {
  ManifestRequest r;
  r.phase = w.manifest_phase();
  const bool atomic = r.phase == ManifestPhase::decode;
  r.rows = r.pass_rows = s.pass_rows > 0 ? std::min(s.rows, s.pass_rows) : s.rows;
  r.order = s.order;
  r.sub_rows = s.order == ManifestOrder::layer_by_layer && s.sub_rows < r.rows ? s.sub_rows : 0;
  r.session_id = w.session_id;
  r.round_rows = atomic ? w.program_rows() : 1;
  r.speculation = w.speculation;
  r.kv_fp8 = w.kv_fp8;
  r.kv_draft = w.kv_draft;
  r.kv_indexed = indexed;
  r.expert_group = w.expert_group_size > 0 ? w.expert_group_size : 8;
  if (tree) r.kv_geometry = tree->session.kv_geometry;
  r.context = std::max({w.max_ctx, w.post_ctx(), end});
  r.pos_begin = atomic ? std::max<int64_t>(0, w.decode_bucket_end(end, r.context) - r.round_rows)
                       : std::max<int64_t>(0, w.pos_begin);
  return r;
}
AccessRules access_rules(const ManifestRequest& mr, const PlanRequest& r) {
  using enum ObjectKind;
  using A = AccessRules;
  AccessRules paths;
  paths.position = mr.pos_begin;
  // Execution binds activation rows and feature taps in its own buffers.
  // Neither can be selected for host spill by the placement search.
  paths.stream &= ~(A::bit(row_result) | A::bit(feature_tap));
  if (mr.phase == ManifestPhase::decode) {
    // Captured graphs need stable addresses. Only the dense ring can supply
    // streamed weights, and only indexed KV has a pageable gather.
    paths.rows = mr.round_rows;
    paths.position = r.work.post_ctx();
    paths.stage_rows = std::max(mr.round_rows, r.work.widest_round_rows);
    paths.stream = r.state.decode_streamed_weights ? A::bit(dense_weights) : 0;
    paths.map = A::bit(kv_exact) | A::bit(kv_draft);
    paths.pageable_map = A::bit(expert_group) | (mr.kv_indexed ? A::bit(kv_exact) : 0);
    paths.host_compute = A::bit(expert_group) | A::bit(dense_weights);
  }
  for (auto k : {dense_weights, head_weights, embed_weights, expert_group, drafter_weights}) paths.map |= A::bit(k);
  return paths;
}
namespace {
using Json = nlohmann::json;
constexpr const char* kinds[] = {"dense_weights", "expert_group", "embed_weights",   "head_weights", "drafter_weights",
                                 "kv_exact",      "kv_draft",     "recurrent_state", "row_result",   "feature_tap",
                                 "staging",       "graph",        "workspace"};
constexpr const char* keeps[] = {"resident", "streamed", "lent", "host_read"};
constexpr const char* tiers[] = {"pinned", "pageable"};
constexpr const char* owners[] = {"single_copy", "keep_host_for_streaming"};
constexpr const char* orders[] = {"pass_by_pass", "layer_by_layer"};
template <size_t N>
int value(const std::string& name, const char* const (&arr)[N]) {
  for (int i = 0; i < int(N); i++)
    if (name == arr[i]) return i;
  throw std::invalid_argument("unknown value " + name);
}
void fields(const Json& obj, std::initializer_list<std::string_view> allowed) {
  if (!obj.is_object()) throw std::invalid_argument("expected object");
  for (auto& [k, v] : obj.items())
    if (std::find(allowed.begin(), allowed.end(), k) == allowed.end()) throw std::invalid_argument("unknown key " + k);
}
bool fail(std::string* err, const std::string& why) {
  if (err) *err = why;
  return false;
}
int number(const Json& j, const char* k, int def, int low = 0) {
  if (!j.contains(k)) return def;
  const auto& v = j.at(k);
  if (!v.is_number_integer() || v < low || v > INT_MAX) throw std::invalid_argument(std::string("invalid ") + k);
  return v.get<int>();
}
}  // namespace
const char* hand_plan_object_kind_name(ObjectKind k) {
  return size_t(k) < std::size(kinds) ? kinds[int(k)] : "unknown";
}
const char* hand_plan_ownership_name(OwnershipPolicy p) { return owners[int(p)]; }
bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err) {
  try {
    auto j = Json::parse(text);
    fields(j, {"name", "model", "description", "shape", "pull_ahead", "stage_ahead", "ring_visits", "expert_group_size",
               "default_keep", "rules"});
    HandPlan p;
    p.name = j.value("name", "");
    p.model = j.value("model", "");
    const auto& s = j.at("shape");
    fields(s, {"rows", "sub_rows", "pass_rows", "order"});
    auto& sh = p.shape;
    sh.rows = number(s, "rows", 0, 1);
    if (!sh.rows) return fail(err, "missing shape rows");
    sh.sub_rows = number(s, "sub_rows", 0);
    sh.pass_rows = number(s, "pass_rows", 0);
    sh.order = ManifestOrder(value(s.value("order", "pass_by_pass"), orders));
    if (sh.pass_rows > sh.rows || sh.sub_rows > sh.rows) return fail(err, "invalid pass_rows or sub_rows");
    int ring = number(j, "ring_visits", 2, 1);
    p.pull_ahead = number(j, "pull_ahead", ring - 1, 1);
    if (j.contains("ring_visits") && ring - 1 != p.pull_ahead)
      return fail(err, "ring_visits disagrees with pull_ahead");
    p.stage_ahead = number(j, "stage_ahead", 0);
    p.expert_group_size = number(j, "expert_group_size", 0, 1);
    p.default_keep = Keep(value(j.value("default_keep", "streamed"), keeps));
    if (j.contains("rules") && !j["rules"].is_array()) return fail(err, "expected rules array");
    for (auto& item : j["rules"]) {
      fields(item, {"kind", "keep", "layers", "visits", "parts", "host", "ownership", "hold_between_uses"});
      HandPlanRule r;
      r.kind = ObjectKind(value(item.at("kind").get<std::string>(), kinds));
      auto field = [&](const char* key, const auto& names) {
        if (!item.at(key).is_string()) throw std::invalid_argument(std::string(key) + " must be a string");
        try {
          return value(item.at(key).get<std::string>(), names);
        } catch (const std::invalid_argument& e) {
          throw std::invalid_argument(std::string(key) + " " + e.what());
        }
      };
      r.keep = Keep(field("keep", keeps));
      if ((r.has_layers = item.contains("layers"))) item.at("layers").get_to(r.layers);
      if ((r.has_visits = item.contains("visits"))) item.at("visits").get_to(r.visits);
      if ((r.has_parts = item.contains("parts"))) item.at("parts").get_to(r.parts);
      if ((r.has_host = item.contains("host"))) r.host = HostTier(value(item.at("host").get<std::string>(), tiers));
      if ((r.has_ownership = item.contains("ownership"))) r.ownership = OwnershipPolicy(field("ownership", owners));
      if (r.has_ownership && r.ownership == OwnershipPolicy::single_copy && r.keep == Keep::resident && r.has_host)
        return fail(err, "single_copy resident cannot specify 'host'");
      if ((r.has_hold_between_uses = item.contains("hold_between_uses"))) {
        const auto& v = item["hold_between_uses"];
        if (!v.is_boolean() && v != 0 && v != 1) return fail(err, "invalid hold_between_uses");
        r.hold_between_uses = v.is_boolean() ? int(v.get<bool>()) : v.get<int>();
      }
      p.rules.push_back(std::move(r));
    }
    *out = std::move(p);
    return true;
  } catch (const std::exception& e) {
    return fail(err, std::string("plan parse error: ") + e.what());
  }
}
bool load_hand_plan_file(const std::string& path, HandPlan* out, std::string* err) {
  std::ifstream input(std::filesystem::u8path(path), std::ios::binary);
  if (!input) return fail(err, "cannot open " + path);
  return parse_hand_plan_json(std::string(std::istreambuf_iterator<char>(input), {}), out, err);
}
std::string format_hand_plan_json(const HandPlan& p, const std::string& description) {
  Json shape = {{"rows", p.shape.rows},
                {"order", orders[int(p.shape.order)]},
                {"sub_rows", p.shape.sub_rows},
                {"pass_rows", p.shape.pass_rows}};
  if (!p.shape.pass_rows) shape.erase("pass_rows");
  Json j = {{"name", p.name},
            {"model", p.model},
            {"description", description},
            {"shape", shape},
            {"pull_ahead", p.pull_ahead},
            {"stage_ahead", p.stage_ahead},
            {"default_keep", keeps[int(p.default_keep)]},
            {"rules", Json::array()}};
  if (p.expert_group_size) j["expert_group_size"] = p.expert_group_size;
  for (auto& r : p.rules) {
    Json v = {{"kind", hand_plan_object_kind_name(r.kind)}, {"keep", keeps[int(r.keep)]}};
    if (r.has_layers) v["layers"] = r.layers;
    if (r.has_visits) v["visits"] = r.visits;
    if (r.has_parts) v["parts"] = r.parts;
    if (r.has_hold_between_uses) v["hold_between_uses"] = r.hold_between_uses;
    if (r.has_ownership) v["ownership"] = owners[int(r.ownership)];
    if (r.has_host) v["host"] = tiers[int(r.host)];
    j["rules"].push_back(std::move(v));
  }
  return j.dump(2) + "\n";
}
bool build_hand_plan_walk(const HandPlan& p, const ResourceManifest& m, WalkPlan* out, std::string* err) {
  auto wp = keep_everything(m, p.default_keep);
  auto n = m.objects.size();
  wp.pull_ahead = p.pull_ahead;
  wp.stage_ahead = p.stage_ahead;
  wp.host_pageable.resize(n);
  wp.hold_between_uses.resize(n);
  for (const auto& r : p.rules) {
    if (int(r.kind) == 12) {
      if (r.keep != Keep::lent) return fail(err, "workspace must be lent");
      for (auto& o : m.objects)
        if (o.kind == ObjectKind::staging) wp.keep[o.id] = Keep::lent;
      continue;
    }
    if (r.has_ownership && wp.ownership.empty()) wp.ownership.resize(n, OwnershipPolicy::keep_host_for_streaming);
    std::set<int> layers, visits, parts;
    auto has = [](auto& a, int v) { return std::find(a.begin(), a.end(), v) != a.end(); };
    for (auto& o : m.objects) {
      if (o.kind != r.kind) continue;
      auto id = o.id;
      int v = o.owner.index;
      if (r.has_layers && (o.owner.kind != OwnerKind::layer || !has(r.layers, v))) continue;
      if (r.has_visits && (o.owner.kind != OwnerKind::visit || !has(r.visits, v))) continue;
      if (r.has_parts && !has(r.parts, o.part)) continue;
      layers.insert(v);
      visits.insert(v);
      parts.insert(o.part);
      wp.keep[id] = r.keep;
      if (r.has_hold_between_uses) wp.hold_between_uses[id] = r.hold_between_uses;
      if (r.has_host) wp.host_pageable[id] = r.host == HostTier::pageable;
      if (r.has_ownership) wp.ownership[id] = r.ownership;
    }
    auto check = [&](auto& keys, auto& matched, const char* what) {
      for (auto k : keys)
        if (!matched.count(k))
          return fail(err,
                      std::string(hand_plan_object_kind_name(r.kind)) + " missing " + what + " " + std::to_string(k));
      return true;
    };
    if (!check(r.layers, layers, "layer") || !check(r.visits, visits, "visit") || !check(r.parts, parts, "part"))
      return false;
  }
  for (auto& o : m.objects) {
    if (!wp.ownership.empty() && wp.ownership[o.id] == OwnershipPolicy::single_copy &&
        wp.keep[o.id] != Keep::resident && wp.keep[o.id] != Keep::host_read)
      return fail(err, o.name + " single_copy needs resident or host_read");
    if (o.kind == ObjectKind::graph && wp.keep[o.id] != Keep::resident)
      return fail(err, o.name + " graph must be resident");
    if (wp.keep[o.id] == Keep::host_read && wp.host_pageable[o.id])
      return fail(err, o.name + " host_read cannot be pageable");
  }
  *out = std::move(wp);
  return true;
}
void apply_pinned_object_keys(const ResourceManifest& m, const std::unordered_set<uint64_t>& keys, WalkPlan* wp) {
  for (auto& o : m.objects)
    if (keys.count(object_key_of(o))) {
      if (size_t(o.id) < wp->host_pageable.size()) wp->host_pageable[o.id] = 0;
      if (size_t(o.id) < wp->host_tier.size() && wp->host_tier[o.id] == FLYX_RES_HOST_PAGEABLE)
        wp->host_tier[o.id] = FLYX_RES_HOST_PINNED;
    }
}
bool same_hand_plan_decisions(const ResourceManifest& m, const WalkPlan& a, const WalkPlan& b, std::string* err) {
  if (a.keep != b.keep || a.pull_ahead != b.pull_ahead || a.stage_ahead != b.stage_ahead)
    return fail(err, "placement mismatch");
  auto hold = [](auto& p, size_t i) { return i < p.hold_between_uses.size() && p.hold_between_uses[i]; };
  for (auto& o : m.objects)
    if (hold(a, o.id) != hold(b, o.id) || resolved_host_tier(a, o.id) != resolved_host_tier(b, o.id))
      return fail(err, o.name + " mismatch");
  return true;
}
bool hand_plan_rules_from_walk(const ResourceManifest& m, const WalkPlan& w, HandPlan* p, std::string* err) {
  if (w.keep.size() != m.objects.size()) return fail(err, "placement size mismatch");
  if (!w.host_tier.empty()) return fail(err, "explicit host_tier not expressible");
  p->rules.clear();
  p->default_keep = Keep::streamed;
  p->expert_group_size = 0;
  p->pull_ahead = w.pull_ahead;
  p->stage_ahead = w.stage_ahead;
  // Collect by part before merging identical owner sets. The unqualified
  // rule goes first so an explicit layer or visit can override it.
  using Decision = std::tuple<ObjectKind, int, Keep, bool, bool, bool>;
  std::map<std::pair<Decision, int>, std::set<int>> parts;
  std::map<std::pair<ObjectKind, int>, std::pair<Decision, std::string>> unqualified;
  for (auto& o : m.objects) {
    size_t i = o.id;
    if (i >= w.keep.size()) return fail(err, "invalid object");
    if (o.kind == ObjectKind::expert_group) p->expert_group_size = std::max(p->expert_group_size, int(o.expert_count));
    auto k = w.keep[i];
    bool single = i < w.ownership.size() && w.ownership[i] == OwnershipPolicy::single_copy;
    bool hold = i < w.hold_between_uses.size() && w.hold_between_uses[i];
    bool pg = resolved_host_tier(w, o.id) == FLYX_RES_HOST_PAGEABLE;
    if (single && k != Keep::resident && k != Keep::host_read) return fail(err, o.name + " invalid single_copy");
    if (k == Keep::host_read && pg) return fail(err, o.name + " pageable host_read");
    if (o.kind == ObjectKind::graph && k != Keep::resident) return fail(err, o.name + " graph must stay resident");
    if (i < w.compute_target.size() &&
        w.compute_target[i] != (k == Keep::host_read ? FLYX_RES_COMPUTE_GPU_HOST_READ : FLYX_RES_COMPUTE_GPU))
      return fail(err, o.name + " unsupported compute target");
    int scope = o.owner.kind == OwnerKind::layer ? 1 : o.owner.kind == OwnerKind::visit ? 2 : 0;
    Decision d{o.kind, scope, k, pg, single, hold};
    auto key = std::pair{o.kind, o.part};
    if (!scope) {
      auto [it, inserted] = unqualified.try_emplace(key, d, o.name);
      if (!inserted && it->second.first != d)
        return fail(err, it->second.second + " and " + o.name +
                             " cannot be written as a plan file: no selector tells them apart");
    }
    parts[{d, o.part}].insert(o.owner.index);
  }
  std::map<std::pair<Decision, std::set<int>>, std::vector<int>> rules;
  for (auto& [selector, ids] : parts) {
    auto& [d, part] = selector;
    auto [kind, scope, keep, pg, single, hold] = d;
    const auto fallback = unqualified.find({kind, part});
    if (scope && fallback != unqualified.end()) {
      if (fallback->second.first == Decision{kind, 0, keep, pg, single, hold}) continue;
    } else if (keep == p->default_keep && !pg && !single && !hold) {
      continue;
    }
    rules[{d, ids}].push_back(part);
  }
  for (auto& [key, indices] : rules) {
    auto& [d, ids] = key;
    auto [kind, scope, keep, pg, single, hold] = d;
    auto& r = p->rules.emplace_back();
    r.kind = kind;
    r.keep = keep;
    r.has_parts = true;
    r.parts = std::move(indices);
    if ((r.has_layers = scope == 1)) r.layers.assign(ids.begin(), ids.end());
    if ((r.has_visits = scope == 2)) r.visits.assign(ids.begin(), ids.end());
    // A scoped rule must also clear any flag set by the broader parts rule.
    bool override_host = false, override_owner = false, override_hold = false;
    if (scope) {
      for (int part : r.parts)
        if (auto it = unqualified.find({kind, part}); it != unqualified.end()) {
          override_host |= std::get<3>(it->second.first);
          override_owner |= std::get<4>(it->second.first);
          override_hold |= std::get<5>(it->second.first);
        }
    }
    r.has_host = pg || override_host;
    r.host = pg ? HostTier::pageable : HostTier::pinned;
    r.has_hold_between_uses = hold || override_hold;
    r.hold_between_uses = hold;
    r.has_ownership = single || override_owner;
    r.ownership = single ? OwnershipPolicy::single_copy : OwnershipPolicy::keep_host_for_streaming;
  }
  return true;
}
bool export_hand_plan(const ResourceManifest& m, const WalkPlan& w, const Shape& s, const std::string& name,
                      const std::string& model, const std::string& desc, HandPlan* out, std::string* json,
                      std::string* err) {
  HandPlan p;
  p.name = name;
  p.model = model;
  p.shape = s;
  if (!hand_plan_rules_from_walk(m, w, &p, err)) return false;
  WalkPlan check;
  if (!build_hand_plan_walk(p, m, &check, err) || !same_hand_plan_decisions(m, w, check, err)) return false;
  if (json) *json = format_hand_plan_json(p, desc);
  if (out) *out = std::move(p);
  return true;
}
ManifestRequest hand_plan_request(const HandPlan& p, const ManifestRequest& base) {
  auto r = base;
  r.rows = p.shape.rows;
  r.sub_rows = p.shape.sub_rows;
  r.order = p.shape.order;
  r.pass_rows = p.shape.pass_rows ? p.shape.pass_rows : r.rows;
  if (p.expert_group_size) r.expert_group = p.expert_group_size;
  return r;
}
bool check_hand_plan_shape(const HandPlan& p, const ManifestRequest& a, std::string* err) {
  auto expect = hand_plan_request(p, a);
  auto describe = [](auto& r) {
    return "rows=" + std::to_string(r.rows) + " pass_rows=" + std::to_string(r.pass_rows) +
           " sub_rows=" + std::to_string(r.sub_rows);
  };
  auto step = [](auto& r) { return r.order == ManifestOrder::layer_by_layer && r.sub_rows ? r.sub_rows : r.pass_rows; };
  if (a.phase == ManifestPhase::decode) return fail(err, "cannot bind manual shape to decode");
  return (a.rows == expect.rows && a.pass_rows == expect.pass_rows && step(a) == step(expect)) ||
         fail(err, describe(expect) + " vs " + describe(a));
}
bool check_hand_plan_fit(const WalkResult& w, const ResourceManifest& m, uint64_t gpu, uint64_t pin, std::string* err,
                         uint64_t ram, uint64_t freed) {
  if (!w.valid) return fail(err, w.error ? w.error : "invalid walk");
  auto check = [&](const char* resource, uint64_t need, uint64_t cap, int step) {
    if (!cap || need <= cap) return true;
    std::ostringstream msg;
    msg << resource << " peak held " << need << " bytes at step " << step << ", budget " << cap << " bytes, shortfall "
        << need - cap << " bytes, logical peak " << w.peak_bytes << " bytes";
    if (resource == std::string_view("RAM"))
      msg << " private pageable " << w.private_pageable_bytes << " bytes, legacy freed " << freed << " bytes, net need "
          << w.private_pageable_bytes - std::min(freed, w.private_pageable_bytes) << " bytes";
    if (size_t(step) < m.steps.size()) {
      msg << " workspace " << m.steps[step].workspace_bytes();
      for (auto& u : m.steps[step].uses) msg << " " << hand_plan_object_kind_name(m.objects[u.object].kind);
    }
    return fail(err, msg.str());
  };
  return check(w.pageable_stage_bytes ? "device including pageable expert stage" : "device", walk_device_need(w), gpu,
               w.held_peak_step) &&
         check("pinned", w.host_peak_bytes, pin, w.host_peak_step) &&
         check("RAM", w.private_pageable_bytes, ram ? ram + std::min(freed, UINT64_MAX - ram) : 0, w.host_peak_step);
}
bool check_hand_plan_fit(const WalkResult& w, const ResourceManifest& m, const Limits& b, std::string* err) {
  if (!check_hand_plan_fit(w, m, b.device_bytes, b.pinned_bytes, err, 0)) return false;
  if (b.ram_bytes && (w.host_peak_bytes > b.ram_bytes || w.private_pageable_bytes > b.ram_bytes - w.host_peak_bytes)) {
    return fail(err, "private RAM (pinned + pageable) shortfall " +
                         std::to_string(w.host_peak_bytes + w.private_pageable_bytes - b.ram_bytes) + " bytes");
  }
  return true;
}
}  // namespace flyx::plan

namespace flyx::plan {
namespace {
void mix(uint64_t& v, uint64_t x) { v ^= x + 0x9e3779b97f4a7c15ULL + (v << 6) + (v >> 2); }
template <class T>
void digest(uint64_t& v, const std::vector<T>& list) {
  mix(v, list.size());
  for (auto& x : list) mix(v, uint64_t(x));
}
auto geometry_fields(const Geometry& g) {
  return std::tie(g.kv_cap, g.rows_cap, g.wide_rows, g.draft_ring_slots, g.paged_kv_mode, g.cache_home);
}
}  // namespace
bool same_kv_geometry_content(const Geometry* a, const Geometry* b) {
  return a == b || (a && b && geometry_fields(*a) == geometry_fields(*b));
}
uint64_t kv_geometry_content_hash(const Geometry* g) {
  if (!g) return 0;
  uint64_t v = 1;
  auto field = [&](auto x) {
    if constexpr (std::is_arithmetic_v<decltype(x)> || std::is_enum_v<decltype(x)>)
      mix(v, uint64_t(x));
    else
      digest(v, x);
  };
  std::apply([&](auto&... a) { (field(a), ...); }, geometry_fields(*g));
  return v;
}
KvGeometryPrice kv_geometry_price_of(const Geometry* g) {
  return g && g->has_hosted_cache() ? KvGeometryPrice{g->hosted_round_row_bytes, g->hosted_prompt_row_bytes}
                                    : KvGeometryPrice{};
}
const KvGeometryKey& KvGeometryInterner::key_of(const std::shared_ptr<const Geometry>& g) {
  static const KvGeometryKey empty{};
  if (!g) return empty;
  for (auto& [k, val] : records)
    if (g == k) return val;
  ++misses;
  auto hash = kv_geometry_content_hash(g.get());
  KvGeometryKey result{g, hash};
  for (auto& [k, val] : records)
    if (val.hash == hash && same_kv_geometry_content(g.get(), k.get())) {
      result = val;
      break;
    }
  if (records.size() >= 32) records.clear();
  records.emplace_back(g, result);
  return records.back().second;
}
uint64_t contract_granule_bytes(const PassWalkContract& c) {
  return c.vmm && c.vmm->granule_bytes ? c.vmm->granule_bytes : c.held_granule_bytes;
}
WalkOptions pass_walk_options(const PassWalkContract& c) {
  WalkOptions o;
  o.vmm = c.vmm;
  o.held_granule_bytes = contract_granule_bytes(c);
  o.stream_arena_kind_mask = c.active_classes_mask;
  o.include_workspace_in_arena = !c.phase;
  o.include_lent_in_arena = !c.phase && c.include_lent_in_arena;
  o.exclude_decode_lent_rows = c.phase != 0;
  o.pack_resident_weights_in_pool = true;
  o.carried_prefill_bytes = c.phase ? 0 : c.carried_prefill_bytes;
  return o;
}
bool same_walk_plan(const WalkPlan& a, const WalkPlan& b) {
  auto fields = [](auto& p) {
    return std::tie(p.keep, p.hold_between_uses, p.pull_ahead, p.host_pageable, p.host_file_backed, p.stage_ahead,
                    p.moves_off_device_in_other_phase, p.compute_target, p.ownership, p.host_tier);
  };
  return fields(a) == fields(b) && a.cold_splits.size() == b.cold_splits.size() &&
         std::equal(a.cold_splits.begin(), a.cold_splits.end(), b.cold_splits.begin(),
                    [](auto& x, auto& y) { return !std::memcmp(&x, &y, sizeof(x)); });
}
uint64_t pass_layout_hash(const ResourceManifest& m, const WalkPlan& w, const Shape& s, int phase, uint32_t mask,
                          bool indexed) {
  uint64_t v = mask;
  for (int a : {s.rows, s.pass_rows, s.sub_rows, int(s.order), phase, int(indexed), w.pull_ahead, w.stage_ahead})
    mix(v, a);
  for (auto& o : m.objects) {
    mix(v, object_key_of(o));
    if (is_weight_object_kind(o.kind)) mix(v, o.bytes);
  }
  digest(v, w.keep);
  digest(v, w.hold_between_uses);
  digest(v, w.host_pageable);
  digest(v, w.host_file_backed);
  digest(v, w.moves_off_device_in_other_phase);
  digest(v, w.compute_target);
  digest(v, w.ownership);
  digest(v, w.host_tier);
  for (auto& split : w.cold_splits)
    for (auto byte : std::as_bytes(std::span(&split, 1))) mix(v, uint64_t(byte));
  return v;
}
uint64_t compute_plan_layout_hash(const ResourceManifest& m, const WalkPlan& w, const Shape& s, int phase,
                                  uint32_t mask, bool indexed) {
  return pass_layout_hash(m, w, s, phase, mask, indexed);
}
ProjectionIndexMap build_projection_index_map(const ResourceManifest* src, const ResourceManifest& dst) {
  ProjectionIndexMap map;
  map.source = src;
  map.target = &dst;
  std::unordered_map<uint64_t, int> ids;
  if (src)
    for (auto& o : src->objects)
      if (!ids.emplace(object_key_of(o), o.id).second) map.source_error = "source objects share one stable key";
  std::unordered_set<uint64_t> used;
  map.identity = src && src->objects.size() == dst.objects.size();
  for (auto& o : dst.objects) {
    auto key = object_key_of(o);
    map.target_keys.push_back(key);
    if (!used.insert(key).second) map.target_error = "target objects share one stable key";
    int id = ids.contains(key) ? ids.at(key) : -1;
    map.from.push_back(id);
    map.identity &= id == o.id;
    map.matched += id >= 0;
  }
  map.same_keys = src && size_t(map.matched) == dst.objects.size() && ids.size() == dst.objects.size();
  return map;
}
PassProjection project_by_index_map(const WalkSource& src, const ResourceManifest& dst, const ProjectionIndexMap& map,
                                    bool indexed, const HostTierFacts& facts) {
  PassProjection result;
  auto& p = result.wp;
  auto refuse = [&](std::string why) {
    result.error = std::move(why);
    return result;
  };
  if (&dst != map.target || src.manifest != map.source) return refuse("projection index mismatch");
  if (!map.target_error.empty()) return refuse(map.target_error);
  if (!map.source_error.empty()) return refuse(map.source_error);
  if (src.kv_indexed != indexed) return refuse("kv_indexed mismatch");
  const auto* w = src.walk_plan;
  const bool own = !src.manifest && w && w->keep.size() == dst.objects.size() && src.layout_hash &&
                   src.layout_hash == pass_layout_hash(dst, *w, src.shape, src.phase, src.hashed_classes_mask, indexed);
  if (own) {
    p = *w;
    result.per_id_adopted = true;
    result.source = ProjectionSource::own;
  } else if (w && src.manifest && src.manifest->objects.size() == w->keep.size()) {
    result.missing = int(dst.objects.size()) - map.matched;
    result.dropped = int(w->keep.size()) - map.matched;
    result.source = map.identity ? ProjectionSource::own : ProjectionSource::by_key;
    p.pull_ahead = w->pull_ahead;
    p.stage_ahead = w->stage_ahead;
    p.cold_splits = w->cold_splits;
    auto remap = [&](auto& x, auto& y, auto fallback) {
      if (x.empty()) return;
      for (int id : map.from) y.push_back(size_t(id) < x.size() ? x[id] : fallback);
    };
    remap(w->keep, p.keep, Keep::streamed);
    remap(w->hold_between_uses, p.hold_between_uses, uint8_t{});
    remap(w->host_pageable, p.host_pageable, uint8_t{});
    remap(w->host_file_backed, p.host_file_backed, uint8_t{});
    remap(w->compute_target, p.compute_target, uint8_t{});
    remap(w->moves_off_device_in_other_phase, p.moves_off_device_in_other_phase, uint8_t{});
    remap(w->ownership, p.ownership, OwnershipPolicy::keep_host_for_streaming);
    remap(w->host_tier, p.host_tier, int8_t(FLYX_RES_HOST_UNSPECIFIED));
    result.per_id_adopted = true;
  } else if (src.hand_plan) {
    result.source = ProjectionSource::hand_rules;
    if (!build_hand_plan_walk(*src.hand_plan, dst, &p, &result.error)) return result;
  } else {
    if (!src.resident_keys) return refuse("no walk or object keys");
    result.source = ProjectionSource::key_sets;
    p = floor_plan(dst);
    for (auto& o : dst.objects) {
      auto key = object_key_of(o);
      if (src.resident_keys->count(key))
        p.keep[o.id] = Keep::resident;
      else if ((is_weight_object_kind(o.kind) || o.persistent) &&
               !(src.off_gpu_keys && src.off_gpu_keys->contains(key)) &&
               !(src.host_read_keys && src.host_read_keys->contains(key)))
        ++result.missing;
      if (src.host_read_keys && src.host_read_keys->count(key)) p.keep[o.id] = Keep::host_read;
      if (src.host_compute_keys && src.host_compute_keys->count(key)) {
        p.compute_target.resize(dst.objects.size());
        p.compute_target[o.id] = FLYX_RES_COMPUTE_CPU;
      }
    }
  }
  if (result.source == ProjectionSource::key_sets && w && w->keep == p.keep && !result.missing) {
    p = *w;
    result.per_id_adopted = true;
  }
  for (auto& o : dst.objects) {
    auto key = object_key_of(o);
    int i = o.id;
    bool weight = is_weight_object_kind(o.kind);
    if (!src.phase && weight && p.keep[i] == Keep::resident && (src.hand_plan || p.ownership.empty()) &&
        (p.ownership.empty() || p.ownership[i] != OwnershipPolicy::single_copy) && facts.other_phase_off_gpu_keys &&
        facts.other_phase_off_gpu_keys->count(key)) {
      p.moves_off_device_in_other_phase.resize(dst.objects.size());
      result.retiered |= !p.moves_off_device_in_other_phase[i];
      p.moves_off_device_in_other_phase[i] = 1;
    }
    if (!p.host_tier.empty() && p.host_tier[i] != FLYX_RES_HOST_UNSPECIFIED) continue;
    bool page = !p.host_pageable.empty() && p.host_pageable[i];
    if (weight && facts.fixed)
      page = p.keep[i] != Keep::host_read && facts.fixed_pageable_keys && facts.fixed_pageable_keys->count(key);
    if ((weight || src.phase) && facts.session_pinned_keys && facts.session_pinned_keys->contains(key)) page = false;
    if (page != (!p.host_pageable.empty() && p.host_pageable[i])) {
      result.retiered = true;
      p.host_pageable.resize(dst.objects.size());
      p.host_pageable[i] = page;
    }
  }
  if (result.retiered && std::none_of(p.host_pageable.begin(), p.host_pageable.end(), [](auto b) { return b != 0; }))
    p.stage_ahead = 0;
  result.same_as_source = (own || map.identity) && w && same_walk_plan(*w, p);
  result.ok = true;
  return result;
}
PassProjection project_pass_walk_plan(const WalkSource& src, const ResourceManifest& dst, bool indexed,
                                      const HostTierFacts& facts) {
  return project_by_index_map(src, dst, build_projection_index_map(src.manifest, dst), indexed, facts);
}
}  // namespace flyx::plan
