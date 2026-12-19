// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <functional>
#include <unordered_set>
#include "core/interfaces/model_tree.h"
#include "core/plan/formula/footprint.h"
#include "core/plan/formula/capacity.h"

namespace flyx::plan {

struct Shape {
  int rows = 0;
  interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
  int sub_rows = 0;

  int pass_rows = 0;
};

enum class HostTier : uint8_t { pinned = 0, pageable = 1 };

struct HandPlanRule {
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  Keep keep = Keep::streamed;
  bool has_hold_between_uses = false;
  uint8_t hold_between_uses = 0;
  bool has_host = false;
  HostTier host = HostTier::pinned;
  bool has_layers = false;
  std::vector<int> layers;
  bool has_visits = false;
  std::vector<int> visits;
  bool has_parts = false;
  std::vector<int> parts;

  bool has_ownership = false;
  OwnershipPolicy ownership = OwnershipPolicy::keep_host_for_streaming;
};

struct HandPlan {
  std::string name;
  std::string model;
  Shape shape;
  int pull_ahead = 1;

  Keep default_keep = Keep::streamed;
  int stage_ahead = 0;
  int expert_group_size = 0;
  std::vector<HandPlanRule> rules;
};

const char* hand_plan_object_kind_name(interfaces::ObjectKind kind);

const char* hand_plan_ownership_name(OwnershipPolicy ownership);

bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err);
bool load_hand_plan_file(const std::string& path, HandPlan* out, std::string* err);

bool build_hand_plan_walk(const HandPlan& plan, const interfaces::ResourceManifest& manifest, WalkPlan* out,
                          std::string* err);

bool same_hand_plan_decisions(const interfaces::ResourceManifest& manifest, const WalkPlan& want, const WalkPlan& got,
                              std::string* why);

bool hand_plan_rules_from_walk(const interfaces::ResourceManifest& manifest, const WalkPlan& wp, HandPlan* out,
                               std::string* err);

void apply_pinned_object_keys(const interfaces::ResourceManifest& manifest,
                              const std::unordered_set<uint64_t>& pinned_keys, WalkPlan* wp);

interfaces::ManifestRequest hand_plan_request(const HandPlan& plan, const interfaces::ManifestRequest& base);

bool check_hand_plan_shape(const HandPlan& plan, const interfaces::ManifestRequest& actual, std::string* err);

bool check_hand_plan_fit(const WalkResult& walk_result, const interfaces::ResourceManifest& manifest,
                         uint64_t device_budget_bytes, uint64_t pinned_budget_bytes, std::string* err,
                         uint64_t ram_budget_bytes = 0, uint64_t legacy_freed_host_bytes = 0);

bool check_hand_plan_fit(const WalkResult& walk_result, const interfaces::ResourceManifest& manifest,
                         const Limits& budgets, std::string* err);
std::string format_hand_plan_json(const HandPlan& plan, const std::string& description = {});

bool export_hand_plan(const interfaces::ResourceManifest& manifest, const WalkPlan& walk, const Shape& shape,
                      const std::string& name, const std::string& model, const std::string& description, HandPlan* plan,
                      std::string* json, std::string* err);

struct PassWalkContract {
  int phase = 0;
  uint32_t active_classes_mask = ~0u;
  std::optional<VmmCostModel> vmm;
  uint64_t held_granule_bytes = 2ull << 20;
  bool include_lent_in_arena = true;
  uint64_t carried_prefill_bytes = 0;
};

uint64_t contract_granule_bytes(const PassWalkContract& c);
WalkOptions pass_walk_options(const PassWalkContract& c);

bool same_walk_plan(const WalkPlan& a, const WalkPlan& b);

uint64_t pass_layout_hash(const interfaces::ResourceManifest& m, const WalkPlan& wp, const Shape& shape, int phase,
                          uint32_t active_classes_mask, bool kv_indexed);

struct WalkSource {
  int phase = 0;
  const WalkPlan* walk_plan = nullptr;
  const interfaces::ResourceManifest* manifest = nullptr;

  uint64_t layout_hash = 0;
  Shape shape;
  uint32_t hashed_classes_mask = ~0u;
  bool kv_indexed = false;

  const std::unordered_set<uint64_t>* resident_keys = nullptr;
  const std::unordered_set<uint64_t>* host_read_keys = nullptr;
  const std::unordered_set<uint64_t>* host_compute_keys = nullptr;
  const std::unordered_set<uint64_t>* off_gpu_keys = nullptr;

  const HandPlan* hand_plan = nullptr;
};

struct HostTierFacts {
  const std::unordered_set<uint64_t>* session_pinned_keys = nullptr;
  const std::unordered_set<uint64_t>* other_phase_off_gpu_keys = nullptr;
  bool fixed = false;
  const std::unordered_set<uint64_t>* fixed_pageable_keys = nullptr;
};

enum class ProjectionSource : uint8_t { own, by_key, hand_rules, key_sets };

struct PassProjection {
  bool ok = false;
  std::string error;
  ProjectionSource source = ProjectionSource::own;
  WalkPlan wp;
  bool same_as_source = false;
  bool retiered = false;
  bool per_id_adopted = false;
  int missing = 0;
  int dropped = 0;
};

PassProjection project_pass_walk_plan(const WalkSource& src, const interfaces::ResourceManifest& target,
                                      bool target_kv_indexed, const HostTierFacts& facts);

struct ProjectionIndexMap {
  const interfaces::ResourceManifest* source = nullptr;
  const interfaces::ResourceManifest* target = nullptr;
  std::string target_error;
  std::string source_error;
  std::vector<uint64_t> target_keys;
  bool same_keys = false;
  std::vector<int> from;
  bool identity = false;
  int matched = 0;
};
ProjectionIndexMap build_projection_index_map(const interfaces::ResourceManifest* source,
                                              const interfaces::ResourceManifest& target);

PassProjection project_by_index_map(const WalkSource& src, const interfaces::ResourceManifest& target,
                                    const ProjectionIndexMap& map, bool target_kv_indexed, const HostTierFacts& facts);
struct Plan;

struct PrefillPassLimits {
  int max_rows = 0;
  int max_snap_lag = 0;
};

using PrefillPassLimitsReader = std::function<PrefillPassLimits()>;

struct PrefillPassInputs {
  static constexpr int kMaxCuts = 4;
  int64_t begin = 0;
  int64_t end = 0;
  int align = 1;
  int explicit_chunk = 0;
  int base_chunk = 0;
  bool prefill_snapshot = false;
  int64_t fresh_cut = 0;
  int64_t fresh_last = -1;
  int cut_count = 0;
  std::array<int64_t, kMaxCuts> cuts{};
  std::optional<PrefillPassLimits> limits;

  bool add_cut(int64_t at);
};

struct PrefillPass {
  int index = 0;
  int64_t pos = 0;
  int rows = 0;
  interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
  int sub_rows = 0;
  int64_t crossed = -1;
  bool last = false;
  bool narrowed = false;
  int64_t end() const { return pos + rows; }
};

struct PrefillPassCursor {
  int64_t pos = 0;
  int cut = 0;
  int index = 0;
};

enum class PrefillSplitStatus : uint8_t {
  ok,
  needs_limits,
  invalid,
};

class PrefillPassSplit {
 public:
  static PrefillSplitStatus make(PrefillPassInputs in, const Shape& planned, const PrefillPassLimitsReader& read_limits,
                                 PrefillPassSplit* out, std::string* err);

  PrefillPassCursor start() const { return {in_.begin, 0, 0}; }

  bool next(PrefillPassCursor* cursor, PrefillPass* out) const;
  PrefillPass first() const;

  const PrefillPassInputs& inputs() const { return in_; }
  const Shape& planned() const { return planned_; }
  int planned_pass() const { return planned_pass_; }
  int width() const { return width_; }
  int passes() const { return passes_; }

 private:
  PrefillSplitStatus step(const PrefillPassCursor& at, PrefillPass* out, PrefillPassCursor* after) const;

  PrefillPassInputs in_;
  Shape planned_;
  int planned_pass_ = 0;
  int width_ = 0;
  int passes_ = 0;
};

Shape prefill_pass_shape(const PrefillPass& pass);

Plan project_prefill_pass(const Plan& solved, const PrefillPass& pass);

struct PrefillPassSchedule {
  std::optional<PrefillPassSplit> split;
  PrefillPassCursor cursor;
  uint64_t epoch = 0;

  bool serves(int64_t pos, uint64_t live_epoch) const;

  void begin(PrefillPassSplit s);
  bool next(PrefillPass* out) { return split && split->next(&cursor, out); }
  void clear();
};

using Geometry = interfaces::SessionKvGeometry;
bool same_kv_geometry_content(const Geometry*, const Geometry*);
uint64_t kv_geometry_content_hash(const Geometry*);
struct KvGeometryKey {
  std::shared_ptr<const Geometry> geometry;
  uint64_t hash = 0;
  bool operator==(const KvGeometryKey&) const = default;
};
struct KvGeometryPrice {
  uint64_t hosted_round_row_bytes = 0, hosted_prompt_row_bytes = 0;
  bool operator==(const KvGeometryPrice&) const = default;
};
KvGeometryPrice kv_geometry_price_of(const Geometry*);

class KvGeometryInterner {
  std::deque<std::pair<std::shared_ptr<const Geometry>, KvGeometryKey>> records;
  uint64_t misses = 0;

 public:
  const KvGeometryKey& key_of(const std::shared_ptr<const Geometry>&);
  void clear() { records.clear(); }
  uint64_t resolutions() const { return misses; }
};

}  // namespace flyx::plan
