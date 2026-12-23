// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A hand-written plan file (tools/plans/README.md): the owner writes, in JSON, the shape one request runs as, for
// each object of a model's resource manifest whether it is resident, streamed, lent or read in place, and how many
// steps ahead to pull.  plan::walk (core/plan/resource_walk.h) turns it into the per-step pull, release and
// write-back lists; the executor only follows them.  There is no automatic planner here: every placement in the
// file is the owner's, and a file that does not fit the device or pinned budgets, or whose shape is not the shape
// the request runs, is refused with the physical reason, never silently replaced by floor_plan().
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/key_set.h"
#include "core/plan/pinned_cap.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// The shape one request runs as, in the manifest's own variables (core/interfaces/resource_manifest.h).
struct HandPlanShape {
  int rows = 0;  // total prompt rows of the prefill request the plan names
  interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
  int sub_rows = 0;   // layer_by_layer: rows of one sub-batch within a pass (sub_rows >= pass_rows is one sub-batch a
                      // visit, the same steps as pass_by_pass); pass_by_pass: 0 (the pass's rows)
  int pass_rows = 0;  // rows per prefill pass (chunk); 0 or >= rows: one pass of all `rows`
};

// Where an object's host copy lives: pinned memory (counts against the pinned cap) or pageable RAM (counts
// against available RAM; staged into the pinned ring before each pull).
enum class HostTier : uint8_t { pinned = 0, pageable = 1 };

// One placement rule.  A rule matches the objects of `kind` its selectors name (layers: the objects owned by that
// physical layer, visits: by that logical visit, parts: part siblings); a selector that is absent (or "all" in the
// file) matches any.  Rules apply in file order: later rules win, per field they set.
// `host` is the plan's tier for a host copy the pass keeps (streamed, host_read, a resident that keeps its host copy);
// the session's own host facts (tiers fixed at load, keys another phase reads in place) still apply at bind time and
// are never written in a file.  `ownership` (optional; a file without it leaves WalkPlan::ownership empty, the legacy
// keep-host behavior) is single_copy only for a resident (its host copy is released once it is on the device) or a
// host_read object (read in place from its one pinned copy); a rule naming single_copy with streamed or lent, or with
// `host` on a resident, is refused.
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
  // Last, so positional initializers written before the field existed keep their meaning.
  bool has_ownership = false;
  OwnershipPolicy ownership = OwnershipPolicy::keep_host_for_streaming;
};

struct HandPlan {
  std::string name;   // the file's "name", if any (informational)
  std::string model;  // the file's "model", if any (informational: core/plan knows no model names)
  HandPlanShape shape;
  int pull_ahead = 1;  // steps ahead a pull is issued; 1 is a ring of 2 visits (the owner's "keep x visits" is x - 1);
                       // the executor waits on a pull_ahead + 1 event ring indexed by issuing step
  Keep default_keep = Keep::streamed;
  int stage_ahead = 0;  // steps before the pull issue to stage pageable pieces (0 = pull_ahead)
  int expert_group_size = 0;  // experts per expert_group object (0 = unspecified; legacy files default to 8)
  std::vector<HandPlanRule> rules;
};

// The canonical name of an object kind in a plan file (core/interfaces/resource_manifest.h's kinds), for messages.
const char* hand_plan_object_kind_name(interfaces::ObjectKind kind);
// The word a plan file spells an ownership policy with ("single_copy", "keep_host_for_streaming").
const char* hand_plan_ownership_name(OwnershipPolicy ownership);

bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err);
bool load_hand_plan_file(const std::string& path, HandPlan* out, std::string* err);

// The walk plan `plan` names on `manifest`: default_keep everywhere, then each rule in order over the objects it
// matches (keep, and hold_between_uses, host and ownership where the rule sets them), pull_ahead and stage_ahead
// carried into the WalkPlan; WalkPlan::ownership stays empty unless a rule sets ownership.  Refuses a rule naming a
// kind, layer, visit or part the manifest has no such object of, naming it; a graph left unresident, because a
// graph exists only on the device; a host_read object in pageable memory; and an object the rules leave single_copy
// but streamed or lent.
bool build_hand_plan_walk(const HandPlan& plan, const interfaces::ResourceManifest& manifest, WalkPlan* out,
                          std::string* err);

// What a plan file states of a walk plan, per object: keep, ownership, hold_between_uses (streamed objects only: no
// other placement reads it) and the host tier (every object but a single-copy resident, which keeps no host copy in
// the pass), plus pull_ahead and stage_ahead.  The runtime's facts are not plan-file decisions and are neither
// written nor compared: moves_off_device_in_other_phase (another phase's layout), host_file_backed (how the host
// copy is mapped), and the host tiers the session fixes at load or pins for another phase.
//
// Whether `got` (built from a plan file) carries every such decision of `want`; false (*why naming the first object
// that differs, or the decision of `want` no file can state) otherwise.
bool same_hand_plan_decisions(const interfaces::ResourceManifest& manifest, const WalkPlan& want, const WalkPlan& got,
                              std::string* why);

// The rules, pull_ahead, stage_ahead and default_keep of a plan file whose build_hand_plan_walk over `manifest`
// reproduces every decision of `wp` a file states (same_hand_plan_decisions), exact by kind, layer, visit and part:
// per kind its most common decision, then the exceptions of objects no layer or visit owns (by part), then those of
// each visit and each layer (whole, or by part), with only the fields a rule changes.  name, model and shape are the
// caller's.  Refuses (false, *err naming the object) a decision no file can state: an explicit host_tier, a
// compute_target other than the keep's own, single_copy on a streamed or lent object, a pageable host_read object, a
// graph not resident, and two objects of one kind no selector tells apart (neither layer- nor visit-owned, same part)
// with different decisions.
bool hand_plan_rules_from_walk(const interfaces::ResourceManifest& manifest, const WalkPlan& wp, HandPlan* out,
                               std::string* err);

// Force objects whose stable identity keys appear in `pinned_keys` onto pinned host memory (`host_pageable[id] = 0`)
// because another phase the session publishes reads them in place (Keep::host_read needs pinned, GPU-accessible RAM).
void apply_pinned_object_keys(const interfaces::ResourceManifest& manifest,
                              const KeySet& pinned_keys, WalkPlan* wp);

// The manifest request for the plan's shape over `base` (phase prefill; context, speculation and the KV/expert
// variables stay base's, as the engine that runs the request set them).
interfaces::ManifestRequest hand_plan_request(const HandPlan& plan, const interfaces::ManifestRequest& base);

// Refuses (false, *err naming both shapes) when the shape `actual` runs is not the plan's shape.  One sub-batch a
// visit (sub_rows >= rows) and pass_by_pass are the same steps, so they are the same shape here.
bool check_hand_plan_shape(const HandPlan& plan, const interfaces::ManifestRequest& actual, std::string* err);

// Real load-time memory budgets for the prefill pass (0 = unchecked).
struct PrefillBudgets {
  uint64_t device_bytes = 0;           // held VRAM limit (resident + lent + stream_arena + workspace)
  uint64_t pinned_bytes = 0;           // live pinned host limit (non-weight pinned + pinned weights + staging ring)
  uint64_t ram_bytes = 0;              // available private host RAM (pinned peak + private pageable weights)
  uint64_t carried_prefill_bytes = 0;  // carried prefill row buffers reserved inside stream_arena [0, carried)

  // pinned_bytes as a limit, the one reading every planner check takes: 0 caps nothing (the backend names no limit on
  // page-locked host memory, as host_pinned does where neither a WDDM budget nor a commit limit applies; the RAM
  // budget still holds the copies), and a limit with no room left is 1 (compute_prefill_budgets).  A limit derived
  // from it is a PinnedCap, so taking bytes off it leaves a limit of 0, never no limit.
  PinnedCap pinned_cap() const { return pinned_bytes != 0 ? PinnedCap::of(pinned_bytes) : PinnedCap::none(); }
};

// Runtime state inputs to compute_prefill_budgets (the single source of truth shared by load fit and solver).
struct PrefillBudgetInputs {
  // Device VRAM (all bytes):
  uint64_t device_total_bytes = 0;            // flyx_memory_info::total (0 = unchecked, e.g. CPU backend)
  uint64_t device_free_bytes = 0;             // flyx_memory_info::free (excludes desktop, CUDA ctx, active seqs, live pool, legacy)
  uint64_t device_reserve_floor_bytes = 0;    // flyx_memory_info::reserve_floor (includes WDDM DXGI reserve when active)
  int64_t device_reserve_override_bytes = -1; // EngineOptions::vram_reserve (< 0 = automatic)
  uint64_t device_granularity_bytes = 0;      // flyx_memory_info::granularity (VMM piece granule, 0 if non-VMM)
  bool gpu_memory_paged = false;              // os::gpu_memory_paged() (true on WSL where WDDM is unseen by DXGI)
  uint64_t live_paged_pool_device_bytes = 0;  // PagePool device bytes already excluded from free
  uint64_t reclaimable_device_bytes = 0;      // legacy GPU weight bytes freed on paged migration
  uint64_t pending_unpaged_session_device_bytes = 0;  // primary session arena + graph room if not yet open
  uint64_t pending_prefill_carried_device_bytes = 0;  // carried workspace allocated at lower_prefill

  // Pinned host (all bytes):
  uint64_t pinned_cap_bytes = 0;              // api_->host_pinned cap (0 = uncapped)
  uint64_t pinned_usage_bytes = 0;            // api_->host_pinned current process usage
  uint64_t live_paged_pinned_bytes = 0;       // current PagedRuntime host pool + HostSlab pinned weights
  uint64_t reclaimable_pinned_bytes = 0;      // legacy pinned host weights freed on paged migration
  uint64_t pending_session_pinned_host_bytes = 0; // session pinned bytes (checkpoints/structs) if not yet open

  // Private host RAM (all bytes):
  uint64_t ram_available_bytes = 0;           // os::system_memory().available (MEMORYSTATUSEX.ullAvailPhys)
  uint64_t legacy_freed_host_bytes = 0;       // legacy host caches (pinned + pageable) freed on migration
  uint64_t live_paged_host_bytes = 0;         // current PagedRuntime host pool + HostSlab pinned + pageable weights
  uint64_t ram_keep_bytes = 0;                // kept free of the RAM budget: --ram-reserve, else host_keep()
};

// Device reserve used by both paged prefill planning/budgeting and Engine::lower_temporary_prefill: when the backend
// allocates in VMM pieces and reports its real allocator + DXGI WDDM floor (`granularity > 0 && live_reserve_floor > 0`),
// honors `live_reserve_floor` directly without adding un-derived total/40 or +64 MiB margins.
uint64_t paged_prefill_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                      uint64_t live_reserve_floor, uint64_t granularity);

// Computes real load-time device, pinned, and private host RAM budgets from live backend/OS observations.
PrefillBudgets compute_prefill_budgets(const PrefillBudgetInputs& inputs);

// The pinned bytes a published plan keeps mapped past its own pinned peak: what the session's largest published pinned
// peak (a long prompt's host copies and stage ring) needs past `own_pinned_peak`, as far as it fits the plan's pinned
// budget (the backend's pinned cap, its map count included) and, beside the plan's own pinned peak and private pageable
// bytes, its RAM budget (a budget of 0 is unchecked).  Holding that room costs the plan nothing: its own tiers were
// solved within the same budget and come first.  Giving it back costs the next such pass the page locking and mapping
// of every granule again and this one their unmapping, so whatever fits is kept.
uint64_t kept_pinned_bytes(uint64_t own_pinned_peak, uint64_t own_private_pageable, uint64_t session_pinned_peak,
                           const PrefillBudgets& budgets);

// Steady device budget to keep after a publish: a known post-publish budget replaces the frozen one, including
// 1 (compute_prefill_budgets' known no-room value); only 0 (unknown) keeps the frozen budget.
uint64_t synced_steady_decode_device_bytes(uint64_t frozen_device_bytes, uint64_t post_device_bytes);

// Unified prefill fit check against PrefillBudgets (device held VRAM, live pinned peak, and joint private host RAM
// `host_peak_bytes + private_pageable_bytes <= budgets.ram_bytes`). A budget of 0 is unchecked. Shared by runtime
// validation and the solver.
bool check_hand_plan_fit(const WalkResult& walk_result, const interfaces::ResourceManifest& manifest,
                         const PrefillBudgets& budgets, std::string* err);

}  // namespace flyx::plan
