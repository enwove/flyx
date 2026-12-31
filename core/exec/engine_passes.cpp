// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the engine's prompt passes and publishes are planned from: the live budgets, the manifest as the backend sizes
// it, the routes the experts took, and the plans it keeps.
#include "core/exec/engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <numeric>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/exec/load_manifests.h"
#include "core/exec/session_room.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/host_keep.h"
#include "core/plan/load_placement.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"

namespace flyx {

void Engine::note_resource_phase(int phase) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  active_resource_phase_ = phase;
}

bool Engine::capture_prefill_budget_snapshot(PrefillBudgetSnapshot* out, int fallback_ctx, std::string* err) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_) {
    if (err) *err = "engine has no open backend model";
    return false;
  }
  // A refused backend query is never read as 0 bytes: the call fails with what failed, and the backend's message when
  // it gave one (last_error may be missing, null or empty).
  auto backend_failure = [this](std::string what) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    if (le && *le) what += std::string(": ") + le;
    return what;
  };
  // Live arenas already reduce free memory. Charge only outstanding fixed arenas here.
  // The walk prices the current session's pages and kv_pool_usage covers its peers.
  exec::PendingSessions pending;
  if (api_->seq_size) {
    const exec::SessionCounts counts = session_counts();
    exec::CommittedSessionBills bills = committed_session_bills();
    if (!bills.known) {
      // No loaded sessions' layout (or none sized yet while admission holds session_mu_): the budget's layout, or one
      // of the options', sized now and not kept.
      flyx_seq_layout sl = budget_.layout;
      if (sl.max_ctx <= 0) sl = context_layout(std::max<int32_t>({opt_.max_ctx, fallback_ctx, 1}));
      std::string why;
      (void)probe_session_bills(sl, &bills, &why);  // refused: nothing pending, as a refused seq_size was before
    }
    pending = exec::pending_sessions(bills, counts.committed, exec::sessions_in_live_free(counts),
                                     counts.paged_owners > 0);
  }
  plan::PrefillBudgetInputs& in = out->base_inputs;
  flyx_memory_info mi{};
  if (api_->memory && api_->memory(bm_, &mi) != 0) {
    if (err) *err = backend_failure("backend memory query failed");
    return false;
  }
  in.device_total_bytes = mi.total;
  in.device_free_bytes = mi.free;
  // The reserve is one bound (compute_prefill_budgets: the larger of --vram-reserve and this floor), the live floor and
  // the device's as the end of the load takes them, never a sum.
  in.device_reserve_floor_bytes = std::max(mi.reserve_floor, device_.reserve_floor);
  in.device_reserve_override_bytes = opt_.vram_reserve;
  in.device_granularity_bytes = mi.granularity;
  in.gpu_memory_paged = os::gpu_memory_paged();
  in.live_paged_pool_device_bytes = mi.paged_device;
  in.live_paged_pinned_bytes = mi.paged_pinned;
  in.live_paged_host_bytes = mi.paged_pinned + mi.paged_pageable;

  in.pending_unpaged_session_device_bytes = pending.device;
  in.pending_session_pinned_host_bytes = pending.pinned;
  // The pinned part comes off the RAM in compute_prefill_budgets; the rest of the sessions' host bytes (pageable) is
  // RAM too, taken off the RAM pool below: their host bytes once, never pinned and host both.
  const uint64_t pending_pageable_host = pending.host > pending.pinned ? pending.host - pending.pinned : 0;

  const SessionKeep keep =
      session_keep(mi.total, opt_.vram_reserve, mi.reserve_floor, device_.reserve_floor, mi.granularity);
  out->kept_reserve_bytes = keep.kept;
  out->device_wddm = keep.wddm;
  out->decode_pool_fragment_bytes = decode_pool_fragment_room();
  out->explicit_pinned_mb = placement_.pinned_host_mb;
  out->reclaimable_device_bytes = mi.reclaimable_device;
  out->pending_session_device_bytes = pending.device;

  if (api_->host_pinned) {
    uint64_t usage = 0, cap = 0;
    if (api_->host_pinned(&usage, &cap) == 0) {
      in.pinned_usage_bytes = usage;
      in.pinned_cap_bytes = cap;
    }
  }
  in.ram_available_bytes = os::system_memory().available;
  in.ram_keep_bytes = plan::ram_keep(os::host_memory(), opt_.ram_reserve, host_keep_.profile());
  // The pending sessions' pageable host bytes off the RAM pool compute_prefill_budgets sums (the available figure, then
  // the paged host bytes it adds to it), the available figure kept nonzero so the RAM stays checked.
  if (in.ram_available_bytes > 0 && pending_pageable_host > 0) {
    uint64_t rest = pending_pageable_host;
    const auto take = [&rest](uint64_t* from, uint64_t keep_floor) {
      const uint64_t t = std::min(rest, *from > keep_floor ? *from - keep_floor : 0);
      *from -= t;
      rest -= t;
    };
    take(&in.ram_available_bytes, 1);
    take(&in.live_paged_host_bytes, 0);
  }
  return true;
}

bool Engine::prefill_budgets_from_snapshot(const PrefillBudgetSnapshot& snap, const plan::HandPlanShape& shape,
                                           plan::PrefillBudgets* out, std::string* err) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_) {
    if (err) *err = "engine has no open backend model";
    return false;
  }
  auto backend_failure = [this](std::string what) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    if (le && *le) what += std::string(": ") + le;
    return what;
  };
  plan::PrefillBudgetInputs in = snap.base_inputs;
  // Always keep steady headroom whatever the platform and the sessions. On WDDM / paged GPU memory, once a session
  // opens its unpaged device allocation is already subtracted from mi.free, so dropping the pad lets post-prefill
  // decode layout expand into the DXGI local-segment cliff (silent WDDM page-out thrashing and OOM on the next
  // prompt's seq_new / cuMemSetAccess). On every platform the pad's dynamic part covers allocations between this
  // budget and the next session/graph allocation (gather scratch, graphs, retained prefill mappings), which no
  // reserve source removes: without it the walk held peak filled the budget exactly while the physical pool ran past
  // it, and the load's tail session-room check refused a load its own budgets had admitted (seen with an explicit
  // reserve on Windows, and on a headless Linux GPU, which has neither paged memory nor a live reserve floor). The pad
  // is priced as a gap over what the reserve already keeps (plan::steady_headroom_pad): the reserve stays the larger
  // of --vram-reserve and the device floor, and an explicit reserve above the 768 MiB WDDM allocation floor owes no
  // floor gap.
  {
    // A decode budget also leaves out the room its pool may take past what the plan packs
    // (decode_pool_fragment_room): the PlanAllocator lets a decode layout use it on top of this budget.
    const uint64_t frag = shape.rows == 0 ? snap.decode_pool_fragment_bytes : 0;
    const uint64_t pad =
        plan::steady_headroom_pad(snap.kept_reserve_bytes, snap.device_wddm, opt_.vram_reserve >= 0) + frag;
    uint64_t& sessions_device = in.pending_unpaged_session_device_bytes;
    sessions_device = sessions_device > UINT64_MAX - pad ? UINT64_MAX : sessions_device + pad;
    if (opt_.verbose && shape.rows == 0 && !snap.quiet)
      log::info("flyx: steady decode budget: free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB reserve "
                "kept %.1f MiB pending sessions %.1f MiB (steady pad %.1f MiB)",
                double(in.device_free_bytes) / double(1ull << 20),
                double(in.live_paged_pool_device_bytes) / double(1ull << 20),
                double(snap.reclaimable_device_bytes) / double(1ull << 20),
                double(snap.kept_reserve_bytes) / double(1ull << 20),
                double(snap.pending_session_device_bytes) / double(1ull << 20), double(pad) / double(1ull << 20));
  }

  uint64_t carried_in_arena_bytes = 0;
  if (shape.rows > 0 && (api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    const int pass_rows =
        (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
    const interfaces::PrefillOrder ord = shape.order == interfaces::ManifestOrder::layer_by_layer
                                             ? interfaces::PrefillOrder::layer_by_layer
                                             : interfaces::PrefillOrder::pass_by_pass;
    const int sub_rows = ord == interfaces::PrefillOrder::layer_by_layer
                             ? (shape.sub_rows > 0 ? std::min(shape.sub_rows, pass_rows) : pass_rows)
                             : 0;
    if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = prefill_nodes_.data();
    prog.n_nodes = uint32_t(prefill_nodes_.size());
    prog.max_rows = pass_rows;
    prog.temporary = 1;
    prog.order = ord == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                 : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows;
    uint64_t ws_bytes = 0, carried_per_row = 0;
    const auto quote_fn = api_->prefill_carried_workspace ? api_->prefill_carried_workspace : api_->prefill_workspace;
    if (quote_fn(bm_, &prog, &ws_bytes, &carried_per_row) != 0) {
      // No quote is no 0-byte workspace: the backend cannot price this shape (e.g. a layer-major layout it does not
      // run), so the shape has no budget and a planner callback answers nullopt for it.
      if (err) {
        *err = backend_failure("backend refused the prefill workspace quote for rows=" + std::to_string(shape.rows) +
                               " pass_rows=" + std::to_string(pass_rows) +
                               (ord == interfaces::PrefillOrder::layer_by_layer ? " layer_by_layer" : " pass_by_pass") +
                               " sub_rows=" + std::to_string(sub_rows));
      }
      return false;
    }
    // The permanent prefill plan is lowered pass by pass.
    const bool fits_perm =
        ord == interfaces::PrefillOrder::pass_by_pass && pass_rows <= prefill_chunk_ &&
        plans_.prefill != nullptr;
    const int eff_sub_rows =
        (ord == interfaces::PrefillOrder::layer_by_layer && sub_rows > 0 && sub_rows < pass_rows) ? sub_rows : 0;
    const std::tuple<int, int, int> plan_key{pass_rows, int(ord), eff_sub_rows};
    const bool already_lowered =
        fits_perm || (unified_prefill_plans_.find(plan_key) != unified_prefill_plans_.end());
    // When the paged runtime owns prefill workspace in the streaming arena (ABI 123), wide temporary prefill plans
    // carve their carried row buffers directly from stream_arena [0, carried_prefill_bytes) — 0 bytes allocated
    // outside DevicePool and no kPrefillRemapPad tax.
    const bool carried_in_arena = flyx_backend_has_resource_plan(api_) && api_->prefill_carried_workspace != nullptr &&
                                  (resource_active_classes_mask_ & plan::kWorkspaceClassBit) != 0u && !fits_perm;
    if (carried_in_arena) {
      in.pending_prefill_carried_device_bytes = 0;
      carried_in_arena_bytes = ws_bytes;
    } else if (already_lowered) {
      // The carried workspace for this exact prefill shape is already live in VRAM (already deducted from mi.free);
      // do not subtract its quote a second time on subsequent passes of a multi-pass prefill.
      in.pending_prefill_carried_device_bytes = 0;
    } else {
      // Lowering a new temporary prefill plan releases any previously cached temporary plan first.
      const uint64_t prev_ws = unified_prefill_plans_.empty() ? 0 : unified_prefill_plan_ws_bytes_;
      in.pending_prefill_carried_device_bytes =
          plan::prefill_workspace_growth(ws_bytes, prev_ws, snap.device_wddm);
    }
  }

  *out = plan::compute_prefill_budgets(in);
  out->pinned_bytes = plan::pinned_budget_limit(out->pinned_bytes, snap.explicit_pinned_mb);
  out->carried_prefill_bytes = carried_in_arena_bytes;
  return true;
}

bool Engine::prefill_budgets(const plan::HandPlanShape& shape, plan::PrefillBudgets* out, std::string* err) const {
  PrefillBudgetSnapshot snap;
  if (!capture_prefill_budget_snapshot(&snap, shape.rows, err)) {
    if (out) *out = {};
    return false;
  }
  return prefill_budgets_from_snapshot(snap, shape, out, err);
}

void Engine::clear_unified_runtime() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (api_) {
    for (auto& [key, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  unified_prefill_plan_ws_bytes_ = 0;
  forget_decode_budgets();
  expert_heat_.clear();
  publish_overhead_ = {};
  prompt_touch_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  backend_weight_bytes_by_key_.clear();
  {
    std::lock_guard<std::mutex> lock(workspace_floors_mu_);
    workspace_floors_.clear();
  }
  unified_manifest_ready_ = false;
  invalidate_session_bills();
}

std::optional<interfaces::ResourceManifest> Engine::build_adjusted_manifest_quoted(
    const interfaces::ManifestRequest& req) const {
  bool unquoted = false;
  interfaces::ResourceManifest m = adjusted_manifest(req, &unquoted);
  if (unquoted) return std::nullopt;
  return m;
}

interfaces::ResourceManifest Engine::adjusted_manifest(const interfaces::ManifestRequest& req, bool* unquoted) const {
  if (!model_) return {};
  interfaces::ManifestGenOptions opts{};
  opts.force_q8_workspace = exec::draft_needs_q8_workspace(
      active_draft_weights_, interfaces::backend_opt_get(opt_.backend_options, "draft_weights"));
  opts.draft_pick_rows = draft_pick_rows_;
  // Every caller (the load's shapes, the planners, hand plans) builds through here.  A request that names no K/V
  // geometry gets the load's snapshot (the primary session's, refresh_load_kv_geometry); one that names its own, a
  // session's off the paged slots among them, keeps it.  No backend call: the snapshot was asked at load.
  const interfaces::ManifestRequest bound = with_default_kv_geometry(req, load_kv_geometry_.get());
  interfaces::ResourceManifest m =
      model_->model_tree() ? model_->generate_tree_manifest(bound, opts).manifest : model_->resource_manifest(bound);
  // The backend's own prefill carve can exceed the model's generic sizing of an op (a backend option the model
  // does not name); its floor lands here, before the object adjustment below and before every early return, so
  // the walk and the arena pack the workspace the pass will actually carve. Pure host, asked once per width;
  // no hook (or no open model to ask) leaves the manifest as generated, and a refusal is the manifest's refusal.
  if (bm_ && flyx_backend_has_prefill_workspace_minimum(api_)) {
    const exec::PrefillWorkspaceMinimumFn minimum =
        [this, unquoted](int32_t rows, int32_t enclosing_rows, int32_t step_kind, uint64_t* out_bytes) {
          const std::tuple<int32_t, int32_t, int32_t> key{rows, enclosing_rows, step_kind};
          {
            std::lock_guard<std::mutex> lock(workspace_floors_mu_);
            if (const auto it = workspace_floors_.find(key); it != workspace_floors_.end()) {
              *out_bytes = it->second;
              return 0;
            }
          }
          if (unquoted) {
            *unquoted = true;
            return -1;
          }
          const int rc = api_->prefill_workspace_minimum(bm_, rows, enclosing_rows, step_kind, out_bytes);
          if (rc == 0) {
            std::lock_guard<std::mutex> lock(workspace_floors_mu_);
            workspace_floors_.emplace(key, *out_bytes);
          }
          return rc;
        };
    std::string why;
    if (!exec::apply_prefill_workspace_minimums(m, bound, minimum, &why)) {
      // A quoted build calls no backend: it leaves a refusal to the caller's own build, which gives the backend's
      // message with it.
      if (unquoted) {
        *unquoted = true;
        return {};
      }
      const char* detail = api_->last_error ? api_->last_error() : nullptr;
      // A refusal states no objects or steps (resource_manifest.h): return only the refusal, never the generated
      // manifest stamped with it, so nothing prices, walks or publishes the refused shape's data.
      return exec::refused_manifest(why + (detail && *detail ? std::string(": ") + detail : std::string()));
    }
  }
  // The bytes the backend bound for an object where they differ from the model's (larger for padded weight layouts, or
  // smaller when adapters are carved outside paged slabs, weights are natively packed or an F32 file's experts held in
  // bf16), its uses' read and in-place bytes and a draft step's reads of it (draft_step_bytes) scaled with them.
  auto take_backend_bytes = [this](interfaces::ResourceManifest& m) {
    if (backend_weight_bytes_by_key_.empty() || m.objects.empty()) return;
    std::vector<uint64_t> old_bytes(m.objects.size(), 0);
    bool any_changed = false;
    for (size_t i = 0; i < m.objects.size(); ++i) {
      auto& o = m.objects[i];
      old_bytes[i] = o.bytes;
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      auto it = backend_weight_bytes_by_key_.find(k);
      if (it != backend_weight_bytes_by_key_.end() && it->second > 0 && it->second != o.bytes) {
        if (o.draft_step_bytes == o.bytes || old_bytes[i] == 0) {
          o.draft_step_bytes = o.draft_step_bytes > 0 ? it->second : 0;
        } else if (o.draft_step_bytes > 0) {
          o.draft_step_bytes = std::min(
              it->second, uint64_t(std::ceil(double(o.draft_step_bytes) * double(it->second) / double(old_bytes[i]))));
        }
        o.bytes = it->second;
        any_changed = true;
      }
    }
    if (!any_changed) return;
    for (auto& st : m.steps) {
      for (auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
        const uint64_t ob = old_bytes[size_t(u.object)];
        const uint64_t nb = m.objects[size_t(u.object)].bytes;
        if (nb == ob) continue;
        if (ob == 0 || u.bytes == ob) {
          u.bytes = nb;
        } else if (u.bytes > 0) {
          u.bytes = std::min(nb, uint64_t(std::ceil(double(u.bytes) * double(nb) / double(ob))));
        }
        if (ob > 0) {
          if (u.read_in_place_bytes == ob) {
            u.read_in_place_bytes = nb;
          } else if (u.read_in_place_bytes > 0) {  // a sliced pass's experts may read more than the object once
            u.read_in_place_bytes = uint64_t(std::ceil(double(u.read_in_place_bytes) * double(nb) / double(ob)));
          }
        }
      }
    }
  };
  take_backend_bytes(m);
  for (auto& o : m.objects) {
    if (o.kind != interfaces::ObjectKind::dense_weights || o.owner.kind != interfaces::OwnerKind::layer) continue;
    const auto packed = packed_lead_bytes_.find(o.owner.index);
    if (packed != packed_lead_bytes_.end()) o.lead_bytes = packed->second;
  }
  // A prompt pass's experts read in place: the share of them a pass of its rows touches, measured on earlier passes of
  // its size.
  if (bound.phase == interfaces::ManifestPhase::prefill) plan::price_measured_expert_touch(&m, prompt_touch_);
  return m;
}

bool Engine::record_backend_object_bytes(const plan::FlatResourcePlan& flat,
                                         const std::vector<uint64_t>& actual_bytes) {
  bool changed = false;
  const size_t n = std::min(flat.objects.size(), actual_bytes.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& fo = flat.objects[i];
    if (actual_bytes[i] == 0) continue;
    const uint64_t k = fo.key;
    if (k == 0) continue;
    // Keep existing entries synchronized if a later probe reports actual_bytes[i] == fo.bytes after an earlier
    // probe recorded a different size for the same key.
    if (actual_bytes[i] == fo.bytes) {
      if (auto it = backend_weight_bytes_by_key_.find(k);
          it != backend_weight_bytes_by_key_.end() && it->second != actual_bytes[i]) {
        it->second = actual_bytes[i];
        changed = true;
      }
      continue;
    }
    uint64_t& slot = backend_weight_bytes_by_key_[k];
    if (slot != actual_bytes[i]) {
      slot = actual_bytes[i];
      changed = true;
    }
  }
  return changed;
}

bool Engine::unified_loop_available() const {
  return bm_ && model_ && flyx_backend_has_resource_plan(api_) && unified_manifest_ready_ && hardware_speeds_.valid();
}

exec::LoopContext Engine::make_unified_loop_context(uint64_t session_id, int64_t prefill_end) {
  exec::LoopContext ctx;
  ctx.api = api_;
  ctx.bmodel = bm_;
  ctx.model = model_.get();
  ctx.planner = &unified_planner_;
  ctx.allocator = &plan_allocator_;
  ctx.speeds = &hardware_speeds_;
  ctx.feedback_queue = &speed_feedback_;
  ctx.expert_heat = &expert_heat_;
  ctx.publish_overhead = &publish_overhead_;
  ctx.prompt_touch = &prompt_touch_;
  ctx.hand_plan_override = hand_plan_ ? &*hand_plan_ : nullptr;
  ctx.model_name = model_file().arch();
  ctx.dense_cpu_fits = dense_cpu_fits_;
  if (step_work_model_) ctx.estimate_step_work = step_work_model_->make_planner_callback();
  // Engine-owned facts only: the allocator's fields (active phase/layout/layers, host tiers, active_weights) are
  // written once by exec::snapshot_runtime_state, never from the engine's own resource phase.
  // The widest single pass is settled once, here, from the load's geometry snapshot: the lambda below runs per
  // step and only copies this scalar, never rescans the geometry's homes.
  const int snapshot_max_prefill_rows =
      prefill_pass_rows_cap(backend_max_prefill_rows(), load_kv_geometry_.get().get());
  // Live memory adds the entire reusable pool back. Keep other sessions' mapped pages
  // out of that credit, including while a prefill is split into independently priced passes.
  struct SolveBudgetScope {
    bool active = false;
    bool snap_captured = false;
    bool snap_ok = false;
    PrefillBudgetSnapshot snap{};
    struct KvEntry {
      int64_t end = 0;
      bool ok = false;
      flyx_kv_pool_usage usage{};
    };
    std::array<KvEntry, 4> kv_cache{};
    size_t kv_count = 0;
    void reset(bool on) {
      active = on;
      snap_captured = false;
      snap_ok = false;
      kv_count = 0;
    }
  };
  auto solve_scope = std::make_shared<SolveBudgetScope>();
  const auto available = [this, session_id, solve_scope](plan::PrefillBudgets b, int64_t end) {
    if (!session_id || !api_->kv_pool_usage) return b;
    flyx_kv_pool_usage usage{};
    bool ok = false;
    if (solve_scope->active) {
      bool found = false;
      for (size_t i = 0; i < solve_scope->kv_count; ++i) {
        if (solve_scope->kv_cache[i].end == end) {
          ok = solve_scope->kv_cache[i].ok;
          usage = solve_scope->kv_cache[i].usage;
          found = true;
          break;
        }
      }
      if (!found) {
        ok = (api_->kv_pool_usage(bm_, session_id, end, &usage) == 0);
        if (solve_scope->kv_count < solve_scope->kv_cache.size()) {
          solve_scope->kv_cache[solve_scope->kv_count++] = {end, ok, usage};
        }
      }
    } else {
      ok = (api_->kv_pool_usage(bm_, session_id, end, &usage) == 0);
    }
    if (!ok) return plan::PrefillBudgets{1, 1, 1};
    // Zero is the solver's unlimited sentinel. An exhausted pool must still constrain a solve.
    auto deduct = [](uint64_t& room, uint64_t used) {
      if (room) room = room > used ? room - used : 1;
    };
    deduct(b.device_bytes, usage.other_device);
    deduct(b.device_bytes, std::max(usage.demand_live, usage.demand_target));
    deduct(b.pinned_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pageable);
    return b;
  };
  const auto budget_for = [this, solve_scope](const plan::HandPlanShape& sh, plan::PrefillBudgets* out) -> bool {
    if (solve_scope->active) {
      if (!solve_scope->snap_captured) {
        solve_scope->snap_ok = capture_prefill_budget_snapshot(&solve_scope->snap, sh.rows, nullptr);
        solve_scope->snap_captured = true;
      }
      if (!solve_scope->snap_ok) return false;
      return prefill_budgets_from_snapshot(solve_scope->snap, sh, out, nullptr);
    }
    return prefill_budgets(sh, out, nullptr);
  };
  const bool pageable_weights_only = (placement_.pinned_host_mb == 0);
  ctx.decode_state_epoch = [this]() -> uint64_t { return decode_state_epoch(); };
  ctx.set_prefill_budget_scope = [solve_scope](bool active) { solve_scope->reset(active); };
  ctx.snapshot_state = [this, snapshot_max_prefill_rows, pageable_weights_only, available,
                        budget_for](const plan::WorkBatch& work) -> plan::RuntimeStateSnapshot {
    plan::RuntimeStateSnapshot st;
    st.active_classes_mask = resource_active_classes_mask_;
    st.vmm_cost = resource_vmm_cost_;
    st.max_prefill_rows = snapshot_max_prefill_rows;
    st.pageable_weights_only = pageable_weights_only;
    st.decode_streamed_weights = opt_.decode_stream;
    st.decode_stream_all = opt_.decode_stream && opt_.decode_stream_all;
    st.expert_cache = expert_cache_;
    st.expert_cache_layers = expert_cache_layers_;
    st.decode_experts = opt_.decode_experts;
    st.decode_sessions = decode_sessions_.load();
    st.graph_room = graph_room_state(ledger_.reservations("session"));
    st.min_shape_rows = 512;
    st.allow_layer_by_layer = (api_ && api_->prefill_workspace != nullptr);
    st.include_lent_in_arena = true;
    st.stage_ring_floor_bytes = plan_allocator_.stage_ring_bytes();
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      st.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    if (steady_decode_budgets_) {
      // Always provide the load-time steady decode budget for decode layout so wide prefill solves decode layout against the exact
      // decode budget (instant decode_layout_cache hit + exact transition cost) and steady decode never flaps on WDDM jitter.
      st.decode_budgets = available(*steady_decode_budgets_, work.decode_demand_end(work.post_ctx()));
      if (api_->kv_pool_usage)
        debit_extra_arenas(*st.decode_budgets, full_session_.size, ledger_.reservations("session"),
                           sessions_.committed());
    }
    if (work.is_decode_round && steady_decode_budgets_) {
      st.budgets = *st.decode_budgets;
    } else {
      plan::HandPlanShape sh;
      sh.rows = work.is_decode_round ? 0 : std::max(work.rows, 1);
      sh.pass_rows = sh.rows;
      plan::PrefillBudgets b;
      if (budget_for(sh, &b)) st.budgets = available(b, work.post_ctx());
    }
    return st;
  };
  ctx.budget_for_shape = [available, budget_for, prefill_end](const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
    plan::PrefillBudgets b;
    if (budget_for(sh, &b)) return available(b, prefill_end);
    return std::nullopt;
  };
  ctx.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  ctx.build_manifest_ahead = [this](const interfaces::ManifestRequest& mr) {
    return build_adjusted_manifest_quoted(mr);
  };
  ctx.reusable_tree_manifest = model_ && model_->model_tree();
  return ctx;
}

int Engine::compute_unified_decode_round_width() const {
  if (!has_drafter() || !model_) return 0;
  const int exp_w = std::max(
      0, plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees) - 1);
  int max_w = 0;
  for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i) {
    if (plans_.drafters[i] >= 0 && plans_.widths[i] > max_w) max_w = plans_.widths[i];
  }
  return max_w > 0 ? std::min(exp_w, max_w) : exp_w;
}

int Engine::compute_sequential_draft_steps() const {
  if (!has_drafter() || !model_) return 0;
  int steps = 0;
  for (int d = 0; d < model_->drafters(); ++d) {
    if (!model_->drafts_sequentially(d)) continue;
    int own = plan::expected_draft_rows(*model_, d, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees);
    int widest = 0;  // the widest round plan of this drafter
    for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] == d) widest = std::max(widest, plans_.widths[i]);
    if (widest > 0) own = std::min(own, widest);
    steps = std::max(steps, own);
  }
  return steps;
}

uint64_t Engine::compute_decode_pool_fragment_room(const flyx_model_desc& d) {
  if (!d.blocks || d.n_blocks <= 0 || !d.weights || d.n_weights <= 0) return 0;
  std::vector<uint64_t> largest;  // per physical routed bank: an expert's bytes (its share of each expert tensor)
  std::unordered_set<int> seen_weights;
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE || b.moe.n_experts <= 1) continue;
    uint64_t bytes = 0;
    for (int w : {b.moe.gate_up, b.moe.gate, b.moe.up, b.moe.down}) {
      if (w >= 0 && w < d.n_weights && d.weights[w].t && seen_weights.insert(w).second)
        bytes += (uint64_t(d.weights[w].t->nbytes) + uint64_t(b.moe.n_experts) - 1) / uint64_t(b.moe.n_experts);
    }
    if (bytes > 0) largest.push_back(bytes);
  }
  return plan::decode_pool_fragment_bytes(largest);
}

uint64_t Engine::compute_decode_pool_fragment_room() const {
  if (decode_pool_fragment_room_override_) return *decode_pool_fragment_room_override_;
  return model_ ? compute_decode_pool_fragment_room(model_->desc()) : 0;
}

uint64_t Engine::decode_pool_fragment_room() const { return decode_shape_.pool_fragment_room; }

int Engine::default_expert_group_size() const {
  if (hand_plan_) return hand_plan_->expert_group_size > 0 ? hand_plan_->expert_group_size : 8;
  if (!opt_.resource_plan_file.empty()) return 8;
  return (model_ && model_->model_tree()) ? 1 : 8;
}

// Preview and ingest must see the same deltas. Only an ingest advances the shared baseline.
plan::RouterHits Engine::read_router_hits(bool commit) {
  plan::RouterHits hits;
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_)) return hits;
  for (const auto& [phys, visit] : phys_to_first_visit_) {
    const auto eit = phys_expert_count_.find(phys);
    if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
    const int E = eit->second;
    std::vector<uint64_t> cur(size_t(E), 0);
    uint64_t distinct = 0, cold_rows = 0;
    if (api_->router_hits(bm_, visit, &distinct, &cold_rows, cur.data(), E) != 0) {
      if (!commit) return {};
      continue;
    }
    const auto prev = last_router_hits_by_phys_.find(phys);
    auto& delta = hits[phys];
    delta.reserve(cur.size());
    const bool known = prev != last_router_hits_by_phys_.end() && prev->second.size() == cur.size();
    for (size_t i = 0; i < cur.size(); ++i) {
      const bool valid = known && cur[i] >= prev->second[i];
      if (!valid && !commit) return {};  // wait for a fresh baseline after a counter reset
      delta.push_back(valid ? cur[i] - prev->second[i] : cur[i]);
    }
    if (commit) last_router_hits_by_phys_[phys] = std::move(cur);
  }
  return hits;
}

exec::DecodeRoutes Engine::sample_decode_routes(int rounds) {
  // The caller holds resource_plan_mu_ through the preview solve. Counters are per model.
  const uint64_t epoch = generation_epoch();
  if (generations() != 1) return {};
  return {read_router_hits(/*commit=*/false), rounds, epoch, plan_allocator_.epoch()};
}

void Engine::clear_active_decode_heat() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  expert_heat_.clear_active_decode();
}

bool Engine::ingest_router_hits(bool is_decode, bool mid_decode, int pass_rows) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_) || phys_to_first_visit_.empty()) return false;
  // A decode on a layout with every expert on the device moves none: its routes come off the counters (the next
  // prompt's reading is its own) and shift no heat; nor do the routes a mid-decode check took in while the reply's
  // layout lacked experts (a decode budget grows where another session lets go of memory), which left in the table
  // would weigh in the next prompt's layout.
  if (is_decode && plan_allocator_.keeps_every_expert()) {
    (void)read_router_hits(/*commit=*/true);
    const uint64_t version = expert_heat_.version();
    expert_heat_.clear_active_decode();
    return expert_heat_.version() != version;
  }
  const double ingest_t0 = os::now_ms();
  std::unordered_map<int, std::unordered_set<int>> active_res_by_phys;
  if (is_decode && opt_.verbose) {
    for (const auto& lr : plan_allocator_.active_layers()) {
      if (lr.physical_layer < 0 || lr.resident_expert_ids.empty()) continue;
      auto& s = active_res_by_phys[lr.physical_layer];
      if (s.empty()) s.insert(lr.resident_expert_ids.begin(), lr.resident_expert_ids.end());
    }
  }
  uint64_t total_delta_routes = 0;
  uint64_t hot_delta_routes = 0;
  int updated_layers = 0;
  const uint64_t prev_ver = expert_heat_.version();
  for (const auto& [phys, delta] : read_router_hits(/*commit=*/true)) {
    const uint64_t layer_sum = std::accumulate(delta.begin(), delta.end(), uint64_t(0));
    if (const auto it = active_res_by_phys.find(phys); it != active_res_by_phys.end()) {
      for (int e : it->second)
        if (size_t(e) < delta.size()) hot_delta_routes += delta[size_t(e)];
    }
    if (layer_sum == 0 && !(is_decode && !mid_decode && expert_heat_.has_active_decode(phys))) continue;
    total_delta_routes += layer_sum;
    if (!is_decode && pass_rows > 0) prompt_touch_.observe(phys, pass_rows, delta);
    const bool moved = !is_decode ? expert_heat_.observe_prompt(phys, delta)
                                  : (mid_decode ? expert_heat_.observe_active_decode(phys, delta)
                                                : expert_heat_.observe_decode(phys, delta));
    if (moved) ++updated_layers;
  }
  if (opt_.verbose && total_delta_routes > 0) {
    if (is_decode) {
      const double hit_pct = 100.0 * double(hot_delta_routes) / double(total_delta_routes);
      log::info("flyx: expert heat (%s): hit_rate=%.2f%% (%llu/%llu routes), shifted=%d layers, version=%llu->%llu",
                mid_decode ? "decode-mid" : "decode", hit_pct, static_cast<unsigned long long>(hot_delta_routes),
                static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()));
    } else {
      log::info("flyx: expert heat (%s): observed=%llu routes, shifted=%d layers, version=%llu->%llu (%.1f ms)",
                "prompt", static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()), os::now_ms() - ingest_t0);
    }
  }
  return expert_heat_.version() != prev_ver;
}

plan::WorkBatch Engine::make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                                uint64_t session_id) const {
  plan::WorkBatch wb;
  wb.rows = std::max(rows, 1);
  wb.pos_begin = std::max<int64_t>(pos_begin, 0);
  wb.max_ctx = std::max<int64_t>(opt_.max_ctx, 1);
  wb.session_id = session_id;
  wb.draft_share = draft_share_.load();
  wb.round_width = layout_round_width(wb.draft_share);
  wb.widest_round_rows = decode_shape_.widest_round_rows;
  wb.bound_pass_rows = bound_pass_rows_;
  wb.is_decode_round = is_decode_round;
  wb.kv_format = opt_.kv_format();
  wb.kv_draft = uses_kv_indexer();
  wb.force_kv_indexed = kv_config_.force_indexed(opt_.max_ctx);
  wb.kv_indexer = kv_config_.indexer;
  wb.speculation = has_drafter();
  wb.context_read_rows = context_read_rows_;
  // A sequential drafter's round runs a step a draft, as many as it drafts; a block drafter's, one pass.
  if (wb.speculation) wb.draft_steps = std::max(wb.draft_steps, decode_shape_.sequential_draft_steps);
  wb.expert_group_size = default_expert_group_size();
  wb.allow_host_compute = placement_.allow_host_compute;
  wb.force_host_compute = placement_.force_host_compute && !hardware_speeds_.plans_no_cpu_work();
  return wb;
}

flyx_plan* Engine::acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err, bool* oom) {
  if (oom) *oom = false;
  if (!api_ || !bm_) {
    if (err) *err = "acquire_unified_prefill_plan: engine is not loaded";
    return nullptr;
  }
  const int width = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  const interfaces::PrefillOrder order =
      (shape.order == interfaces::ManifestOrder::layer_by_layer) ? interfaces::PrefillOrder::layer_by_layer
                                                                 : interfaces::PrefillOrder::pass_by_pass;
  // layer_by_layer with no sub-batch narrower than the pass (a hand plan's 128-row sub-batches on a 64-row pass) is
  // one sub-batch a visit (HandPlanShape::sub_rows): lowered as such, never refused for a missing sub_rows.
  const int sub_rows = order != interfaces::PrefillOrder::layer_by_layer      ? 0
                       : (shape.sub_rows > 0 && shape.sub_rows < width) ? shape.sub_rows
                                                                          : width;

  // Reuse the permanent (pass-by-pass) prefill plan whenever pass_by_pass fits within its lowered max_rows
  // (0 lowering cost!).
  if (order == interfaces::PrefillOrder::pass_by_pass && width <= prefill_chunk_ &&
      plans_.prefill) {
    return plans_.prefill;
  }

  const std::tuple<int, int, int> key{width, int(order), sub_rows};
  if (auto it = unified_prefill_plans_.find(key); it != unified_prefill_plans_.end() && it->second) {
    return it->second;
  }

  // Keep at most one wide temporary prefill plan resident at a time so carried workspaces from an earlier width
  // never stack in VRAM alongside a newly lowered width.
  if (!unified_prefill_plans_.empty()) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
    unified_prefill_plans_.clear();
    unified_prefill_plan_ws_bytes_ = 0;
  }
  flyx_plan* lowered = nullptr;
  if (!lower_temporary_prefill(width, order, sub_rows, &lowered, err, oom) || !lowered) {
    return nullptr;
  }
  unified_prefill_plans_[key] = lowered;
  unified_prefill_plan_ws_bytes_ = 0;
  if ((api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = prefill_nodes_.data();
    prog.n_nodes = uint32_t(prefill_nodes_.size());
    prog.max_rows = width;
    prog.temporary = 1;
    prog.order = order == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                   : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows > 0 ? sub_rows : (order == interfaces::PrefillOrder::layer_by_layer ? width : 0);
    uint64_t ws_q = 0, cpr = 0;
    const auto qfn = api_->prefill_workspace ? api_->prefill_workspace : api_->prefill_carried_workspace;
    if (qfn(bm_, &prog, &ws_q, &cpr) == 0) unified_prefill_plan_ws_bytes_ = ws_q;
  }
  return lowered;
}

bool Engine::lower_temporary_prefill(int width, interfaces::PrefillOrder order, int sub_rows, flyx_plan** out,
                                     std::string* err, bool* oom) {
  *out = nullptr;
  if (oom) *oom = false;
  auto refuse = [&](std::string why) {
    if (err) *err = std::move(why);
    return false;
  };
  auto backend_error = [&](const char* what) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return std::string(what) + ": " + (detail && *detail ? detail : "failed");
  };
  if (width < 1) return refuse("shape width must be at least 1");
  const bool lbl = order == interfaces::PrefillOrder::layer_by_layer;
  if (lbl && sub_rows < 1) return refuse("layer_by_layer needs an explicit sub_rows");
  if (!lbl && sub_rows != 0 && sub_rows != width)
    return refuse("pass_by_pass takes sub_rows 0 or equal to the width (the same thing)");
  if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
  flyx_program prog{FLYX_PHASE_PREFILL, 0, width, int32_t(prefill_nodes_.size()), prefill_nodes_.data()};
  prog.cold_path = FLYX_PROGRAM_COLD_AUTO;
  prog.order = lbl ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  prog.sub_rows = lbl ? std::min(sub_rows, width) : 0;  // a sub-pass wider than the pass is the pass
  // Row buffers of its own (flyx_program::temporary): the quote below prices the buffers lower allocates, with the
  // pass rings its passes past a session's sliding-window ring room take.
  prog.temporary = 1;
  // The pass's workspace must fit beside what the device holds now (less the reserve) before it is lowered.
  if (api_->prefill_workspace && api_->memory) {
    uint64_t workspace = 0, carried_per_row = 0;
    if (const int rc = api_->prefill_workspace(bm_, &prog, &workspace, &carried_per_row); rc != 0) {
      if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
      return refuse(backend_error("prefill_workspace"));
    }
    flyx_memory_info live{};
    if (const int rc = api_->memory(bm_, &live); rc != 0) {
      if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
      return refuse(backend_error("prefill device memory"));
    }
    if (live.total) {
      const uint64_t reserve = plan::paged_prefill_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                                  live.reserve_floor, live.granularity);
      const uint64_t effective_free = live.free + live.reclaimable_device;
      const uint64_t room = std::min(live.free, effective_free - std::min(effective_free, reserve));
      if (workspace > room)
        return refuse("prefill workspace shortfall " + std::to_string(workspace - room) + " B: needs " +
                      std::to_string(workspace) + " B with " + std::to_string(room) + " B available (" +
                      std::to_string(live.free) + " B physical free, " + std::to_string(reserve) +
                      " B device reserve after residency change)");
    }
  }
  if (const int rc = api_->lower(bm_, &prog, out); rc != 0) {
    if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
    return refuse(backend_error("lower prefill"));
  }
  return true;
}

void Engine::release_unified_prefill_plans() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (unified_prefill_plans_.empty()) return;
  if (api_) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  unified_prefill_plan_ws_bytes_ = 0;
}

}  // namespace flyx
