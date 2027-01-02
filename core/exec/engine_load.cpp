// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's load: the resources the model's layouts name, their placement, and the weights and K/V put there.
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/exec/hardware_probe_registry.h"
#include "core/exec/load_ask.h"
#include "core/exec/load_manifests.h"
#include "core/exec/plans.h"
#include "core/exec/session_room.h"
#include "core/interfaces/options.h"
#include "core/modelfile/load_reads.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/file_fit.h"
#include "core/plan/host_keep.h"
#include "core/plan/load_placement.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "core/resources/core_ledger.h"

namespace flyx {

namespace {

// Where --ple auto keeps a table it can read from its file (plan::auto_table_placement): whole in host memory where
// that and the page-locked memory hold it beside every weight and the host memory the K/V may take (`host_kv`), so a
// pass reads its rows there rather than from the file, else read from the file through its row cache.  On WDDM memory
// the page-locked room the load leaves is not known before the open (on native Windows the device memory it allocates
// counts against the commit limit page-locked memory comes from), so the table stays in its file there.
int auto_file_table_placement(const flyx_model_desc& d, uint64_t table_bytes, const flyx_device_info& dev,
                              const plan::FitRoom& room, uint64_t host_kv) {
  if (plan::wddm_device_memory(os::gpu_memory_paged(), dev.reserve_floor)) return FLYX_PLE_DISK;
  uint64_t total = 0;
  for (int i = 0; i < d.n_weights; ++i)
    for (const flyx_tensor_view* t : {d.weights[i].t, d.weights[i].scale, d.weights[i].scale2})
      if (t) total += t->nbytes;
  return plan::auto_table_placement({total, table_bytes, 0}, room, host_kv);
}

// The host memory the QSA layers' K/V takes where the backend hosts it (flyx_backend_api::qsa_host_bytes_per_position,
// under the open's options and K/V format), for `sessions` sessions of `ctx` positions: none where the backend hosts no
// QSA layer, all of it where it cannot size them.
uint64_t qsa_host_kv_bytes(const flyx_backend_api& api, const flyx_model_desc& d, const char* options, int32_t kv_format,
                           int ctx, int sessions) {
  if (!api.qsa_host_bytes_per_position) return 0;
  flyx_open_options o{};
  o.options = options;
  o.max_ctx = ctx;
  o.kv_format = kv_format;
  uint64_t per_position = 0;
  if (api.qsa_host_bytes_per_position(&d, &o, &per_position) != 0) return UINT64_MAX;
  const uint64_t positions = uint64_t(std::max(ctx, 1)) * uint64_t(std::max(sessions, 1));
  return per_position > UINT64_MAX / positions ? UINT64_MAX : per_position * positions;
}

// The bytes of the model's files an open copies: the views its description binds that lie in the files' mappings, each
// once, less a table it reads rows of on demand after the load (on_demand: a PLE / n-gram table on the disk or in
// hybrid placement), which the open never reads whole.
uint64_t open_file_bytes(const flyx_model_desc& d, const std::vector<const os::MappedFile*>& files,
                         const flyx_tensor_view* on_demand) {
  auto mapped = [&](const void* p) {
    const auto at = reinterpret_cast<uintptr_t>(p);
    for (const os::MappedFile* f : files) {
      const auto base = reinterpret_cast<uintptr_t>(f->data());
      if (base && at >= base && at - base < f->size()) return true;
    }
    return false;
  };
  std::unordered_set<const void*> seen;
  uint64_t n = 0;
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_tensor_view* v = d.weights[i].t;
    if (!v || !v->data || (on_demand && v->data == on_demand->data) || !mapped(v->data)) continue;
    if (seen.insert(v->data).second)
      n = v->nbytes > UINT64_MAX - n ? UINT64_MAX : n + v->nbytes;  // saturates: a huge count stays huge
  }
  return n;
}

// Check typed options and effective backend options (environment first, last key wins).
std::string unsupported_load_option(const EngineOptions& opt) {
  const auto value = [&](const char* key) { return interfaces::backend_opt_get(opt.backend_options, key); };
  if (const auto v = value("expert_profile"); !v.empty() && v != "0")
    return "expert_profile expects 0 (keep no record of this machine's expert routes). Remove it to keep one.";
  return {};
}

int32_t to_abi_vision_device(interfaces::VisionDeviceMode m) {
  switch (m) {
    case interfaces::VisionDeviceMode::kDisk: return FLYX_VISION_DEV_DISK;
    case interfaces::VisionDeviceMode::kHost: return FLYX_VISION_DEV_HOST;
    case interfaces::VisionDeviceMode::kGpu: return FLYX_VISION_DEV_GPU;
    case interfaces::VisionDeviceMode::kAuto: return FLYX_VISION_DEV_AUTO;
  }
  return FLYX_VISION_DEV_DISK;
}

int32_t to_abi_vision_quant(interfaces::VisionQuantMode m) {
  switch (m) {
    case interfaces::VisionQuantMode::kQ8: return FLYX_VISION_QUANT_Q8;
    case interfaces::VisionQuantMode::kExact: return FLYX_VISION_QUANT_EXACT;
    case interfaces::VisionQuantMode::kNvfp4: return FLYX_VISION_QUANT_NVFP4;
  }
  return FLYX_VISION_QUANT_Q8;
}

int32_t to_abi_draft_weights(interfaces::DraftWeightsMode m) {
  switch (m) {
    case interfaces::DraftWeightsMode::kAuto: return FLYX_DRAFT_WEIGHTS_AUTO;
    case interfaces::DraftWeightsMode::kNvfp4: return FLYX_DRAFT_WEIGHTS_NVFP4;
    case interfaces::DraftWeightsMode::kQ8: return FLYX_DRAFT_WEIGHTS_Q8;
    case interfaces::DraftWeightsMode::kExact: return FLYX_DRAFT_WEIGHTS_EXACT;
  }
  return FLYX_DRAFT_WEIGHTS_AUTO;
}

}  // namespace

std::string fit_refusal_reason(const std::string& resource, const std::string& detail) {
  const std::string res = resource.empty() ? "unknown_room" : resource;
  if (detail.empty()) return res + ": no further detail";
  return res + ": " + detail;
}

bool unified_load_reads_offered(int load_reads, bool unbuffered, bool ahead_started, bool cpu_cold,
                                uint64_t copied_bytes, uint64_t pinned_bytes, uint64_t pageable_bytes,
                                uint64_t available_bytes) {
  if (load_reads > 0) return true;
  if (load_reads < 0 || !unbuffered || ahead_started || cpu_cold) return false;
  auto sat_add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  const uint64_t need = sat_add(sat_add(copied_bytes, pinned_bytes), pageable_bytes);
  return need > available_bytes;
}

// CUDA needs rates before packing. The host can seed prices after timing its loaded rounds.
void Engine::initialize_load_prices() {
  step_work_model_ = plan::ExactStepWorkModel::from_model(*model_, opt_.kv_format());
  exec::HardwareProbeRequest hpr;
  hpr.api = api_;
  hpr.bmodel = bm_;
  hpr.model = model_.get();
  hpr.step_work = step_work_model_.get();
  hpr.vmm_cost = resource_vmm_cost_;
  hpr.plain_round_ms = prices_.first_timed_ms();
  const std::string profile_dir = os::strata_profile_dir();
  if (interfaces::strata_cache_enabled(profile_dir, opt_.backend_options))
    hpr.cache_dir = profile_dir + "/plan_cache";
  hardware_speeds_ = exec::probe_hardware(hpr);
  rebuild_dense_cpu_fits();
}

struct Engine::LoadResources {
  interfaces::ManifestRequest primary;
  exec::LoadManifests shapes;
  std::unordered_map<uint64_t, uint64_t> max_obj_bytes;
  uint64_t max_ws_bytes = 0;

  void absorb(const interfaces::ResourceManifest& m) {
    for (const auto& o : m.objects) {
      const uint64_t key = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      auto& slot = max_obj_bytes[key];
      slot = std::max(slot, o.bytes);
    }
    for (const auto& step : m.steps) max_ws_bytes = std::max(max_ws_bytes, step.workspace_bytes);
  }
};

// The manifests the load placed its weights from, and where they went.
struct Engine::PlacedWeights {
  bool stated = false;  // false: the backend or the model states no resources, and nothing below is set
  LoadResources resources;
  plan::LoadPlacement placement;
  plan::KeySet off_gpu_keys;  // decode_off_gpu_keys_ as the placement left it
  // The load solves and publishes for the primary (owner) session, whose geometry is the snapshot this load took, but
  // no session exists yet.  This tree-less binding (valid() false: every other request field still comes from the work
  // batch, as with a null bound model) keys the planner's and the allocator's caches on that snapshot, so that the
  // owner session's first request hits them (equal content under a new pointer interns to the same key; OFF and short
  // sessions key apart by content).
  interfaces::BoundModelTree primary;
  const interfaces::BoundModelTree* binding() const { return primary.session.kv_geometry ? &primary : nullptr; }
};

// What the loaded model leaves its sessions.
struct Engine::LoadRoom {
  flyx_memory_info live{};  // total 0: the backend reports no device memory
  exec::SessionCounts counts;
  exec::CommittedSessionBills bills;
  exec::CommittedRoom committed;
};

// Where the model's file table (`ple`; null: none) goes: as the options say, and under auto a table with no file to
// read whole on the host, and one it can read where auto_file_table_placement says (DISK reads rows through a row cache
// of ple_hot_bytes, none at 0).
int Engine::table_placement(const LoadAsk& ask, const flyx_tensor_view* ple, uint64_t host_room, int ctx) const {
  if (!ple || opt_.ple_placement != FLYX_PLE_AUTO) return opt_.ple_placement;
  if (!ple->read_at) return FLYX_PLE_HOST;
  plan::FitRoom room;
  room.host = host_room;
  room.ple_hot_bytes = opt_.ple_hot_bytes;
  // What the load may pin: --backend-opt pinned_host_mb where given, never more than the backend says the process
  // may still pin, and none where it cannot tell and nothing is given.
  uint64_t pinned_usage = 0, pinned_cap = 0;
  const bool pinned_known = host_pinned(&pinned_usage, &pinned_cap);
  if (placement_.pinned_host_mb >= 0)
    room.pinned = std::min<uint64_t>(uint64_t(placement_.pinned_host_mb), UINT64_MAX >> 20) << 20;
  else if (!pinned_known)
    room.pinned = 0;
  if (pinned_known && pinned_cap)
    room.pinned = std::min(room.pinned, pinned_cap - std::min(pinned_cap, pinned_usage));
  // The host memory the K/V may take after the open, as the options plan it: --kv-ram's bytes, which bound the host
  // K/V of every session; else what the load leaves, where positions past --kv-gpu go to host memory (--kv-ram auto)
  // or a context read through its low-bit copy keeps its exact K/V there (--kv-method strata, or auto's switch set
  // inside the context); else, unless --kv-ram 0 keeps every position on the GPU, the K/V of the QSA layers the
  // backend may host, for every session the load holds at the whole context.  Not counted: the K/V a layout puts in
  // host memory where a context's K/V outgrows the GPU on its own, which only the open sizes.
  const auto& tiers = kv_config_;
  const bool kv_tier_on_host = tiers.gpu >= 0 && tiers.gpu < ctx && tiers.ram < 0;
  const bool kv_copy_read = tiers.force_indexed(ctx).value_or(false);
  uint64_t host_kv = 0;
  if (tiers.ram > 0)
    host_kv = uint64_t(tiers.ram);
  else if (kv_tier_on_host || kv_copy_read)
    host_kv = UINT64_MAX;
  else if (tiers.ram != 0)
    host_kv = qsa_host_kv_bytes(*api_, model_->desc(), ask.backend_options.c_str(), int32_t(opt_.kv_format()), ctx,
                                sessions_.limit() > 0 ? sessions_.limit() : kDefaultSessions);
  return auto_file_table_placement(model_->desc(), ple->nbytes, device_, room, host_kv);
}

// The model opened in the backend, on CUDA its metadata alone, and what the open handle says of itself.
bool Engine::open_load_backend(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                               std::string* err) {
  const flyx_tensor_view* ple = interfaces::ple_table(file_);
  loaded_open_ = flyx_open_options{};
  loaded_open_text_ = ask.backend_options;
  flyx_open_options& oo = loaded_open_;
  oo.max_ctx = opt_.max_ctx;
  oo.verbose = opt_.verbose;
  oo.ple_host_room =
      plan::ple_host_room(os::host_memory(), opt_.host_reserved, opt_.ram_reserve, host_keep_.profile());
  oo.ple_placement = table_placement(ask, ple, oo.ple_host_room, opt_.max_ctx);
  oo.ple_hot_bytes = opt_.ple_hot_bytes;
  oo.lock_auto_from = kv_config_.method == FLYX_KV_AUTO;
  oo.auto_from = kv_config_.open_auto_from();
  oo.kv_format = int32_t(opt_.kv_format());
  oo.vision_device = to_abi_vision_device(ask.vision_device);
  oo.vision_quant = to_abi_vision_quant(ask.vision_quant);
  oo.draft_weights = to_abi_draft_weights(ask.draft_weights);
  oo.prompt_attention = prompt.e4m3 ? FLYX_PROMPT_ATTENTION_E4M3 : FLYX_PROMPT_ATTENTION_OWN;
  oo.prompt_experts = prompt.mxfp8 ? FLYX_PROMPT_EXPERTS_MXFP8 : FLYX_PROMPT_EXPERTS_OWN;
  // The backend's CPU pools follow the process's core ledger (its quota and the leases beside them); the ledger is
  // process-lived, so its cap word and brand outlive the model.
  const resources::CoreLedger& cores = resources::CoreLedger::process();
  oo.cpu_cap = cores.cap();
  oo.cpu_brand = cores.brand().c_str();
  oo.cpu_quota_milli = cores.quota_milli();
  oo.round_rows = plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees);
  if (unified_manifest_load_) {
    // Leave omitted expert options unset. The planner can use measured CPU work on cache misses,
    // while an explicit mapped path must keep them on the GPU.
    // Honor an explicit --prefill-chunk (including 256) by keeping the lowered prefill width on hosted QSA sessions.
    if (opt_.prefill_chunk > 0 && interfaces::backend_opt_get(loaded_open_text_, "qsa_rows_cap").empty())
      loaded_open_text_ += ",qsa_rows_cap=0";
    // A table auto keeps in host memory but the backend finds no page-locked room for at bind is read from its file, as
    // auto places one past the page-locked room, rather than copied whole into pageable memory (--ple host's copy).
    if (ple && ple->read_at && opt_.ple_placement == FLYX_PLE_AUTO && oo.ple_placement == FLYX_PLE_HOST &&
        interfaces::backend_opt_get(loaded_open_text_, "ple_unpinned").empty())
      loaded_open_text_ += ",ple_unpinned=file";
    if (!model_->model_tree()) {
      const std::string why = model_->model_tree_refusal();
      return *err = "unified CUDA loading requires a ModelTree for " + file_.arch() +
                    (why.empty() ? std::string() : " (" + why + ")") +
                    ". Use --backend cpu_ref for reference execution.",
             false;
    }
  }
  flyx_open_options asked = oo;
  asked.options = loaded_open_text_.c_str();
  if (const int opened = api_->open(&model_->desc(), &asked, &bm_); opened != 0) {
    *err = exec::backend_message(api_, "unified backend open failed");
    // A plain refusal (-1: not device or host memory, nor a failed device) is taken as the K/V format's: another
    // format's open differs in that alone.
    if (opened == -1) setups->refuse(plan::SetupSearch::Refusal::kFormat, *err);
    return false;
  }
  if (!bm_) return *err = "unified backend open returned no model", false;
  prefill_nodes_ = model_->prefill_program();
  step_workspaces_.open(exec::StepWorkspaces::of_backend(api_, bm_, prefill_nodes_));
  if (flyx_backend_abilities ab{}; flyx_backend_query_abilities(api_, bm_, &ab) == 0) {
    context_read_rows_ = ab.context_read_rows;
    // The manifests the planner keeps from before the open price a pick as a read of the whole head.
    if (ab.draft_pick_rows != draft_pick_rows_) unified_planner_.clear_cache();
    draft_pick_rows_ = ab.draft_pick_rows;
  }
  if (model_->drafters() > 0 && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }
  return true;
}

// The prefill width against the open handle, the rounds' and passes' plans lowered on it, and the decode rounds' shape.
bool Engine::lower_load_plans(std::string* err) {
  prefill_align_ = std::max(1, int(api_->prefill_align(bm_)));
  const auto aligned = [this](int rows) { return rows / prefill_align_ * prefill_align_; };
  if (opt_.prefill_chunk > 0) {
    if (plan::user_prefill_width_refused(api_, bm_, opt_.prefill_chunk, err)) return false;
    prefill_chunk_ = std::max(prefill_align_, aligned(opt_.prefill_chunk));
  } else {
    const int backend_max = backend_max_prefill_rows();
    const int cap_rows = backend_max > 0 ? std::min(opt_.max_ctx, backend_max) : opt_.max_ctx;
    const int raw_base = std::min(256, std::max(1, cap_rows));
    prefill_chunk_ = raw_base >= prefill_align_ ? aligned(raw_base) : raw_base;
  }
  unmerged_chunk_ = 0;
  if (!plan::build(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative, opt_.draft_trees,
                   &plans_, err, opt_.adaptive))
    return false;
  for (const size_t i : opt_.cycle) {
    if (i < plans_.widths.size()) continue;
    std::string why = "--cycle " + std::to_string(i) + ": the rounds are";
    for (size_t k = 0; k < plans_.widths.size(); ++k)
      why += (k ? ", " : " ") + std::to_string(k) + " (" + round_name(k) + ")";
    return *err = why, false;
  }
  drafter_ = model_->drafter();
  if (drafter_ == "none") active_draft_weights_.clear();
  decode_shape_.round_width = compute_unified_decode_round_width();
  decode_shape_.sequential_draft_steps = compute_sequential_draft_steps();
  decode_shape_.widest_round_rows = plans_.widest_round_rows();
  reset_workload();
  // The room for prompt passes on the bound decode layout: a width the options fix, no wider than an explicit
  // prefill_chunk; a priced one is kept once the decode layout is solved (enter_load_layout).
  bound_pass_rows_ = std::min(std::max(opt_.bound_pass_rows, 0), opt_.prefill_chunk > 0 ? prefill_chunk_ : INT_MAX);
  return true;
}

// The low-bit copies the options keep on the GPU (--kv-copy-gpu) as the layers' the layout puts in host memory.
void Engine::place_kv_copies() {
  if (kv_config_.method == FLYX_KV_READ_ALL || kv_config_.gpu < 0 || kv_config_.gpu >= opt_.max_ctx ||
      kv_config_.copy_gpu < 0 || !api_->seq_size)
    return;
  flyx_seq_layout probe = context_layout(opt_.max_ctx);
  probe.copy_host = INT32_MAX;
  flyx_seq_size size{};
  if (api_->seq_size(bm_, &probe, &size) == 0 && size.copies > 0)
    kv_config_.copy_host = std::max(0, size.copies - kv_config_.copy_gpu);
}

// The ledgers and budgets the placement works in, from the unpaged session and the memory the open handle takes.
bool Engine::budget_load(std::string* err) {
  budget_ = plan::Budget{};
  if (!take_context(opt_.max_ctx, err)) return false;
  flyx_memory_info mi{};
  if (api_->memory && api_->memory(bm_, &mi) != 0)
    return *err = exec::backend_message(api_, "memory() failed after unified open"), false;
  if (mi.total > 0) {
    budget_.device_reserve =
        session_keep(mi.total, opt_.vram_reserve, mi.reserve_floor, device_.reserve_floor, mi.granularity).session;
    ledger_.set_budget(mi.total > budget_.device_reserve ? mi.total - budget_.device_reserve : 0);
    std::string lease_why;
    budget_.weights = ledger_.reserve("weights", "engine", mi.weights, &lease_why);
    budget_.workspace = ledger_.reserve("workspace", "engine", mi.workspace, &lease_why);
    budget_.sessions_room = ledger_.available();
  } else {
    ledger_.set_budget(0);
  }
  const auto host = plan::kv_host_budget(os::host_memory(), kv_config_.ram, opt_.host_reserved, opt_.ram_reserve,
                                         host_keep_.profile());
  host_ledger_.set_budget(host.total);
  host_pageable_budget_ = host.pageable;
  budget_.host_budget = host.total;
  prices_.clear();
  if (unified_manifest_load_) initialize_load_prices();
  return true;
}

// The context and the K/V split that fit before any weight is read, and what this setup decodes at.
bool Engine::quote_load(std::string* err) {
  wanted_ctx_ = opt_.max_ctx;
  load_quote_ = {};
  if (!split_load_kv(err) || !settle_context("", &Engine::context_fits_before_weights, err)) return false;
  if (kv_config_.split_open && opt_.max_ctx != wanted_ctx_) {
    // A shorter context than asked: the split again beside it, and its quote.
    if (!split_load_kv(err)) return false;
    if (plan::ContextFit fit = context_fits_before_weights(); !fit.fits()) return *err = fit.why, false;
  }
  load_quote_.ctx = opt_.max_ctx;
  load_quote_.kv_on_gpu = kv_config_.split_open ? kv_config_.gpu : opt_.max_ctx;
  invalidate_session_bills();  // Publication prices the starting footprint of demand-paged caches.
  std::lock_guard<std::mutex> lock(plan_mu_);
  load_pass_rows_ = prefill_chunk_;
  room_at_load_ = budget_.sessions_room;
  return true;
}

// The files' reads the backend copies its weights with, past the OS's page cache; null where the load is better off
// without them.
std::unique_ptr<LoadReads> Engine::offer_load_reads(bool read_ahead) const {
  const bool unbuffered = os::load_reads_unbuffered();
  uint64_t copied = 0;
  if (opt_.load_reads == 0 && unbuffered && !read_ahead)
    copied = open_file_bytes(model_->desc(), file_.mapped_files(),
                             loaded_open_.ple_placement == FLYX_PLE_DISK ? interfaces::ple_table(file_) : nullptr);
  const uint64_t host_est = copied > device_.mem_free ? copied - device_.mem_free : 0;
  if (!unified_load_reads_offered(opt_.load_reads, unbuffered, read_ahead, /*cpu_cold=*/false, copied, host_est, 0,
                                  os::host_memory().available))
    return nullptr;
  return std::make_unique<LoadReads>(file_.mapped_files(),
                                     opt_.load_reads > 0 ? LoadReads::Probe::none : LoadReads::Probe::timed);
}

bool Engine::load_setup(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                        std::string* err) {
  const double t_load0 = os::now_ms();
  load_reads_ = LoadReads::Record{};
  if (generations() != 0)
    return *err = fit_refusal_reason("unknown_room", "unified load requires no active generations"), false;
  if (const auto why = unsupported_load_option(opt_); !why.empty()) return *err = why, false;
  // Only device slots need a bound VA geometry. Host caches have exactly max_ctx entries and
  // no device round headroom. The reference backend validates the same manifests with static sizes.
  if (unified_manifest_load_ && (!flyx_backend_has_resource_plan(api_) || !api_->seq_kv_geometry))
    return *err = "unified CUDA loading requires resource plan entry points and seq_kv_geometry. Use a matching CUDA "
                  "backend.",
           false;
  const int ctx = asked_ctx();
  if (ctx <= 0 || ctx > interfaces::kMaxContext)
    return *err = "invalid context length " + std::to_string(ctx), false;
  opt_.ctx_max = opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0);
  opt_.max_ctx = ctx;

  if (!open_load_backend(ask, prompt, setups, err)) return false;
  const double t_skel_ms = os::now_ms() - t_load0;
  if (!lower_load_plans(err)) return false;
  // The session's layout at the upper bound: its addresses reserved, the packed objects' exact bytes asked (phase=3).
  place_kv_copies();
  if (!reserve_load_resource_vas(context_layout(ctx), err) || !budget_load(err) || !quote_load(err)) return false;

  // Every weight in one sequential disk sweep, directly into its final VRAM/pinned/pageable slab (phase=2).  A host
  // backend already has all its weights: its actual rounds are timed, without a device packing pass.
  std::unique_ptr<LoadReads> pack_reads;
  if (unified_manifest_load_) {
    pack_reads = offer_load_reads(ask.read_ahead);
  } else {
    setups->take(load_quote_);
    if (!time_load_rounds(err)) return false;
  }
  PlacedWeights placed;
  const bool ok = place_load_weights(pack_reads ? pack_reads->abi() : nullptr,
                                     unified_manifest_load_ ? setups : nullptr, &placed, err);
  if (pack_reads) {
    load_reads_ = pack_reads->record();
    const LoadReads::Report& r = load_reads_.report;
    if (opt_.verbose && (r.reads || r.resident || r.failed))
      log::info("flyx: load reads (unified materialize): %s", pack_reads->what().c_str());
    pack_reads.reset();
  }
  // The decode layout, the context and the sessions' room, settled on the memory the weights left.
  LoadRoom room;
  if (!ok || !settle_load(placed, &room, err)) return false;
  if (opt_.verbose && room.live.total > 0) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
    log::info("flyx: unified load done in %.2fs (skeleton %.0f ms; GPU room %.1f MiB, need %.1f MiB, "
              "free %.1f MiB, paged %.1f MiB)",
              (os::now_ms() - t_load0) / 1000.0, t_skel_ms, mib(room.committed.room.room), mib(room.committed.need),
              mib(room.live.free), mib(room.live.paged_device));
  }
  return true;
}

bool Engine::load_unified(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                          std::string* err) {
  if (load_setup(ask, prompt, setups, err)) return true;
  close_model();
  return false;
}

bool Engine::refresh_load_kv_geometry(const flyx_seq_layout& layout, std::string* err) {
  if (!unified_manifest_load_) {
    load_kv_geometry_.clear();  // another route's manifests keep the static sizing
    return true;
  }
  // Query the common paged layout independent of the active session, asked whether or not a resource plan made its
  // slots yet, so the answer never depends on which pages exist now.
  flyx_seq_layout owner = layout;
  owner.paged_kv = FLYX_PAGED_KV_SESSION;
  std::string why;
  if (owner.max_ctx <= 0) {
    why = "no session layout to ask the K/V geometry of (max_ctx " + std::to_string(owner.max_ctx) + ")";
  } else {
    bool asked = false;
    if (load_kv_geometry_.refresh(api_, bm_, owner, &why, &asked)) {
      if (asked && opt_.verbose) {
        const auto g = load_kv_geometry_.get();
        log::info("flyx: session K/V geometry (owner of the paged slots) at %d tokens: kv_cap %lld, rows_cap %d, "
                  "wide_rows %d, %zu caches",
                  owner.max_ctx, (long long)g->kv_cap, g->rows_cap, g->wide_rows, g->cache_home.size());
      }
      return true;
    }
  }
  if (err) *err = "session K/V geometry: " + why;
  return false;
}

bool Engine::read_hand_plan(std::string* err) {
  if (opt_.resource_plan_file.empty()) return true;
  plan::HandPlan hand_plan;
  if (!plan::load_hand_plan_file(opt_.resource_plan_file, &hand_plan, err)) return false;
  hand_plan_ = std::move(hand_plan);
  return true;
}

// What the backend reports while it reserves or places a layout: its VMM costs, active classes and packed sizes.
struct Engine::LayoutReport {
  flyx_res_vmm_cost vmm{};
  uint32_t active_classes = ~0u;
  std::vector<uint64_t> object_bytes;
  std::vector<uint64_t> cpu_mlp_bytes, lead_bytes;  // place_weights alone fills them

  LayoutReport(size_t objects, flyx_res_layout* layout)
      : object_bytes(objects, 0), cpu_mlp_bytes(objects, 0), lead_bytes(objects, 0) {
    layout->out_vmm_cost = &vmm;
    layout->out_active_classes_mask = &active_classes;
    layout->out_object_bytes = objects ? object_bytes.data() : nullptr;
    layout->out_object_cpu_mlp_bytes = objects ? cpu_mlp_bytes.data() : nullptr;
    layout->out_object_lead_bytes = objects ? lead_bytes.data() : nullptr;
  }
  LayoutReport(const LayoutReport&) = delete;
};

void Engine::take_layout_report(const plan::FlatResourcePlan& flat, const LayoutReport& report, int phase) {
  record_backend_object_bytes(flat, report.object_bytes);
  if (phase == 2) {
    // The packing's own split of each layer's dense object, which rebuild_dense_cpu_fits takes for its MLP's bytes and
    // build_adjusted_manifest for the parts the decode dense ring copies.
    packed_cpu_mlp_bytes_.clear();
    packed_lead_bytes_.clear();
    for (size_t i = 0; i < flat.objects.size(); ++i) {
      const flyx_res_object& fo = flat.objects[i];
      if (fo.kind != FLYX_RES_OBJ_DENSE_WEIGHTS || fo.owner_kind != FLYX_RES_OWNER_LAYER) continue;
      packed_cpu_mlp_bytes_[fo.owner_index] = report.cpu_mlp_bytes[i];
      packed_lead_bytes_[fo.owner_index] = report.lead_bytes[i];
    }
  }
  resource_active_classes_mask_ = report.active_classes;
  active_resource_phase_ = phase;
  plan::VmmCostModel vmm;
  vmm.granule_bytes = report.vmm.granule_bytes;
  vmm.map_ms_per_granule = report.vmm.map_ms_per_granule;
  vmm.unmap_ms_per_granule = report.vmm.unmap_ms_per_granule;
  vmm.access_ms_per_granule = report.vmm.access_ms_per_granule;
  vmm.create_release_ms_per_granule = report.vmm.create_release_ms_per_granule;
  if (vmm.valid()) resource_vmm_cost_ = vmm;
}

// Reservation and publication need the same shapes, each sized from the layout current at that phase.
bool Engine::build_load_resources(const flyx_seq_layout& layout, const char* phase, LoadResources& out,
                                  std::string* err) {
  auto refuse = [&](const std::string& why) {
    log::warn("flyx: %s refused: %s", phase, why.c_str());
    return *err = std::string(phase) + ": " + why, false;
  };
  if (std::string why; !refresh_load_kv_geometry(layout, &why)) return refuse(why);
  const int context = opt_.max_ctx;

  auto& req = out.primary;
  req.kv_geometry = load_kv_geometry_.get();
  const auto* geometry = req.kv_geometry.get();
  const int capacity_rows = load_capacity_round_rows(geometry);
  // A hosted QSA ring bounds a single pass, never the context.
  const int width = prefill_pass_rows_cap(std::min(std::max(context, 1), backend_max_prefill_rows()), geometry);
  req.rows = req.pass_rows = width;
  req.context = std::max(context, width);
  req.speculation = has_drafter();
  req.kv_format = opt_.kv_format();
  req.kv_draft = uses_kv_indexer();
  req.expert_group = default_expert_group_size();

  auto& shapes = out.shapes;
  shapes = exec::build_load_manifests(
      req, /*tree_route=*/unified_manifest_load_ && model_->model_tree() != nullptr,
      exec::load_lbl_sub_rows(width, req.context), capacity_rows,
      [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); });
  if (!shapes.error.empty()) return refuse(shapes.error);
  if (!shapes.stated) return true;
  if (opt_.verbose && !shapes.lbl_refusal.empty())
    log::info("flyx: %s without the layer-by-layer prefill: %s", phase, shapes.lbl_refusal.c_str());
  if (opt_.verbose && !shapes.capacity_refusal.empty())
    log::info("flyx: %s takes the 1-row decode round (%d rows refused: %s)", phase, capacity_rows,
              shapes.capacity_refusal.c_str());
  out.absorb(shapes.prefill);
  out.absorb(shapes.lbl);
  out.absorb(shapes.decode);
  return true;
}

bool Engine::reserve_load_resource_vas(const flyx_seq_layout& layout, std::string* err) {
  if (!read_hand_plan(err)) return false;
  if (!flyx_backend_has_resource_plan(api_)) return true;

  LoadResources resources;
  if (!build_load_resources(layout, "load VA reservation", resources, err)) return false;
  if (!resources.shapes.stated) return true;
  const auto& manifest = resources.shapes.prefill;

  plan::WalkOptions wopt;
  wopt.held_granule_bytes = pool_granule_bytes();
  const plan::WalkPlan floor_wp = plan::floor_plan(manifest);
  const plan::WalkResult wr = plan::walk(manifest, floor_wp, wopt);
  if (!wr.valid) {
    *err = std::string("load VA reservation walk failed: ") + (wr.error ? wr.error : "invalid resource walk");
    log::warn("flyx: %s", err->c_str());
    return false;
  }

  plan::FlatResourcePlan flat = plan::flatten_resource_plan(
      manifest, wr, resources.primary, resources.max_ws_bytes, &resources.max_obj_bytes, &floor_wp);
  flyx_res_layout res_layout = flat.make_layout();
  LayoutReport report(flat.objects.size(), &res_layout);
  plan_allocator_.invalidate();  // an external publish: whatever the allocator bound no longer holds
  if (api_->reserve_resources(bm_, &res_layout) != 0) {
    *err = "reserve_resources: " + exec::backend_message(api_, "reserve_resources failed");
    log::warn("flyx: %s", err->c_str());
    return false;
  }
  take_layout_report(flat, report, /*phase=*/3);
  return true;
}

namespace {

// One manual pass's walk plan, exactly as PlanAllocator::prepare binds a manual-origin plan: the file's rules
// replayed on this pass's own manifest (an explicit manual source, never inferred), then completed with the
// session's host-tier facts by stable key (pinned for another phase's in-place reads, tiers fixed at load
// restored, a resident another phase moves off the device keeps its host copy unless it is single_copy).
// Load-time validation and every manual prefill publish share this judgement; what differs is only the facts
// known at each point (load runs before the fixed tiers are seeded, a publish after they are).
bool project_hand_plan_walk(const plan::HandPlan& hand, const interfaces::ResourceManifest& target,
                            bool target_kv_indexed, const plan::HostTierFacts& facts, plan::WalkPlan* out,
                            std::string* err) {
  plan::WalkPlan rules;
  if (!plan::build_hand_plan_walk(hand, target, &rules, err)) return false;
  plan::WalkSource src;
  src.phase = 0;
  src.walk_plan = &rules;
  src.manifest = &target;
  src.shape = hand.shape;
  src.kv_indexed = target_kv_indexed;
  src.hand_plan = &hand;  // the explicit manual origin: facts complete its residents' moves_off by key
  const plan::PassProjection proj = plan::project_pass_walk_plan(src, target, target_kv_indexed, facts);
  if (!proj.ok) {
    if (err) *err = proj.error;
    return false;
  }
  *out = proj.wp;
  return true;
}

}  // namespace

exec::CommittedRoom Engine::committed_room_at(const flyx_memory_info& live,
                                              const exec::CommittedSessionBills& bills,
                                              const exec::SessionCounts& counts) const {
  plan::SessionRoomInputs base;
  base.total = live.total;
  // Less the unspent room the decode pool may still grow into past `live.paged_device` (bytes already held past
  // `decode_budget` have already reduced `live.free`): an expert swap's, not a session's.
  // The bound decode layout's pool may also hold the sessions' graph room its weights took (its rounds capture no graphs
  // of it).  As far as the pool holds it past the steady budget now and the sessions leased now hold that room, their
  // leases count it and free has it less: it is added back once.
  const uint64_t lent = bound_lent_graph_bytes_.load();
  const uint64_t steady = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
  const uint64_t pool_past_steady = steady && live.paged_device > steady ? live.paged_device - steady : 0;
  const uint64_t leased_lent =
      std::min({lent, pool_past_steady,
                graph_room_state(ledger_.reservations("session")).lent(bound_round_graphs_.load())});
  const uint64_t decode_budget = steady ? steady + lent : 0;
  const uint64_t rem_frag =
      plan::remaining_decode_pool_fragment_room(decode_pool_fragment_room(), live.paged_device, decode_budget);
  base.free = live.free - std::min(live.free, rem_frag) + leased_lent;
  base.reserve =
      session_keep(live.total, opt_.vram_reserve, live.reserve_floor, device_.reserve_floor, live.granularity).session;
  base.leased = ledger_.used();
  return exec::committed_session_room(base, bills, counts);
}

// The heat the load's placement and its decode layout are solved with: the model's prior, then this machine's profile.
void Engine::seed_expert_heat(const interfaces::ResourceManifest& manifest) {
  expert_heat_.clear();
  prompt_touch_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  if (const auto* tree = model_->model_tree()) {
    expert_heat_.seed_from_model_tree(*tree);
  }
  if (!expert_heat_.has_any_signal()) {
    expert_heat_.seed_from_manifest(manifest);
  }
  int target_visits = 0;
  for (const auto& st : manifest.steps) {
    if (st.kind == interfaces::StepKind::layer && st.physical_layer >= 0 && st.visit >= 0) {
      phys_to_first_visit_.try_emplace(st.physical_layer, st.visit);
      target_visits = std::max(target_visits, st.visit + 1);
    }
  }
  for (const auto& o : manifest.objects) {
    if (o.kind == interfaces::ObjectKind::expert_group && o.owner.kind == interfaces::OwnerKind::layer &&
        o.owner.index >= 0 && o.expert_count > 0) {
      int& cnt = phys_expert_count_[o.owner.index];
      cnt = std::max(cnt, int(o.expert_first + o.expert_count));
    }
  }
  // A drafter's routed layer (an MTP's experts, which no layer step reads) answers router_hits and expert_prior_scores
  // at the count of target visits, past the target's layers.
  for (const auto& [phys, count] : phys_expert_count_) {
    if (count > 0 && phys_to_first_visit_.try_emplace(phys, target_visits).second) break;
  }
  // This machine's decode expert profile (expert_prior_scores, ABI 113): where the backend holds routes its earlier
  // user requests decoded through a layer, their blend with the model's prior (the backend's own, mixed there once)
  // replaces the layer's seeded prior before any decode layout is solved below; every other layer keeps the seed above.
  if (flyx_backend_has_expert_prior_scores(api_)) {
    int applied = 0;
    for (const auto& [phys, visit] : phys_to_first_visit_) {
      const auto eit = phys_expert_count_.find(phys);
      if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
      std::vector<double> scores(size_t(eit->second), 0.0);
      if (api_->expert_prior_scores(bm_, visit, scores.data(), eit->second) != 0) continue;
      double sum = 0.0;
      bool valid = true;
      for (const double p : scores) {
        valid = valid && std::isfinite(p) && p >= 0.0;
        sum += p;
      }
      if (!valid || !(sum > 0.0)) continue;
      expert_heat_.set_layer_prior(phys, scores, /*empirical_decode=*/true);
      ++applied;
    }
    if (opt_.verbose)
      log::info("flyx: expert heat seeded from this machine's decode expert profile in %d of %zu layers", applied,
                phys_expert_count_.size());
  }
}

// What a hand-written plan fixes of the load: where its weights go, and the room its own pass takes.
struct Engine::HandLoad {
  plan::LoadReservation reservation;
  std::optional<plan::HandLoadPlacement> placement;
};

static constexpr const char* kNoManifestForHandPlan =
    "hand plan file specified, but this model does not expose a resource manifest";

// Validate a hand-written plan file at load: walk its own shape's manifest (detail on, for the refusal's
// by-kind breakdown) and refuse it if the peak live bytes, pinned union, or private pageable RAM exceed the
// budgets the engine already knows.
bool Engine::check_hand_plan(LoadResources* resources, HandLoad* out, std::string* err) const {
  const interfaces::ResourceManifest check_m =
      build_adjusted_manifest(plan::hand_plan_request(*hand_plan_, resources->primary));
  resources->absorb(check_m);
  if (!exec::manifest_stated(check_m)) {
    return *err = check_m.refusal.empty() ? kNoManifestForHandPlan
                                          : "hand plan shape refused by the model: " + check_m.refusal,
           false;
  }
  plan::WalkPlan wp;
  {
    // The same projection a manual publish binds (project_hand_plan_walk), with the facts known at load: the
    // decode-default pinned/off-GPU sets above. The fixed host tiers are seeded only by the load walk below,
    // so the allocator reports none here; the publish after seeding re-projects with them.
    plan::HostTierFacts facts;
    facts.session_pinned_keys = &session_pinned_keys_;
    facts.other_phase_off_gpu_keys = &decode_off_gpu_keys_;
    facts.fixed = plan_allocator_.host_tiers_fixed();
    facts.fixed_pageable_keys = &plan_allocator_.host_pageable_keys();
    if (!project_hand_plan_walk(*hand_plan_, check_m, /*target_kv_indexed=*/false, facts, &wp, err)) return false;
  }
  out->placement = plan::hand_load_placement(check_m, wp, decode_layout_published_, decode_off_gpu_keys_);
  plan::PrefillBudgets hand_budgets;
  if (!prefill_budgets(hand_plan_->shape, &hand_budgets, err)) return false;
  plan::WalkOptions detail;
  detail.detail = true;
  detail.held_granule_bytes = pool_granule_bytes();
  detail.stream_arena_kind_mask = resource_active_classes_mask_;
  detail.carried_prefill_bytes = hand_budgets.carried_prefill_bytes;
  const plan::WalkResult check_wr = plan::walk(check_m, wp, detail);
  if (!check_wr.valid)
    return *err = std::string("hand plan walk failed: ") + (check_wr.error ? check_wr.error : "invalid manifest"), false;
  if (!plan::check_hand_plan_fit(check_wr, check_m, hand_budgets, err)) return false;
  out->reservation = {check_wr.host_peak_bytes, check_wr.stream_arena_bytes, check_wr.held_peak_bytes};
  if (opt_.verbose) {
    log::info(
        "flyx: hand plan '%s' validated: held peak %.1f MiB (arena %.1f MiB, waste %.1f MiB), "
        "logical peak %.1f MiB (step %d), pinned peak %.1f MiB (step %d, stage_ring %.1f MiB), "
        "private pageable %.1f MiB, other-phase host %.1f MiB, pull_ahead=%d, stage_ahead=%d "
        "[budgets: dev %.1f MiB, pin %.1f MiB, ram %.1f MiB]",
        opt_.resource_plan_file.c_str(), double(check_wr.held_peak_bytes) / double(1ull << 20),
        double(check_wr.stream_arena_bytes) / double(1ull << 20),
        double(check_wr.arena_packing_waste_bytes) / double(1ull << 20),
        double(check_wr.peak_bytes) / double(1ull << 20), check_wr.peak_step,
        double(check_wr.host_peak_bytes) / double(1ull << 20), check_wr.host_peak_step,
        double(check_wr.stage_ring_bytes) / double(1ull << 20),
        double(check_wr.private_pageable_bytes) / double(1ull << 20),
        double(check_wr.other_phase_host_bytes) / double(1ull << 20), wp.pull_ahead, wp.stage_ahead,
        double(hand_budgets.device_bytes) / double(1ull << 20),
        double(hand_budgets.pinned_bytes) / double(1ull << 20),
        double(hand_budgets.ram_bytes) / double(1ull << 20));
  }
  return true;
}

exec::AllocateRequest Engine::load_allocate_request(const plan::UnifiedPlan& plan, const plan::WorkBatch& work,
                                                    const interfaces::BoundModelTree* binding) const {
  exec::AllocateRequest request;
  request.api = api_;
  request.bmodel = bm_;
  request.bound_model = binding;
  request.plan = &plan;
  request.work = work;
  request.dense_cpu_fits = &dense_cpu_fits_;
  if (steady_decode_budgets_) request.device_budget_ceiling_bytes = steady_decode_budgets_->device_bytes;
  if (plan.phase == 1 && steady_decode_budgets_) request.decode_budgets = *steady_decode_budgets_;
  request.active_classes_mask = resource_active_classes_mask_;
  request.held_granule_bytes = pool_granule_bytes();
  request.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  return request;
}

// With a hand plan the first request runs its prefill pass, so the load ends in that plan rather than in decode.
bool Engine::enter_hand_prefill(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* binding,
                                std::string* err) {
  const auto refuse = [&](const std::string& why) {
    return *err = "initial hand prefill resource plan failed: " + why, false;
  };
  if (!unified_loop_available() || !decode.ok)
    return refuse(decode.error.empty() ? "no unified decode layout to return to" : decode.error);
  decode_layout_published_ = !decode.layers.empty();
  plan_allocator_.seed_last_decode_keys(decode.resident_keys);
  const plan::WorkBatch work = make_unified_work_batch(hand_plan_->shape.rows, /*pos_begin=*/0, /*is_decode_round=*/false);
  const exec::LoopContext loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, binding, work);
  request.state = exec::snapshot_runtime_state(loop, work);
  const plan::UnifiedPlan prefill = unified_planner_.plan(request);
  if (!prefill.ok || prefill.phase != 0)
    return refuse(prefill.error.empty() ? "hand plan solve failed" : prefill.error);
  exec::AllocateRequest allocate = load_allocate_request(prefill, work, binding);
  // Only a prefill bind carries the live-budget query: prepare() checks its actual pass shape before touching the
  // backend. A steady decode round was solved against the steady budgets and its fast path makes no query.
  allocate.budget_for_shape = loop.budget_for_shape;
  const exec::PreparedExecution bound = plan_allocator_.prepare(allocate);
  if (!bound.ok) return refuse(bound.error);
  active_resource_phase_ = 0;
  return true;
}

void Engine::log_load_decode_layout(const plan::UnifiedPlan& decode, const plan::WorkBatch& work) const {
  if (!hardware_speeds_.cold_layer_caps.empty()) {
    int eligible = 0, exact = 0, whole = 0, dense_exec = 0, dense_exact = 0;
    for (int layer = 0; layer < int(hardware_speeds_.cold_layer_caps.size()); ++layer) {
      const auto caps = hardware_speeds_.cold_layer_caps[size_t(layer)];
      exact += (caps & FLYX_COLD_CAP_CPU_EXACT) != 0;
      whole += (caps & FLYX_COLD_CAP_CPU_WHOLE) != 0;
      eligible += hardware_speeds_.cold_cpu_auto_eligible(layer);
      dense_exec += (caps & FLYX_COLD_CAP_DENSE_MLP_CPU) != 0;
      dense_exact += (caps & FLYX_COLD_CAP_DENSE_MLP_EXACT) != 0;
    }
    log::info("flyx: cold CPU policy: allowed=%d forced=%d experts(exact=%d whole=%d auto_eligible=%d) "
              "dense_mlp(exec=%d exact=%d fits=%zu), %zu CPU candidate objects",
              int(work.allow_host_compute), int(work.force_host_compute), exact, whole, eligible,
              dense_exec, dense_exact, dense_cpu_fits_.size(), decode.host_compute_keys.size());
    int pass_copies = 0;
    for (const uint32_t caps : hardware_speeds_.cold_layer_caps)
      pass_copies += (caps & FLYX_COLD_CAP_PASS_GATHER) != 0;
    // (tests/e2e/pass_gather_test.cpp reads this line)
    log::info("flyx: prompt passes copy the cold experts of %d layers; the others' read in place at %.1f GB/s "
              "(0: unmeasured, priced as copies)",
              pass_copies, hardware_speeds_.pass_host_read_bytes_per_ms / 1e6);
  }
  if (decode.ok) {
    int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
    for (size_t li = 1; li + 1 < decode.layers.size(); ++li) {
      ++n_layers;
      if (decode.layers[li].dense_on_device) ++dense_gpu;
      if (decode.layers[li].cold_on_cpu) ++cpu_cold_layers;
      min_exp = std::min(min_exp, decode.layers[li].resident_experts);
      max_exp = std::max(max_exp, decode.layers[li].resident_experts);
    }
    if (min_exp == INT32_MAX) min_exp = 0;
    const uint64_t solve_budget = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
    const auto& lays = decode.layers;
    log::info("flyx: unified decode layout solved from walk (kv=%s, cold=%s): %d/%d dense on GPU, embed %s, head %s, "
              "experts/layer %d..%d, held peak %.1f MiB, budget %.1f MiB (slack %.1f MiB, sessions' graph room %.1f MiB "
              "past it)",
              decode.kv_indexed ? "strata" : "exact", cpu_cold_layers > 0 ? "cpu" : "gpu_host_read",
              dense_gpu, n_layers, lays.size() > 1 && lays.front().dense_on_device ? "GPU" : "host",
              lays.size() > 1 && lays.back().dense_on_device ? "GPU" : "host", min_exp, max_exp,
              double(decode.held_peak_bytes) / double(1ull << 20),
              double(solve_budget) / double(1ull << 20),
              double(solve_budget > decode.held_peak_bytes ? solve_budget - decode.held_peak_bytes : 0) /
                  double(1ull << 20),
              double(decode.lent_graph_bytes) / double(1ull << 20));
  }
}

// The steady decode layout at the start of a context, on the memory as it is: before the weights are read
// (`weights_on_disk`) it decides where they go; after, `load.placement` says what is resident.  A newly loaded engine
// starts at one token of active K/V: sizing the initial residency for max_ctx / 4 strands GiB of empty K/V space under
// --ctx max and forces multi-GiB expert relocation on the first short prompt.
plan::UnifiedPlan Engine::solve_load_decode(const PlacedWeights& load, bool weights_on_disk, plan::WorkBatch* work) {
  forget_decode_budgets();
  *work = make_unified_work_batch(/*rows=*/1, /*pos_begin=*/0, /*is_decode_round=*/true);
  const exec::LoopContext loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, load.binding(), *work);
  request.state = exec::snapshot_runtime_state(loop, *work);
  request.state.weights_on_disk = weights_on_disk;
  const double solve_at = os::now_ms();
  plan::UnifiedPlan decode = unified_planner_.solve_decode_layout(request, /*post_ctx=*/1);
  const double solve_ms = os::now_ms() - solve_at;
  // The decode layouts are prepared where the load decides where the weights go and again once they lie there: the
  // backend says which dense layers the CPU runs only of weights it holds (rebuild_dense_cpu_fits), and a layout
  // leaving such layers off the device rounds cheaper with them on the CPU than read over the link.
  // From here on `decode` is the layout entered.
  const plan::LayoutsTaken taken = unified_planner_.prepare_load_layouts(
      request, /*post_ctx=*/1, std::move(decode), solve_ms, layout_rounds(), &decode);
  log_layouts_taken(taken);
  // What --auto compares its setups by is a round of the replies the load expects, here as where the context ends
  // (context_fits_before_weights), whichever layout decoding starts in.
  if (weights_on_disk && taken.solved) {
    load_quote_.start_ms = taken.solved->ms;
    load_quote_.start_off_gpu = taken.solved->off_gpu;
    // Without measurements --auto rates the best round of the layout actually entered.
    load_quote_.start_rate = quoted_rate(decode, plan::kLayoutPriceContext);
  }
  unified_planner_.decode_round().stamp(work);
  if (decode.ok || !weights_on_disk) {
    steady_decode_budgets_ = request.state.budgets;
    follow_at_ms_.store(0.0, std::memory_order_relaxed);
  }
  bump_decode_state_epoch();
  if (decode.ok) {
    if (!decode.layers.empty()) decode_layout_published_ = true;
    decode.update_pinned_reads(session_pinned_keys_);
    decode_off_gpu_keys_.insert(decode.off_gpu_keys.begin(), decode.off_gpu_keys.end());
    // The other layouts: every weight one leaves off the device keeps its host copy too, and stays pinned where it
    // reads it in place, so a move to it (UnifiedPlanner::weigh_decode_layouts) finds it there.
    for (const plan::PreparedLayout& other : unified_planner_.prepared_layouts()) {
      if (!other.plan.ok) continue;
      plan::KeySet pinned;
      other.plan.update_pinned_reads(pinned);
      session_pinned_keys_.insert(pinned.begin(), pinned.end());
      decode_off_gpu_keys_.insert(other.plan.off_gpu_keys.begin(), other.plan.off_gpu_keys.end());
    }
  }
  return decode;
}

void Engine::reset_workload() {
  // What the load prepares serves every reply: where neither a workload nor a weight says who reads them, it weighs a
  // first output as a reply that does not stream does.
  const plan::ReplyObjective objective =
      plan::reply_objective(opt_.workload, {}, /*streams=*/false, /*shows_output=*/true);
  unified_planner_.start_workload(has_drafter(), decode_shape_.round_width, plans_.given_widths,
                                  objective.first_output_weight);
}

bool Engine::place_load_weights(const flyx_file_reads* pack_reads, plan::SetupSearch* setups, PlacedWeights* out,
                                std::string* err) {
  session_pinned_keys_.clear();
  decode_off_gpu_keys_.clear();
  if (!flyx_backend_has_resource_plan(api_)) return true;

  LoadResources& resources = out->resources;
  if (!build_load_resources(budget_.layout, "load resource manifest", resources, err)) return false;
  const auto& shapes = resources.shapes;
  if (!shapes.stated) {
    if (hand_plan_) return *err = kNoManifestForHandPlan, false;
    return true;
  }
  out->stated = true;
  const auto& primary_req = resources.primary;
  out->primary.session.kv_geometry = primary_req.kv_geometry;
  const auto& manifest = shapes.prefill;

  seed_expert_heat(manifest);

  // Query default decode residency once before validating any hand plan:
  // 1. Any weight kept Keep::resident across both the prefill plan and default decode never leaves the GPU
  //    and needs NO host copy (solver branch); weights that decode moves off GPU (`decode_off_gpu_keys`)
  //    keep a host copy across prefill too (`moves_off_device_in_other_phase`).
  // 2. Any object decode accesses directly from the GPU (`Keep::host_read`) must stay pinned for the entire
  //    session (`session_pinned_keys_`) so prefill/decode transitions never re-tier.
  decode_layout_published_ = false;
  active_resource_phase_ = -1;
  // Whether the decode rounds may replace the experts a layout keeps on the device (RuntimeStateSnapshot::expert_cache):
  // a backend that runs the cache answers both of its callbacks.
  flyx_expert_cache_stats cache{};
  expert_cache_ = api_->expert_cache_stats && api_->expert_cache_layers &&
                  api_->expert_cache_stats(bm_, &cache) == 0 && cache.enabled;
  expert_cache_layers_.clear();  // (any layer whose experts qualify, until they are packed)
  plan::UnifiedPlan pre_decode_plan;
  if (unified_manifest_load_ && hardware_speeds_.valid()) {
    // Skeleton load: solve steady decode layout on live free VRAM before phase=2 so Stage 1 places all decode-resident
    // weights directly into their final monotonic shared-pool slots (dual-copy prefix [0..D_dual) + single-copy suffix).
    plan::WorkBatch work;
    pre_decode_plan = solve_load_decode(*out, /*weights_on_disk=*/true, &work);
  }
  // Nothing was read yet: a setup --auto passes over ends here, and Engine::load opens the next one.
  if (setups && !setups->take(load_quote_)) return *err = "another setup is tried", false;

  std::optional<HandLoad> hand;
  if (hand_plan_ && !check_hand_plan(&resources, &hand.emplace(), err)) return false;

  plan::LoadPlacementInput load{manifest, resources.max_obj_bytes, decode_off_gpu_keys_, session_pinned_keys_,
                                expert_heat_, phys_expert_count_};
  load.options.held_granule_bytes = pool_granule_bytes();
  load.full_device_kv = budget_.layout.device_positions >= budget_.layout.max_ctx;
  load.explicit_pinned_mb = placement_.pinned_host_mb;
  // shapes.lbl reserves VA up to full max_ctx; walking a full-context LBL manifest for load-time pinned headroom
  // would bill tens of GiB of row_result scratch and wipe out dual-copy / spill host weights. Size load-time LBL
  // headroom for a two-pass LBL width (2 * max_prefill, the smallest width where LBL avoids a second weight sweep
  // over pass_by_pass), clamped to max_ctx.
  interfaces::ResourceManifest lbl_headroom_manifest;
  if (!shapes.lbl.objects.empty() && !shapes.lbl.steps.empty()) {
    const int64_t hr_cap = std::min<int64_t>(std::max<int64_t>(primary_req.context, primary_req.rows),
                                             2 * int64_t(std::max(primary_req.rows, 1)));
    const int hr_rows = int(std::min<int64_t>(hr_cap, INT32_MAX));
    if (primary_req.context <= hr_rows) {
      load.lbl_manifest = &shapes.lbl;
    } else {
      interfaces::ManifestRequest hr_req = primary_req;
      hr_req.order = interfaces::ManifestOrder::layer_by_layer;
      hr_req.rows = hr_rows;
      hr_req.pass_rows = hr_rows;
      const int sub_cap = shapes.lbl_sub_rows > 0 ? shapes.lbl_sub_rows : std::max(primary_req.rows, 1);
      hr_req.sub_rows = std::min(sub_cap, hr_rows);
      lbl_headroom_manifest = build_adjusted_manifest(hr_req);
      if (exec::manifest_stated(lbl_headroom_manifest) && !lbl_headroom_manifest.steps.empty()) {
        load.lbl_manifest = &lbl_headroom_manifest;
      }
    }
  }
  load.hand = hand ? &*hand->placement : nullptr;
  if (!load.hand) {
    if (!prefill_budgets({0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &load.budgets, err)) return false;
  }
  auto& placement = out->placement;
  placement = plan::plan_load_placement(load, pre_decode_plan.ok ? &pre_decode_plan : nullptr);
  if (!placement.error.empty()) return *err = placement.error, false;
  if (opt_.verbose)
    log::info("flyx: load placement: %zu weights direct (%zu dual-copy, %zu single-copy), %zu spilled, "
              "held %.1f MiB, pinned %.1f MiB (budgets: dev %.1f pin %.1f ram %.1f MiB)",
              placement.direct_weights, placement.dual_copy_weights, placement.single_copy_keys.size(),
              placement.spilled, double(placement.walk.held_peak_bytes) / (1ull << 20),
              double(placement.walk.host_peak_bytes) / (1ull << 20),
              double(load.budgets.device_bytes) / (1ull << 20),
              double(load.budgets.pinned_bytes) / (1ull << 20),
              double(load.budgets.ram_bytes) / (1ull << 20));
  plan::FlatResourcePlan flat = plan::flatten_resource_plan(
      manifest, placement.walk, primary_req, resources.max_ws_bytes, &resources.max_obj_bytes, &placement.plan, nullptr,
      &placement.pool_layout);
  flyx_res_layout layout = flat.make_layout();
  plan::set_load_reservation(layout, hand ? &hand->reservation : nullptr,
                              pre_decode_plan.ok ? pre_decode_plan.held_peak_bytes : 0);
  LayoutReport report(flat.objects.size(), &layout);
  std::vector<uint8_t> actual_host_pageable(flat.objects.size(), uint8_t(0xFFu));
  layout.out_object_host_tier = actual_host_pageable.empty() ? nullptr : actual_host_pageable.data();
  // ABI 114: the reads the open was given, for this call's packing of the experts it deferred alone.
  layout.file_reads = pack_reads;
  plan_allocator_.invalidate();
  if (api_->place_weights(bm_, &layout) != 0) {
    *err = "place_weights: " + exec::backend_message(api_, "place_weights failed");
    log::warn("flyx: %s", err->c_str());
    return false;
  }
  take_layout_report(flat, report, /*phase=*/2);
  refresh_expert_cache_layers();
  for (size_t i = 0; i < flat.objects.size(); ++i) {
    const uint8_t live = actual_host_pageable[i];
    if (live > 1u) continue;
    const flyx_res_object& fo = flat.objects[i];
    if (!is_weight_object_kind(static_cast<interfaces::ObjectKind>(fo.kind))) continue;
    if (live == 1u) {
      placement.pinned.erase(fo.key);
      placement.pageable.insert(fo.key);
    } else {
      placement.pageable.erase(fo.key);
    }
  }
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  session_pinned_keys_ = std::move(placement.pinned);
  plan_allocator_.seed_host_pageable_keys(placement.pageable,
                                          unified_manifest_load_ && placement.single_copy_experts);
  // The experts the placement packed into the GPU's pool stay there by the planner's swap hysteresis, instead of a
  // load-time retire and copy between the two layouts.
  plan::KeySet placed = placement.dual_copy_keys;
  placed.insert(placement.single_copy_keys.begin(), placement.single_copy_keys.end());
  plan_allocator_.seed_last_decode_keys(placed);
  if (unified_manifest_load_) {
    plan_allocator_.seed_bound_weights(manifest, flat, resource_active_classes_mask_, &report.object_bytes);
    plan_allocator_.seed_decode_pool_layout(manifest, placement.pool_layout, &report.object_bytes);
  }
  unified_manifest_ready_ = true;
  // The published plan made the paged K/V slots an OWNER quote binds: the bills are priced again (before it, the quote
  // found none).
  invalidate_session_bills();

  if (unified_manifest_load_) {
    // The publish bound the weights: what the backend knows of them now, before the decode layout is solved.
    exec::read_backend_facts(*api_, bm_, &hardware_speeds_);
    rebuild_dense_cpu_fits();
  } else {
    initialize_load_prices();
  }

  out->off_gpu_keys = decode_off_gpu_keys_;
  return true;
}

// Windows counts what a process maps some milliseconds after the call returns, and the process's own use at once: until
// then the device reads freer than it is, and other programs seem to hold that much less than `before` the mapping (774
// MiB on an RTX 5070 Ti: 300 to 500 of them not counted yet, for 12 to 31 ms).  Past kMost they hold less indeed.
void Engine::wait_for_mapped(const plan::GpuHeld& before) const {
  constexpr double kMost = 100.0;  // ms
  const double until = os::now_ms() + kMost;
  while (before.runtime_known && os::now_ms() < until) {
    flyx_memory_info mi{};
    if (api_->memory(bm_, &mi) != 0) return;
    if (const plan::GpuHeld now = plan::held_of(mi); !now.runtime_known || now.others >= before.others) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Solve the decode layout for the weights as they lie, price its rounds and enter it (a hand plan: its prefill pass).
// Stage 1 lands directly in the steady decode layout whose weights were already placed in monotonic shared-pool slots
// (dual-copy prefix [0..D_dual) + single-copy suffix): zero default-prefill relocation churn.  The first real request
// slides the prefill watermark [0..W) on demand.  `compact`: publish strictly within the budget, without the pool's
// room for expert swaps, so that no hole an earlier publish left is kept.
bool Engine::enter_load_layout(const PlacedWeights& load, bool compact, std::string* err) {
  decode_off_gpu_keys_ = load.off_gpu_keys;
  plan_allocator_.set_other_phase_off_gpu_keys(decode_off_gpu_keys_);
  plan::UnifiedPlan decode;
  plan::WorkBatch work;
  if (hardware_speeds_.valid()) {
    decode = solve_load_decode(load, /*weights_on_disk=*/false, &work);
    // The room every session keeps for prompt passes on its bound decode layout: the options' (kept since the load's
    // start), else priced on the layout just solved.  Where the width kept changes, the sessions' bytes and the decode
    // plans' stage change with it, and the layout is solved again with them (and with the planner's state the quotes
    // left), its solve timed as the one of the layout decoding runs in.  A compact publish keeps the room the first one
    // kept.
    if (!compact) {
      const int was = bound_pass_rows_;
      const int rows = opt_.bound_pass_rows >= 0 ? was : priced_bound_pass_rows(decode, load.binding(), /*post_ctx=*/1);
      if (std::string why; !keep_bound_pass_rows(rows, &why))
        log::warn("flyx: no room kept for prompt passes of %d rows on the bound decode layout: %s", rows, why.c_str());
      if (bound_pass_rows_ != was) decode = solve_load_decode(load, /*weights_on_disk=*/false, &work);
    }
    if (opt_.verbose) log_load_decode_layout(decode, work);
  } else {
    forget_decode_budgets();
  }
  if (unified_manifest_load_) {
    if (!unified_loop_available() || !decode.ok)
      return *err = decode.error.empty() ? "unified decode layout unavailable" : decode.error, false;
    if (!step_work_model_ || !step_work_model_->valid())
      return *err = "unified load did not initialize round costs", false;
  }
  plan_allocator_.set_other_phase_off_gpu_keys(decode_off_gpu_keys_);
  plan_allocator_.seed_session_keys(session_pinned_keys_, decode_off_gpu_keys_);
  decode_shape_.pool_fragment_room = compute_decode_pool_fragment_room();
  const uint64_t swap_room = decode_pool_fragment_room();
  plan_allocator_.set_decode_pool_fragment_bytes(swap_room);
  if (opt_.verbose && swap_room > 0)
    log::info("flyx: decode pool room past its plan for expert swaps: %.1f MiB",
              double(swap_room) / double(1ull << 20));
  if (hand_plan_) {
    // Priced as solved: the hand plan's prefill pass is entered, no decode layout published.
    if (unified_manifest_load_) seed_unified_round_costs(decode, load.resources.shapes.prefill);
    return enter_hand_prefill(decode, load.binding(), err);
  }
  if (!decode.ok) return true;  // a host backend's rounds were timed: it needs no layout

  const auto& placement = load.placement;
  if ((!placement.dual_copy_keys.empty() || !placement.single_copy_keys.empty()) && decode.manifest)
    plan::apply_load_ownership(*decode.manifest, placement.dual_copy_keys, placement.single_copy_keys,
                               &decode.walk_plan);
  exec::PreparedExecution entered;
  {
    // Compact the retry decode layout strictly within its budget without spending swap fragment room on stale holes;
    // restore on scope exit even on exception so steady-state expert swaps keep their headroom.
    struct RestoreDecodePoolFragment {
      exec::PlanAllocator& alloc;
      uint64_t bytes;
      ~RestoreDecodePoolFragment() { alloc.set_decode_pool_fragment_bytes(bytes); }
    } restore_frag{plan_allocator_, swap_room};
    if (compact) plan_allocator_.set_decode_pool_fragment_bytes(0);
    exec::AllocateRequest request = load_allocate_request(decode, work, load.binding());
    request.expert_cache = expert_cache_;  // (the publish learns which layers' caches it made live)
    flyx_memory_info before{};
    const bool read = api_->memory && api_->memory(bm_, &before) == 0;
    entered = plan_allocator_.prepare(request);
    if (read && entered.ok) wait_for_mapped(plan::held_of(before));
  }
  if (!entered.ok) return *err = "initial unified decode layout failed: " + entered.error, false;
  active_resource_phase_ = 1;
  // Priced once published, on the layers its expert cache serves (seed_unified_round_costs).
  if (unified_manifest_load_) seed_unified_round_costs(decode, load.resources.shapes.prefill);
  return true;
}

bool Engine::read_load_room(LoadRoom* out, std::string* err) const {
  *out = {};
  if (!api_->memory) return true;
  out->counts = session_counts();
  if (api_->memory(bm_, &out->live) != 0)
    return *err = exec::backend_message(api_, "memory() failed after placing the weights"), false;
  if (out->live.total == 0) return true;
  if (std::string why; !probe_session_bills(full_session_.layout, &out->bills, &why))
    return *err = "the committed sessions' bills after placing the weights: " + why, false;
  out->committed = committed_room_at(out->live, out->bills, out->counts);
  return true;
}

// Refuse a load that leaves the sessions it commits to too little memory; otherwise the ledgers take what it leaves.
bool Engine::take_load_room(const LoadRoom& load, std::string* err) {
  const auto& [live, counts, bills, committed] = load;
  const plan::SessionRoomInputs& in = committed.in;
  const plan::SessionRoom& room = committed.room;
  const auto refuse = [&](const char* resource, const std::string& detail) {
    return *err = fit_refusal_reason(resource, detail), false;
  };
  const auto sessions_text = [](const exec::PendingSessions& p, uint64_t first, uint64_t additional) {
    const int n = p.sessions;
    std::string t = std::to_string(n) + " session" + (n == 1 ? "" : "s");
    if (p.owner_taken || first == additional) return t + " of " + gb(p.owner_taken ? additional : first);
    if (n == 1) return t + " of " + gb(first);
    return t + " (the first " + gb(first) + ", each other " + gb(additional) + ")";
  };
  if (!committed.fits()) {
    const std::string held = plan::held_note(plan::held_of(live));
    return refuse(
        "vram", "the load leaves its sessions too little GPU memory: " +
                    sessions_text(committed.pending, bills.first_device, bills.additional_device) +
                    " at " + std::to_string(full_session_.layout.max_ctx) + " tokens need " +
                    gb(committed.need) + ", " + gb(in.free) + " free less " + gb(in.reserve) +
                    " kept free (the larger of --vram-reserve and the device's floor) leaves " + gb(room.room) +
                    ", " + gb(committed.shortfall) + " short" + (held.empty() ? "" : " (" + held + ")"));
  }
  const exec::PendingSessions host_pending =
      exec::pending_sessions(bills, counts.committed, counts.leased, counts.paged_owners > 0);
  if (const uint64_t avail = host_ledger_.available(); host_pending.host > avail)
    return refuse(
        "combined_host", "the load leaves its sessions too little host memory: " +
                             sessions_text(host_pending, bills.first_host, bills.additional_host) +
                             " need " + gb(host_pending.host) + " of it, " + gb(avail) + " left of " +
                             gb(host_ledger_.budget()) + " (--kv-ram GB gives more)");
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  if (host_pending.unmapped > pg_avail)
    return refuse(
        "pageable_host", "the load leaves its sessions too little process memory: " +
                             sessions_text(host_pending, bills.first_unmapped, bills.additional_unmapped) +
                             " need " + gb(host_pending.unmapped) + " of it, " + gb(pg_avail) + " left");
  if (uint64_t pinned_usage = 0, pinned_cap = 0;
      api_->host_pinned && api_->host_pinned(&pinned_usage, &pinned_cap) == 0 && pinned_cap > 0) {
    const uint64_t pinned_room = pinned_cap > pinned_usage ? pinned_cap - pinned_usage : 0;
    if (committed.pending.pinned > pinned_room)
      return refuse(
          "pinned_host", "the load leaves its sessions too little page-locked host memory: " +
                             sessions_text(committed.pending, bills.first_pinned, bills.additional_pinned) +
                             " pin " + gb(committed.pending.pinned) + ", " + gb(pinned_usage) + " held of " +
                             gb(pinned_cap) + " the process may pin");
  }
  sessions_.store_bills(bills, full_session_.sizing_epoch);
  budget_.device_reserve = in.reserve;
  budget_.paged_device = live.paged_device;
  budget_.held = plan::held_of(live);
  ledger_.set_budget(room.ledger_budget);
  budget_.sessions_room = ledger_.available();
  std::lock_guard<std::mutex> lock(plan_mu_);
  room_at_load_ = budget_.sessions_room;
  return true;
}

double Engine::until_device_poll_ms() const {
  return follow_at_ms_.load(std::memory_order_relaxed) - os::now_ms();
}

int Engine::prepare_growth(exec::DecodeGrowth& p, double deadline_ms) {
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu_);
  // A prompt can ask before its return to decode has been published. Take the epoch and the
  // physical footprint from the running round, not from that prompt.
  const auto epoch = plan_allocator_.epoch();
  if (generations() != 1 || (p.ready && p.epoch != epoch)) return p.cancel(*api_, bm_, epoch);
  const auto& vmm = *resource_vmm_cost_;
  if (!p.step_bytes(deadline_ms - os::now_ms(), vmm)) return 0;
  PrefillBudgetSnapshot now;
  if (!capture_prefill_budget_snapshot(&now)) return p.cancel(*api_, bm_, epoch);
  now.quiet = true;
  plan::PrefillBudgets live;
  prefill_budgets_from_snapshot(now, {0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &live);
  if (!live.device_bytes || plan::device_budget_move(p.limit, live.device_bytes) < 0) {
    follow_at_ms_.store(0.0, std::memory_order_relaxed);
    return p.cancel(*api_, bm_, epoch);
  }
  const double start = os::now_ms();
  const auto step = p.step_bytes(deadline_ms - start, vmm);
  if (!step) return 0;
  if (!p.ready) p.begin(epoch, now.base_inputs.live_paged_pool_device_bytes, deadline_ms - start, vmm);
  uint64_t ready = 0;
  const int rc = api_->prepare_decode_growth(bm_, p.target, p.pool_limit(live.device_bytes), step, &ready);
  if (rc < 0) return rc;
  if (rc > 0) return p.cancel(*api_, bm_, epoch);
  const double elapsed = os::now_ms() - start;
  p.advanced(ready, step, vmm.granule_bytes, elapsed);
  if (opt_.verbose)
    log::info("flyx: decode preparation: %llu/%llu bytes ready, %.2f ms", (unsigned long long)ready,
              (unsigned long long)p.target, elapsed);
  return 0;
}

void Engine::cancel_growth(exec::DecodeGrowth& p) {
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu_);
  if (p.cancel(*api_, bm_, plan_allocator_.epoch()) < 0)
    log::warn("flyx: failed to trim idle decode pages: %s", api_->last_error());
}

bool Engine::follow_device_memory(const plan::ReplyObjective& admission) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (steady_decode_budgets_ &&
      (until_device_poll_ms() <= 0.0 || (growth_ && growth_->deferred) || recovery_window_.earned(admission))) {
    PrefillBudgetSnapshot now;
    read_device_budget(now, {.admission = &admission});
  }
  return device_budget_moved();
}

void Engine::take_device_memory() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!steady_decode_budgets_) return;
  PrefillBudgetSnapshot now;
  read_device_budget(now, {});
}

plan::DecodeRecovery Engine::quote_growth(const plan::DecodeHome& reply, const plan::PrefillBudgets& budget,
                                          double horizon_ms, const exec::DecodeGrowth* prepared) {
  auto here = reply.request();
  const auto room = decode_budget(budget, here.work, here.work.session_id, nullptr);
  const auto price = unified_planner_.price_decode_recovery(
      std::move(here), room, reply, horizon_ms, layout_rounds(), plan_allocator_.expert_cache_live_layers(),
      plan_allocator_.fixed_va_weight_keys(), prepared ? prepared->prepared : 0);
  // A quote that discounts work already done must not cheapen a later admission.
  if (!prepared) {
    recovery_window_.quote(price);
    pricing_growth_ = recovery_window_.priced();
  }
  return price;
}

bool Engine::read_device_budget(PrefillBudgetSnapshot& now, BudgetRead reading) {
  const auto [prompt, reply, preparation, admission] = reading;
  const auto previous = std::exchange(growth_, std::nullopt);
  const double began = os::now_ms();
  const bool read = capture_prefill_budget_snapshot(&now, prompt ? prompt->rows : 0);
  if (prompt && (!read || !steady_decode_budgets_ || refused_budget_ == RefusedBudget::shrink)) {
    recovery_window_ = {};
    pricing_growth_ = false;
    return read;
  }
  // The sessions opened past those the load committed to are in the live figure, and off the budget at each solve.
  const plan::PrefillBudgets held = *steady_decode_budgets_;
  plan::PrefillBudgets solved = held, live;
  debit_extra_arenas(solved, full_session_.size, now.live_sessions, sessions_.committed());
  if (read) {
    now.quiet = true;
    prefill_budgets_from_snapshot(now, {0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &live);
  }
  const int64_t move = plan::device_budget_move(solved.device_bytes, live.device_bytes);
  recovery_window_.observe(move > 0 ? uint64_t(move) : 0);
  pricing_growth_ = recovery_window_.priced();
  if (preparation && preparation->active() &&
      (move <= 0 || (preparation->ready && preparation->epoch != plan_allocator_.epoch()) ||
       plan::device_budget_move(preparation->limit, live.device_bytes)))
    cancel_growth(*preparation);
  // A drop always matters: returning to the old budget would remap pages the prompt just released.
  if (prompt && (!move || (move > 0 && refused_budget_ == RefusedBudget::grow))) return read;
  const bool prepared = preparation && preparation->complete();
  const bool early = reply && !prepared && began < follow_at_ms_.load(std::memory_order_relaxed);
  if (early && !move) return read;
  const auto schedule_poll = [&](double ended) {
    const double next = ended + (ended - began) / kFollowShare;
    follow_at_ms_.store(prompt || early ? std::max(next, follow_at_ms_.load(std::memory_order_relaxed)) : next,
                        std::memory_order_relaxed);
  };
  refused_budget_ = RefusedBudget::none;
  double ended = os::now_ms();
  if (move) {
    // What leaves the device goes to host memory, so both budgets are taken as they are now.
    plan::PrefillBudgets budget = held;
    // The steady limits are before the extra arenas, the reading already after them. Restore the debit
    // on every tier so the next solve takes it off once. Zero remains an unlimited tier.
    const auto before_arenas = [](uint64_t room, uint64_t base, uint64_t net) {
      return room ? room + std::min(UINT64_MAX - room, base - net) : 0;
    };
    budget.device_bytes = before_arenas(live.device_bytes, held.device_bytes, solved.device_bytes);
    budget.pinned_bytes = plan::pinned_budget_limit(
        before_arenas(live.pinned_bytes, held.pinned_bytes, solved.pinned_bytes), now.explicit_pinned_mb);
    budget.ram_bytes = before_arenas(live.ram_bytes, held.ram_bytes, solved.ram_bytes);
    // Neither a prompt nor a new request gets an unpriced upgrade. A series of short replies
    // can earn a move once, for as long as the same room remains available.
    const bool deferred = previous && previous->deferred;
    if (move > 0 && (prompt || (admission && !recovery_window_.earned(*admission)))) {
      growth_ = GrowthHint{budget, prompt && deferred};
      if (admission) schedule_poll(ended);
      return read;
    }
    if (reply && move > 0) {
      if (preparation && preparation->active() && !prepared) {
        schedule_poll(ended);
        return read;
      }
      const auto horizon = early ? until_device_poll_ms() : HUGE_VAL;
      const bool valid = !prepared || (generations() == 1 && preparation->still_ready(*api_, bm_, live.device_bytes));
      plan::DecodeRecovery price;
      if (valid && reply->first_output_shown && !reply->ended && reply->budget > 0) {
        if ((!early || recovery_window_.could_pay(reply->budget, horizon)) &&
            unified_planner_.recovery_can_pay(horizon))
          price = quote_growth(*reply, budget, horizon, prepared ? preparation : nullptr);
        else if (!recovery_window_.priced())
          // A short reply can end before every poll. Price its tokens for admission only.
          quote_growth(*reply, budget, HUGE_VAL, nullptr);
      }
      const bool stage = !prepared && price.pays() && price.arena_bytes && preparation &&
                         api_->prepare_decode_growth && resource_vmm_cost_ && generations() == 1;
      const bool publish = price.pays() && !stage && (!prepared || price.arena_bytes <= preparation->ready);
      if (opt_.verbose && price.move_ms > 0.0)
        log::info("flyx: decode recovery: %.2f ms saved against %.2f ms to move%s", price.saved_ms, price.move_ms,
                  stage ? ": preparing" : publish ? ": moving" : "");
      if (stage) *preparation = {.target = price.arena_bytes, .limit = live.device_bytes};
      if (!publish) {
        if (prepared) cancel_growth(*preparation);
        if (!early || deferred) growth_ = GrowthHint{budget, true};
        if (!early) schedule_poll(ended);  // the quote must not delay detection of a drop
        return read;
      }
    }
    recovery_window_ = {};
    pricing_growth_ = false;
    steady_decode_budgets_ = budget;
    bump_decode_state_epoch();
    auto fit = context_fits_after_weights();
    if (fit.fits() && running_kv_fits_ && !running_kv_fits_())
      fit = plan::ContextFit::unsized("cannot fit the running requests' K/V");
    if (opt_.verbose)
      log::info("flyx: %s memory reading (free %.1f MiB, pool %.1f MiB): decode budget %.1f MiB -> %.1f MiB%s%s",
                prompt ? "prompt" : early ? "recovery" : "poll",
                double(now.base_inputs.device_free_bytes) / double(1ull << 20),
                double(now.base_inputs.live_paged_pool_device_bytes) / double(1ull << 20),
                double(held.device_bytes) / double(1ull << 20), double(budget.device_bytes) / double(1ull << 20),
                fit.fits() ? "" : ", kept as it was: ", fit.why.c_str());
    if (fit.fits()) {
      if (prepared) *preparation = {};
      device_budget_moved_.store(true, std::memory_order_release);
      const exec::LoopContext loop = make_unified_loop_context();
      const interfaces::BoundModelTree bound = full_context_binding();
      plan::DecodeHome home;
      home.refresh = true;
      home.request = [&] {
        plan::PlanRequest req = exec::make_plan_request(loop, &bound, make_unified_work_batch(1, 0, true));
        req.state = exec::snapshot_runtime_state(loop, req.work);
        return req;
      };
      weigh_decode_layouts(std::move(home));
      if (prompt) unified_planner_.decode_round().stamp(prompt);
      if (prompt || (early && move < 0)) return true;  // keep the existing poll deadline on a drop
    } else {
      if (prepared) cancel_growth(*preparation);
      steady_decode_budgets_ = held;
      refused_budget_ = move < 0 ? RefusedBudget::shrink : RefusedBudget::grow;
      bump_decode_state_epoch();
    }
    // More taken is followed at the next reading; after a move back, or one refused, the next waits for its cost too,
    // so memory that comes and goes moves the layouts no more often than their share.
    if (move > 0 || !fit.fits()) ended = os::now_ms();
  }
  schedule_poll(ended);
  return read;
}

void Engine::forget_decode_budgets() {
  steady_decode_budgets_.reset();
  running_kv_fits_ = {};
  growth_.reset();
  recovery_window_ = {};
  pricing_growth_ = false;
  refused_budget_ = RefusedBudget::none;
  device_budget_moved_.store(false, std::memory_order_release);
  follow_at_ms_.store(HUGE_VAL, std::memory_order_relaxed);
  bump_decode_state_epoch();
}

// The budgets the layouts are solved on, as the published layout left them: scratch it dropped (unused gather rows) is
// room to use, and mappings it kept are room already spent, which a layout solved on the older figure would grow into.
// A budget of 1 is compute_prefill_budgets' known "no room" and counts; 0 is unknown and keeps the older figure.
void Engine::sync_steady_decode_budgets() {
  plan::PrefillBudgets now;
  if (!steady_decode_budgets_ || !prefill_budgets({0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &now, nullptr))
    return;
  auto& steady = *steady_decode_budgets_;
  const uint64_t before = steady.device_bytes;
  steady.device_bytes = plan::synced_steady_decode_device_bytes(steady.device_bytes, now.device_bytes);
  steady.pinned_bytes = plan::synced_steady_decode_device_bytes(steady.pinned_bytes, now.pinned_bytes);
  steady.ram_bytes = plan::synced_steady_decode_device_bytes(steady.ram_bytes, now.ram_bytes);
  bump_decode_state_epoch();
  if (opt_.verbose && steady.device_bytes != before)
    log::info("flyx: steady decode budget after publish: frozen %.1f MiB -> %.1f MiB",
              double(before) / double(1ull << 20), double(steady.device_bytes) / double(1ull << 20));
}

// With the weights placed, everything that depends on the memory they left: the decode layout, the budgets later layouts
// are solved on, the context and the sessions' room.
bool Engine::settle_load(const PlacedWeights& placed, LoadRoom* room, std::string* err) {
  if (placed.stated) {
    if (!enter_load_layout(placed, /*compact=*/false, err)) return false;
    if (active_resource_phase_ == 1) {
      // The publish may have enabled scratch every session then holds (the cold experts' gather: hundreds of MiB where
      // experts are large), which the layout was solved without.  Where the sessions no longer fit beside it, solve and
      // publish it once more with their new bills instead of refusing the load.  The load still allocates a little
      // before its end (a 2 MiB page measured): kLoadTail is kept for it.
      constexpr uint64_t kLoadTail = 16ull << 20;
      if (!read_load_room(room, err)) return false;
      room->live.free -= std::min(room->live.free, kLoadTail);
      if (room->live.total > 0) room->committed = committed_room_at(room->live, room->bills, room->counts);
      if (!room->committed.fits()) {
        if (opt_.verbose)
          log::info("flyx: the published decode layout leaves the sessions %.1f MiB short: solving it again",
                    double(room->committed.shortfall) / double(1ull << 20));
        invalidate_session_bills();
        if (!enter_load_layout(placed, /*compact=*/true, err)) return false;
        invalidate_session_bills();
      }
    }
    // On the sessions' bills from before the publish (or fresh post-retry bills after a compact retry):
    // steady_headroom_pad already keeps room for the scratch pass 1 enabled.
    sync_steady_decode_budgets();
    (void)read_router_hits(/*commit=*/true);
    // The publish made the paged K/V slots a session's quote binds: it is sized again (before it, the quote found none).
    if (!take_context(opt_.max_ctx, err)) return false;
  }
  return settle_context(" after loading weights", &Engine::context_fits_after_weights, err) &&
         read_load_room(room, err) && (room->live.total == 0 || take_load_room(*room, err));
}

}  // namespace flyx
