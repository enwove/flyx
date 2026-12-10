// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace flyx::cuda::paged {
namespace {

uint64_t fallback_key(const flyx_res_object& fo) {
  const uint64_t k = uint64_t(uint8_t(fo.kind)) & 0xFFu;
  const uint64_t ok = uint64_t(uint8_t(fo.owner_kind)) & 0xFFu;
  const uint64_t oi = uint64_t(uint32_t(fo.owner_index)) & 0xFFFFFFu;
  const uint64_t pt = uint64_t(uint32_t(fo.part)) & 0xFFFFFFu;
  return (k << 56) | (ok << 48) | (oi << 24) | pt;
}

double median_of(std::array<double, 5> v) {
  std::sort(v.begin(), v.end());
  return v[2];
}

}  // namespace

PagedRuntime::PagedRuntime(int device, uint32_t active_classes_mask, PagePool::BytesCallback on_dev_bytes,
                           PagePool::BytesCallback on_host_bytes, bool register_audit)
    : dev_pool_(/*host=*/false, device, std::numeric_limits<size_t>::max(), std::move(on_dev_bytes)),
      host_pool_(/*host=*/true, dev_pool_.device(), std::numeric_limits<size_t>::max(), on_host_bytes),
      table_(dev_pool_, host_pool_, register_audit),
      executor_(table_),
      active_classes_mask_(active_classes_mask) {
  if (on_host_bytes) executor_.set_stage_bytes_callback(std::move(on_host_bytes));
  probe_vmm_cost();
}

PagedRuntime::~PagedRuntime() {
  // Drain every stream owned by the executor BEFORE unmapping any VMM VA ranges (F-04).
  executor_.drain();
  retire_resident_holds();
  release_direct_kv_holds();
  table_.release_all_device();
}

void PagedRuntime::retire_resident_holds() noexcept {
  for (auto it = resident_holds_.rbegin(); it != resident_holds_.rend(); ++it) {
    try {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    } catch (...) {
    }
  }
  resident_holds_.clear();
}

void PagedRuntime::probe_vmm_cost() {
  const size_t gran = dev_pool_.granule();
  const int dev = dev_pool_.device();
  const auto& api = vmm::driver();

  uintptr_t va = 0;
  uint64_t handle = 0;
  bool mapped = false;
  try {
    va = vmm::reserve(gran);
    handle = vmm::create(gran, /*host=*/false, dev);
    std::array<double, 5> map_samples{}, access_samples{}, unmap_samples{};
    for (int i = 0; i < 5; ++i) {
      auto t0 = vmm::Clock::now();
      vmm::check(api.map(va, gran, 0, handle, 0), "probing VMM map");
      map_samples[size_t(i)] = vmm::elapsed_ms(t0);
      mapped = true;

      t0 = vmm::Clock::now();
      vmm::access(va, gran, dev, /*cpu=*/false);
      access_samples[size_t(i)] = vmm::elapsed_ms(t0);

      t0 = vmm::Clock::now();
      vmm::check(api.unmap(va, gran), "probing VMM unmap");
      unmap_samples[size_t(i)] = vmm::elapsed_ms(t0);
      mapped = false;
    }
    api.release(handle);
    handle = 0;
    api.free_va(va, gran);
    va = 0;

    constexpr double kMinPositiveMs = 1e-6;  // clock floor (1 ns) so measured values are strictly > 0
    vmm_cost_.granule_bytes = gran;
    vmm_cost_.map_ms_per_granule = std::max(median_of(map_samples), kMinPositiveMs);
    vmm_cost_.access_ms_per_granule = std::max(median_of(access_samples), kMinPositiveMs);
    vmm_cost_.unmap_ms_per_granule = std::max(median_of(unmap_samples), kMinPositiveMs);
  } catch (...) {
    if (mapped && va) api.unmap(va, gran);
    if (handle) api.release(handle);
    if (va) api.free_va(va, gran);
    throw;
  }
}

int PagedRuntime::ensure_workspace_va(size_t va_bytes) {
  if (va_bytes == 0) return workspace_id_;
  const size_t rounded = vmm::round_up(va_bytes, dev_pool_.granule());
  if (workspace_id_ >= 0) {
    if (rounded > workspace_va_bytes_) {
      // Between passes nothing is mapped on the workspace, so its reservation may grow to the newest need (a
      // small first publish must not strand later, larger shapes — the load grid publishes in arbitrary order).
      table_.grow_device_va(workspace_id_, rounded);
      workspace_va_bytes_ = rounded;
    }
    return workspace_id_;
  }
  ObjectDesc d;
  d.name = "paged workspace";
  d.kind = ObjectClass::workspace;
  d.owner_kind = FLYX_RES_OWNER_MODEL;
  d.owner_index = 0;
  d.part = 0;
  d.va_bytes = rounded;
  d.bytes = 0;
  d.persistent = false;
  workspace_id_ = table_.add_object(d);
  workspace_va_bytes_ = rounded;
  return workspace_id_;
}

void PagedRuntime::prewarm_pools(size_t dev_bytes, size_t host_bytes, size_t dev_cap, size_t host_cap,
                                 VmmStats* stats) {
  if (dev_cap < std::numeric_limits<size_t>::max()) dev_pool_.set_cap_bytes(dev_cap);
  if (host_cap < std::numeric_limits<size_t>::max()) host_pool_.set_cap_bytes(host_cap);
  if (dev_bytes > 0) dev_pool_.prewarm(dev_bytes, stats);
  if (host_bytes > 0) host_pool_.prewarm(host_bytes, stats);
}

int PagedRuntime::find_object_by_key(uint64_t key) const {
  const auto it = key_to_id_.find(key);
  return it == key_to_id_.end() ? -1 : it->second;
}

bool PagedRuntime::is_resident_object(int tid) const { return resident_bytes_for_object(tid) > 0; }

bool PagedRuntime::is_session_resident_object(int tid) const {
  return session_resident_tids_.find(tid) != session_resident_tids_.end();
}

void PagedRuntime::pin_resident_object(int tid, size_t bytes) {
  if (bytes == 0) return;
  const size_t existing = resident_bytes_for_object(tid);
  if (existing >= bytes) return;
  if (existing > 0) {
    throw std::logic_error("paged PagedRuntime::pin_resident_object: object " + std::to_string(tid) +
                           " is already pinned at a smaller size");
  }
  table_.acquire_device_range(tid, 0, bytes, &load_vmm_stats_);
  resident_holds_.push_back({tid, 0, bytes, 0});
}

void PagedRuntime::unpin_resident_object(int tid) {
  for (auto it = resident_holds_.begin(); it != resident_holds_.end(); ++it) {
    if (it->object == tid) {
      const StepPiece p = *it;
      resident_holds_.erase(it);
      if (p.bytes > 0) table_.release_device_range(p.object, p.offset, p.bytes, &load_vmm_stats_);
      return;
    }
  }
}

size_t PagedRuntime::resident_bytes_for_object(int tid) const {
  for (const auto& piece : resident_holds_) {
    if (piece.object == tid && piece.bytes > 0) return piece.bytes;
  }
  return 0;
}

const uint8_t* PagedRuntime::resident_device_ptr(int tid) const {
  if (!is_resident_object(tid)) return nullptr;
  return table_.get(tid).device_ptr();
}

void PagedRuntime::load_resident_contents(int tid, const uint8_t* host_src, size_t bytes, cudaStream_t stream) {
  const size_t held = resident_bytes_for_object(tid);
  if (held == 0) {
    throw std::logic_error("paged PagedRuntime::load_resident_contents: object " + std::to_string(tid) +
                           " is not pinned resident (load a plan marking it resident first)");
  }
  if (bytes == 0) return;
  if (!host_src) {
    throw std::invalid_argument("paged PagedRuntime::load_resident_contents: null host source for object " +
                                std::to_string(tid));
  }
  if (bytes > held) {
    throw std::out_of_range("paged PagedRuntime::load_resident_contents: " + std::to_string(bytes) +
                            " B exceeds the pinned range (" + std::to_string(held) + " B) for object " +
                            std::to_string(tid));
  }
  // The caller (class wiring) owns filling resident contents; the runtime only maps/pins the VA range.
  CK(cudaMemcpyAsync(const_cast<uint8_t*>(resident_device_ptr(tid)), host_src, bytes, cudaMemcpyHostToDevice,
                     stream));
}

void PagedRuntime::load_plan(const flyx_resource_plan* plan, bool preserve_resident_kv) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::load_plan: cannot replace plan while a pass is active");
  }
  // Direct-mapped K/V ranges (bind_kv.h) belong to the outgoing lists' regime: release them before
  // any plan mutation (their streams are drained by the caller contract of a publish, as reads are
  // complete when plans publish between requests). When a live session has written state onto those
  // fixed VAs (e.g. an unaligned layer-major pass transitioning to decode or a continuation chunk),
  // preserve its persistent KV/ShortConv ranges in pinned host backing before unmapping them.
  if (preserve_resident_kv && !direct_holds_.empty()) {
    cudaStream_t save_st = nullptr;
    try {
      for (const auto& [tid, end_bytes] : direct_held_end_) {
        if (end_bytes == 0) continue;
        const ObjectRecord& rec = table_.get(tid);
        if (!rec.persistent || !rec.device_ptr()) continue;
        if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
        const size_t len = std::min(end_bytes, rec.va_bytes);
        if (len == 0 || !rec.device_range_mapped(0, len)) continue;
        table_.ensure_host_backing_range(tid, 0, len, &load_vmm_stats_);
        if (!save_st) CK(cudaStreamCreateWithFlags(&save_st, cudaStreamNonBlocking));
        CK(cudaMemcpyAsync(table_.get(tid).host_ptr(), rec.device_ptr(), len, cudaMemcpyDeviceToHost, save_st));
        table_.add_host_valid_range(tid, 0, len);
      }
      if (save_st) {
        CK(cudaStreamSynchronize(save_st));
        CK(cudaStreamDestroy(save_st));
      }
    } catch (...) {
      if (save_st) (void)cudaStreamDestroy(save_st);
      throw;
    }
  }
  release_direct_kv_holds();
  if (!plan) {
    retire_resident_holds();
    last_decode_resident_holds_.clear();
    session_resident_tids_.clear();
    table_.release_host_scratch_arena(nullptr);
    executor_.release_stage_ring();
    lists_ = {};
    manifest_to_table_.clear();
    has_plan_ = false;
    return;
  }
  // pull_ahead rides in the old ABI 100 pad: 0 is the legacy default written by plans built before the field
  // existed, so it means 1. Anything else must be a real lookahead depth.
  int pull_ahead = plan->pull_ahead;
  if (pull_ahead == 0) pull_ahead = 1;
  if (pull_ahead < 1) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead must be at least 1");
  }
  if (plan->struct_size != sizeof(flyx_resource_plan)) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: unexpected flyx_resource_plan struct_size");
  }
  if (plan->n_objects > 0 && !plan->objects) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null objects array with n_objects > 0");
  }
  if (plan->n_steps > 0 && !plan->steps) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null steps array with n_steps > 0");
  }
  if (plan->n_pull_before_first > 0 && !plan->pull_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pull_before_first array");
  }
  if (plan->n_stage_before_first > 0 && !plan->stage_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null stage_before_first array");
  }
  if (plan->stage_ahead < 0) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: stage_ahead must be at least 0");
  }
  if (plan->n_pieces > 0 && !plan->pieces) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pieces array");
  }
  const int64_t max_pull_ahead = std::max<int64_t>(1, int64_t(plan->n_steps));
  if (int64_t(pull_ahead) > max_pull_ahead) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead " + std::to_string(pull_ahead) +
                                " is outside [1, " + std::to_string(max_pull_ahead) + "] for " +
                                std::to_string(plan->n_steps) +
                                " steps (the executor ring holds pull_ahead + 1 event slots; a deeper lookahead "
                                "has no step to serve)");
  }

  // Report live GPU measured VMM costs and active ObjectClass bitmask back to core if requested.
  if (plan->out_vmm_cost) {
    *plan->out_vmm_cost = vmm_cost_;
  }
  if (plan->out_active_classes_mask) {
    *plan->out_active_classes_mask = active_classes_mask_;
  }

  // Phase 4 (ABI 107): decode-layout prewarm & resident-hold seed at load (no device mapping or active-plan mutation).
  // Records decode's resident weight objects for tail-of-pass preloading on request 0 and prewarms dev_pool_ to
  // decode's granule-rounded peak so request 0 never pays cuMemCreate or misses tail preload.
  if (plan->phase == 4u) {
    const size_t gran = dev_pool_.granule();
    auto is_active_tid = [&](int tid) {
      return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
    };
    std::vector<StepPiece> decode_weights;
    size_t decode_dev_bytes = 0;
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const uint64_t key = fo.key ? fo.key : fallback_key(fo);
      const auto it = key_to_id_.find(key);
      if (it == key_to_id_.end()) continue;
      const int tid = it->second;
      if (!is_active_tid(tid)) continue;
      decode_dev_bytes += vmm::round_up(size_t(fo.bytes), gran);
      const auto k = table_.get(tid).kind;
      if (k == ObjectClass::dense_weights || k == ObjectClass::expert_group ||
          k == ObjectClass::embed_weights || k == ObjectClass::head_weights) {
        decode_weights.push_back({tid, 0, size_t(fo.bytes), 0});
      }
    }
    last_decode_resident_holds_ = std::move(decode_weights);
    if (active_classes_mask_ != 0 && decode_dev_bytes > dev_pool_.created_bytes()) {
      const size_t dev_cap = dev_pool_.cap_bytes();
      const size_t target = (dev_cap < std::numeric_limits<size_t>::max())
                                ? std::min(decode_dev_bytes, dev_cap)
                                : decode_dev_bytes;
      if (target > dev_pool_.created_bytes()) dev_pool_.prewarm(target);
    }
    return;
  }

  // Phase 1: validate every object and step header BEFORE mutating ObjectTable or active lists.
  const bool is_load_va_phase = (plan->phase == 2u || plan->phase == 3u);
  const size_t gran = dev_pool_.granule();
  std::unordered_set<uint64_t> seen_keys;
  seen_keys.reserve(plan->n_objects);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    if (fo.kind < 0 || fo.kind > kMaxObjectClass) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range ObjectClass " +
                                  std::to_string(fo.kind));
    }
    const auto kind = static_cast<ObjectClass>(fo.kind);
    // Decode uses captured CUDA graphs that hold fixed device pointers: refuse any decode plan that streams an
    // active-class object through the streaming arena (resident, lent, or host_read only).
    if (plan->phase == 1u && (active_classes_mask_ & object_class_bit(kind)) != 0 &&
        fo.keep == FLYX_RES_KEEP_STREAMED) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: decode plan marks active object '") +
                                  (fo.name ? fo.name : "") +
                                  "' as streamed; captured CUDA graphs hold fixed pointers, so decode objects must be "
                                  "resident, lent, or host_read");
    }
    if (!is_load_va_phase && fo.keep == FLYX_RES_KEEP_RESIDENT && fo.bytes > 0 && fo.resident == 0) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=resident with resident=0");
    }
    if (fo.keep == FLYX_RES_KEEP_HOST_READ && fo.host_pageable > 0) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=host_read with host_pageable=1 (host_read requires pinned memory)");
    }
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    if (!seen_keys.insert(key).second) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: duplicate object key in plan");
    }
    const auto it = key_to_id_.find(key);
    if (it != key_to_id_.end()) {
      const auto& rec = table_.get(it->second);
      const size_t need_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      if (need_bytes > rec.va_bytes) {
        throw std::out_of_range("paged PagedRuntime::load_plan: object '" + rec.name + "' need (" +
                                std::to_string(need_bytes) + " B) exceeds reserved VA (" +
                                std::to_string(rec.va_bytes) + " B)");
      }
    }
  }
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    if (plan->steps[i].workspace_bytes > plan->max_workspace_bytes) {
      throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) + " workspace (" +
                              std::to_string(plan->steps[i].workspace_bytes) +
                              " B) exceeds plan->max_workspace_bytes (" +
                              std::to_string(plan->max_workspace_bytes) + " B)");
    }
  }
  // Executable plans must fit the reservation made so far; phase-2 load publishes may grow it (phase 2 below).
  if (workspace_id_ >= 0 && plan->max_workspace_bytes > 0 && !is_load_va_phase) {
    const size_t ws_rounded = vmm::round_up(size_t(plan->max_workspace_bytes), gran);
    if (ws_rounded > workspace_va_bytes_) {
      throw std::out_of_range("paged PagedRuntime::load_plan: workspace need (" + std::to_string(ws_rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(workspace_va_bytes_) + " B)");
    }
  }

  // Phase 2: bind/register objects into ObjectTable (reusing fixed VAs for existing keys).
  std::vector<int> next_manifest_to_table(plan->n_objects, -1);
  std::unordered_map<int, int> tid_keep;
  tid_keep.reserve(plan->n_objects);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const auto kind = static_cast<ObjectClass>(fo.kind);
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    auto it = key_to_id_.find(key);
    int tid = -1;
    const int8_t stated_tier = fo.host_pageable < 0 ? int8_t(-1) : (fo.host_pageable != 0 ? int8_t(1) : int8_t(0));
    if (it == key_to_id_.end()) {
      ObjectDesc d;
      d.name = fo.name ? fo.name : "";
      d.kind = kind;
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.expert_first = fo.expert_first;
      d.expert_count = fo.expert_count;
      d.key = key;
      d.slices = std::max<int>(fo.slices, 1);
      d.persistent = fo.persistent != 0;
      d.host_pageable = (stated_tier > 0);
      d.planned_host_pageable = stated_tier;
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table_.add_object(d);
      key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      const bool has_ext = table_.get(tid).external_host != nullptr;
      table_.set_logical_bytes(tid, size_t(fo.bytes));
      table_.set_planned_host_pageable(tid, stated_tier);
      // Keep ObjectRecord::host_pageable describing the actual host slab: never overwrite from plans that state
      // no tier (< 0, floor/decode plans) or once a host slab is bound (bind_weights updates it on a re-tier move).
      if (stated_tier >= 0 && !has_ext && (plan->phase == 2u || fo.keep != FLYX_RES_KEEP_RESIDENT)) {
        table_.set_host_pageable(tid, stated_tier != 0);
      }
    }
    tid_keep[tid] = fo.keep;
    if (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size()) {
      next_manifest_to_table[size_t(fo.id)] = tid;
    } else {
      next_manifest_to_table[i] = tid;
    }
  }

  if (plan->max_workspace_bytes > 0) {
    ensure_workspace_va(size_t(plan->max_workspace_bytes));
  }

  auto is_active = [&](int tid) -> bool {
    if (tid < 0) return false;
    return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
  };

  // Phase 3: validate and translate every piece into next_lists before swapping lists_.
  size_t active_arena_end = 0;
  auto translate = [&](const flyx_res_piece& fp, bool is_pull, bool is_device_lifecycle) -> StepPiece {
    if (fp.object < 0 || size_t(fp.object) >= next_manifest_to_table.size() ||
        next_manifest_to_table[size_t(fp.object)] < 0) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece references invalid object id " +
                              std::to_string(fp.object));
    }
    const int tid = next_manifest_to_table[size_t(fp.object)];
    const auto& rec = table_.get(tid);
    if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece range [" + std::to_string(fp.offset) + ", " +
                              std::to_string(fp.offset + fp.bytes) + ") exceeds reserved VA (" +
                              std::to_string(rec.va_bytes) + ") for " + rec.name);
    }
    StepPiece sp;
    sp.object = tid;
    sp.slice = fp.slice;
    sp.bytes = size_t(fp.bytes);
    sp.offset = size_t(fp.offset);
    sp.arena_offset = (fp.arena_offset == FLYX_RES_NO_ARENA_OFFSET) ? kNoArenaOffset : size_t(fp.arena_offset);
    sp.copy_group = fp.copy_group;
    if (!is_load_va_phase && is_active(tid) && sp.bytes > 0) {
      const auto kit = tid_keep.find(tid);
      const bool obj_streamed = (kit != tid_keep.end() && kit->second == FLYX_RES_KEEP_STREAMED);
      if (sp.arena_offset != kNoArenaOffset) {
        if (plan->phase == 1u) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan uses streaming-arena offset on '" +
                                      rec.name + "' (captured CUDA graphs hold fixed pointers)");
        }
        if (sp.arena_offset > plan->stream_arena_bytes || sp.bytes > plan->stream_arena_bytes - sp.arena_offset) {
          throw std::out_of_range("paged PagedRuntime::load_plan: piece arena range [" +
                                  std::to_string(sp.arena_offset) + ", " +
                                  std::to_string(sp.arena_offset + sp.bytes) + ") exceeds stream_arena_bytes (" +
                                  std::to_string(plan->stream_arena_bytes) + ") for " + rec.name);
        }
        active_arena_end = std::max(active_arena_end, sp.arena_offset + sp.bytes);
      } else if (is_pull || (is_device_lifecycle && obj_streamed)) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: streamed piece on '" + rec.name +
                                    "' has no arena_offset (per-pull VMM mapping is deleted; provide a StreamArenaPlan)");
      }
    }
    return sp;
  };

  StepLists next_lists;
  next_lists.workspace_object = workspace_id_;
  next_lists.pull_ahead = pull_ahead;
  next_lists.stage_ahead = plan->stage_ahead;
  next_lists.pull_before_first.reserve(plan->n_pull_before_first);
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    next_lists.pull_before_first.push_back(translate(plan->pull_before_first[i], /*is_pull=*/true, /*is_dev=*/true));
  }
  next_lists.stage_before_first.reserve(plan->n_stage_before_first);
  for (uint32_t i = 0; i < plan->n_stage_before_first; ++i) {
    next_lists.stage_before_first.push_back(translate(plan->stage_before_first[i], /*is_pull=*/false, /*is_dev=*/false));
  }

  const bool ws_active = (active_classes_mask_ & object_class_bit(ObjectClass::workspace)) != 0;
  bool saw_ws_in_arena = false;
  bool saw_ws_outside_arena = false;
  next_lists.steps.reserve(plan->n_steps);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const flyx_res_step& fs = plan->steps[i];
    StepEntry e;
    e.kind = fs.kind;
    e.visit = fs.visit;
    e.physical_layer = fs.physical_layer;
    e.chunk = fs.chunk;
    e.slice = fs.slice;
    e.rows = fs.rows;
    e.workspace_bytes = size_t(fs.workspace_bytes);
    e.workspace_arena_offset = (fs.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET)
                                   ? kNoArenaOffset
                                   : size_t(fs.workspace_arena_offset);
    if (!is_load_va_phase && ws_active && e.workspace_bytes > 0) {
      if (e.workspace_arena_offset != kNoArenaOffset)
        saw_ws_in_arena = true;
      else
        saw_ws_outside_arena = true;
    }
    if (!is_load_va_phase && ws_active && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      if (plan->phase == 1u) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan places workspace in streaming arena "
                                    "(captured CUDA graphs hold fixed pointers)");
      }
      if (e.workspace_arena_offset > plan->stream_arena_bytes ||
          e.workspace_bytes > plan->stream_arena_bytes - e.workspace_arena_offset) {
        throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                " workspace arena range [" + std::to_string(e.workspace_arena_offset) + ", " +
                                std::to_string(e.workspace_arena_offset + e.workspace_bytes) +
                                ") exceeds stream_arena_bytes (" + std::to_string(plan->stream_arena_bytes) + " B)");
      }
      active_arena_end = std::max(active_arena_end, e.workspace_arena_offset + e.workspace_bytes);
    }
    auto copy_range = [&](uint32_t off, uint32_t cnt, std::vector<StepPiece>* dst, bool is_pull, bool is_dev) {
      if (cnt == 0) return;
      if (uint64_t(off) + uint64_t(cnt) > plan->n_pieces) {
        throw std::out_of_range("paged PagedRuntime::load_plan: piece range out of bounds");
      }
      dst->reserve(cnt);
      for (uint32_t k = 0; k < cnt; ++k) dst->push_back(translate(plan->pieces[off + k], is_pull, is_dev));
    };
    copy_range(fs.pull_offset, fs.pull_count, &e.pull_for_next, /*is_pull=*/true, /*is_dev=*/true);
    copy_range(fs.alloc_offset, fs.alloc_count, &e.allocate, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.write_back_offset, fs.write_back_count, &e.write_back, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.release_offset, fs.release_count, &e.release, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.host_release_offset, fs.host_release_count, &e.release_host, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.stage_offset, fs.stage_count, &e.stage, /*is_pull=*/false, /*is_dev=*/false);

    // Reject release or arena-bound workspace overlapping pull_for_next on the same arena bytes or fixed-VA granules.
    if (e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) continue;
        if (e.workspace_arena_offset < p.arena_offset + p.bytes &&
            p.arena_offset < e.workspace_arena_offset + e.workspace_bytes) {
          throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                 " workspace arena range overlaps pull_for_next");
        }
      }
    }
    for (const auto& r : e.release) {
      if (r.bytes == 0) continue;
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0) continue;
        if (r.arena_offset != kNoArenaOffset && p.arena_offset != kNoArenaOffset) {
          if (r.arena_offset < p.arena_offset + p.bytes && p.arena_offset < r.arena_offset + r.bytes) {
            throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                   " release arena range overlaps pull_for_next");
          }
          continue;
        }
        if (p.object != r.object) continue;
        const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
        const size_t pg0 = p.offset / gran, pg1 = (p.offset + p.bytes + gran - 1) / gran;
        if (rg0 < pg1 && pg0 < rg1) {
          throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                 " release overlaps pull_for_next on object " + table_.get(r.object).name);
        }
      }
    }
    next_lists.steps.push_back(std::move(e));
  }

  // Phase 3b: whole-object ranges this plan keeps resident. Only executable plans (phase 0/1) of currently migrated
  // classes pin anything; phase 2 (load VA reservation) leaves any existing pins alone. A resident object's bytes
  // are its logical bytes for this request, not the grid-max VA reservation.
  // Pool simulation/prewarm stays gated on having any active class; resident collection is gated per object on
  // its own class bit only (M-8), so flipping the mask cannot conflate the two switches.
  const bool simulate_pools = active_classes_mask_ != 0 && !is_load_va_phase;
  const bool keep_resident_holds = is_load_va_phase;
  const size_t needed_arena_bytes = active_arena_end > 0 ? size_t(plan->stream_arena_bytes) : 0;
  std::vector<StepPiece> next_resident;
  if (plan->phase == 2u) {
    session_resident_tids_.clear();
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid >= 0 && is_active(tid)) session_resident_tids_.insert(tid);
    }
  }
  if (!keep_resident_holds) {
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid >= 0 && is_active(tid)) next_resident.push_back({tid, 0, size_t(fo.bytes), 0});
    }
  }

  // Phase 4a: simulate the device peak (resident pins + single streaming arena counted once + lent + workspace)
  // and the pinned-host write-back footprint for the active classes, refusing here if either exceeds its pool cap.
  size_t peak_dev_bytes = 0;
  size_t host_prewarm_bytes = 0;
  size_t sim_stage_ring_bytes = 0;
  size_t non_pers_host_peak = 0;
  size_t pers_host_total = 0;
  std::unordered_map<int, size_t> non_pers_max_wb;
  std::unordered_map<int, size_t> pers_max_wb;
  if (simulate_pools) {
    // Decode (phase 1) forbids streamed objects and needs the full VRAM budget for decode-resident weights and KV,
    // so publishing a decode plan retires the prefill streaming arena before acquiring decode pins (matching the
    // decode walk's stream_arena_bytes == 0). Prefill publishes (phase 0) keep the arena mapped and grow-only.
    const bool release_arena_for_decode = (plan->phase == 1u && needed_arena_bytes == 0);
    const size_t arena_mapped_target =
        release_arena_for_decode
            ? 0
            : (needed_arena_bytes > 0
                   ? std::max(table_.stream_arena_mapped_bytes(), vmm::round_up(needed_arena_bytes, gran))
                   : table_.stream_arena_mapped_bytes());
    size_t cur_dev_bytes = 0;
    int peak_step = 0;
    std::unordered_map<int, std::vector<uint32_t>> sim_refs;
    auto sim_add = [&](const StepPiece& p) {
      // Streamed pieces live inside the pre-mapped streaming arena (counted once via arena_mapped_target).
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      // S2: decode row buffers live in the seq round arena (fixed addresses for CUDA graphs), never in ObjectTable.
      if (plan->phase == 1u && table_.get(p.object).kind == ObjectClass::row_result) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (refs.size() < g1) refs.resize(g1, 0);
      for (size_t g = g0; g < g1; ++g) {
        if (refs[g]++ == 0) cur_dev_bytes += gran;
      }
    };
    auto sim_sub = [&](const StepPiece& p) {
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      if (plan->phase == 1u && table_.get(p.object).kind == ObjectClass::row_result) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      for (size_t g = g0; g < g1 && g < refs.size(); ++g) {
        if (refs[g] > 0 && --refs[g] == 0) cur_dev_bytes -= gran;
      }
    };
    auto consider_peak = [&](int step, size_t ws_bytes) {
      const size_t total = cur_dev_bytes + arena_mapped_target + ws_bytes;
      if (total > peak_dev_bytes) {
        peak_dev_bytes = total;
        peak_step = step;
      }
    };
    for (const auto& p : next_resident) sim_add(p);
    for (const auto& p : next_lists.pull_before_first) sim_add(p);
    consider_peak(0, 0);
    // Live host-backing peak, not the cumulative sum: an object's backing (pool-backed write-back targets only)
    // grows to its furthest write-back end and is freed at its release_host step, so prewarm and the cap check
    // size to what is simultaneously live (49 transient row-results peak at ~7 live, not 49).
    std::unordered_map<int, size_t> host_live_by_obj;
    std::unordered_map<int, size_t> non_pers_live_by_obj;
    size_t host_total = 0;
    size_t host_peak = 0;
    size_t non_pers_live = 0;
    int host_exceed_step = -1;
    size_t cur_ws_bytes = 0;
    for (size_t si = 0; si < next_lists.steps.size(); ++si) {
      const auto& st = next_lists.steps[si];
      if (ws_active) {
        // When workspace is packed inside the pre-mapped transient arena, its bytes are already counted once in
        // arena_mapped_target (zero extra granules outside the arena).
        cur_ws_bytes = (st.workspace_arena_offset != kNoArenaOffset) ? 0 : vmm::round_up(st.workspace_bytes, gran);
      }
      for (const auto& p : st.allocate) sim_add(p);
      for (const auto& p : st.pull_for_next) sim_add(p);
      consider_peak(int(si), cur_ws_bytes);
      for (const auto& p : st.write_back) {
        if (p.bytes == 0 || !is_active(p.object)) continue;
        const auto& rec = table_.get(p.object);
        if (!rec.external_host) {
          const size_t raw_end = p.offset + p.bytes;
          const size_t need = vmm::round_up(raw_end, gran);
          size_t& slot = host_live_by_obj[p.object];
          if (need > slot) {
            host_total += need - slot;
            slot = need;
          }
          if (rec.persistent) {
            size_t& pm = pers_max_wb[p.object];
            if (raw_end > pm) {
              pers_host_total += vmm::round_up(raw_end, gran) - vmm::round_up(pm, gran);
              pm = raw_end;
            }
          } else {
            size_t& nm = non_pers_max_wb[p.object];
            if (raw_end > nm) nm = raw_end;
            const size_t need_256 = vmm::round_up(raw_end, size_t(256));
            size_t& nslot = non_pers_live_by_obj[p.object];
            if (need_256 > nslot) {
              non_pers_live += need_256 - nslot;
              nslot = need_256;
            }
          }
        }
      }
      if (host_total > host_peak) host_peak = host_total;
      if (non_pers_live > non_pers_host_peak) non_pers_host_peak = non_pers_live;
      if (host_exceed_step < 0 && host_pool_.cap_bytes() < std::numeric_limits<size_t>::max() &&
          host_total > host_pool_.cap_bytes()) {
        host_exceed_step = int(si);
      }
      for (const auto& p : st.release) sim_sub(p);
      for (const auto& p : st.release_host) {
        const auto it = host_live_by_obj.find(p.object);
        if (it != host_live_by_obj.end()) {
          host_total -= it->second;
          host_live_by_obj.erase(it);
        }
        const auto nit = non_pers_live_by_obj.find(p.object);
        if (nit != non_pers_live_by_obj.end()) {
          non_pers_live -= nit->second;
          non_pers_live_by_obj.erase(nit);
        }
      }
    }
    // The pinned staging ring (StepExecutor allocates directly via cudaHostAlloc, so it adds to the cap check
    // without prewarming host_pool_ to avoid double-reserving pinned RAM).
    const size_t stage_ring_bytes = compute_stage_ring_bytes(next_lists);
    sim_stage_ring_bytes = stage_ring_bytes;
    host_prewarm_bytes = host_peak;
    const size_t host_total_need = host_peak + stage_ring_bytes;
    const size_t dev_cap = dev_pool_.cap_bytes();
    if (dev_cap < std::numeric_limits<size_t>::max() && peak_dev_bytes > dev_cap) {
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated device peak (" +
                              std::to_string(peak_dev_bytes) + " B at step " + std::to_string(peak_step) +
                              ") exceeds device pool cap (" + std::to_string(dev_cap) + " B) by " +
                              std::to_string(peak_dev_bytes - dev_cap) +
                              " B; the cap is the VRAM budget for the active classes, so raise it or shrink the "
                              "plan's live bytes at the peak step");
    }
    const size_t host_cap = host_pool_.cap_bytes();
    if (host_cap < std::numeric_limits<size_t>::max() && host_total_need > host_cap) {
      const int step = host_exceed_step >= 0 ? host_exceed_step : int(next_lists.steps.size()) - 1;
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pinned-host peak (" +
                              std::to_string(host_total_need) + " B at step " + std::to_string(step) +
                              ", stage_ring=" + std::to_string(stage_ring_bytes) +
                              " B) exceeds host pool cap (" + std::to_string(host_cap) + " B) by " +
                              std::to_string(host_total_need - host_cap) +
                              " B; the cap is the pinned-RAM budget for write-back backing and staging, so raise it "
                              "or shrink the plan's pinned footprint");
    }
  }

  // Phase 4b (before commit): reserve/grow the streaming arena and transition resident pins without transient
  // old-union-new VRAM spikes (M5) while preserving atomic rollback on failure (M-7).
  // 1. Pre-validate every object that will need a new or grown interval acquire (e.g. reject whole_prefix mode
  //    conflicts before mutating any existing hold).
  // 2. Retire dropped pins and shrink deltas FIRST (and on decode publish, retire the prefill streaming arena) so
  //    their 1-granule handles return to dev_pool_'s free list and are immediately reused by the streaming arena or
  //    new resident pins (eliminating the decode-union-prefill peak spike).
  // 3. Map/grow the streaming arena (grow-only across prefill publishes; never unmapped during a pass) and acquire
  //    new pins and grow deltas; on failure, roll back everything from dev_pool_'s still-cached free list.
  if (is_load_va_phase && plan->stream_arena_bytes > 0 && table_.stream_arena_mapped_bytes() == 0) {
    table_.reserve_stream_arena_va(size_t(plan->stream_arena_bytes));
  }
  struct PendingShrink {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    StepPiece old_piece;
  };
  std::vector<StepPiece> planned_resident_holds;
  if (!keep_resident_holds) {
    auto granule_end = [&](size_t bytes) { return vmm::round_up(bytes, gran); };
    std::vector<StepPiece> to_acquire;
    std::vector<StepPiece> to_retire;
    std::vector<PendingShrink> to_shrink;
    std::vector<char> old_used(resident_holds_.size(), 0);
    for (const auto& piece : next_resident) {
      int old_idx = -1;
      for (size_t i = 0; i < resident_holds_.size(); ++i) {
        if (!old_used[i] && resident_holds_[i].object == piece.object) {
          old_idx = int(i);
          break;
        }
      }
      if (old_idx < 0) {
        if (table_.get(piece.object).map_mode == DeviceMapMode::whole_prefix) {
          throw std::logic_error("paged PagedRuntime::load_plan: cannot pin object '" + table_.get(piece.object).name +
                                 "' while mapped in whole_prefix mode");
        }
        to_acquire.push_back(piece);
        planned_resident_holds.push_back(piece);
        continue;
      }
      old_used[size_t(old_idx)] = 1;
      const StepPiece old_piece = resident_holds_[size_t(old_idx)];
      planned_resident_holds.push_back(piece);
      if (old_piece.offset != 0) {
        to_retire.push_back(old_piece);
        to_acquire.push_back(piece);
      } else if (piece.bytes > old_piece.bytes) {
        const size_t d0 = granule_end(old_piece.bytes);
        const size_t d1 = granule_end(piece.bytes);
        if (d1 > d0) to_acquire.push_back({piece.object, 0, d1 - d0, d0});
      } else if (piece.bytes < old_piece.bytes) {
        const size_t d0 = granule_end(piece.bytes);
        const size_t d1 = granule_end(old_piece.bytes);
        if (d1 > d0) to_shrink.push_back({piece.object, d0, d1 - d0, old_piece});
      }
    }
    for (size_t i = 0; i < resident_holds_.size(); ++i) {
      if (old_used[i]) continue;
      if (!is_active(resident_holds_[i].object)) {
        planned_resident_holds.push_back(resident_holds_[i]);  // unmigrated class: leave its pin alone (M-8)
      } else {
        to_retire.push_back(resident_holds_[i]);
      }
    }

    // Before retiring any resident persistent object (e.g. decode KV/ShortConv pins when switching back to a
    // continuation prefill pass with pos_begin > 0, or while another live session owns the paged KV slots),
    // save ranges back to pinned host backing so tokens written on-device during decode or loaded via
    // snapshot_load survive. Fresh single-session prefill passes (pos_begin == 0, preserve_resident_kv == false)
    // emit zero KV/ShortConv pulls, so this copies 0 bytes on fresh prompts.
    {
      std::unordered_map<int, std::vector<std::pair<size_t, size_t>>> incoming_pulls;
      auto record_pulls = [&](const std::vector<StepPiece>& ps) {
        for (const auto& p : ps) {
          if (p.bytes > 0 && p.object >= 0) incoming_pulls[p.object].push_back({p.offset, p.offset + p.bytes});
        }
      };
      record_pulls(next_lists.pull_before_first);
      for (const auto& st : next_lists.steps) record_pulls(st.pull_for_next);

      cudaStream_t save_st = nullptr;
      try {
        for (const auto& old : to_retire) {
          const ObjectRecord& rec = table_.get(old.object);
          if (!rec.persistent || !rec.device_ptr()) continue;
          const auto it = incoming_pulls.find(old.object);
          const bool save_whole =
              preserve_resident_kv &&
              (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state);
          if (it == incoming_pulls.end() && !save_whole) continue;
          auto save_span = [&](size_t lo, size_t hi) {
            const size_t clamped_lo = std::max(lo, old.offset);
            const size_t clamped_hi = std::min(hi, old.offset + old.bytes);
            if (clamped_hi <= clamped_lo) return;
            const size_t len = clamped_hi - clamped_lo;
            if (!rec.device_range_mapped(clamped_lo, len)) return;
            table_.ensure_host_backing_range(old.object, clamped_lo, len, &load_vmm_stats_);
            if (!save_st) CK(cudaStreamCreateWithFlags(&save_st, cudaStreamNonBlocking));
            CK(cudaMemcpyAsync(table_.get(old.object).host_ptr() + clamped_lo, rec.device_ptr() + clamped_lo, len,
                               cudaMemcpyDeviceToHost, save_st));
            table_.add_host_valid_range(old.object, clamped_lo, len);
          };
          if (save_whole) {
            save_span(old.offset, old.offset + old.bytes);
          } else {
            for (const auto& [lo, hi] : it->second) save_span(lo, hi);
          }
        }
        if (save_st) {
          CK(cudaStreamSynchronize(save_st));
          CK(cudaStreamDestroy(save_st));
        }
      } catch (...) {
        if (save_st) (void)cudaStreamDestroy(save_st);
        throw;
      }
    }

    const size_t prev_arena_mapped = table_.stream_arena_mapped_bytes();
    std::vector<StepPiece> retired_before;
    std::vector<PendingShrink> shrunk_before;
    std::vector<StepPiece> rollback_acquired;
    try {
      for (const auto& old : to_retire) {
        table_.release_device_range(old.object, old.offset, old.bytes, &load_vmm_stats_);
        retired_before.push_back(old);
      }
      for (const auto& shrink : to_shrink) {
        table_.release_device_range(shrink.object, shrink.offset, shrink.bytes, &load_vmm_stats_);
        shrunk_before.push_back(shrink);
      }
      if (plan->phase == 1u && needed_arena_bytes == 0 && prev_arena_mapped > 0) {
        // Release the prefill streaming arena at decode publish so decode-resident weights reuse its handles.
        table_.unmap_stream_arena_tail(0, &load_vmm_stats_);
      } else if (simulate_pools && needed_arena_bytes > 0) {
        table_.ensure_stream_arena(needed_arena_bytes, &load_vmm_stats_);
      }
      for (const auto& acq : to_acquire) {
        table_.acquire_device_range(acq.object, acq.offset, acq.bytes, &load_vmm_stats_);
        rollback_acquired.push_back(acq);
      }
    } catch (...) {
      for (auto it = rollback_acquired.rbegin(); it != rollback_acquired.rend(); ++it) {
        try {
          table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      try {
        if (table_.stream_arena_mapped_bytes() > prev_arena_mapped) {
          table_.unmap_stream_arena_tail(prev_arena_mapped);
        } else if (table_.stream_arena_mapped_bytes() < prev_arena_mapped) {
          table_.ensure_stream_arena(prev_arena_mapped, nullptr);
        }
      } catch (...) {
      }
      for (auto it = shrunk_before.rbegin(); it != shrunk_before.rend(); ++it) {
        try {
          table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      for (auto it = retired_before.rbegin(); it != retired_before.rend(); ++it) {
        try {
          table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      throw;
    }
  }

  // Commit translated plan.
  manifest_to_table_.swap(next_manifest_to_table);
  lists_ = std::move(next_lists);
  pull_ahead_ = pull_ahead;
  peak_bytes_ = plan->peak_bytes;
  if (simulate_pools) simulated_peak_dev_bytes_ = peak_dev_bytes;
  if (plan->phase == 2u || plan->phase == 0u) {
    reserved_host_pool_bytes_ = size_t(plan->host_peak_bytes);
  } else if (plan->host_peak_bytes > reserved_host_pool_bytes_) {
    reserved_host_pool_bytes_ = size_t(plan->host_peak_bytes);
  }
  plan_rows_ = plan->rows;
  plan_sub_rows_ = plan->sub_rows;
  plan_order_ = plan->order;
  plan_phase_ = plan->phase;
  workspace_in_arena_ =
      (!is_load_va_phase && ws_active && saw_ws_in_arena && !saw_ws_outside_arena && workspace_id_ >= 0 &&
       needed_arena_bytes > 0);
  has_plan_ = true;
  if (!keep_resident_holds) resident_holds_ = planned_resident_holds;
  if (plan->phase == 1u) {
    last_decode_resident_holds_.clear();
    for (const auto& p : resident_holds_) {
      if (p.object < 0 || p.bytes == 0) continue;
      const auto k = table_.get(p.object).kind;
      if (k == ObjectClass::dense_weights || k == ObjectClass::expert_group || k == ObjectClass::embed_weights ||
          k == ObjectClass::head_weights) {
        last_decode_resident_holds_.push_back(p);
      }
    }
  }

  // Prewarm to the simulated peaks (phase 4a already refused any peak over a pool cap, so this never silently
  // under-caps). When Class 5 (row_result) is active, there are no unmigrated prefill carried row buffers needing raw
  // VRAM outside PagedRuntime, so keep decode's created device granules warm in dev_pool_ across prefill (phase 0)
  // instead of releasing thousands of handles before prefill and cuMemCreate-ing them right back on decode publish.
  const bool rows_paged = (active_classes_mask_ & object_class_bit(ObjectClass::row_result)) != 0u;
  if (simulate_pools) {
    if (peak_dev_bytes > dev_pool_.created_bytes()) {
      dev_pool_.prewarm(peak_dev_bytes);
    } else if (dev_pool_.created_bytes() > peak_dev_bytes && (plan->phase != 0u || !rows_paged)) {
      const size_t lent = dev_pool_.lent_bytes();
      dev_pool_.trim(peak_dev_bytes > lent ? (peak_dev_bytes - lent) : 0);
    }
    const size_t host_cap = host_pool_.cap_bytes();
    const size_t host_pool_cap_after_stage =
        (host_cap < std::numeric_limits<size_t>::max() && host_cap > sim_stage_ring_bytes)
            ? (host_cap - sim_stage_ring_bytes)
            : host_cap;
    // Keep the pinned host scratch arena mapped across phase 1 (decode) so warm prefill passes avoid ~900 WDDM
    // cuMemUnmap + cuMemMap + cuMemSetAccess calls per request; release only if phase 0 needs none or cap requires.
    if ((plan->phase == 0u && non_pers_host_peak == 0) ||
        (plan->phase == 1u && table_.host_scratch_arena_mapped_bytes() > 0 &&
         pers_host_total + table_.host_scratch_arena_mapped_bytes() > host_pool_cap_after_stage)) {
      table_.release_host_scratch_arena(nullptr);
    }
    const size_t desired_pool = std::max(host_prewarm_bytes, pers_host_total + non_pers_host_peak);
    const size_t prewarm_target = std::min(desired_pool, host_pool_cap_after_stage);
    if (prewarm_target > host_pool_.created_bytes()) host_pool_.prewarm(prewarm_target);
    if (plan->phase == 0u) {
      for (const auto& [tid, max_end] : non_pers_max_wb) table_.set_host_scratch_hint(tid, max_end);
      // Pre-map the pinned host scratch arena once for non-persistent write-back objects (row_result) so per-step
      // write_back / release_host perform zero WDDM cuMemMap/cuMemSetAccess/cuMemUnmap calls during the pass.
      if (non_pers_host_peak > 0 && pers_host_total < host_pool_cap_after_stage) {
        const size_t scratch_target = std::min(non_pers_host_peak, host_pool_cap_after_stage - pers_host_total);
        if (scratch_target > 0) table_.ensure_host_scratch_arena(scratch_target, nullptr);
      }
      // Pre-map persistent KV/ShortConv write-back ranges once at plan publish (zero host VMM in end_step).
      for (const auto& [tid, max_end] : pers_max_wb) {
        if (max_end > 0) table_.ensure_host_backing_range(tid, 0, max_end, nullptr);
      }
      // Pre-allocate the pinned staging ring at plan publish (and keep it across prefill passes of the same
      // capacity) so start_pass does not stall on cudaHostAlloc(2.6 GiB) or trigger first-touch faults mid-pass.
      if (sim_stage_ring_bytes > 0) {
        executor_.preallocate_stage_ring(lists_);
      }
    }
  }
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
