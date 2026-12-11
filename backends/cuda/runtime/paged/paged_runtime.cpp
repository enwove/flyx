// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

bool is_kv_or_state_kind(ObjectClass k) {
  return k == ObjectClass::kv_exact || k == ObjectClass::kv_draft || k == ObjectClass::recurrent_state;
}

bool is_weight_class(ObjectClass k) {
  return k == ObjectClass::dense_weights || k == ObjectClass::expert_group || k == ObjectClass::embed_weights ||
         k == ObjectClass::head_weights || k == ObjectClass::drafter_weights;
}

std::mutex& vmm_cost_cache_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<int, flyx_res_vmm_cost>& vmm_cost_cache() {
  static std::unordered_map<int, flyx_res_vmm_cost> cache;
  return cache;
}

}  // namespace

PagedRuntime::PagedRuntime(int device, uint32_t active_classes_mask, PagePool::BytesCallback on_dev_bytes,
                           PagePool::BytesCallback on_host_bytes, bool register_audit,
                           PageablePool::BytesCallback on_pageable_bytes)
    : dev_pool_(/*host=*/false, device, std::numeric_limits<size_t>::max(), std::move(on_dev_bytes)),
      host_pool_(/*host=*/true, dev_pool_.device(), std::numeric_limits<size_t>::max(), on_host_bytes),
      pageable_pool_(dev_pool_.granule(), std::numeric_limits<size_t>::max(), std::move(on_pageable_bytes)),
      table_(dev_pool_, host_pool_, register_audit, &pageable_pool_),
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
  table_.clear_all_resident_pool_bindings();
  for (auto it = fixed_resident_holds_.rbegin(); it != fixed_resident_holds_.rend(); ++it) {
    try {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    } catch (...) {
    }
  }
  fixed_resident_holds_.clear();
  resident_holds_.clear();
  pool_valid_contents_.clear();
}

void PagedRuntime::build_decode_pool_layout(const std::vector<StepPiece>& specs,
                                            const std::unordered_set<int>& permanent_fixed_tids,
                                            std::unordered_map<int, PoolSlot>* out_layout,
                                            size_t* out_end_bytes) const {
  out_layout->clear();
  *out_end_bytes = 0;
  std::vector<StepPiece> ordered;
  ordered.reserve(specs.size());
  for (const auto& sp : specs) {
    if (sp.object < 0 || sp.bytes == 0) continue;
    if (permanent_fixed_tids.count(sp.object) != 0) continue;
    ordered.push_back(sp);
  }
  // Place KV/ShortConv first starting at offset 0 (overlap zone: prefill always writes and decode reloads them),
  // followed by decode-only weights sorted deterministically by table id so weights at offset >= prefill_pool_end
  // live in the high zone disjoint from prefill and survive across requests without re-copy.
  std::sort(ordered.begin(), ordered.end(), [&](const StepPiece& a, const StepPiece& b) {
    const bool a_kv = is_kv_or_state_kind(table_.get(a.object).kind);
    const bool b_kv = is_kv_or_state_kind(table_.get(b.object).kind);
    if (a_kv != b_kv) return a_kv > b_kv;
    return a.object < b.object;
  });
  size_t cursor = 0;
  for (const auto& sp : ordered) {
    cursor = align256(cursor);
    const auto& rec = table_.get(sp.object);
    const size_t slot_bytes = is_kv_or_state_kind(rec.kind) ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
    (*out_layout)[sp.object] = PoolSlot{sp.object, cursor, slot_bytes};
    cursor += slot_bytes;
  }
  *out_end_bytes = cursor;
}

void PagedRuntime::probe_vmm_cost() {
  const size_t gran = dev_pool_.granule();
  const int dev = dev_pool_.device();
  {
    std::lock_guard<std::mutex> lock(vmm_cost_cache_mu());
    const auto& cache = vmm_cost_cache();
    auto it = cache.find(dev);
    if (it != cache.end() && it->second.granule_bytes == gran) {
      vmm_cost_ = it->second;
      return;
    }
  }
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
    {
      std::lock_guard<std::mutex> lock(vmm_cost_cache_mu());
      vmm_cost_cache()[dev] = vmm_cost_;
    }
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
                                 VmmStats* stats, size_t pageable_cap) {
  if (dev_cap < std::numeric_limits<size_t>::max()) dev_pool_.set_cap_bytes(dev_cap);
  if (host_cap < std::numeric_limits<size_t>::max()) host_pool_.set_cap_bytes(host_cap);
  if (pageable_cap < std::numeric_limits<size_t>::max()) pageable_pool_.set_cap_bytes(pageable_cap);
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
  const StepPiece sp{tid, 0, bytes, 0};
  resident_holds_.push_back(sp);
  fixed_resident_holds_.push_back(sp);
}

void PagedRuntime::unpin_resident_object(int tid) {
  for (auto it = resident_holds_.begin(); it != resident_holds_.end(); ++it) {
    if (it->object == tid) {
      resident_holds_.erase(it);
      break;
    }
  }
  if (table_.get(tid).is_pool_resident()) {
    table_.unbind_resident_pool_range(tid);
    pool_valid_contents_.erase(tid);
    return;
  }
  for (auto it = fixed_resident_holds_.begin(); it != fixed_resident_holds_.end(); ++it) {
    if (it->object == tid) {
      const StepPiece p = *it;
      fixed_resident_holds_.erase(it);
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
  return table_.current_device_base_ptr(tid);
}

bool PagedRuntime::is_pool_resident_object(int tid) const {
  return tid >= 0 && size_t(tid) < table_.size() && table_.get(tid).is_pool_resident();
}

bool PagedRuntime::is_pool_contents_valid(int tid, size_t bytes) const {
  if (!table_.stream_arena_ptr() || uintptr_t(table_.stream_arena_ptr()) != pool_valid_va_base_) return false;
  const auto it = pool_valid_contents_.find(tid);
  if (it == pool_valid_contents_.end() || it->second.bytes != bytes) return false;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    return it->second.offset == rec.resident_pool_offset;
  }
  const auto dit = decode_pool_layout_.find(tid);
  return dit != decode_pool_layout_.end() && dit->second.offset == it->second.offset;
}

void PagedRuntime::mark_pool_contents_valid(int tid, size_t offset, size_t bytes) {
  const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
  if (!cur_va || bytes == 0) return;
  if (cur_va != pool_valid_va_base_) {
    pool_valid_contents_.clear();
    pool_valid_va_base_ = cur_va;
  }
  pool_valid_contents_[tid] = PoolSlot{tid, offset, bytes};
}

std::vector<PagedRuntime::PoolSlot> PagedRuntime::high_zone_decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.stream_arena_ptr()) return out;
  const size_t mapped = table_.stream_arena_mapped_bytes();
  for (const auto& [tid, slot] : decode_pool_layout_) {
    if (!is_weight_class(table_.get(tid).kind)) continue;
    if (slot.offset >= prefill_pool_end_bytes_ && slot.offset + slot.bytes <= mapped) {
      out.push_back(slot);
    }
  }
  std::sort(out.begin(), out.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
  return out;
}

uint8_t* PagedRuntime::decode_pool_ptr(int tid) const {
  if (!table_.stream_arena_ptr()) return nullptr;
  const auto it = decode_pool_layout_.find(tid);
  if (it == decode_pool_layout_.end()) return nullptr;
  if (it->second.offset + it->second.bytes > table_.stream_arena_mapped_bytes()) return nullptr;
  return table_.stream_arena_ptr() + it->second.offset;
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
        const auto& saved_rec = table_.get(tid);
        copy_d2h_host_aware(saved_rec.host_ptr(), saved_rec.host_tier, rec.device_ptr(), len, save_st);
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
    host_read_tids_.clear();
    kv_draft_epoch_.clear();
    session_resident_tids_.clear();
    decode_resident_specs_.clear();
    decode_resident_tids_.clear();
    decode_pool_layout_.clear();
    decode_pool_end_bytes_ = 0;
    prefill_pool_end_bytes_ = 0;
    pool_valid_va_base_ = 0;
    shared_phase_pool_enabled_ = false;
    has_seen_phase2_ = false;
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

  // Phase 4 (ABI 107): decode-layout prewarm & shared-pool layout seed at load (no device mapping or active-plan
  // mutation). Records decode's resident objects (KV/SC + weights), builds the deterministic shared-pool layout for
  // non-session-resident decode objects, and prewarms dev_pool_ to decode's exact VRAM footprint.
  if (plan->phase == 4u) {
    const size_t gran = dev_pool_.granule();
    auto is_active_tid = [&](int tid) {
      return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
    };
    std::vector<StepPiece> decode_all;
    std::vector<StepPiece> decode_weights;
    std::unordered_set<int> decode_tids;
    size_t fixed_dev_bytes = 0;
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const uint64_t key = fo.key ? fo.key : fallback_key(fo);
      const auto it = key_to_id_.find(key);
      if (it == key_to_id_.end()) continue;
      const int tid = it->second;
      if (!is_active_tid(tid)) continue;
      const StepPiece sp{tid, 0, size_t(fo.bytes), 0};
      decode_all.push_back(sp);
      decode_tids.insert(tid);
      if (session_resident_tids_.count(tid) != 0 || table_.get(tid).mapped_bytes > 0) {
        fixed_dev_bytes += vmm::round_up(size_t(fo.bytes), gran);
      }
      if (is_weight_class(table_.get(tid).kind)) {
        decode_weights.push_back(sp);
      }
    }
    shared_phase_pool_enabled_ = true;
    decode_resident_specs_ = std::move(decode_all);
    decode_resident_tids_ = std::move(decode_tids);
    last_decode_resident_holds_ = std::move(decode_weights);
    std::unordered_set<int> perm_fixed = session_resident_tids_;
    for (const auto& sp : fixed_resident_holds_) perm_fixed.insert(sp.object);
    build_decode_pool_layout(decode_resident_specs_, perm_fixed, &decode_pool_layout_, &decode_pool_end_bytes_);
    const size_t decode_dev_bytes = fixed_dev_bytes + vmm::round_up(decode_pool_end_bytes_, gran);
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
    if (fo.compute_target < FLYX_RES_COMPUTE_GPU || fo.compute_target > FLYX_RES_COMPUTE_CPU) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range compute_target " +
                                  std::to_string(fo.compute_target));
    }
    if (fo.compute_target == FLYX_RES_COMPUTE_CPU && fo.host_pageable > 0) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares compute_target=cpu with host_pageable=1 (CPU compute requires pinned slab)");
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
      d.compute_target = int8_t(fo.compute_target);
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table_.add_object(d);
      key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      const bool has_backing = table_.get(tid).has_host_backing();
      table_.set_logical_bytes(tid, size_t(fo.bytes));
      table_.set_planned_host_pageable(tid, stated_tier);
      table_.set_compute_target(tid, int8_t(fo.compute_target));
      // Keep ObjectRecord::host_pageable describing the actual host backing: never overwrite from plans that state
      // no tier (< 0, floor/decode plans) or once host backing is allocated (re-tier moves update it explicitly).
      if (stated_tier >= 0 && !has_backing && (plan->phase == 2u || fo.keep != FLYX_RES_KEEP_RESIDENT)) {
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
  std::unordered_set<int> next_host_read_tids;
  std::vector<int> next_host_read_kv_tids;
  if (plan->phase == 2u) {
    has_seen_phase2_ = true;
    shared_phase_pool_enabled_ = true;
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
      if (fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid < 0 || !is_active(tid)) continue;
      if (fo.resident != 0) {
        next_resident.push_back({tid, 0, size_t(fo.bytes), 0});
      } else if (fo.keep == FLYX_RES_KEEP_HOST_READ) {
        next_host_read_tids.insert(tid);
        if (is_kv_or_state_kind(table_.get(tid).kind)) {
          next_host_read_kv_tids.push_back(tid);
        }
      }
    }
  }

  // Classify active resident objects into:
  // 1) Permanent fixed-VA holds (objects that stay resident across both prefill and decode: keep their fixed VA
  //    address and pages forever, zero copy and zero VMM across phase switches); and
  // 2) Phase-switching pool-resident objects (packed 256B-aligned inside the shared pre-mapped phase pool
  //    ObjectTable::stream_arena_va_ sized to max(prefill_pool_end, decode_pool_end) so prefill <-> decode switches
  //    perform zero cuMemMap / cuMemUnmap / cuMemSetAccess).
  const bool next_shared_pool_enabled =
      shared_phase_pool_enabled_ || (plan->phase == 2u) || (plan->phase == 4u) ||
      (plan->phase == 0u && (needed_arena_bytes > 0 || plan_phase_ == 1u || table_.stream_arena_mapped_bytes() > 0)) ||
      (plan->phase == 1u && (plan_phase_ == 0u || table_.stream_arena_mapped_bytes() > 0));
  std::vector<StepPiece> next_fixed_resident;
  std::vector<PoolSlot> next_pool_slots;
  std::unordered_map<int, PoolSlot> next_decode_layout = decode_pool_layout_;
  size_t next_decode_pool_end = decode_pool_end_bytes_;
  size_t next_prefill_pool_end = prefill_pool_end_bytes_;
  if (!keep_resident_holds) {
    if (!next_shared_pool_enabled) {
      next_fixed_resident = next_resident;
    } else if (plan->phase == 0u) {
      std::vector<StepPiece> prefill_only_res;
      std::unordered_set<int> perm_fixed = session_resident_tids_;
      for (const auto& sp : next_resident) {
        const auto& rec = table_.get(sp.object);
        // Persistent mutable KV/state objects written live by GPU kernels must never be placed in a shifting
        // phase-0 pool slot (pass-width changes or phase 0->1 switches would move their address without copying
        // their live state). Pin them on their dedicated fixed VA whenever phase 0 keeps them resident.
        const bool keep_fixed = (session_resident_tids_.count(sp.object) != 0) || (rec.mapped_bytes > 0) ||
                                (rec.persistent && is_kv_or_state_kind(rec.kind)) ||
                                (decode_resident_tids_.count(sp.object) != 0 && decode_pool_layout_.empty()) ||
                                (!has_seen_phase2_ && decode_resident_tids_.empty() && plan_phase_ != 1u);
        if (keep_fixed) {
          next_fixed_resident.push_back(sp);
          perm_fixed.insert(sp.object);
        } else {
          prefill_only_res.push_back(sp);
        }
      }
      // Preserve existing decode_pool_layout_ slots that lie strictly at/above needed_arena_bytes so phase=1 ->
      // phase=0 never double-allocates fixed VA on top of stream_arena_va_ and reuses resident weights zero-copy.
      // Never allow pinned decode slots to fragment to_pack past max(decode_pool_end_bytes_, compact_end), which
      // would silently inflate the shared pool beyond the device budget; fall back to compact packing if needed.
      size_t compact_cursor = needed_arena_bytes;
      for (const auto& sp : prefill_only_res) {
        const auto& rec = table_.get(sp.object);
        const size_t slot_bytes = is_kv_or_state_kind(rec.kind) ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
        compact_cursor = align256(compact_cursor) + slot_bytes;
      }
      const size_t pool_ceiling = std::max(decode_pool_end_bytes_, compact_cursor);
      std::vector<std::pair<size_t, size_t>> reserved_spans;
      std::vector<StepPiece> to_pack;
      size_t prefill_end = needed_arena_bytes;
      for (const auto& sp : prefill_only_res) {
        const auto& rec = table_.get(sp.object);
        const size_t slot_bytes = is_kv_or_state_kind(rec.kind) ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
        const auto dit = decode_pool_layout_.find(sp.object);
        if (dit != decode_pool_layout_.end() && dit->second.offset >= needed_arena_bytes &&
            dit->second.bytes >= slot_bytes) {
          next_pool_slots.push_back(PoolSlot{sp.object, dit->second.offset, dit->second.bytes});
          reserved_spans.push_back({dit->second.offset, dit->second.offset + dit->second.bytes});
          prefill_end = std::max(prefill_end, dit->second.offset + dit->second.bytes);
        } else {
          to_pack.push_back(sp);
        }
      }
      std::sort(reserved_spans.begin(), reserved_spans.end());
      std::sort(to_pack.begin(), to_pack.end(),
                [](const StepPiece& a, const StepPiece& b) { return a.object < b.object; });
      size_t cursor = needed_arena_bytes;
      for (const auto& sp : to_pack) {
        const auto& rec = table_.get(sp.object);
        const size_t slot_bytes = is_kv_or_state_kind(rec.kind) ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
        cursor = align256(cursor);
        for (const auto& [lo, hi] : reserved_spans) {
          if (cursor + slot_bytes <= lo) break;
          if (cursor < hi) cursor = align256(hi);
        }
        next_pool_slots.push_back(PoolSlot{sp.object, cursor, slot_bytes});
        reserved_spans.push_back({cursor, cursor + slot_bytes});
        std::sort(reserved_spans.begin(), reserved_spans.end());
        cursor += slot_bytes;
        prefill_end = std::max(prefill_end, cursor);
      }
      if (prefill_end > pool_ceiling) {
        next_pool_slots.clear();
        std::vector<StepPiece> all_pack = prefill_only_res;
        std::sort(all_pack.begin(), all_pack.end(),
                  [](const StepPiece& a, const StepPiece& b) { return a.object < b.object; });
        size_t c = needed_arena_bytes;
        for (const auto& sp : all_pack) {
          const auto& rec = table_.get(sp.object);
          const size_t slot_bytes = is_kv_or_state_kind(rec.kind) ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
          c = align256(c);
          next_pool_slots.push_back(PoolSlot{sp.object, c, slot_bytes});
          c += slot_bytes;
        }
        prefill_end = c;
      }
      std::sort(next_pool_slots.begin(), next_pool_slots.end(),
                [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
      next_prefill_pool_end = prefill_end;
      if (!decode_resident_specs_.empty() && decode_pool_layout_.empty()) {
        build_decode_pool_layout(decode_resident_specs_, perm_fixed, &next_decode_layout, &next_decode_pool_end);
      }
    } else if (plan->phase == 1u) {
      std::unordered_set<int> perm_fixed = session_resident_tids_;
      for (const auto& sp : next_resident) {
        const bool keep_fixed =
            (session_resident_tids_.count(sp.object) != 0) || (table_.get(sp.object).mapped_bytes > 0);
        if (keep_fixed) {
          next_fixed_resident.push_back(sp);
          perm_fixed.insert(sp.object);
        }
      }
      build_decode_pool_layout(next_resident, perm_fixed, &next_decode_layout, &next_decode_pool_end);
      next_pool_slots.reserve(next_decode_layout.size());
      for (const auto& [tid, slot] : next_decode_layout) next_pool_slots.push_back(slot);
      std::sort(next_pool_slots.begin(), next_pool_slots.end(),
                [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
    } else {
      next_fixed_resident = next_resident;
    }
  }

  // Phase 4a: simulate the device peak (fixed-VA resident pins + shared phase pool counted once + lent + workspace)
  // and the pinned-host write-back footprint for the active classes, refusing here if either exceeds its pool cap.
  size_t peak_dev_bytes = 0;
  size_t arena_mapped_target = table_.stream_arena_mapped_bytes();
  size_t host_prewarm_bytes = 0;
  size_t sim_stage_ring_bytes = 0;
  size_t non_pers_host_peak = 0;
  size_t pers_host_total = 0;
  const size_t weight_pinned_bytes = table_.weight_pinned_host_bytes();
  const size_t weight_pageable_bytes = table_.weight_pageable_host_bytes();
  std::unordered_map<int, size_t> non_pers_max_wb;
  std::unordered_map<int, size_t> pers_max_wb;
  if (simulate_pools) {
    const size_t cur_mapped_pool = table_.stream_arena_mapped_bytes();
    size_t min_pool_need = 0;
    size_t desired_pool_need = 0;
    if (!next_shared_pool_enabled) {
      const bool release_arena_for_decode = (plan->phase == 1u && needed_arena_bytes == 0);
      min_pool_need = release_arena_for_decode
                          ? 0
                          : (needed_arena_bytes > 0 ? std::max(cur_mapped_pool, vmm::round_up(needed_arena_bytes, gran))
                                                    : cur_mapped_pool);
      desired_pool_need = min_pool_need;
    } else {
      const size_t this_phase_need =
          vmm::round_up(plan->phase == 0u ? next_prefill_pool_end : next_decode_pool_end, gran);
      const size_t other_phase_need =
          vmm::round_up(plan->phase == 0u ? next_decode_pool_end : next_prefill_pool_end, gran);
      min_pool_need = this_phase_need;
      desired_pool_need = std::max({cur_mapped_pool, this_phase_need, other_phase_need});
    }
    size_t cur_dev_bytes = 0;
    int peak_step = 0;
    std::unordered_map<int, std::vector<uint32_t>> sim_refs;
    auto sim_add = [&](const StepPiece& p) {
      // Streamed and pool-resident pieces live inside the shared pre-mapped pool (counted once via arena_mapped_target).
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      // S2: decode row and feature-tap buffers live in the seq round arena (fixed addresses for CUDA graphs).
      const ObjectClass sim_kind = table_.get(p.object).kind;
      if (plan->phase == 1u && (sim_kind == ObjectClass::row_result || sim_kind == ObjectClass::feature_tap)) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (refs.size() < g1) refs.resize(g1, 0);
      for (size_t g = g0; g < g1; ++g) {
        if (refs[g]++ == 0) cur_dev_bytes += gran;
      }
    };
    auto sim_sub = [&](const StepPiece& p) {
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      const ObjectClass sim_kind = table_.get(p.object).kind;
      if (plan->phase == 1u && (sim_kind == ObjectClass::row_result || sim_kind == ObjectClass::feature_tap)) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      for (size_t g = g0; g < g1 && g < refs.size(); ++g) {
        if (refs[g] > 0 && --refs[g] == 0) cur_dev_bytes -= gran;
      }
    };
    for (const auto& p : next_fixed_resident) sim_add(p);
    // Clamp speculative other-phase pool growth to device cap so a tight single-phase cap is never falsely tripped.
    const size_t dev_cap = dev_pool_.cap_bytes();
    arena_mapped_target = desired_pool_need;
    if (dev_cap < std::numeric_limits<size_t>::max() && cur_dev_bytes + arena_mapped_target > dev_cap) {
      const size_t avail = dev_cap > cur_dev_bytes ? ((dev_cap - cur_dev_bytes) / gran) * gran : 0;
      arena_mapped_target = std::max(min_pool_need, avail);
    }
    auto consider_peak = [&](int step, size_t ws_bytes) {
      const size_t total = cur_dev_bytes + arena_mapped_target + ws_bytes;
      if (total > peak_dev_bytes) {
        peak_dev_bytes = total;
        peak_step = step;
      }
    };
    for (const auto& p : next_lists.pull_before_first) sim_add(p);
    consider_peak(0, 0);
    // Live host-backing peak, not the cumulative sum: an object's backing (pool-backed write-back targets only)
    // grows to its furthest write-back end and is freed at its release_host step, so prewarm and the cap check
    // size to what is simultaneously live (49 transient row-results peak at ~7 live, not 49).
    std::unordered_map<int, size_t> host_live_by_obj;
    std::unordered_map<int, size_t> pageable_live_by_obj;
    std::unordered_map<int, size_t> non_pers_live_by_obj;
    size_t host_total = 0;
    size_t host_peak = 0;
    size_t pageable_total = 0;
    size_t pageable_peak = 0;
    size_t non_pers_live = 0;
    int host_exceed_step = -1;
    for (int tid : next_host_read_kv_tids) {
      const auto& rec = table_.get(tid);
      if (!rec.external_host && rec.logical_bytes > 0) {
        const size_t need = vmm::round_up(rec.logical_bytes, gran);
        size_t& slot = host_live_by_obj[tid];
        if (need > slot) {
          host_total += need - slot;
          slot = need;
        }
        size_t& pm = pers_max_wb[tid];
        if (rec.logical_bytes > pm) {
          pers_host_total += vmm::round_up(rec.logical_bytes, gran) - vmm::round_up(pm, gran);
          pm = rec.logical_bytes;
        }
      }
    }
    if (host_total > host_peak) host_peak = host_total;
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
          const bool dst_pageable =
              rec.host_tier == HostTier::pageable || (rec.host_tier == HostTier::none && rec.host_pageable);
          if (dst_pageable) {
            size_t& pslot = pageable_live_by_obj[p.object];
            if (need > pslot) {
              pageable_total += need - pslot;
              pslot = need;
            }
            if (rec.persistent) {
              size_t& pm = pers_max_wb[p.object];
              if (raw_end > pm) pm = raw_end;
            }
          } else {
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
      }
      if (host_total > host_peak) host_peak = host_total;
      if (pageable_total > pageable_peak) pageable_peak = pageable_total;
      if (non_pers_live > non_pers_host_peak) non_pers_host_peak = non_pers_live;
      if (host_exceed_step < 0 && host_pool_.cap_bytes() < std::numeric_limits<size_t>::max() &&
          weight_pinned_bytes + host_total > host_pool_.cap_bytes()) {
        host_exceed_step = int(si);
      }
      for (const auto& p : st.release) sim_sub(p);
      for (const auto& p : st.release_host) {
        const auto it = host_live_by_obj.find(p.object);
        if (it != host_live_by_obj.end()) {
          host_total -= it->second;
          host_live_by_obj.erase(it);
        }
        const auto pit = pageable_live_by_obj.find(p.object);
        if (pit != pageable_live_by_obj.end()) {
          pageable_total -= pit->second;
          pageable_live_by_obj.erase(pit);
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
    host_prewarm_bytes = weight_pinned_bytes + host_peak;
    const size_t host_total_need = weight_pinned_bytes + host_peak + stage_ring_bytes;
    const size_t pageable_total_need = weight_pageable_bytes + pageable_peak;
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
    const size_t pageable_cap = pageable_pool_.cap_bytes();
    if (pageable_cap < std::numeric_limits<size_t>::max() && pageable_total_need > pageable_cap) {
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pageable-host peak (" +
                              std::to_string(pageable_total_need) + " B) exceeds pageable pool cap (" +
                              std::to_string(pageable_cap) + " B) by " +
                              std::to_string(pageable_total_need - pageable_cap) + " B");
    }
  }

  // Phase 4b (before commit): reserve/grow the shared phase pool and transition fixed-VA pins without transient
  // old-union-new VRAM spikes (M5) while preserving atomic rollback on failure (M-7). In steady state with the shared
  // phase pool enabled, fixed-VA deltas are empty and the shared pool is already mapped to max(prefill, decode), so
  // prefill <-> decode transitions perform zero VMM calls.
  if (is_load_va_phase && plan->stream_arena_bytes > 0 && table_.stream_arena_mapped_bytes() == 0) {
    table_.reserve_stream_arena_va(size_t(plan->stream_arena_bytes));
  }
  struct PendingShrink {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    StepPiece old_piece;
  };
  std::vector<StepPiece> planned_fixed_holds;
  std::vector<StepPiece> planned_resident_holds;
  if (!keep_resident_holds) {
    auto granule_end = [&](size_t bytes) { return vmm::round_up(bytes, gran); };
    std::vector<StepPiece> to_acquire;
    std::vector<StepPiece> to_retire;
    std::vector<PendingShrink> to_shrink;
    std::vector<char> old_fixed_used(fixed_resident_holds_.size(), 0);
    for (const auto& piece : next_fixed_resident) {
      int old_idx = -1;
      for (size_t i = 0; i < fixed_resident_holds_.size(); ++i) {
        if (!old_fixed_used[i] && fixed_resident_holds_[i].object == piece.object) {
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
        planned_fixed_holds.push_back(piece);
        continue;
      }
      old_fixed_used[size_t(old_idx)] = 1;
      const StepPiece old_piece = fixed_resident_holds_[size_t(old_idx)];
      planned_fixed_holds.push_back(piece);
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
    for (size_t i = 0; i < fixed_resident_holds_.size(); ++i) {
      if (old_fixed_used[i]) continue;
      if (!is_active(fixed_resident_holds_[i].object)) {
        planned_fixed_holds.push_back(fixed_resident_holds_[i]);  // unmigrated class: leave its pin alone (M-8)
      } else {
        to_retire.push_back(fixed_resident_holds_[i]);
      }
    }

    // Build planned_resident_holds = next_resident + any preserved unmigrated-class holds (M-8).
    planned_resident_holds = next_resident;
    std::unordered_set<int> next_res_tids;
    next_res_tids.reserve(next_resident.size());
    for (const auto& p : next_resident) next_res_tids.insert(p.object);
    std::vector<StepPiece> retired_from_residency;
    for (const auto& old : resident_holds_) {
      if (next_res_tids.count(old.object) != 0) continue;
      if (!is_active(old.object)) {
        planned_resident_holds.push_back(old);
      } else {
        retired_from_residency.push_back(old);
      }
    }

    // Before retiring any resident persistent object (fixed-VA OR pool-resident, e.g. decode KV/ShortConv when
    // switching back to a continuation prefill pass with pos_begin > 0, or while another live session owns the paged
    // KV slots), save ranges back to pinned host backing so tokens written on-device during decode or loaded via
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

      // Before allocating pinned host backing for KV/state demoted from GPU to host_read in decode (e.g. Strata),
      // release prefill-only staging ring and host scratch arena so their pinned RAM does not overlap with host KV.
      if (plan->phase == 1u && !next_host_read_kv_tids.empty()) {
        table_.release_host_scratch_arena(nullptr);
        executor_.release_stage_ring();
        host_pool_.trim(0);
      }

      cudaStream_t save_st = nullptr;
      try {
        for (const auto& old : retired_from_residency) {
          const ObjectRecord& rec = table_.get(old.object);
          if (!rec.persistent) continue;
          const auto it = incoming_pulls.find(old.object);
          const bool demoting_to_host_read =
              (next_host_read_tids.count(old.object) != 0) &&
              (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state);
          const bool save_whole =
              (preserve_resident_kv || demoting_to_host_read) &&
              (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state);
          if (it == incoming_pulls.end() && !save_whole) continue;
          auto save_span = [&](size_t lo, size_t hi) {
            const size_t clamped_lo = std::max(lo, old.offset);
            const size_t clamped_hi = std::min(hi, old.offset + old.bytes);
            if (clamped_hi <= clamped_lo) return;
            const size_t len = clamped_hi - clamped_lo;
            if (!table_.device_range_resident_or_bound(old.object, clamped_lo, len)) return;
            if (demoting_to_host_read) {
              if (table_.get(old.object).host_tier == HostTier::pageable) {
                table_.retier_host_backing(old.object, HostTier::pinned, &load_vmm_stats_);
              }
              table_.ensure_host_backing_range(old.object, clamped_lo, len, HostTier::pinned, &load_vmm_stats_);
            } else {
              table_.ensure_host_backing_range(old.object, clamped_lo, len, &load_vmm_stats_);
            }
            if (!save_st) CK(cudaStreamCreateWithFlags(&save_st, cudaStreamNonBlocking));
            const auto& drec = table_.get(old.object);
            copy_d2h_host_aware(drec.host_ptr() + clamped_lo, drec.host_tier,
                                table_.current_device_ptr(old.object, clamped_lo, len), len, save_st);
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

    // Snapshot previous pool bindings for M-7 atomic rollback, and preserve any persistent KV/state object whose
    // live device backing relocates (e.g. pool_resident in phase 1 -> fixed VA in phase 0, or shifted pool slot).
    std::vector<PoolSlot> prev_pool_bindings;
    std::unordered_map<int, PoolSlot> prev_pool_by_tid;
    for (size_t i = 0; i < table_.size(); ++i) {
      const auto& rec = table_.get(int(i));
      if (rec.is_pool_resident()) {
        const PoolSlot ps{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
        prev_pool_bindings.push_back(ps);
        prev_pool_by_tid[int(i)] = ps;
      }
    }
    std::unordered_map<int, PoolSlot> next_pool_by_tid;
    for (const auto& slot : next_pool_slots) next_pool_by_tid[slot.tid] = slot;
    std::vector<StepPiece> relocated_persistent;
    for (const auto& sp : next_resident) {
      const auto& rec = table_.get(sp.object);
      if (!rec.persistent || !is_kv_or_state_kind(rec.kind)) continue;
      const auto pit = prev_pool_by_tid.find(sp.object);
      if (pit == prev_pool_by_tid.end()) continue;  // was fixed-VA (stays fixed-VA) or newly acquired
      const auto nit = next_pool_by_tid.find(sp.object);
      const bool same_slot = (nit != next_pool_by_tid.end() && nit->second.offset == pit->second.offset &&
                              nit->second.bytes >= pit->second.bytes);
      if (!same_slot && pit->second.bytes > 0) {
        relocated_persistent.push_back({sp.object, 0, std::min(sp.bytes, pit->second.bytes), 0});
      }
    }
    if (!relocated_persistent.empty()) {
      cudaStream_t reloc_st = nullptr;
      try {
        for (const auto& rp : relocated_persistent) {
          if (!table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
          table_.ensure_host_backing_range(rp.object, 0, rp.bytes, &load_vmm_stats_);
          if (!reloc_st) CK(cudaStreamCreateWithFlags(&reloc_st, cudaStreamNonBlocking));
          const auto& rrec = table_.get(rp.object);
          copy_d2h_host_aware(rrec.host_ptr(), rrec.host_tier, table_.current_device_ptr(rp.object, 0, rp.bytes),
                              rp.bytes, reloc_st);
          table_.add_host_valid_range(rp.object, 0, rp.bytes);
        }
        if (reloc_st) {
          CK(cudaStreamSynchronize(reloc_st));
          CK(cudaStreamDestroy(reloc_st));
        }
      } catch (...) {
        if (reloc_st) (void)cudaStreamDestroy(reloc_st);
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
      table_.clear_all_resident_pool_bindings();
      if (!next_shared_pool_enabled && plan->phase == 1u && needed_arena_bytes == 0 && prev_arena_mapped > 0) {
        table_.unmap_stream_arena_tail(0, &load_vmm_stats_);
      } else if (simulate_pools && arena_mapped_target > prev_arena_mapped) {
        table_.ensure_stream_arena(arena_mapped_target, &load_vmm_stats_);
      } else if (simulate_pools && arena_mapped_target < prev_arena_mapped) {
        table_.unmap_stream_arena_tail(arena_mapped_target, &load_vmm_stats_);
      }
      for (const auto& acq : to_acquire) {
        table_.acquire_device_range(acq.object, acq.offset, acq.bytes, &load_vmm_stats_);
        rollback_acquired.push_back(acq);
      }
      for (const auto& slot : next_pool_slots) {
        table_.bind_resident_pool_range(slot.tid, slot.offset, slot.bytes);
      }
      if (!relocated_persistent.empty()) {
        cudaStream_t restore_st = nullptr;
        try {
          for (const auto& rp : relocated_persistent) {
            if (!table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
            const auto& rrec = table_.get(rp.object);
            if (!rrec.host_ptr()) continue;
            if (!restore_st) CK(cudaStreamCreateWithFlags(&restore_st, cudaStreamNonBlocking));
            copy_h2d_host_aware(table_.current_device_ptr(rp.object, 0, rp.bytes), rrec.host_ptr(), rrec.host_tier,
                                rp.bytes, restore_st);
          }
          if (restore_st) {
            CK(cudaStreamSynchronize(restore_st));
            CK(cudaStreamDestroy(restore_st));
          }
        } catch (...) {
          if (restore_st) (void)cudaStreamDestroy(restore_st);
          throw;
        }
      }
    } catch (...) {
      table_.clear_all_resident_pool_bindings();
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
      for (const auto& prev : prev_pool_bindings) {
        try {
          table_.bind_resident_pool_range(prev.tid, prev.offset, prev.bytes);
        } catch (...) {
        }
      }
      throw;
    }
  }

  // Commit translated plan.
  const uint32_t prev_plan_phase = plan_phase_;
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
  if (!keep_resident_holds) {
    std::unordered_map<int, size_t> prev_fixed_draft_bytes;
    for (const auto& sp : fixed_resident_holds_) {
      if (sp.object >= 0 && table_.get(sp.object).kind == ObjectClass::kv_draft) {
        prev_fixed_draft_bytes[sp.object] = sp.bytes;
      }
    }
    const auto prev_host_read_tids = std::move(host_read_tids_);
    host_read_tids_ = std::move(next_host_read_tids);

    resident_holds_ = std::move(planned_resident_holds);
    fixed_resident_holds_ = std::move(planned_fixed_holds);
    shared_phase_pool_enabled_ = next_shared_pool_enabled;
    decode_pool_layout_ = std::move(next_decode_layout);
    decode_pool_end_bytes_ = next_decode_pool_end;
    prefill_pool_end_bytes_ = next_prefill_pool_end;

    const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
    if (cur_va != pool_valid_va_base_) {
      pool_valid_contents_.clear();
      pool_valid_va_base_ = cur_va;
    }
    if (plan->phase == 0u) {
      // Prefill streaming arena clobbers [0, needed_arena_bytes), and any resident pool slot in next_pool_slots
      // clobbers only OTHER objects whose previous pool span overlaps that slot. Any object staying at its exact
      // same (offset, bytes) in next_pool_slots (e.g., high-zone or stay-at-R_home reuse) survives untouched.
      for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
        const size_t lo = it->second.offset;
        const size_t hi = lo + it->second.bytes;
        bool clobbered = (lo < needed_arena_bytes);
        if (!clobbered) {
          for (const PoolSlot& slot : next_pool_slots) {
            const size_t slo = slot.offset;
            const size_t shi = slo + slot.bytes;
            if (hi <= slo || lo >= shi) continue;
            if (slot.tid != it->first || slo != lo || slot.bytes != it->second.bytes) {
              clobbered = true;
              break;
            }
          }
        }
        if (clobbered)
          it = pool_valid_contents_.erase(it);
        else
          ++it;
      }
    } else if (plan->phase == 1u) {
      // Keep only decode pool entries whose (offset, bytes) still match decode_pool_layout_.
      for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
        const auto dit = decode_pool_layout_.find(it->first);
        if (dit == decode_pool_layout_.end() || dit->second.offset != it->second.offset ||
            dit->second.bytes != it->second.bytes) {
          it = pool_valid_contents_.erase(it);
        } else {
          ++it;
        }
      }
    }

    // Bump kv_draft_epoch_ for any ObjectClass::kv_draft whose backing changed, was clobbered, or went inactive
    // so sync_paged_kv_pointers lazily rematerializes stale/clobbered Strata buffers on next activation.
    std::unordered_map<int, size_t> cur_fixed_draft_bytes;
    for (const auto& sp : fixed_resident_holds_) {
      if (sp.object >= 0 && table_.get(sp.object).kind == ObjectClass::kv_draft) {
        cur_fixed_draft_bytes[sp.object] = sp.bytes;
      }
    }
    for (size_t i = 0; i < table_.size(); ++i) {
      const int tid = int(i);
      const auto& rec = table_.get(tid);
      if (rec.kind != ObjectClass::kv_draft) continue;
      const bool kept_fixed =
          cur_fixed_draft_bytes.count(tid) != 0 && prev_fixed_draft_bytes.count(tid) != 0 &&
          cur_fixed_draft_bytes[tid] == prev_fixed_draft_bytes[tid];
      const bool kept_pool = rec.is_pool_resident() && pool_valid_contents_.count(tid) != 0;
      const bool kept_host = host_read_tids_.count(tid) != 0 && prev_host_read_tids.count(tid) != 0;
      if (!kept_fixed && !kept_pool && !kept_host) {
        kv_draft_epoch_[tid] = next_kv_draft_epoch_++;
      }
    }
  }
  if (plan->phase == 1u) {
    decode_resident_specs_ = resident_holds_;
    decode_resident_tids_.clear();
    last_decode_resident_holds_.clear();
    for (const auto& p : resident_holds_) {
      if (p.object < 0 || p.bytes == 0) continue;
      decode_resident_tids_.insert(p.object);
      if (is_weight_class(table_.get(p.object).kind)) {
        last_decode_resident_holds_.push_back(p);
      }
    }
  }

  // Prewarm to the simulated peaks (phase 4a already refused any peak over a pool cap, so this never silently
  // under-caps). When Class 5 (row_result) is active OR the shared phase pool manages workspace on a linear-residual
  // model (no unmigrated banked row buffers outside PagedRuntime), keep decode's created device granules warm in
  // dev_pool_ across prefill (phase 0) instead of releasing handles before prefill and cuMemCreate-ing them right back.
  const bool rows_paged = (active_classes_mask_ & object_class_bit(ObjectClass::row_result)) != 0u;
  const bool keep_warm_in_prefill = rows_paged || (ws_active && next_shared_pool_enabled);
  if (simulate_pools) {
    if (peak_dev_bytes > dev_pool_.created_bytes()) {
      dev_pool_.prewarm(peak_dev_bytes);
    } else if (dev_pool_.created_bytes() > peak_dev_bytes && (plan->phase != 0u || !keep_warm_in_prefill)) {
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
    if ((plan->phase == 0u &&
         (non_pers_host_peak == 0 ||
          (table_.host_scratch_arena_mapped_bytes() > 0 &&
           weight_pinned_bytes + pers_host_total + table_.host_scratch_arena_mapped_bytes() >
               host_pool_cap_after_stage))) ||
        (plan->phase == 1u && table_.host_scratch_arena_mapped_bytes() > 0 &&
         weight_pinned_bytes + pers_host_total + table_.host_scratch_arena_mapped_bytes() >
             host_pool_cap_after_stage)) {
      table_.release_host_scratch_arena(nullptr);
    }
    // Pre-allocate the contiguous pinned staging ring BEFORE growing host_pool_ (and trim any excess unlent host
    // granules first) so large cudaHostAlloc calls never fail due to transient host_pool_ + old stage_buf_ overlap.
    try {
      if (plan->phase == 0u && sim_stage_ring_bytes > 0) {
        if (host_pool_.created_bytes() > host_pool_cap_after_stage) {
          const size_t lent = host_pool_.lent_bytes();
          host_pool_.trim(host_pool_cap_after_stage > lent ? (host_pool_cap_after_stage - lent) : 0);
        }
        executor_.preallocate_stage_ring(lists_);
      }
      const size_t desired_pool =
          std::max(host_prewarm_bytes, weight_pinned_bytes + pers_host_total + non_pers_host_peak);
      const size_t prewarm_target = std::min(desired_pool, host_pool_cap_after_stage);
      if (prewarm_target > host_pool_.created_bytes()) host_pool_.prewarm(prewarm_target);
      // Ensure full GPU+CPU accessible pinned host backing for every Keep::host_read KV/draft/state object so decode
      // kernels can read and append tokens directly over PCIe without faults, and mark exact KV host-valid so
      // continuation prefills pull newly decoded tokens seamlessly.
      for (int tid : next_host_read_kv_tids) {
        const auto& rec = table_.get(tid);
        if (!rec.external_host && rec.logical_bytes > 0) {
          if (rec.host_tier == HostTier::pageable) {
            table_.retier_host_backing(tid, HostTier::pinned, &load_vmm_stats_);
          }
          table_.ensure_host_backing_range(tid, 0, rec.logical_bytes, HostTier::pinned, &load_vmm_stats_);
          if (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) {
            table_.add_host_valid_range(tid, 0, rec.logical_bytes);
          }
        }
      }
      if (plan->phase == 0u) {
        for (const auto& [tid, max_end] : non_pers_max_wb) table_.set_host_scratch_hint(tid, max_end);
        // Pre-map the pinned host scratch arena once for non-persistent write-back objects (row_result) so per-step
        // write_back / release_host perform zero WDDM cuMemMap/cuMemSetAccess/cuMemUnmap calls during the pass.
        if (non_pers_host_peak > 0 && weight_pinned_bytes + pers_host_total < host_pool_cap_after_stage) {
          const size_t scratch_target =
              std::min(non_pers_host_peak, host_pool_cap_after_stage - (weight_pinned_bytes + pers_host_total));
          if (scratch_target > 0) table_.ensure_host_scratch_arena(scratch_target, nullptr);
        }
        // Pre-map persistent KV/ShortConv write-back ranges once at plan publish (zero host VMM in end_step).
        for (const auto& [tid, max_end] : pers_max_wb) {
          if (max_end > 0) table_.ensure_host_backing_range(tid, 0, max_end, nullptr);
        }
      }
    } catch (...) {
      // Release transient pinned allocations on failure so callers falling back to decode R_home start clean.
      try {
        table_.release_host_scratch_arena(nullptr);
      } catch (...) {
      }
      try {
        executor_.release_stage_ring();
      } catch (...) {
      }
      try {
        host_pool_.trim(0);
      } catch (...) {
      }
      throw;
    }
  }
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
