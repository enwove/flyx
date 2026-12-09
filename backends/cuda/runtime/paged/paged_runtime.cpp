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
      host_pool_(/*host=*/true, dev_pool_.device(), std::numeric_limits<size_t>::max(), std::move(on_host_bytes)),
      table_(dev_pool_, host_pool_, register_audit),
      executor_(table_),
      active_classes_mask_(active_classes_mask) {
  probe_vmm_cost();
}

PagedRuntime::~PagedRuntime() {
  // Drain every stream owned by the executor BEFORE unmapping any VMM VA ranges (F-04).
  executor_.drain();
  retire_resident_holds();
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
      throw std::out_of_range("paged PagedRuntime: workspace need (" + std::to_string(rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(workspace_va_bytes_) + " B)");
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

void PagedRuntime::load_plan(const flyx_resource_plan* plan) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::load_plan: cannot replace plan while a pass is active");
  }
  if (!plan) {
    retire_resident_holds();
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
  if (plan->n_pieces > 0 && !plan->pieces) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pieces array");
  }

  // Report live GPU measured VMM costs back to core if requested.
  if (plan->out_vmm_cost) {
    *plan->out_vmm_cost = vmm_cost_;
  }

  // Phase 1: validate every object and step header BEFORE mutating ObjectTable or active lists.
  const size_t gran = dev_pool_.granule();
  std::unordered_set<uint64_t> seen_keys;
  seen_keys.reserve(plan->n_objects);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    if (fo.kind < 0 || fo.kind > kMaxObjectClass) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range ObjectClass " +
                                  std::to_string(fo.kind));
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
  if (workspace_id_ >= 0 && plan->max_workspace_bytes > 0) {
    const size_t ws_rounded = vmm::round_up(size_t(plan->max_workspace_bytes), gran);
    if (ws_rounded > workspace_va_bytes_) {
      throw std::out_of_range("paged PagedRuntime::load_plan: workspace need (" + std::to_string(ws_rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(workspace_va_bytes_) + " B)");
    }
  }

  // Phase 2: bind/register objects into ObjectTable (reusing fixed VAs for existing keys).
  std::vector<int> next_manifest_to_table(plan->n_objects, -1);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const auto kind = static_cast<ObjectClass>(fo.kind);
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    auto it = key_to_id_.find(key);
    int tid = -1;
    if (it == key_to_id_.end()) {
      ObjectDesc d;
      d.name = fo.name ? fo.name : "";
      d.kind = kind;
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.key = key;
      d.slices = std::max<int>(fo.slices, 1);
      d.persistent = fo.persistent != 0;
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table_.add_object(d);
      key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      table_.set_logical_bytes(tid, size_t(fo.bytes));
    }
    if (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size()) {
      next_manifest_to_table[size_t(fo.id)] = tid;
    } else {
      next_manifest_to_table[i] = tid;
    }
  }

  if (plan->max_workspace_bytes > 0) {
    ensure_workspace_va(size_t(plan->max_workspace_bytes));
  }

  // Phase 3: validate and translate every piece into next_lists before swapping lists_.
  auto translate = [&](const flyx_res_piece& fp) -> StepPiece {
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
    return sp;
  };

  StepLists next_lists;
  next_lists.workspace_object = workspace_id_;
  next_lists.pull_ahead = pull_ahead;
  next_lists.pull_before_first.reserve(plan->n_pull_before_first);
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    next_lists.pull_before_first.push_back(translate(plan->pull_before_first[i]));
  }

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
    auto copy_range = [&](uint32_t off, uint32_t cnt, std::vector<StepPiece>* dst) {
      if (cnt == 0) return;
      if (uint64_t(off) + uint64_t(cnt) > plan->n_pieces) {
        throw std::out_of_range("paged PagedRuntime::load_plan: piece range out of bounds");
      }
      dst->reserve(cnt);
      for (uint32_t k = 0; k < cnt; ++k) dst->push_back(translate(plan->pieces[off + k]));
    };
    copy_range(fs.pull_offset, fs.pull_count, &e.pull_for_next);
    copy_range(fs.alloc_offset, fs.alloc_count, &e.allocate);
    copy_range(fs.write_back_offset, fs.write_back_count, &e.write_back);
    copy_range(fs.release_offset, fs.release_count, &e.release);

    // Reject release overlapping pull_for_next on the same object & granule range.
    for (const auto& r : e.release) {
      if (r.bytes == 0) continue;
      const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0 || p.object != r.object) continue;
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
  auto is_active = [&](int tid) -> bool {
    if (tid < 0) return false;
    return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
  };
  const bool simulate_pools = active_classes_mask_ != 0 && plan->phase != 2u;
  const bool keep_resident_holds = plan->phase == 2u;
  std::vector<StepPiece> next_resident;
  if (!keep_resident_holds && simulate_pools) {
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid >= 0 && is_active(tid)) next_resident.push_back({tid, 0, size_t(fo.bytes), 0});
    }
  }

  // Phase 4a: simulate the device peak (resident pins included, live at every step) and the pinned-host write-back
  // footprint for the active classes, and refuse the plan here if either exceeds its pool cap. The caps are the
  // VRAM / pinned-RAM budgets the caller configured; a plan over budget fails at load naming the peak, the step it
  // occurs at, and the shortfall, instead of loading and throwing mid-pass.
  size_t peak_dev_bytes = 0;
  size_t host_prewarm_bytes = 0;
  if (simulate_pools) {
    size_t cur_dev_bytes = 0;
    int peak_step = 0;
    std::unordered_map<int, std::vector<uint32_t>> sim_refs;
    auto sim_add = [&](const StepPiece& p) {
      if (p.bytes == 0 || !is_active(p.object)) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (refs.size() < g1) refs.resize(g1, 0);
      for (size_t g = g0; g < g1; ++g) {
        if (refs[g]++ == 0) cur_dev_bytes += gran;
      }
    };
    auto sim_sub = [&](const StepPiece& p) {
      if (p.bytes == 0 || !is_active(p.object)) return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      for (size_t g = g0; g < g1 && g < refs.size(); ++g) {
        if (refs[g] > 0 && --refs[g] == 0) cur_dev_bytes -= gran;
      }
    };
    auto consider_peak = [&](int step) {
      if (cur_dev_bytes > peak_dev_bytes) {
        peak_dev_bytes = cur_dev_bytes;
        peak_step = step;
      }
    };
    for (const auto& p : next_resident) sim_add(p);
    for (const auto& p : next_lists.pull_before_first) sim_add(p);
    consider_peak(0);
    std::unordered_map<int, size_t> host_need_by_obj;
    size_t host_total = 0;
    int host_exceed_step = -1;
    size_t cur_ws_bytes = 0;
    const bool ws_active = (active_classes_mask_ & object_class_bit(ObjectClass::workspace)) != 0;
    for (size_t si = 0; si < next_lists.steps.size(); ++si) {
      const auto& st = next_lists.steps[si];
      if (ws_active) cur_ws_bytes = vmm::round_up(st.workspace_bytes, gran);
      for (const auto& p : st.allocate) sim_add(p);
      for (const auto& p : st.pull_for_next) sim_add(p);
      {
        const size_t saved = peak_dev_bytes;
        const size_t total = cur_dev_bytes + cur_ws_bytes;
        if (total > saved) {
          peak_dev_bytes = total;
          peak_step = int(si);
        }
      }
      for (const auto& p : st.write_back) {
        if (p.bytes == 0 || !is_active(p.object)) continue;
        const auto& rec = table_.get(p.object);
        if (!rec.external_host) {
          const size_t need = vmm::round_up(p.offset + p.bytes, gran);
          size_t& slot = host_need_by_obj[p.object];
          if (need > slot) {
            host_total += need - slot;
            slot = need;
          }
        }
      }
      if (host_exceed_step < 0 && host_pool_.cap_bytes() < std::numeric_limits<size_t>::max() &&
          host_total > host_pool_.cap_bytes()) {
        host_exceed_step = int(si);
      }
      for (const auto& p : st.release) sim_sub(p);
    }
    host_prewarm_bytes = host_total;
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
    if (host_cap < std::numeric_limits<size_t>::max() && host_prewarm_bytes > host_cap) {
      const int step = host_exceed_step >= 0 ? host_exceed_step : int(next_lists.steps.size()) - 1;
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pinned-host peak (" +
                              std::to_string(host_prewarm_bytes) + " B at step " + std::to_string(step) +
                              ") exceeds host pool cap (" + std::to_string(host_cap) + " B) by " +
                              std::to_string(host_prewarm_bytes - host_cap) +
                              " B; the cap is the pinned-RAM budget for write-back backing, so raise it or shrink "
                              "the plan's write-back footprint");
    }
  }

  // Commit translated plan.
  manifest_to_table_.swap(next_manifest_to_table);
  lists_ = std::move(next_lists);
  pull_ahead_ = pull_ahead;
  peak_bytes_ = plan->peak_bytes;
  plan_rows_ = plan->rows;
  plan_sub_rows_ = plan->sub_rows;
  plan_order_ = plan->order;
  has_plan_ = true;

  // Phase 4b (after commit): pin the new resident set and prewarm the pools to the simulated peaks. Phase 2
  // (load VA reservation) skips both.
  if (!keep_resident_holds) {
    auto same_piece = [](const StepPiece& a, const StepPiece& b) {
      return a.object == b.object && a.offset == b.offset && a.bytes == b.bytes;
    };
    // Retire pins the new plan no longer holds; keep (don't remap) pins it still holds at the same size, so a
    // re-publish of the same resident set does not discard the pinned contents. A pin whose size changed is
    // retired and re-acquired whole.
    std::vector<StepPiece> kept;
    for (const auto& old : resident_holds_) {
      bool still = false;
      for (const auto& np : next_resident) still = still || same_piece(old, np);
      if (still) {
        kept.push_back(old);
      } else {
        try {
          table_.release_device_range(old.object, old.offset, old.bytes, nullptr);
        } catch (...) {
          kept.push_back(old);  // still pinned; retry the retirement on the next load
        }
      }
    }
    resident_holds_ = kept;
    std::vector<StepPiece> newly;
    try {
      for (const auto& piece : next_resident) {
        bool held = false;
        for (const auto& h : resident_holds_) held = held || same_piece(h, piece);
        if (held) continue;
        table_.acquire_device_range(piece.object, piece.offset, piece.bytes, nullptr);
        newly.push_back(piece);
        resident_holds_.push_back(piece);
      }
    } catch (...) {
      for (auto it = newly.rbegin(); it != newly.rend(); ++it) {
        try {
          table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      resident_holds_ = kept;
      throw;
    }
  }

  // Prewarm to the simulated peaks (phase 4a already refused any peak over a pool cap, so this never silently
  // under-caps). Serving then makes zero cuMemCreate calls for the active classes.
  if (simulate_pools) {
    if (peak_dev_bytes > dev_pool_.created_bytes()) dev_pool_.prewarm(peak_dev_bytes);
    if (host_prewarm_bytes > host_pool_.created_bytes()) host_pool_.prewarm(host_prewarm_bytes);
  }
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
