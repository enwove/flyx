// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <system_error>
#include <thread>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "ops/activation/ref.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {
namespace {
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
void relax() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}
}  // namespace

HybridPool::HybridPool(int threads, CpuIsa isa) : isa_(isa) {
  const int n =
      threads > 0 ? std::min(threads, 64) : std::clamp(cpu_pool_threads(nullptr) - 1, 1, kDefaultMaxThreads);
  worker_scratch_.resize(size_t(n));
  workers_.reserve(size_t(n));
  try {
    for (int i = 0; i < n; ++i) {
      if (i == fail_worker_for_test.load(std::memory_order_relaxed))
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "a hybrid worker");
      workers_.emplace_back([this, i] { work(i); });
    }
  } catch (...) {
    stop_workers();  // else the started threads' destructors, still joinable, would terminate the process
    throw;
  }
}

void HybridPool::work(int index) {
  uint64_t seen = 0;  // a helper's: the last visit it woke for
  uint32_t spins = 0;
  int64_t cached_now = 0;
  // Amortize steady_clock::now() (QueryPerformanceCounter on Windows) to 1-in-64 spin ticks, while honoring an
  // immediate awake_until_ == 0 (quiesce / cold start) on the very next iteration.
  auto stay_awake = [&]() {
    if (paused_.load(std::memory_order_relaxed)) return false;
    const int64_t until = awake_until_.load(std::memory_order_relaxed);
    if (until <= 0) return false;
    if ((spins++ & 63u) == 0) cached_now = now_ns();
    return cached_now < until;
  };
  while (!stop_.load(std::memory_order_relaxed)) {
    if (take_chunk(index)) {
      spins = 0;
      continue;
    }
    if (index == 0) {
      // One worker, the lead, watches the doorbells (the GPU writes them into host memory: nothing wakes a
      // sleeper) and starts the visits, so the boxes' lock is not contended.
      if (lead()) {
        spins = 0;
        continue;
      }
      if (stay_awake()) {
        relax();
        continue;
      }
      std::unique_lock lock(sleep_mu_);
      ++sleeping_;
      sleep_cv_.wait_for(lock, std::chrono::milliseconds(200),
                         [&] { return stop_.load() || now_ns() < awake_until_.load(); });
      --sleeping_;
      spins = 0;
      continue;
    }
    // Keep helpers spinning on cursor_ while a decode round is active (within awake_until_) so the 48 sub-100us
    // layer visits do not pay 96 OS scheduler condition_variable wakes per round (~3-5 ms on Windows). Once idle past
    // awake_until_ (50 ms), helpers block on visit_cv_ with zero CPU burn.
    if (stay_awake()) {
      relax();
      continue;
    }
    std::unique_lock lock(visit_mu_);
    helpers_waiting_.fetch_add(1, std::memory_order_seq_cst);
    visit_cv_.wait_for(lock, std::chrono::milliseconds(200), [&] {
      return stop_.load(std::memory_order_relaxed) || visits_started_ != seen ||
             now_ns() < awake_until_.load(std::memory_order_acquire);
    });
    helpers_waiting_.fetch_sub(1, std::memory_order_relaxed);
    seen = visits_started_;
    spins = 0;
  }
}

HybridPool::~HybridPool() {
  stop_workers();
  clear_q4k_panels();
}

void HybridPool::stop_workers() noexcept {
  stop_ = true;
  {
    std::lock_guard lock(sleep_mu_);
  }
  sleep_cv_.notify_all();
  {
    std::lock_guard lock(visit_mu_);
  }
  visit_cv_.notify_all();
  for (auto& t : workers_)
    if (t.joinable()) t.join();
}

bool HybridPool::reserve_scratch(const HybridScratchShape& s) noexcept {
  if (s.max_K < 0 || (s.max_K > 0 && (s.max_K & 31)) || s.max_down_I < 0 || (s.max_down_I > 0 && (s.max_down_I & 31)) ||
      s.worker_K < 0)
    return false;
  const size_t in_f32_need = s.max_K > 0 && s.need_f32 ? size_t(kHybridMaxRows) * size_t(s.max_K) : 0;
  const size_t in_q8_need = s.max_K > 0 && s.need_q8 ? size_t(kHybridMaxRows) * size_t(s.max_K / 32) : 0;
  const size_t in_q8_cu_need =
      s.max_K >= 256 && s.need_q8 ? size_t(kHybridMaxRows) * size_t(s.max_K / 256) : 0;
  const size_t gu_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(2) * size_t(s.max_down_I) : 0;
  const size_t act_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(s.max_down_I) : 0;
  const size_t q8_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(s.max_down_I / 32) : 0;
  const size_t q8_cu_need =
      s.need_down_q4k && s.max_down_I >= 256 ? size_t(kHybridMaxPairs) * size_t(s.max_down_I / 256) : 0;
  const size_t worker_need = s.worker_K > 0 ? cold_split_scratch_bytes(s.worker_K) : 0;
  std::lock_guard lock(lead_mu_);
  wait_current();
  try {
    if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
    for (auto& v : visits_) {
      if (v.in_float.size() < in_f32_need) v.in_float.resize(in_f32_need);
      if (v.in_q8.size() < in_q8_need) v.in_q8.resize(in_q8_need);
      if (v.in_q8_cuda.size() < in_q8_cu_need) v.in_q8_cuda.resize(in_q8_cu_need);
      if (v.gu_scratch.size() < gu_need) v.gu_scratch.resize(gu_need);
      if (v.act_float.size() < act_need) v.act_float.resize(act_need);
      if (v.act_q8.size() < q8_need) v.act_q8.resize(q8_need);
      if (v.act_q8_cuda.size() < q8_cu_need) v.act_q8_cuda.resize(q8_cu_need);
    }
    if (worker_need > 0) {
      for (auto& ws : worker_scratch_)
        if (ws.size() < worker_need) ws.resize(worker_need);
    }
  } catch (const std::bad_alloc&) {
    if (s.max_down_I > 0) {
      for (auto& v : visits_) {
        v.gu_scratch.clear();
        v.gu_scratch.shrink_to_fit();
        v.act_float.clear();
        v.act_float.shrink_to_fit();
        v.act_q8.clear();
        v.act_q8.shrink_to_fit();
        v.act_q8_cuda.clear();
        v.act_q8_cuda.shrink_to_fit();
      }
    }
    return false;
  }
  return true;
}

bool HybridPool::reserve_whole(int max_I) noexcept {
  if (max_I <= 0 || (max_I & 31)) return false;
  HybridScratchShape s;
  s.max_down_I = max_I;
  return reserve_scratch(s);
}

size_t HybridPool::scratch_bytes() const {
  size_t total = 0;
  for (const auto& v : visits_) {
    total += v.gu_scratch.size() * sizeof(float) + v.act_float.size() * sizeof(float) +
             v.act_q8.size() * sizeof(ColdQ8) + v.act_q8_cuda.size() * sizeof(Q8CudaSB) +
             v.in_float.size() * sizeof(float) + v.in_q8.size() * sizeof(ColdQ8) +
             v.in_q8_cuda.size() * sizeof(Q8CudaSB);
  }
  for (const auto& ws : worker_scratch_) total += ws.size();
  return total;
}

void HybridPool::insert_plane_locked(Plane&& plane) {
  const uintptr_t p_base = reinterpret_cast<uintptr_t>(plane.base);
  const auto it = std::lower_bound(planes_.begin(), planes_.end(), p_base, [](const Plane& p, uintptr_t a) {
    return reinterpret_cast<uintptr_t>(p.base) < a;
  });
  if (it != planes_.begin()) {
    const Plane& prev = *(it - 1);
    if (reinterpret_cast<uintptr_t>(prev.base) + prev.bytes > p_base) planes_disjoint_ = false;
  }
  if (it != planes_.end()) {
    if (p_base + plane.bytes > reinterpret_cast<uintptr_t>(it->base)) planes_disjoint_ = false;
  }
  planes_.insert(it, std::move(plane));
}

bool HybridPool::readable_locked(const void* at, size_t bytes) const noexcept {
  if (!bytes) return true;
  if (!at || planes_.empty()) return false;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(at);
  auto check_plane = [&](const Plane& p) -> int {
    const uintptr_t p_base = reinterpret_cast<uintptr_t>(p.base);
    if (addr < p_base) return -1;
    const size_t off = size_t(addr - p_base);
    if (off >= p.bytes) return -1;
    if (bytes > p.bytes - off) return 0;
    if (p.all_readable) return 1;
    const size_t first = off / p.granule;
    const size_t last = (off + bytes - 1) / p.granule;
    for (size_t i = first; i <= last; ++i)
      if (!p.readable[i]) return 0;
    return 1;
  };
  if (planes_disjoint_) {
    if (planes_.size() > 8) {
      const auto it = std::upper_bound(planes_.begin(), planes_.end(), addr, [](uintptr_t a, const Plane& p) {
        return a < reinterpret_cast<uintptr_t>(p.base);
      });
      return it != planes_.begin() && check_plane(*(it - 1)) == 1;
    }
    for (const auto& p : planes_) {
      const int r = check_plane(p);
      if (r >= 0) return r == 1;
    }
    return false;
  }
  for (const auto& p : planes_) {
    if (check_plane(p) == 1) return true;
  }
  return false;
}

void HybridPool::add_plane(const uint8_t* base, size_t pages, size_t granule) {
  if (!base || pages == 0 || granule == 0) return;
  if (pages > std::numeric_limits<size_t>::max() / granule) return;
  const size_t bytes = pages * granule;
  if (bytes > std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(base)) return;
  std::lock_guard lock(planes_mu_);
  insert_plane_locked({base, bytes, pages, granule, false, std::vector<uint8_t>(pages, 0)});
}

void HybridPool::set_readable(const uint8_t* base, size_t page, bool readable) {
  std::lock_guard lock(planes_mu_);
  for (auto& p : planes_)
    if (!p.all_readable && p.base == base && page < p.pages) p.readable[page] = readable ? 1 : 0;
}

void HybridPool::clear_planes() {
  std::lock_guard lock(planes_mu_);
  planes_.clear();
  planes_disjoint_ = true;
}

void HybridPool::register_readable_slab(const uint8_t* base, size_t bytes) {
  if (!base || bytes == 0) return;
  if (bytes > std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(base)) return;
  std::lock_guard lock(planes_mu_);
  insert_plane_locked({base, bytes, 0, 0, true, {}});
}

bool HybridPool::readable(const void* at, size_t bytes) {
  if (!bytes) return true;
  std::lock_guard lock(planes_mu_);
  return readable_locked(at, bytes);
}

void HybridPool::update_panel_bytes_locked(size_t new_total) noexcept {
  const size_t prev = panel_bytes_.exchange(new_total, std::memory_order_acq_rel);
  panel_count_.store(q4k_panels_.size(), std::memory_order_release);
  if (new_total != prev && panel_bytes_cb_) {
    const int64_t delta =
        new_total >= prev ? int64_t(new_total - prev) : -int64_t(prev - new_total);
    try {
      panel_bytes_cb_(delta);
    } catch (...) {
    }
  }
}

const Q4KPanelMatrix* HybridPool::find_q4k_panel_locked(uint64_t payload, uint64_t scales, int rows,
                                                        int cols) const noexcept {
  const Q4KPanelKey key{uintptr_t(payload), uintptr_t(scales)};
  const auto it = q4k_panels_.find(key);
  if (it == q4k_panels_.end() || !it->second) return nullptr;
  const Q4KPanelMatrix& m = it->second->mat;
  return (m.rows == rows && m.cols == cols && m.panels != nullptr) ? &m : nullptr;
}

Q4KPanelIsa HybridPool::active_q4k_isa() const noexcept {
  const auto ov = static_cast<Q4KPanelIsa>(q4k_isa_override_.load(std::memory_order_acquire));
  return ov == Q4KPanelIsa::auto_best ? q4k_panel_isa_from_cpu_isa(isa_) : q4k_panel_resolve_isa(ov);
}

void HybridPool::set_panel_bytes_callback(std::function<void(int64_t)> cb) {
  std::lock_guard lock(lead_mu_);
  wait_current();
  const size_t cur = panel_bytes_.load(std::memory_order_acquire);
  if (panel_bytes_cb_ && cur > 0) {
    try {
      panel_bytes_cb_(-int64_t(cur));
    } catch (...) {
    }
  }
  panel_bytes_cb_ = std::move(cb);
  if (panel_bytes_cb_ && cur > 0) {
    try {
      panel_bytes_cb_(int64_t(cur));
    } catch (...) {
    }
  }
}

bool HybridPool::register_q4k_panel(const Q4KPanelDesc& desc) noexcept {
  if (!desc.payload || desc.rows <= 0 || desc.cols <= 0 || (desc.cols % 256) != 0) return false;
  const size_t p_stride = desc.payload_stride ? desc.payload_stride : cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, desc.cols);
  const size_t s_stride =
      desc.scales ? (desc.scale_stride ? desc.scale_stride : cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, desc.cols)) : 0;
  std::lock_guard lock(lead_mu_);
  wait_current();
  const Q4KPanelKey key{reinterpret_cast<uintptr_t>(desc.payload), reinterpret_cast<uintptr_t>(desc.scales)};
  if (const auto it = q4k_panels_.find(key);
      it != q4k_panels_.end() && it->second && it->second->tag == desc.tag && it->second->mat.rows == desc.rows &&
      it->second->mat.cols == desc.cols) {
    return true;
  }
  try {
    auto entry = std::make_unique<Q4KPanelEntry>();
    entry->tag = desc.tag;
    entry->mat = repack_q4k_panels_split(desc.payload, p_stride, desc.scales, s_stride, desc.rows, desc.cols, nullptr);
    size_t live = panel_bytes_.load(std::memory_order_acquire);
    if (const auto it = q4k_panels_.find(key); it != q4k_panels_.end() && it->second) {
      live -= it->second->mat.storage_bytes();
    }
    live += entry->mat.storage_bytes();
    q4k_panels_[key] = std::move(entry);
    update_panel_bytes_locked(live);
    return true;
  } catch (...) {
    return false;
  }
}

bool HybridPool::sync_q4k_panels(const std::vector<Q4KPanelDesc>& descs) noexcept {
  std::lock_guard lock(lead_mu_);
  wait_current();
  try {
    std::unordered_map<Q4KPanelKey, size_t, Q4KPanelKeyHash> wanted;
    wanted.reserve(descs.size());
    for (size_t i = 0; i < descs.size(); ++i) {
      const Q4KPanelDesc& d = descs[i];
      if (!d.payload || d.rows <= 0 || d.cols <= 0 || (d.cols % 256) != 0) continue;
      wanted[Q4KPanelKey{reinterpret_cast<uintptr_t>(d.payload), reinterpret_cast<uintptr_t>(d.scales)}] = i;
    }

    size_t live = panel_bytes_.load(std::memory_order_acquire);
    for (auto it = q4k_panels_.begin(); it != q4k_panels_.end();) {
      const auto w = wanted.find(it->first);
      bool keep = false;
      if (w != wanted.end() && it->second) {
        const Q4KPanelDesc& d = descs[w->second];
        keep = (it->second->tag == d.tag && it->second->mat.rows == d.rows && it->second->mat.cols == d.cols);
      }
      if (!keep) {
        if (it->second) live -= it->second->mat.storage_bytes();
        it = q4k_panels_.erase(it);
      } else {
        ++it;
      }
    }
    // Release evicted bytes immediately so peak RAM does not overlap evicted and newly repacked panels.
    update_panel_bytes_locked(live);

    std::vector<size_t> to_pack;
    to_pack.reserve(wanted.size());
    for (const auto& [k, idx] : wanted) {
      if (q4k_panels_.find(k) == q4k_panels_.end()) to_pack.push_back(idx);
    }
    if (to_pack.empty()) return true;

    std::vector<std::unique_ptr<Q4KPanelEntry>> built(to_pack.size());
    std::atomic<bool> any_fail{false};
    const int n_threads = std::max(1, int(workers_.size()));
    auto pack_one = [&](size_t i, ColdPool* inner_pool) {
      const Q4KPanelDesc& d = descs[to_pack[i]];
      const size_t p_stride = d.payload_stride ? d.payload_stride : cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, d.cols);
      const size_t s_stride =
          d.scales ? (d.scale_stride ? d.scale_stride : cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, d.cols)) : 0;
      try {
        auto e = std::make_unique<Q4KPanelEntry>();
        e->tag = d.tag;
        e->mat = repack_q4k_panels_split(d.payload, p_stride, d.scales, s_stride, d.rows, d.cols, inner_pool);
        built[i] = std::move(e);
      } catch (...) {
        any_fail.store(true, std::memory_order_relaxed);
      }
    };
    if (n_threads > 1) {
      ColdPool repack_pool(n_threads, 200);
      if (to_pack.size() < size_t(n_threads)) {
        for (size_t i = 0; i < to_pack.size(); ++i) pack_one(i, &repack_pool);
      } else {
        repack_pool.run(int(to_pack.size()), [&](int idx) { pack_one(size_t(idx), nullptr); });
      }
    } else {
      for (size_t i = 0; i < to_pack.size(); ++i) pack_one(i, nullptr);
    }

    for (size_t i = 0; i < to_pack.size(); ++i) {
      if (!built[i]) continue;
      const Q4KPanelDesc& d = descs[to_pack[i]];
      const Q4KPanelKey key{reinterpret_cast<uintptr_t>(d.payload), reinterpret_cast<uintptr_t>(d.scales)};
      live += built[i]->mat.storage_bytes();
      q4k_panels_[key] = std::move(built[i]);
    }
    update_panel_bytes_locked(live);
    return !any_fail.load(std::memory_order_relaxed);
  } catch (...) {
    return false;
  }
}

void HybridPool::prune_unreadable_q4k_panels() noexcept {
  std::lock_guard lock(lead_mu_);
  wait_current();
  if (q4k_panels_.empty()) return;
  size_t live = panel_bytes_.load(std::memory_order_acquire);
  bool changed = false;
  {
    std::lock_guard planes_lock(planes_mu_);
    for (auto it = q4k_panels_.begin(); it != q4k_panels_.end();) {
      bool keep = false;
      if (it->second && it->second->mat.rows > 0 && it->second->mat.cols > 0) {
        const size_t p_bytes =
            size_t(it->second->mat.rows) * cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, it->second->mat.cols);
        const size_t s_bytes =
            it->first.scales
                ? size_t(it->second->mat.rows) * cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, it->second->mat.cols)
                : 0;
        keep = readable_locked(reinterpret_cast<const void*>(it->first.payload), p_bytes) &&
               (s_bytes == 0 || readable_locked(reinterpret_cast<const void*>(it->first.scales), s_bytes));
      }
      if (!keep) {
        if (it->second) live -= it->second->mat.storage_bytes();
        it = q4k_panels_.erase(it);
        changed = true;
      } else {
        ++it;
      }
    }
  }
  if (changed) update_panel_bytes_locked(live);
}

void HybridPool::clear_q4k_panels() noexcept {
  std::lock_guard lock(lead_mu_);
  wait_current();
  q4k_panels_.clear();
  update_panel_bytes_locked(0);
}

void HybridPool::wait_lead_poll_quiescent() const noexcept {
  // Pairs with worker 0's seq_cst store to lead_poll_epoch_ (odd) followed by seq_cst load of poll_snap_.
  const uint64_t ep = lead_poll_epoch_.load(std::memory_order_seq_cst);
  if ((ep & 1u) == 0) return;
  while (lead_poll_epoch_.load(std::memory_order_acquire) == ep) relax();
}

void HybridPool::add(HybridMailbox* box) {
  std::lock_guard lead(lead_mu_);
  const uint32_t bell = box->doorbell;
  const size_t new_count = boxes_.size() + 1;
  boxes_.reserve(new_count);
  if (active_snap_ && new_count <= active_snap_->capacity) {
    box->ticket = bell;  // nothing outstanding
    boxes_.push_back({box, bell});
    poll_snap_.store(nullptr, std::memory_order_seq_cst);
    wait_lead_poll_quiescent();
    active_snap_->items[new_count - 1].box = box;
    active_snap_->items[new_count - 1].seen.store(bell, std::memory_order_relaxed);
    active_snap_->count = new_count;
    poll_snap_.store(active_snap_.get(), std::memory_order_release);
    return;
  }
  const size_t new_cap = std::max<size_t>(new_count, active_snap_ ? active_snap_->capacity * 2 : 4);
  auto next = std::make_unique<PollSnap>();
  next->items = std::make_unique<PollBox[]>(new_cap);
  next->capacity = new_cap;
  next->count = new_count;
  for (size_t i = 0; i < boxes_.size(); ++i) {
    next->items[i].box = boxes_[i].box;
    next->items[i].seen.store(boxes_[i].seen, std::memory_order_relaxed);
  }
  next->items[new_count - 1].box = box;
  next->items[new_count - 1].seen.store(bell, std::memory_order_relaxed);
  box->ticket = bell;  // nothing outstanding
  boxes_.push_back({box, bell});
  poll_snap_.store(next.get(), std::memory_order_seq_cst);
  wait_lead_poll_quiescent();
  active_snap_ = std::move(next);
}

void HybridPool::remove(HybridMailbox* box) {
  std::lock_guard lead(lead_mu_);
  const uint64_t vid = visit_id_.load(std::memory_order_relaxed);
  if (vid != 0 && visits_[vid & 1].box == box) wait_current();
  boxes_.erase(std::remove_if(boxes_.begin(), boxes_.end(), [&](const Box& b) { return b.box == box; }),
               boxes_.end());
  next_box_ = 0;
  // Detach poll_snap_ and wait for any in-progress lock-free poll on worker 0 before compacting in place and
  // returning, so neither active_snap_ nor `box` is ever touched after remove() returns (zero heap allocation).
  poll_snap_.store(nullptr, std::memory_order_seq_cst);
  wait_lead_poll_quiescent();
  if (active_snap_) {
    active_snap_->count = boxes_.size();
    for (size_t i = 0; i < boxes_.size(); ++i) {
      active_snap_->items[i].box = boxes_[i].box;
      active_snap_->items[i].seen.store(boxes_[i].seen, std::memory_order_relaxed);
    }
    if (active_snap_->count > 0) {
      poll_snap_.store(active_snap_.get(), std::memory_order_release);
    }
  }
}

void HybridPool::awake_at_least(int64_t until) {
  int64_t was = awake_until_.load();
  while (was < until && !awake_until_.compare_exchange_weak(was, until)) {
  }
}

void HybridPool::wake() {
  const bool hands_off = !paused_.load(std::memory_order_acquire);
  // Rounds launch back to back while a sequence decodes, so the time between launches is a round's.  The workers
  // watch for twice the rounds' recent length past this launch: a narrow link's rounds outlast kAwakeMs (PCIe 3.0 x4:
  // 104 ms plain, over 200 ms at width 3), and a visit late in one found the lead asleep, the GPU waiting its whole
  // wait_us and then computing the pairs itself (29% of hand-offs late there at a 25% share, 3% at 50%).
  const int64_t now = now_ns(), last = last_wake_ns_.exchange(now);
  int64_t round = round_ns_.load(std::memory_order_relaxed);
  if (last && now - last < int64_t(kRoundMaxMs) * 1000000) {
    round = round ? (3 * round + (now - last)) / 4 : now - last;
    round_ns_.store(round, std::memory_order_relaxed);
  }
  if (hands_off) awake_at_least(now + std::max<int64_t>(int64_t(kAwakeMs) * 1000000, 2 * round));
  if (hands_off && sleeping_.load(std::memory_order_seq_cst)) {
    std::lock_guard lock(sleep_mu_);
    sleep_cv_.notify_all();
  }
  if (hands_off && helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(visit_mu_);
    visit_cv_.notify_all();
  }
}

void HybridPool::quiesce() {
  paused_.store(true, std::memory_order_release);
  std::lock_guard lead(lead_mu_);
  wait_current();
  awake_until_.store(0, std::memory_order_release);
  for (size_t i = 0; i < boxes_.size(); ++i) {
    Box& b = boxes_[i];
    const uint32_t bell = b.box->doorbell;
    if (bell == b.seen) continue;
    b.seen = bell;
    if (active_snap_ && i < active_snap_->count) {
      active_snap_->items[i].seen.store(bell, std::memory_order_release);
    }
    b.box->ticket = bell | kHybridRefused;
  }
}

void HybridPool::resume() { paused_.store(false, std::memory_order_release); }

bool HybridPool::current_done() const {
  const uint64_t vid = visit_id_.load(std::memory_order_acquire);
  return vid == 0 || visits_[vid & 1].answered.load(std::memory_order_acquire);
}

void HybridPool::wait_current() {
  while (!current_done()) relax();
}

bool HybridPool::take_chunk(int worker_index) {
  uint64_t c = cursor_.load(std::memory_order_acquire);
  for (;;) {
    Visit& v = visits_[(c >> 32) & 1];
    const int next = int(uint32_t(c));
    if (next >= v.chunks.load(std::memory_order_acquire)) return false;
    if (!cursor_.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
    if (!v.down_dtype) {
      // The chunk count is read before this worker's chunk counts as done: from then on the others can finish the visit
      // and the lead start the next two, the second in this slot (start() writes its count), and a worker preempted
      // after its increment would compare it with that visit's count and answer it early.
      const int gu_chunks = v.gu_chunks;
      run_chunk(v, next, worker_index);
      // The last chunk's worker answers, after every chunk's outputs (acq_rel on done orders them before), and only then
      // marks the visit answered: until then the visit, and so its slot, stays the current one.
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == gu_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
      return true;
    }
    const int gu_chunks = v.gu_chunks;
    if (next < gu_chunks) {
      const int per_job = v.per_job;
      const int jobs = v.jobs;
      const int j = next / per_job;
      run_chunk(v, next, worker_index);
      if (v.job_done[j].fetch_add(1, std::memory_order_acq_rel) + 1 == per_job) {
        if (!v.failed.load(std::memory_order_relaxed)) {
          // Exact IEEE-754 float32 SiTU (matching GPU moe_situ) or SwiGLU, then full float32-scaled 8-bit
          // quantization (quantize_q8_cuda for Q4_K, prepare_cold_q8 otherwise; both matching GPU k_moe_stage_q8 0 ULP).
          const HybridJob& hj = v.job[j];
          for (int r = 0; r < hj.rows; ++r) {
            const size_t q = size_t(hj.out_rows[r]);
            const float* gu = v.gu_scratch.data() + q * v.N;
            float* act = v.act_float.data() + q * size_t(v.I);
            cold_situ_exact(gu, gu + v.I, v.I, v.situ_beta, v.situ_linear_beta, act);
            if (v.down_dtype == FLYX_DT_GGML_Q4_K)
              quantize_q8_cuda(act, v.act_q8_cuda.data() + q * size_t(v.I / 256), v.I, isa_);
            else
              prepare_cold_q8(act, v.act_q8.data() + q * size_t(v.I / 32), v.I, isa_);
          }
        }
        if (v.jobs_ready.fetch_add(1, std::memory_order_acq_rel) + 1 == jobs) {
          if (v.failed.load(std::memory_order_relaxed)) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            v.box->ticket = v.gen | kHybridRefused;
            v.answered.store(true, std::memory_order_release);
          } else {
            v.chunks.store(gu_chunks + v.down_chunks, std::memory_order_release);
            if (helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
              std::lock_guard lock(visit_mu_);
              ++visits_started_;
              visit_cv_.notify_all();
            }
          }
        }
      }
    } else {
      const int down_chunks = v.down_chunks;
      run_down_chunk(v, next - gu_chunks, worker_index);
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == down_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
    }
    return true;
  }
}

void HybridPool::run_chunk(Visit& v, int chunk, int worker_index) {
  const int j = chunk / v.per_job, local = chunk % v.per_job;
  const bool is_up = v.up_dtype != 0 && local >= v.half_per_job;
  const int half = v.up_dtype ? v.N / 2 : v.N;
  const int c0 = (is_up ? local - v.half_per_job : local) * v.columns, c1 = std::min(half, c0 + v.columns);
  const HybridJob& hj = v.job[j];
  const int dtype = is_up ? v.up_dtype : v.dtype;
  const uint8_t* payload = reinterpret_cast<const uint8_t*>(uintptr_t(is_up ? hj.up_payload : hj.payload));
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(uintptr_t(is_up ? hj.up_scales : hj.scales));
  const float gain = is_up ? hj.up_gain : hj.gain;
  const size_t p_row = cold_row_payload_bytes(dtype, v.K), s_row = cold_row_scale_bytes(dtype, v.K);
  float* out = (v.down_dtype ? v.gu_scratch.data() : v.box->out()) + (is_up ? half : 0);
  const size_t ld_out = v.down_dtype ? size_t(v.N) : size_t(v.box->ld_out);
  try {
    bool ok = false;
    if (dtype == FLYX_DT_GGML_Q4_K) {
      const Q8CudaSB* q8_cu[kHybridMaxRows]{};
      const int n_sb = v.K / 256;
      for (int r = 0; r < hj.rows; ++r) q8_cu[r] = v.in_q8_cuda.data() + size_t(hj.x_rows[r]) * size_t(n_sb);
      const Q4KPanelMatrix* panel = is_up ? v.q4k_up_panel[j] : v.q4k_gu_panel[j];
      const Q4KPanelIsa p_isa = active_q4k_isa();
      if (panel) {
        q4k_panel_project_cuda_exact(*panel, q8_cu, hj.out_rows, hj.rows, gain, out, ld_out, c0, c1, p_isa);
        ok = true;
      } else {
        ok = q4k_split_project_cuda_exact(payload, p_row, scales, s_row, half, v.K, q8_cu, hj.out_rows, hj.rows, gain,
                                          out, ld_out, c0, c1, p_isa);
      }
    } else if (dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_NVFP4) {
      const ColdQ8* q8_in[kHybridMaxRows]{};
      const int q8_units = v.K / 32;
      for (int r = 0; r < hj.rows; ++r) q8_in[r] = v.in_q8.data() + size_t(hj.x_rows[r]) * size_t(q8_units);
      ok = cold_split_q8_project(dtype, payload, p_row, scales, s_row, c0, c1, v.K, q8_in, hj.out_rows, hj.rows, gain,
                                 out, ld_out, isa_);
    } else {
      const ColdQ8* q8_in[kHybridMaxRows]{};
      const float* f32_in[kHybridMaxRows]{};
      const int q8_units = v.K / 32;
      const bool use_f32 = cold_split_f32_input(dtype);
      for (int r = 0; r < hj.rows; ++r) {
        if (!use_f32) q8_in[r] = v.in_q8.data() + size_t(hj.x_rows[r]) * size_t(q8_units);
        else f32_in[r] = v.in_float.data() + size_t(hj.x_rows[r]) * size_t(v.K);
      }
      std::vector<uint8_t>& row_tmp = worker_scratch_[size_t(worker_index)];
      const size_t need = cold_split_scratch_bytes(v.K);
      if (row_tmp.size() < need) {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        row_tmp.resize(need);
      }
      ok = cold_split_project(dtype, payload, p_row, scales, s_row, c0, c1, v.K, use_f32 ? nullptr : q8_in,
                              use_f32 ? f32_in : nullptr, hj.out_rows, hj.rows, gain, out, ld_out, row_tmp.data(),
                              isa_);
    }
    if (!ok) v.failed.store(true, std::memory_order_relaxed);
  } catch (...) {
    v.failed.store(true, std::memory_order_relaxed);
  }
}

void HybridPool::run_down_chunk(Visit& v, int chunk, int worker_index) {
  const int j = chunk / v.down_per_job, c0 = (chunk % v.down_per_job) * v.down_columns,
            c1 = std::min(v.down_N, c0 + v.down_columns);
  const HybridJob& hj = v.job[j];
  const uint8_t* payload = reinterpret_cast<const uint8_t*>(uintptr_t(hj.down_payload));
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(uintptr_t(hj.down_scales));
  const size_t p_row = cold_row_payload_bytes(v.down_dtype, v.I), s_row = cold_row_scale_bytes(v.down_dtype, v.I);
  float* out = v.box->out();
  const size_t ld_out = v.box->ld_out;
  try {
    bool ok = false;
    if (v.down_dtype == FLYX_DT_GGML_Q4_K) {
      const Q8CudaSB* q8_cu[kHybridMaxRows]{};
      const int n_sb = v.I / 256;
      for (int r = 0; r < hj.rows; ++r) q8_cu[r] = v.act_q8_cuda.data() + size_t(hj.out_rows[r]) * size_t(n_sb);
      const Q4KPanelMatrix* panel = v.q4k_down_panel[j];
      const Q4KPanelIsa p_isa = active_q4k_isa();
      if (panel) {
        q4k_panel_project_cuda_exact(*panel, q8_cu, hj.out_rows, hj.rows, hj.down_gain, out, ld_out, c0, c1, p_isa);
        ok = true;
      } else {
        ok = q4k_split_project_cuda_exact(payload, p_row, scales, s_row, v.down_N, v.I, q8_cu, hj.out_rows, hj.rows,
                                          hj.down_gain, out, ld_out, c0, c1, p_isa);
      }
    } else if (v.down_dtype == FLYX_DT_GGML_Q8_0 || v.down_dtype == FLYX_DT_GGML_NVFP4) {
      const ColdQ8* q8_in[kHybridMaxRows]{};
      const int q8_units = v.I / 32;
      for (int r = 0; r < hj.rows; ++r) q8_in[r] = v.act_q8.data() + size_t(hj.out_rows[r]) * size_t(q8_units);
      ok = cold_split_q8_project(v.down_dtype, payload, p_row, scales, s_row, c0, c1, v.I, q8_in, hj.out_rows, hj.rows,
                                 hj.down_gain, out, ld_out, isa_);
    } else {
      const ColdQ8* q8_in[kHybridMaxRows]{};
      const float* f32_in[kHybridMaxRows]{};
      const int q8_units = v.I / 32;
      for (int r = 0; r < hj.rows; ++r) {
        const size_t q = size_t(hj.out_rows[r]);
        q8_in[r] = v.act_q8.data() + q * size_t(q8_units);
        f32_in[r] = v.act_float.data() + q * size_t(v.I);
      }
      std::vector<uint8_t>& row_tmp = worker_scratch_[size_t(worker_index)];
      const size_t need = cold_split_scratch_bytes(v.I);
      if (row_tmp.size() < need) {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        row_tmp.resize(need);
      }
      ok = cold_split_project(v.down_dtype, payload, p_row, scales, s_row, c0, c1, v.I, q8_in, f32_in, hj.out_rows,
                              hj.rows, hj.down_gain, out, ld_out, row_tmp.data(), isa_);
    }
    if (!ok) v.failed.store(true, std::memory_order_relaxed);
  } catch (...) {
    v.failed.store(true, std::memory_order_relaxed);
  }
}

bool HybridPool::lead() {
  if (paused_.load(std::memory_order_acquire) || !current_done()) return false;
  // Lock-free doorbell poll (zero mutexes on idle ticks).  The odd/even lead_poll_epoch_ handshake pairs with
  // add()/remove()'s seq_cst store to poll_snap_ so a mailbox is never dereferenced after remove() returns.
  const uint64_t ep = lead_poll_epoch_.load(std::memory_order_relaxed);
  lead_poll_epoch_.store(ep + 1, std::memory_order_seq_cst);
  const PollSnap* snap = poll_snap_.load(std::memory_order_seq_cst);
  bool found = false;
  if (snap) {
    const size_t n = snap->count;
    for (size_t i = 0; i < n; ++i) {
      const PollBox& pb = snap->items[i];
      if (pb.box->doorbell != pb.seen.load(std::memory_order_acquire)) {
        found = true;
        break;
      }
    }
  }
  lead_poll_epoch_.store(ep + 2, std::memory_order_release);
  if (!found) return false;

  std::unique_lock lead(lead_mu_, std::try_to_lock);
  if (!lead || paused_.load(std::memory_order_acquire) || !current_done()) return false;
  for (size_t i = 0; i < boxes_.size(); ++i) {
    const size_t idx = (next_box_ + i) % boxes_.size();
    Box& b = boxes_[idx];
    const uint32_t bell = b.box->doorbell;
    if (bell == b.seen) continue;
    next_box_ = (idx + 1) % boxes_.size();
    b.seen = bell;
    if (active_snap_ && idx < active_snap_->count) {
      active_snap_->items[idx].seen.store(bell, std::memory_order_release);
    }
    // Awake until kAwakeMs past the last visit too, never shortening the launch's window (wake).
    awake_at_least(now_ns() + int64_t(kAwakeMs) * 1000000);
    std::atomic_thread_fence(std::memory_order_acquire);  // the visit's contents after its doorbell
    if (!start(b, bell)) b.box->ticket = bell | kHybridRefused;
    return true;
  }
  return false;
}

void HybridPool::set_mode(int rows, bool whole_pair) {
  std::lock_guard lead(lead_mu_);
  const int wide = rows >= kHybridTakeWideRows;
  if (down_mode_[wide] == whole_pair) return;
  down_mode_[wide] = whole_pair;
  publish_arm(wide);
}

void HybridPool::publish_arm(int wide) {
  const uint64_t prev = revision_[wide].load(std::memory_order_relaxed);
  const uint64_t next = (((prev >> 2) + 1) << 2) | (uint64_t(down_mode_[wide]) << 1);
  revision_[wide].store(next, std::memory_order_release);
}

bool HybridPool::start(Box& b, uint32_t bell) {
  HybridMailbox& m = *b.box;
  const int active_rows = m.active_rows;
  if (m.work_kind != 0 || m.rows == 0 || m.rows > kHybridMaxRows || active_rows < 1 ||
      uint32_t(active_rows) > m.rows)
    return false;
  const int dtype = m.dtype, up_dtype = m.up_dtype, K = m.K, N = m.N, jobs = m.jobs;
  const int down_dtype = m.down_dtype, down_N = m.down_N, I = m.I;
  auto block_ok = [](int dt, int cols) {
    const int align = cold_split_block_align(dt);
    return align > 0 && cols > 0 && cols % align == 0;
  };
  if (!block_ok(dtype, K) || K > kColdSplitMaxK || uint32_t(K) > m.K_max || N <= 0 || jobs <= 0 ||
      jobs > kHybridMaxJobs)
    return false;
  if (up_dtype) {
    if (!block_ok(up_dtype, K) || cold_split_f32_input(up_dtype) != cold_split_f32_input(dtype) || N % 2 != 0)
      return false;
  }
  if (!down_dtype) {
    if (uint32_t(N) > m.N_max || uint32_t(N) > m.ld_out) return false;
  } else {
    if (cold_split_f32_input(dtype) || !cold_hybrid_down_type(down_dtype) || I <= 0 || 2 * I != N ||
        !block_ok(down_dtype, I) || I > kColdSplitMaxK || down_N <= 0 || uint32_t(down_N) > m.N_max ||
        uint32_t(down_N) > m.ld_out)
      return false;
  }
  const uint64_t next_vid = visit_id_.load(std::memory_order_relaxed) + 1;
  Visit& v = visits_[next_vid & 1];
  const int half = up_dtype ? N / 2 : N;
  const size_t gu_p_bytes = size_t(half) * cold_row_payload_bytes(dtype, K),
               gu_s_bytes = size_t(half) * cold_row_scale_bytes(dtype, K);
  const size_t up_p_bytes = up_dtype ? size_t(half) * cold_row_payload_bytes(up_dtype, K) : 0,
               up_s_bytes = up_dtype ? size_t(half) * cold_row_scale_bytes(up_dtype, K) : 0;
  const size_t down_p_bytes = down_dtype ? size_t(down_N) * cold_row_payload_bytes(down_dtype, I) : 0,
               down_s_bytes = down_dtype ? size_t(down_N) * cold_row_scale_bytes(down_dtype, I) : 0;
  {
    std::lock_guard planes_lock(planes_mu_);
    for (int j = 0; j < jobs; ++j) {
      v.job[j] = m.job[j];
      const HybridJob& job = v.job[j];
      if (job.rows <= 0 || job.rows > active_rows) return false;
      for (int r = 0; r < job.rows; ++r)
        if (uint32_t(job.x_rows[r]) >= uint32_t(active_rows) ||
            uint32_t(job.out_rows[r]) >= uint32_t(kHybridMaxPairs))
          return false;
      if (!readable_locked(reinterpret_cast<const void*>(uintptr_t(job.payload)), gu_p_bytes) ||
          !readable_locked(reinterpret_cast<const void*>(uintptr_t(job.scales)), gu_s_bytes))
        return false;
      if (up_dtype && (!readable_locked(reinterpret_cast<const void*>(uintptr_t(job.up_payload)), up_p_bytes) ||
                       !readable_locked(reinterpret_cast<const void*>(uintptr_t(job.up_scales)), up_s_bytes)))
        return false;
      if (down_dtype && (!readable_locked(reinterpret_cast<const void*>(uintptr_t(job.down_payload)), down_p_bytes) ||
                         !readable_locked(reinterpret_cast<const void*>(uintptr_t(job.down_scales)), down_s_bytes)))
        return false;
    }
  }
  const bool f32_in = cold_split_f32_input(dtype);
  const bool need_f32 = f32_in;
  const bool need_q8_cuda = (dtype == FLYX_DT_GGML_Q4_K || up_dtype == FLYX_DT_GGML_Q4_K);
  const bool need_q8 = !f32_in && (dtype != FLYX_DT_GGML_Q4_K || (up_dtype != 0 && up_dtype != FLYX_DT_GGML_Q4_K));
  {
    const size_t gu_need = down_dtype ? size_t(kHybridMaxPairs) * size_t(N) : 0;
    const size_t act_need = down_dtype ? size_t(kHybridMaxPairs) * size_t(I) : 0;
    const size_t act_q8_need =
        down_dtype && down_dtype != FLYX_DT_GGML_Q4_K ? size_t(kHybridMaxPairs) * size_t(I / 32) : 0;
    const size_t act_q8_cu_need =
        down_dtype == FLYX_DT_GGML_Q4_K ? size_t(kHybridMaxPairs) * size_t(I / 256) : 0;
    const size_t in_float_need = need_f32 ? size_t(active_rows) * size_t(K) : 0;
    const size_t in_q8_need = need_q8 ? size_t(active_rows) * size_t(K / 32) : 0;
    const size_t in_q8_cu_need = need_q8_cuda ? size_t(active_rows) * size_t(K / 256) : 0;
    if (v.gu_scratch.size() < gu_need || v.act_float.size() < act_need || v.act_q8.size() < act_q8_need ||
        v.act_q8_cuda.size() < act_q8_cu_need || v.in_float.size() < in_float_need || v.in_q8.size() < in_q8_need ||
        v.in_q8_cuda.size() < in_q8_cu_need) {
      try {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        if (v.gu_scratch.size() < gu_need) v.gu_scratch.resize(gu_need);
        if (v.act_float.size() < act_need) v.act_float.resize(act_need);
        if (v.act_q8.size() < act_q8_need) v.act_q8.resize(act_q8_need);
        if (v.act_q8_cuda.size() < act_q8_cu_need) v.act_q8_cuda.resize(act_q8_cu_need);
        if (v.in_float.size() < in_float_need) v.in_float.resize(in_float_need);
        if (v.in_q8.size() < in_q8_need) v.in_q8.resize(in_q8_need);
        if (v.in_q8_cuda.size() < in_q8_cu_need) v.in_q8_cuda.resize(in_q8_cu_need);
      } catch (const std::bad_alloc&) {
        return false;
      }
    }
  }
  if (need_q8) {
    // Pack staged 8-bit mailbox inputs directly into ColdQ8 groups (zero float32 dequantize on hot path).
    const int8_t* x = m.x();
    const float* dx = m.dx();
    const int units = K / 32;
    for (int r = 0; r < active_rows; ++r) {
      for (int g = 0; g < units; ++g) {
        ColdQ8& dst = v.in_q8[size_t(r) * size_t(units) + size_t(g)];
        dst.d = dx[size_t(r) * size_t(units) + size_t(g)];
        std::memcpy(dst.q, x + size_t(r) * size_t(K) + size_t(g) * 32, 32);
      }
    }
  }
  if (need_q8_cuda) {
    // Pack staged 8-bit mailbox inputs into Q8CudaSB with exact CUDA half-group sums (ds.x + ds.y, 0 ULP).
    const int8_t* x = m.x();
    const float* dx = m.dx();
    const int units = K / 32;
    const int n_sb = K / 256;
    for (int r = 0; r < active_rows; ++r) {
      pack_q8_cuda_from_staged(x + size_t(r) * size_t(K), dx + size_t(r) * size_t(units),
                               v.in_q8_cuda.data() + size_t(r) * size_t(n_sb), K);
    }
  }
  if (f32_in) {
    const float* xf = reinterpret_cast<const float*>(m.x());
    std::copy_n(xf, size_t(active_rows) * size_t(K), v.in_float.data());
  }
  for (int j = 0; j < jobs; ++j) {
    const HybridJob& job = v.job[j];
    v.q4k_gu_panel[j] =
        (dtype == FLYX_DT_GGML_Q4_K) ? find_q4k_panel_locked(job.payload, job.scales, half, K) : nullptr;
    v.q4k_up_panel[j] =
        (up_dtype == FLYX_DT_GGML_Q4_K) ? find_q4k_panel_locked(job.up_payload, job.up_scales, half, K) : nullptr;
    v.q4k_down_panel[j] = (down_dtype == FLYX_DT_GGML_Q4_K)
                              ? find_q4k_panel_locked(job.down_payload, job.down_scales, down_N, I)
                              : nullptr;
  }
  v.box = b.box;
  v.gen = bell;
  v.dtype = dtype;
  v.up_dtype = up_dtype;
  v.K = K;
  v.N = N;
  v.jobs = jobs;
  // About three chunks a worker, of whole 32-column runs.
  const int target = std::max(1, int(workers_.size()) * 3);
  const int columns = std::clamp(((N * jobs + target - 1) / target + 31) / 32 * 32, std::min(32, half), half);
  v.columns = columns;
  v.half_per_job = (half + columns - 1) / columns;
  v.per_job = up_dtype ? 2 * v.half_per_job : v.half_per_job;
  v.gu_chunks = jobs * v.per_job;
  v.down_dtype = down_dtype;
  v.down_N = down_N;
  v.I = I;
  v.situ_beta = m.situ_beta;
  v.situ_linear_beta = m.situ_linear_beta;
  if (down_dtype) {
    const int dcols = std::clamp(((down_N * jobs + target - 1) / target + 31) / 32 * 32, std::min(32, down_N), down_N);
    v.down_columns = dcols;
    v.down_per_job = (down_N + dcols - 1) / dcols;
    v.down_chunks = jobs * v.down_per_job;
    for (int j = 0; j < jobs; ++j) v.job_done[j].store(0, std::memory_order_relaxed);
    v.jobs_ready.store(0, std::memory_order_relaxed);
  } else {
    v.down_columns = 0;
    v.down_per_job = 0;
    v.down_chunks = 0;
  }
  v.failed.store(false, std::memory_order_relaxed);
  v.answered.store(false, std::memory_order_relaxed);
  v.done.store(0, std::memory_order_relaxed);
  v.chunks.store(v.gu_chunks, std::memory_order_release);
  visit_id_.store(next_vid, std::memory_order_release);
  cursor_.store(next_vid << 32, std::memory_order_release);
  if (helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(visit_mu_);
    ++visits_started_;
    visit_cv_.notify_all();
  }
  return true;
}

}  // namespace flyx::cuda
