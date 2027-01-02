// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Physical VMM page pool (VRAM or pinned host), reusing the shared VMM helpers.
//
// Uniform 1-granule physical handles: measured WDDM driver costs on RTX 5070 Ti (driver 610.88, P2_REPORT.md §F2)
// scale linearly with granules rather than call count (cuMemUnmap ~0.09-0.115 ms/granule regardless of batching,
// cuMemSetAccess ~0.09-0.17 ms/granule, while cuMemMap is ~0.5-0.8 us/granule and cuMemCreate ~2.3-2.7 us/call).
// Uniform 1-granule handles eliminate size-class fragmentation, allow exact interval mapping/unmapping, and guarantee
// shrink never discards retained prefix bytes.
//
// A granule at rest is idle and still mapped where its borrower left it: cuMemSetAccess and cuMemUnmap cost by the
// handle (`cuda_bench granules`, RTX 5080, Linux driver 595.99: 512 MiB as 2 MiB handles 22.0 and 11.4 ms, as one
// 512 MiB handle 0.14 and 0.06 ms, whatever the number of calls), so a borrower whose successor wants the same
// granules at the same addresses (a session's K/V and state after the session before it) gives them back at rest
// and takes them back with no driver call.  The pool unmaps one before it lends it to anyone else or releases it,
// and lends its clean granules first.
//
// Lifetime requirement: a PagePool must outlive every ObjectTable that borrows handles from it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

struct VmmStats {
  uint64_t map_calls = 0;
  uint64_t unmap_calls = 0;
  uint64_t access_calls = 0;
  uint64_t map_granules = 0;
  uint64_t unmap_granules = 0;
  uint64_t access_granules = 0;
  uint64_t create_calls = 0;
  uint64_t release_calls = 0;
  double map_ms = 0.0;
  double unmap_ms = 0.0;
  double access_ms = 0.0;
  double create_ms = 0.0;
  double release_ms = 0.0;

  void reset() { *this = {}; }
  void add(const VmmStats& o) {
    map_calls += o.map_calls;
    unmap_calls += o.unmap_calls;
    access_calls += o.access_calls;
    map_granules += o.map_granules;
    unmap_granules += o.unmap_granules;
    access_granules += o.access_granules;
    create_calls += o.create_calls;
    release_calls += o.release_calls;
    map_ms += o.map_ms;
    unmap_ms += o.unmap_ms;
    access_ms += o.access_ms;
    create_ms += o.create_ms;
    release_ms += o.release_ms;
  }
  // What was done since `o` was taken of the same counts.
  VmmStats since(const VmmStats& o) const {
    VmmStats d = *this;
    d.map_calls -= o.map_calls;
    d.unmap_calls -= o.unmap_calls;
    d.access_calls -= o.access_calls;
    d.map_granules -= o.map_granules;
    d.unmap_granules -= o.unmap_granules;
    d.access_granules -= o.access_granules;
    d.create_calls -= o.create_calls;
    d.release_calls -= o.release_calls;
    d.map_ms -= o.map_ms;
    d.unmap_ms -= o.unmap_ms;
    d.access_ms -= o.access_ms;
    d.create_ms -= o.create_ms;
    d.release_ms -= o.release_ms;
    return d;
  }
  double total_ms() const { return map_ms + unmap_ms + access_ms + create_ms + release_ms; }
};

class PagePool {
 public:
  // Optional callback invoked with signed byte delta whenever created_bytes_ changes (for backend VRAM/pinned ledger).
  using BytesCallback = std::function<void(int64_t delta_bytes)>;
  // Optional callback invoked by trim(0) before releasing idle handles so lazy-unmap caches return handles first.
  using ReclaimCallback = std::function<void(size_t need_bytes, VmmStats* stats)>;

  explicit PagePool(bool host, int device = -1, BytesCallback on_bytes_changed = {});
  PagePool(const PagePool&) = delete;
  PagePool& operator=(const PagePool&) = delete;
  ~PagePool();

  // Borrow `count` 1-granule physical handles. Appends exactly `count` handles to *out (atomic: all or none).
  void acquire_granules(size_t count, std::vector<uint64_t>* out, VmmStats* stats = nullptr);

  // Return previously borrowed 1-granule handles to the free list (no cuMemRelease while serving).
  // Throws std::logic_error if any handle is not currently lent by this pool (catches double-return aliasing).
  void give_back(uint64_t handle);
  void give_back(std::vector<uint64_t>& handles);

  // A lent granule and the address it is mapped at.
  struct Mapped {
    uint64_t handle;
    uintptr_t va;
  };
  // Return borrowed granules that stay mapped at their addresses: idle like any other, at rest until the pool needs
  // them.  Throws std::logic_error, and changes nothing, if any handle is not currently lent by this pool.
  void give_back_at_rest(const std::vector<Mapped>& granules);
  // Borrow `handle` again as it was left, if it is still at rest at `va`; false once the pool has unmapped it.
  bool take_at_rest(uint64_t handle, uintptr_t va);
  // Unmap every granule at rest (they stay idle), before the addresses they are mapped at are freed.
  void unmap_at_rest(VmmStats* stats = nullptr) noexcept;

  // Pre-create idle handles at load so serving makes zero cuMemCreate calls up to `bytes`.
  // Does not touch lent_bytes_ or peak_lent_bytes_.
  void prewarm(size_t bytes, VmmStats* stats = nullptr);
  // Makes `bytes` of handles idle (free or at rest): the holder gives back what they lack first, as for
  // acquire_granules, and the rest are created, refused past cap_bytes as acquire_granules is.  A caller about to make
  // changes it cannot undo takes what a later acquire needs first, so that acquire finds them idle.
  void reserve_idle(size_t bytes, VmmStats* stats = nullptr);

  // Release idle handles back to the driver until free_bytes() <= target_free_bytes.
  // A bounded trim may stop earlier, even if another borrower returns pages during the call.
  void trim(size_t target_free_bytes = 0, VmmStats* stats = nullptr,
            size_t max_bytes = std::numeric_limits<size_t>::max());

  // Testing: acquire_granules refuses to create a handle past `cap_bytes`, as the driver does where memory is short.
  void set_cap_bytes(size_t cap_bytes);
  void set_reclaim_callback(ReclaimCallback cb);

  // A borrower may hold lent handles for the pool: still mapped where it had them, read by nothing, given back when
  // the pool asks (ObjectTable's stream arena, past what the bound plan uses).  Held bytes count as idle (usage,
  // free_bytes, lent_bytes): an acquire that finds too few idle handles (free or at rest), and a trim past those, have
  // the holder give them back first, so a held handle costs what an idle one does, and the holder takes it back for
  // its own use without a mapping call.  One holder a pool: the ObjectTable it lends to.
  using GiveBackHeld = std::function<void(size_t need_bytes, VmmStats* stats)>;
  void set_holder(GiveBackHeld give_back);
  void drop_holder();
  void hold(size_t bytes);       // of the holder's lent bytes, these are now held
  void take_held(size_t bytes);  // held bytes the holder takes back for its own use
  void unhold(size_t bytes);     // held bytes the holder gives back next

  bool is_host() const { return host_; }
  int device() const { return device_; }
  size_t granule() const { return granule_; }
  // A loan remains charged while any stream is still using it.
  struct Usage {
    size_t lent, idle;
    size_t created() const { return lent + idle; }
  };
  Usage usage() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {lent_bytes_ - held_bytes_, free_bytes_ + held_bytes_};
  }
  size_t created_bytes() const;
  // The bytes every host pool of the process has created (pinned host handles: their mappings bound them, map_room.h).
  static size_t process_host_created_bytes();
  size_t lent_bytes() const;
  size_t free_bytes() const;
  size_t peak_lent_bytes() const;  // the most lent_bytes() at once

 private:
  void notify_delta_locked(int64_t delta);
  void note_peak_lent_locked();
  size_t release_idle_locked(size_t needed_bytes, VmmStats* stats);
  // One granule at rest out of its mapping and out of rest_: its handle, or 0 where the driver refused the unmap of
  // all of them.
  uint64_t unmap_one_at_rest_locked(VmmStats* stats) noexcept;
  // Has the holder give back what `need_bytes` past the idle handles (free or at rest) asks for (none held, or none
  // past them: no call).
  void ask_holder(size_t need_bytes, VmmStats* stats);
  // One new handle, refused past cap_bytes_ as the driver refuses where memory is short.
  uint64_t create_one_locked(VmmStats* stats);

  bool host_ = false;
  int device_ = 0;
  size_t granule_ = 0;
  BytesCallback on_bytes_changed_;
  ReclaimCallback on_reclaim_;
  GiveBackHeld give_back_held_;
  size_t held_bytes_ = 0;
  mutable std::mutex mu_;
  std::vector<uint64_t> free_;
  std::unordered_map<uint64_t, uintptr_t> rest_;  // idle and mapped: handle -> address; counted in free_bytes_
  std::unordered_set<uint64_t> lent_handles_;
  size_t cap_bytes_ = std::numeric_limits<size_t>::max();
  size_t created_bytes_ = 0;
  size_t lent_bytes_ = 0;
  size_t free_bytes_ = 0;
  size_t peak_lent_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
