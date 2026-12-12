// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/weight_pages.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/offload/load_layout.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <set>

namespace flyx::cuda {
namespace {

using vmm::Clock;
using vmm::access;
using vmm::check;
using vmm::create;
using vmm::driver;
using vmm::permissions;
using vmm::reserve;
double elapsed(Clock::time_point start) { return vmm::elapsed_ms(start); }

}  // namespace

void WeightSwapTiming::copy(void* dest, const void* source, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  const auto start = Clock::now();
  CK(cudaMemcpyAsync(dest, source, bytes, cudaMemcpyDefault, stream));
  submit_ms += elapsed(start);
  ++submissions;
  if (kind == cudaMemcpyHostToDevice) host_to_device += bytes;
  if (kind == cudaMemcpyDeviceToHost) device_to_host += bytes;
  if (kind == cudaMemcpyDeviceToDevice) device_to_device += bytes;
}

void WeightSwapTiming::wait(cudaStream_t stream) {
  const auto start = Clock::now();
  CK(cudaStreamSynchronize(stream));
  fence_ms += elapsed(start);
  ++fences;
}

void WeightSwapTiming::swap_host(uint8_t* a, uint8_t* b, uint8_t* scratch, size_t bytes) {
  const auto start = Clock::now();
  std::memcpy(scratch, a, bytes);
  std::memcpy(a, b, bytes);
  std::memcpy(b, scratch, bytes);
  host_ms += elapsed(start);
  host += 2 * bytes;
}

void WeightSwapTiming::report(size_t slots) const {
  std::fprintf(stderr, "flyx-cuda: paged adapt slots=%zu h2h_bytes=%zu gpu_h2h_bytes=%zu d2h_bytes=%zu h2d_bytes=%zu "
                       "d2d_bytes=%zu "
                       "submissions=%zu fences=%zu submit_ms=%.3f fence_ms=%.3f h2h_ms=%.3f plan_ms=%.3f\n",
               slots, host, gpu_host, device_to_host, host_to_device, device_to_device, submissions, fences,
               submit_ms, fence_ms, host_ms, plan_ms);
}

WeightPages::~WeightPages() { clear(); }

void WeightPages::clear() noexcept {
  audit::dynamic_drop(this);
  if (!object_) return;
  const auto& api = driver();
  for (const auto& chunk : chunks_) {
    if (chunk.device || chunk.host_mapped)
      api.unmap(object_ + chunk.offset, chunk.device ? chunk.bytes : chunk.host_mapped * chunk.host_granule());
    const size_t grain = chunk.host_granule();
    for (size_t page = 0; page < chunk.host_slots(); ++page) {
      if (!chunk.host[page]) continue;
      api.unmap(host_ + chunk.offset + page * grain, grain);
      api.release(chunk.host[page]);
    }
    if (chunk.device) api.release(chunk.device);
  }
  if (host_) api.free_va(host_, bytes_);
  api.free_va(object_, bytes_);
  chunks_.clear();
  object_ = 0;
  host_ = 0;
  bytes_ = 0;
  cpu_access_ = false;
}

void WeightPages::copy_range_to(size_t src_off, void* dest, size_t len, cudaStream_t stream) const {
  if (!len) return;
  auto* out = static_cast<uint8_t*>(dest);
  for (size_t i = 0; i < chunks_.size(); ++i) {
    const auto& chunk = chunks_[i];
    if (chunk.offset + chunk.bytes <= src_off) continue;
    if (chunk.offset >= src_off + len) break;
    const size_t lo = std::max(src_off, chunk.offset);
    const size_t hi = std::min(src_off + len, chunk.offset + chunk.bytes);
    const uint8_t* src = (chunk.resident() ? data() : host_data()) + lo;
    CK(cudaMemcpyAsync(out + (lo - src_off), src, hi - lo, cudaMemcpyDefault, stream));
  }
}

void WeightPages::bind(std::span<const Placement> placement, bool map_host_for_upload) {
  const auto& api = driver();
  int device = 0;
  CK(cudaGetDevice(&device));
  granule_ = vmm_granularity();
  chunks_.reserve(placement.size());
  for (const auto& item : placement) {
    if (!item.bytes || item.bytes % granule_)
      throw std::invalid_argument("weight chunk is not aligned to the VMM granularity");
    auto& chunk = chunks_.emplace_back();
    chunk.offset = bytes_;
    chunk.bytes = item.bytes;
    chunk.granular = item.granular_host;
    chunk.host.resize(item.bytes / granule_, 0);
    bytes_ = size_add(bytes_, item.bytes);
  }
  object_ = reserve(bytes_);
  host_ = reserve(bytes_);
  audit::dynamic(this, "weight_pages", [this] {  // the chunks on the device now (they move while the model serves)
    size_t on_device = 0;
    for (const auto& chunk : chunks_) on_device += chunk.device ? chunk.bytes : 0;
    return on_device;
  });
  for (size_t i = 0; i < chunks_.size(); ++i) {
    auto& chunk = chunks_[i];
    if (placement[i].resident) {
      chunk.device = create(chunk.bytes, false, device);
      check(api.map(object_ + chunk.offset, chunk.bytes, 0, chunk.device, 0), "mapping initial device weights");
    }
    if (placement[i].resident && !placement[i].cached) continue;
    const size_t grain = chunk.host_granule();
    for (size_t index = 0; index < chunk.host_slots(); ++index) {
      auto& handle = chunk.host[index];
      const size_t offset = chunk.offset + index * grain;
      handle = create(grain, true, device);
      check(api.map(host_ + offset, grain, 0, handle, 0), "mapping pinned backing");
      if (!chunk.resident() && map_host_for_upload) {
        check(api.map(object_ + offset, grain, 0, handle, 0), "mapping initial host weights");
        ++chunk.host_mapped;
      }
    }
  }
  for (size_t at = 0; at < chunks_.size();) {
    const size_t first = at;
    const auto bound = [](const Chunk& chunk) { return chunk.resident() || chunk.host_mapped; };
    const bool mapped = bound(chunks_[at]), pinned = has_host(at);
    do { ++at; } while (at < chunks_.size() && bound(chunks_[at]) == mapped && has_host(at) == pinned);
    const auto offset = chunks_[first].offset;
    const auto bytes = chunks_[at - 1].offset + chunks_[at - 1].bytes - offset;
    if (mapped) access(object_ + offset, bytes, device);
    if (pinned)
      access(host_ + offset, bytes, device);
  }
}

void WeightPages::map_host_on_read() {
  const auto missing = [](const Chunk& chunk) { return !chunk.resident() && !chunk.host_mapped; };
  for (size_t at = 0; at < chunks_.size();) {
    if (!missing(chunks_[at])) {
      ++at;
      continue;
    }
    const auto& api = driver();
    int device = 0;
    CK(cudaGetDevice(&device));
    const size_t first = at++;
    while (at < chunks_.size() && missing(chunks_[at])) ++at;
    try {
      for (size_t i = first; i < at; ++i) {
        auto& chunk = chunks_[i];
        const size_t grain = chunk.host_granule();
        for (size_t slot = 0; slot < chunk.host_slots(); ++slot) {
          check(api.map(object_ + chunk.offset + slot * grain, grain, 0, chunk.host[slot], 0),
                "mapping pinned expert weights for an in-place read");
          ++chunk.host_mapped;
        }
      }
      const size_t offset = chunks_[first].offset;
      const auto& last = chunks_[at - 1];
      access(object_ + offset, last.offset + last.bytes - offset, device, cpu_access_);
    } catch (...) {
      for (size_t i = first; i < at; ++i) {
        auto& chunk = chunks_[i];
        if (chunk.host_mapped && api.unmap(object_ + chunk.offset, chunk.host_mapped * chunk.host_granule()) ==
                                     CUDA_SUCCESS)
          chunk.host_mapped = 0;
      }
      throw;
    }
  }
}

void WeightPages::enable_cpu_access() {
  int device = 0;
  CK(cudaGetDevice(&device));
  for (const auto& chunk : chunks_) {
    if (std::all_of(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(), [](uint64_t h) { return h != 0; }))
      access(host_ + chunk.offset, chunk.bytes, device, true);
    if (!chunk.resident() && chunk.host_mapped)
      access(object_ + chunk.offset, chunk.bytes, device, true);
  }
  cpu_access_ = true;
}

void WeightPages::exchange_slots(std::span<const Exchange> swaps, size_t bytes, cudaStream_t stream,
                                 WeightSwapTiming& timing) {
  auto chunk_at = [&](size_t offset) -> const Chunk& {
    return *std::prev(std::upper_bound(chunks_.begin(), chunks_.end(), offset,
                                     [](size_t at, const Chunk& chunk) { return at < chunk.offset; }));
  };
  for (const auto [a, b] : swaps) {
    if (a + bytes > bytes_ || b + bytes > bytes_)
      throw std::logic_error("expert exchange outside paged backing");
    for (size_t offset = 0; offset < bytes;) {
      const size_t x = a + offset, y = b + offset;
      const auto& first = chunk_at(x);
      const auto& second = chunk_at(y);
      const size_t xp = (x - first.offset) / first.host_granule();
      const size_t yp = (y - second.offset) / second.host_granule();
      const size_t n = std::min({bytes - offset, granule_,
                                 first.offset + (xp + 1) * first.host_granule() - x,
                                 second.offset + (yp + 1) * second.host_granule() - y});
      const bool xc = first.host[xp] != 0, yc = second.host[yp] != 0;
      auto* xd = data() + x;
      auto* yd = data() + y;
      auto* xh = host_data() + x;
      auto* yh = host_data() + y;
      // Exchange the canonical bytes through their GPU mappings. Host pages need no CPU first touch,
      // and a device-only slot can exchange directly with a pinned alias without staging either source.
      const auto start = Clock::now();
      swap_page_bytes(xc ? xh : xd, yc ? yh : yd, n, stream);
      CK(cudaPeekAtLastError());
      timing.submit_ms += elapsed(start);
      ++timing.submissions;
      if (xc && yc) {
        timing.gpu_host += 2 * n;
      } else if (xc || yc) {
        timing.host_to_device += n;
        timing.device_to_host += n;
      } else {
        timing.device_to_device += 2 * n;
      }
      if (xc && first.resident()) timing.copy(xd, xh, n, cudaMemcpyHostToDevice, stream);
      if (yc && second.resident()) timing.copy(yd, yh, n, cudaMemcpyHostToDevice, stream);
      offset += n;
    }
  }
}

void WeightPages::copy_to(uint8_t* dest, size_t bytes, cudaStream_t stream) const {
  for (size_t at = 0; at < chunks_.size() && chunks_[at].offset < bytes;) {
    const auto& first = chunks_[at++];
    while (at < chunks_.size() && chunks_[at].resident() == first.resident()) ++at;
    const auto& last = chunks_[at - 1];
    const auto end = std::min(bytes, last.offset + last.bytes);
    const auto* source = first.resident() ? data() : host_data();
    CK(cudaMemcpyAsync(dest + first.offset, source + first.offset, end - first.offset, cudaMemcpyDefault, stream));
  }
}

bool WeightPages::has_host(size_t index) const {
  const auto& chunk = chunks_.at(index);
  return std::all_of(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(),
                     [](uint64_t handle) { return handle != 0; });
}

size_t WeightPages::pinned_bytes() const {
  size_t bytes = 0;
  for (const auto& chunk : chunks_)
    bytes += size_t(std::count_if(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(),
                                 [](uint64_t h) { return h != 0; })) * chunk.host_granule();
  return bytes;
}

void WeightPages::pin(size_t index) {
  const auto& api = driver();
  auto& chunk = chunks_.at(index);
  if (!chunk.device || has_host(index)) return;
  int device = 0;
  CK(cudaGetDevice(&device));
  const auto at = host_ + chunk.offset;
  const size_t grain = chunk.host_granule();
  try {
    for (size_t i = 0; i < chunk.host_slots(); ++i) {
      chunk.host[i] = create(grain, true, device);
      check(api.map(at + i * grain, grain, 0, chunk.host[i], 0), "mapping load-time pinned backing");
    }
    access(at, chunk.bytes, device, cpu_access_);
    CK(cudaMemcpy(reinterpret_cast<void*>(at), data() + chunk.offset, chunk.bytes, cudaMemcpyDefault));
  } catch (...) {
    for (size_t i = 0; i < chunk.host_slots(); ++i) {
      if (!chunk.host[i]) continue;
      api.unmap(at + i * grain, grain);
      api.release(std::exchange(chunk.host[i], 0));
    }
    throw;
  }
}

void WeightPages::measure(cudaStream_t stream, WeightPageTiming* to_device, WeightPageTiming* to_host) const {
  const auto& api = driver();
  int device = 0;
  CK(cudaGetDevice(&device));
  for (size_t i = 0; i < chunks_.size(); ++i) {
    const auto& chunk = chunks_[i];
    if (!has_host(i)) throw OutOfHostMemory("the layer move sample needs a canonical pinned slot");
    device_room(chunk.bytes, pieces_floor());
    const auto alias = reserve(chunk.bytes);
    uint64_t physical = 0;
    bool mapped = false;
    try {
      auto start = Clock::now();
      physical = create(chunk.bytes, false, device);
      to_device->create += elapsed(start);
      start = Clock::now();
      check(api.map(alias, chunk.bytes, 0, physical, 0), "mapping a move sample");
      mapped = true;
      to_device->map += elapsed(start);
      start = Clock::now();
      access(alias, chunk.bytes, device);
      to_device->access += elapsed(start);
      CudaEvent begin, end;
      begin.create(cudaEventDefault);
      end.create(cudaEventDefault);
      CK(cudaEventRecord(begin, stream));
      CK(cudaMemcpyAsync(reinterpret_cast<void*>(alias), host_data() + chunk.offset,
                         chunk.bytes, cudaMemcpyDefault, stream));
      CK(cudaEventRecord(end, stream));
      start = Clock::now();
      CK(cudaStreamSynchronize(stream));
      to_device->sync += elapsed(start);
      float copy_ms = 0;
      CK(cudaEventElapsedTime(&copy_ms, begin, end));
      to_device->copy += copy_ms;
      to_device->copied += chunk.bytes;
      start = Clock::now();
      check(api.unmap(alias, chunk.bytes), "unmapping a move sample");
      mapped = false;
      to_host->unmap += elapsed(start);
      start = Clock::now();
      check(api.release(physical), "releasing a move sample");
      physical = 0;
      to_host->release += elapsed(start);
    } catch (...) {
      cudaStreamSynchronize(stream);
      if (mapped) api.unmap(alias, chunk.bytes);
      if (physical) api.release(physical);
      api.free_va(alias, chunk.bytes);
      throw;
    }
    check(api.free_va(alias, chunk.bytes), "freeing the move sample address");
  }
}

void WeightPages::move(std::span<const Change> changes, std::span<WeightPages* const> pool, cudaStream_t stream,
                       WeightPageTiming (&out)[2][FLYX_WEIGHT_KINDS], const std::function<void()>& publish,
                       bool* restore_failed, const std::function<void()>& prepare,
                       const std::function<void(WeightPages*)>& prepare_plane) {
  const auto wall_start = Clock::now();
  const auto& api = driver();
  int device = 0;
  CK(cudaGetDevice(&device));
  struct PageChange {
    Chunk* chunk;
    WeightPages* plane;
    WeightPageTiming* timing;
    uint64_t fresh = 0;
    bool to_device, object_unmapped = false;
    bool mapped = false;
  };
  std::vector<PageChange> pages;
  std::set<Chunk*> changing;
  for (const auto& change : changes) {
    auto& timing = out[change.to_device][change.kind];
    for (size_t index = change.first; index < change.end; ++index) {
      auto& chunk = change.plane->chunks_[index];
      if (chunk.resident() == change.to_device) throw std::logic_error("unchanged weight chunk in a page move");
      pages.push_back({&chunk, change.plane, &timing, 0, change.to_device});
      timing.backing += chunk.bytes;
      ++timing.handles;
      changing.insert(&chunk);
    }
  }
  if (pages.empty()) {
    publish();
    return;
  }
  struct Slot {
    WeightPages* plane;
    Chunk* chunk;
    size_t index;
    uintptr_t address() const { return plane->host_ + chunk->offset + index * plane->granule_; }
    uint64_t& handle() const { return chunk->host[index]; }
  };
  struct HostChange {
    Slot old_slot, new_slot;
    WeightPageTiming* timing;
    bool donor_unmapped = false, mapped = false, copied = false;
    bool fresh = false;  // new_slot's handle was created here (no donor): old_slot is new_slot itself
  };
  const size_t granule = vmm_granularity();
  size_t pool_bytes = 0, reclaimable_before = 0;
  std::vector<Slot> spare;
  for (auto* plane : pool)
    for (auto& chunk : plane->chunks_)
      for (size_t i = 0; i < chunk.host_slots(); ++i) {
        if (!chunk.host[i]) continue;
        const size_t grain = chunk.host_granule();
        pool_bytes += grain;
        if (!chunk.device || grain != granule) continue;
        reclaimable_before += grain;
        if (!changing.contains(&chunk)) spare.push_back({plane, &chunk, i});
      }
  // Destination demand first (the assignment loop below consumes spare, then fresh slots):
  // plan_pinned_slots splits it so the fresh count is known before any slot is touched.
  size_t demand = 0;
  for (auto& page : pages) {
    if (!page.chunk->granular && !page.chunk->host.front()) page.chunk->granular = true;
    if (page.to_device) continue;
    for (size_t i = 0; i < page.chunk->host_slots(); ++i)
      if (!page.chunk->host[i]) ++demand;
  }
  const auto [slot_reused, slot_fresh] = plan_pinned_slots(demand, spare.size());
  (void)slot_reused;
  size_t fresh_left = slot_fresh;
  std::vector<HostChange> host_changes;
  host_changes.reserve(demand);
  for (auto& page : pages) {
    if (!page.chunk->granular && !page.chunk->host.front()) page.chunk->granular = true;
    for (size_t i = 0; i < page.chunk->host_slots(); ++i) {
      if (page.chunk->host[i]) continue;
      if (page.to_device) throw std::logic_error("a host weight chunk lost part of its pinned backing");
      if (!spare.empty()) {
        host_changes.push_back({spare.back(), {page.plane, page.chunk, i}, page.timing});
        spare.pop_back();
        continue;
      }
      // No spare slot to reuse. Reuse is only an optimisation (it avoids a cuMemCreate per slot): the
      // hard limit is the system commit limit, which create() itself enforces by refusing
      // (OutOfHostMemory). Allocate a fresh pinned granule for this destination instead of refusing
      // the move on the spare estimate — the estimate depends on which chunks the load layout left
      // cached, and layouts that fit the device budget can still leave spare short (measured:
      // 137 granules on the 32K forced shape).
      if (!fresh_left) throw std::logic_error("paged weights: pinned slot plan undercounts fresh demand");
      --fresh_left;
      Slot dest{page.plane, page.chunk, i};
      const auto cstart = Clock::now();
      uint64_t fresh_handle = 0;
      try {
        fresh_handle = create(granule, /*host=*/true, device);
        check(api.map(dest.address(), granule, 0, fresh_handle, 0), "mapping fresh pinned slot");
      } catch (...) {
        if (fresh_handle) (void)api.release(fresh_handle);
        for (auto& done : host_changes) {
          if (!done.fresh || !done.mapped) continue;
          (void)api.unmap(done.new_slot.address(), granule);
          (void)api.release(done.new_slot.handle());
          done.new_slot.handle() = 0;
        }
        throw OutOfHostMemory("paged weights: pinned pool short: fresh pinned slot allocation refused");
      }
      page.timing->create += elapsed(cstart);
      dest.handle() = fresh_handle;
      host_changes.push_back({dest, dest, page.timing, false, true, false, true});
    }
  }
  const bool copy_out = !host_changes.empty();
  struct CopyTiming {
    WeightPageTiming* summary;
    CudaEvent start, end;
  };
  std::vector<CopyTiming> copies;
  auto copy = [&](WeightPageTiming& summary, uintptr_t dest, uintptr_t source, size_t bytes) {
    auto& event = copies.emplace_back();
    event.summary = &summary;
    event.start.create(cudaEventDefault);
    event.end.create(cudaEventDefault);
    CK(cudaEventRecord(event.start, stream));
    CK(cudaMemcpyAsync(reinterpret_cast<void*>(dest), reinterpret_cast<void*>(source), bytes, cudaMemcpyDefault, stream));
    CK(cudaEventRecord(event.end, stream));
    summary.copied += bytes;
  };
  try {
    for (auto& page : pages) {
      if (!page.to_device) continue;
      const auto start = Clock::now();
      page.fresh = create(page.chunk->bytes, false, device);
      page.timing->create += elapsed(start);
    }
    if (prepare) prepare();
    const auto host_begin = Clock::now();
    for (auto& change : host_changes) {
      if (change.fresh) continue;  // handle already created and mapped at the destination above
      auto start = Clock::now();
      check(api.unmap(change.old_slot.address(), granule), "reclaiming a pinned slot");
      change.donor_unmapped = true;
      const double unmap = elapsed(start);
      change.timing->unmap += unmap;
      change.timing->donor_remap += unmap;
      start = Clock::now();
      check(api.map(change.new_slot.address(), granule, 0, change.old_slot.handle(), 0),
            "mapping a reserved pinned slot");
      change.new_slot.handle() = change.old_slot.handle();
      change.mapped = true;
      const double map = elapsed(start);
      change.timing->map += map;
      change.timing->donor_remap += map;
    }
    for (size_t at = 0; at < host_changes.size();) {
      auto& first = host_changes[at];
      const size_t begin = at++;
      while (at < host_changes.size() && host_changes[at].new_slot.plane == first.new_slot.plane &&
             host_changes[at].new_slot.address() == first.new_slot.address() + (at - begin) * granule)
        ++at;
      const size_t bytes = (at - begin) * granule;
      const auto start = Clock::now();
      access(first.new_slot.address(), bytes, device, first.new_slot.plane->cpu_access_);
      const double access_ms = elapsed(start);
      first.timing->access += access_ms;
      first.timing->donor_remap += access_ms;
      for (size_t i = begin; i < at; ++i) host_changes[i].copied = true;
      const auto& slot = first.new_slot;
      copy(*first.timing, slot.address(), slot.plane->object_ + slot.chunk->offset + slot.index * granule, bytes);
    }
    if (copy_out) {
      const auto start = Clock::now();
      CK(movable_weight_copy_done(stream));
      const double wait = elapsed(start);
      for (const auto& change : changes)
        if (!change.to_device) out[false][change.kind].sync = wait;
      auto* timing = host_changes.front().timing;
      if (std::all_of(host_changes.begin(), host_changes.end(),
                      [=](const HostChange& change) { return change.timing == timing; }))
        timing->host_materialize = elapsed(host_begin);
    }
    // Queue each DMA after its object range is ready. The copy engine reads
    // the stable pinned alias while the CPU maps the following range.
    size_t next = 0;
    for (const auto& change : changes) {
      auto& plane = *change.plane;
      if (prepare_plane && change.to_device) prepare_plane(&plane);
      const auto offset = plane.chunks_[change.first].offset;
      const auto& last = plane.chunks_[change.end - 1];
      const auto bytes = last.offset + last.bytes - offset;
      auto& timing = out[change.to_device][change.kind];
      const auto address = plane.object_ + offset;
      const size_t end = next + change.end - change.first;
      for (size_t at = next; at < end;) {
        const size_t first = at++;
        const bool mapped = !change.to_device || pages[first].chunk->host_mapped;
        while (at < end && (!change.to_device || bool(pages[at].chunk->host_mapped)) == mapped) ++at;
        if (!mapped) continue;
        const auto& first_chunk = *pages[first].chunk;
        const auto& last_chunk = *pages[at - 1].chunk;
        const auto start = Clock::now();
        check(CUresult(movable_weight_remap_fault()), "checking active weight unmap");
        check(api.unmap(plane.object_ + first_chunk.offset, last_chunk.offset + last_chunk.bytes - first_chunk.offset),
              "unmapping the active weight range");
        for (size_t i = first; i < at; ++i) pages[i].object_unmapped = true;
        timing.unmap += elapsed(start);
      }
      if (!change.to_device) {
        next = end;
        continue;
      }
      auto start = Clock::now();
      for (; next < end; ++next) {
        auto& page = pages[next];
        auto& chunk = *page.chunk;
        check(CUresult(movable_weight_remap_fault()), "checking active device weight map");
        check(api.map(plane.object_ + chunk.offset, chunk.bytes, 0, page.fresh, 0), "mapping new device weights");
        page.mapped = true;
      }
      timing.map += elapsed(start);
      start = Clock::now();
      access(address, bytes, device);
      timing.access += elapsed(start);
      copy(timing, address, plane.host_ + offset, bytes);
    }
    if (prepare_plane) prepare_plane(nullptr);  // finish exchanges in planes outside the restore
    const auto sync = Clock::now();
    CK(movable_weight_copy_done(stream));
    const double sync_ms = elapsed(sync);
    for (const auto& change : changes)
      if (change.to_device || !copy_out) out[change.to_device][change.kind].sync = sync_ms;
    for (const auto& sample : copies) {
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, sample.start, sample.end));
      sample.summary->copy += ms;
    }
    publish();
  } catch (...) {
    bool restored = cudaStreamSynchronize(stream) == cudaSuccess;
    for (auto& page : pages) {
      auto& chunk = *page.chunk;
      const auto at = page.plane->object_ + chunk.offset;
      if (page.mapped) restored &= api.unmap(at, chunk.bytes) == CUDA_SUCCESS;
      if (page.object_unmapped) {
        const auto mode = permissions(device);
        if (page.to_device) {
          const size_t grain = chunk.host_granule();
          for (size_t i = 0; i < chunk.host_slots(); ++i)
            restored &= api.map(at + i * grain, grain, 0, chunk.host[i], 0) == CUDA_SUCCESS;
        } else {
          restored &= api.map(at, chunk.bytes, 0, chunk.device, 0) == CUDA_SUCCESS;
        }
        restored &= api.access(at, chunk.bytes, mode.data(), page.to_device && page.plane->cpu_access_ ? 2 : 1) ==
                    CUDA_SUCCESS;
      }
      if (page.fresh) restored &= api.release(page.fresh) == CUDA_SUCCESS;
    }
    for (auto& change : host_changes) {
      if (change.fresh) {
        // Release the fresh pinned slot; the destination chunk returns to having no host backing.
        if (change.mapped) {
          restored &= api.unmap(change.new_slot.address(), granule) == CUDA_SUCCESS;
          restored &= api.release(change.new_slot.handle()) == CUDA_SUCCESS;
          change.new_slot.handle() = 0;
        }
        continue;
      }
      if (!change.donor_unmapped) continue;
      if (change.mapped) {
        restored &= api.unmap(change.new_slot.address(), granule) == CUDA_SUCCESS;
        change.new_slot.handle() = 0;
      }
      const auto& slot = change.old_slot;
      const auto mode = permissions(device);
      restored &= api.map(slot.address(), granule, 0, slot.handle(), 0) == CUDA_SUCCESS;
      restored &= api.access(slot.address(), granule, mode.data(), slot.plane->cpu_access_ ? 2 : 1) == CUDA_SUCCESS;
      if (restored && change.copied)
        restored &= cudaMemcpy(reinterpret_cast<void*>(slot.address()),
                               slot.plane->data() + slot.chunk->offset + slot.index * granule,
                               granule, cudaMemcpyDefault) == cudaSuccess;
    }
    *restore_failed |= !restored;
    throw;
  }
  for (const auto& change : host_changes)
    if (!change.fresh) change.old_slot.handle() = 0;  // donors moved; fresh slots keep their handle
  for (auto& page : pages) {
    if (page.to_device) {
      page.chunk->device = page.fresh;
      page.chunk->host_mapped = 0;
    } else {
      const auto start = Clock::now();
      auto rc = api.release(page.chunk->device);
      if (rc != CUDA_SUCCESS) {
        *restore_failed = true;
        check(rc, "releasing evicted device backing");
      }
      page.chunk->device = 0;
      page.timing->release += elapsed(start);
    }
  }
  const auto wall = elapsed(wall_start);
  size_t reclaimable_after = 0;
  for (const auto* plane : pool)
    for (const auto& chunk : plane->chunks_)
      if (chunk.device && chunk.host_granule() == granule)
        reclaimable_after += size_t(std::count_if(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(),
                                                  [](uint64_t h) { return h != 0; })) * granule;
  for (const auto& change : changes) {
    auto& timing = out[change.to_device][change.kind];
    timing.wall = wall;
    timing.pool_bytes = pool_bytes;
    timing.pool_reclaimable_before = reclaimable_before;
    timing.pool_reclaimable_after = reclaimable_after;
  }
}

size_t WeightPages::unbacked_prefix_bytes(size_t prefix) const {
  size_t bytes = 0;
  for (const auto& chunk : chunks_) {
    if (chunk.offset >= prefix) break;
    bytes += chunk.host_granule() *
             size_t(std::count(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(), uint64_t{0}));
  }
  return bytes;
}

size_t WeightPages::reclaimable_pinned_bytes() const {
  size_t bytes = 0;
  for (const auto& chunk : chunks_) {
    if (!chunk.resident() || chunk.host_granule() != granule_) continue;
    bytes += granule_ * size_t(std::count_if(chunk.host.begin(), chunk.host.begin() + chunk.host_slots(),
                                           [](const uint64_t slot) { return slot != 0; }));
  }
  return bytes;
}

size_t WeightPages::release_resident_host_caches() noexcept {
  if (!host_ || chunks_.empty()) return 0;
  const auto& api = driver();
  size_t freed = 0;
  for (auto& chunk : chunks_) {
    if (!chunk.resident()) continue;
    const size_t g = chunk.host_granule();
    const size_t slots = chunk.host_slots();
    for (size_t s = 0; s < slots; ++s) {
      if (!chunk.host[s]) continue;
      (void)api.unmap(host_ + chunk.offset + s * g, g);
      (void)api.release(chunk.host[s]);
      chunk.host[s] = 0;
      freed += g;
    }
  }
  return freed;
}

void WeightPages::report(flyx_bmodel* model, const WeightPageTiming (&timing)[2][FLYX_WEIGHT_KINDS],
                         flyx_layer_residency_cost& cost) {
  constexpr const char* names[] = {"dense_layer", "embed", "head", "routed_expert"};
  uint64_t live_room = query_pinned_budget(model->opt);
  if (model->opt.pinned_host_mb >= 0) live_room -= std::min<uint64_t>(live_room, model->pinned_bytes);
  for (bool device : {false, true})
    for (int kind = 0; kind < FLYX_WEIGHT_KINDS; ++kind) {
      const auto& t = timing[device][kind];
      if (!t.wall) continue;
      auto& direction = (device ? cost.to_device : cost.to_host)[kind];
      direction.bytes = t.copied;
      direction.backing_bytes = t.backing;
      direction.ms = t.create + t.release + t.map + t.unmap + t.access + t.copy + t.sync;
      direction.host_materialize_ms = t.host_materialize;
      if (model->verbose)
        std::fprintf(stderr, "flyx-cuda: paged %s %s bytes=%zu handles=%zu backing_bytes=%zu create_ms=%.3f "
                             "release_ms=%.3f map_ms=%.3f "
                             "unmap_ms=%.3f set_access_ms=%.3f copy_ms=%.3f sync_ms=%.3f wall_ms=%.3f "
                             "pinned_before=%zu pinned_after=%zu weight_pool_bytes=%zu reclaimable_before=%zu "
                             "reclaimable_after=%zu live_pinned_room=%llu\n",
                     names[kind], device ? "to_device" : "to_host", t.copied, t.handles, t.backing, t.create,
                     t.release, t.map, t.unmap, t.access, t.copy, t.sync, t.wall, size_t(model->pinned_bytes),
                     size_t(model->pinned_bytes), t.pool_bytes, t.pool_reclaimable_before, t.pool_reclaimable_after,
                     static_cast<unsigned long long>(live_room));
    }
}

}  // namespace flyx::cuda
