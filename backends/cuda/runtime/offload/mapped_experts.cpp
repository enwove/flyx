// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/mapped_experts.h"

#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"
#include "backends/cuda/runtime/offload/exact_expert_split.h"
#include "backends/cuda/runtime/offload/paged_group_offsets.h"
#include "core/interfaces/atomic_file.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iterator>
#include <random>
#include <system_error>
#include <thread>
#include <tuple>

namespace flyx::cuda {

// Each embedded training slot contributes two pseudo-slots. The file contains only local observations.
constexpr uint64_t kPriorWeight = 2;

std::atomic<int> g_forced_pairs{0};
void expert_move_pairs_for_test(int pairs) { g_forced_pairs.store(std::max(pairs, 0), std::memory_order_relaxed); }

size_t MappedExpertPair::Projection::gather_bytes(int pairs) const {
  return checkpoint_align(size_mul(pairs, payload / mat.n_experts)) +
         checkpoint_align(size_mul(pairs, scales / mat.n_experts)) +
         checkpoint_align(size_mul(pairs, e8 / mat.n_experts)) + pairs * sizeof(float);
}

size_t ExpertAddressSpace::gather_bytes(int pairs) const {
  size_t max = 0;
  for (const auto& layer : pairs_) {
    // never gathers: biases, or experts not loaded (their paged groups gather once packed: bind_weights)
    if (layer.biased) continue;
    max = std::max({max, layer.gate.gather_bytes(pairs), layer.down.gather_bytes(pairs)});
    if (layer.separate) max = std::max(max, layer.up.gather_bytes(pairs));
  }
  return max;
}

ExpertMat MappedExpertPair::Projection::gather(uint8_t* buffer, const int* ids, int* compact, int pairs,
                                               cudaStream_t st) const {
  GatherPlanes planes;
  auto staged = copies(buffer, pairs, &planes);
  gather_expert_planes(planes, ids, compact, pairs, st);
  return staged;
}

ExpertMat MappedExpertPair::Projection::copies(uint8_t* buffer, int pairs, GatherPlanes* out) const {
  GatherPlanes& planes = *out;
  planes = {};
  auto copy = [&](auto& ptr, size_t stride, size_t offset) {
    if (!ptr || !stride) return;
    const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
    planes.plane[planes.count++] = {reinterpret_cast<const uint8_t*>(ptr), buffer + offset, stride, blocks};
    planes.blocks += blocks;
    ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(buffer + offset);
  };
  const size_t data = payload / mat.n_experts, scale = scales / mat.n_experts, exps = e8 / mat.n_experts;
  const size_t scale_at = checkpoint_align(size_mul(data, pairs));
  const size_t e8_at = scale_at + checkpoint_align(size_mul(scale, pairs));
  const size_t gains_at = e8_at + checkpoint_align(size_mul(exps, pairs));
  auto staged = mat;
  copy(staged.w, data, 0);
  copy(staged.q, data, 0);
  copy(staged.blk.data, data, 0);
  copy(staged.s, scale, scale_at);
  copy(staged.blk.scales, scale, scale_at);
  copy(staged.blk.e8, exps, e8_at);
  copy(staged.rs, sizeof(float), gains_at);
  staged.n_experts = pairs;
  if (staged.blk.data) staged.blk.rows = pairs * staged.N;
  return staged;
}

void MappedExpertPair::PromptPlane::upload(cudaStream_t stream) const {
  if (!bytes) return;
  if (paged) {
    paged->copy_to(dest, bytes, stream);
    return;
  }
  if (!view.va) {
    CK(cudaMemcpyAsync(dest, source, bytes, cudaMemcpyDeviceToDevice, stream));
    return;
  }
  const size_t gran = vmm_granularity();
  for (size_t p = 0; p < hot->size();) {
    if ((*hot)[p]) {
      ++p;
      continue;
    }
    const size_t start = p * gran;
    do { ++p; } while (p < hot->size() && !(*hot)[p]);
    const size_t end = std::min(bytes, p * gran);
    CK(cudaMemcpyAsync(dest + start, source + start, end - start, cudaMemcpyDeviceToDevice, stream));
  }
}

void ExpertAddressSpace::init_prefill(flyx_bmodel* model, const std::array<size_t, 3>& slots) {
  const audit::Scope audit_scope("staging", "expert prompt slots");
  std::array<uint8_t*, 3> backing{};
  for (size_t i = 0; i < slots.size(); ++i) {
    backing[i] = static_cast<uint8_t*>(expert_pages(slots[i], slots[i], &prefill_backing_[i]));
    if (backing[i]) model->bytes = size_add(model->bytes, slots[i]);
  }
  prefill_ring_.allocate(model, slots, false, nullptr, backing);
  for (auto& pair : pairs_) {
    if (pair.stage_min_rows == INT_MAX || pair.deferred) continue;  // deferred: no planes to stage from
    for (int k = 0; k < 3; ++k) {
      if (k == 1 && !pair.separate) continue;
      auto& projection = k == 0 ? pair.gate : k == 1 ? pair.up : pair.down;
      const size_t i = size_t(prompt_slot(pair.separate, k, slots[2] != 0));
      auto& mat = projection.prompt = projection.mat;
      size_t first = 0;
      auto bind = [&](auto& ptr, size_t bytes, size_t index) {
        if (!ptr || !bytes) return;
        auto it = std::find_if(planes_.begin(), planes_.end(), [&](const Plane& plane) {
          return static_cast<const void*>(ptr) == plane.data;
        });
        if (it == planes_.end()) throw std::logic_error("missing prompt expert plane");
        if (it->hot.empty()) return;  // small resident plane, already directly addressable
        auto& p = projection.planes[index];
        p.bytes = bytes;
        p.first = first;
        p.hot = &it->hot;
        p.slot = &prefill_backing_[i];
        p.source = it->data;
        p.paged = it->paged.get();
        first = size_add(first, it->hot.size());
        if (first > slots[i] / granule_) throw std::logic_error("expert projection exceeds prefill slot");
        if (backing[i] && !it->paged) {
          std::vector<unsigned long long> handles(it->hot.size());
          for (size_t j = 0; j < handles.size(); ++j)
            handles[j] = it->hot[j] ? it->memory.handles[j] : p.slot->handles[p.first + j];
          p.dest = static_cast<uint8_t*>(expert_page_view(handles, &p.view));
        }
        if (p.dest) it->views.push_back(&p);
        else p.dest = prefill_ring_.device(i) + p.first * granule_;
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(p.dest);
      };
      bind(mat.w, projection.payload, 0);
      bind(mat.q, projection.payload, 0);
      bind(mat.blk.data, projection.payload, 0);
      bind(mat.s, projection.scales, 1);
      bind(mat.blk.scales, projection.scales, 1);
      bind(mat.blk.e8, projection.e8, 2);
    }
  }
}

bool ExpertAddressSpace::hold_prefill(const MoeBlock& f, cudaStream_t stream) {
  if (paged_released_) return false;
  release_prefill();
  const bool separate = f.mapped->separate;
  if (separate && !prefill_ring_.capacity(2)) return false;
  PrefillHold hold;
  hold.pipe = std::make_unique<StagingRing<3>::Pipeline>(prefill_ring_, stream);
  hold.pair = f.mapped;
  for (int k = 0; k < 3; ++k) {
    if (k == 1 && !separate) continue;
    const auto& projection = k == 0 ? f.mapped->gate : k == 1 ? f.mapped->up : f.mapped->down;
    hold.pipe->enqueue_with(size_t(prompt_slot(separate, k, true)), [&](uint8_t*, size_t, cudaStream_t copy) {
      for (const auto& plane : projection.planes) plane.upload(copy);
    });
  }
  hold_ = std::move(hold);
  return true;
}

void ExpertAddressSpace::release_prefill() {
  if (hold_.pipe)
    for (size_t i = 0; i < 3; ++i)
      if (hold_.pipe->pending(i)) hold_.pipe->release(i);
  hold_ = {};
}

void ExpertAddressSpace::prefill(const Pass& ps, const MoeBlock& f, const MoeScratch* sc, float* out, bool accumulate,
                                 bool fused) {
  const auto& b = ps.v.b;
  const auto& launch = ps.v.L;
  const int H = f.hidden, I = f.inter, K = f.top_k, R = ps.rows;
  const bool separate = f.mapped->separate;
  int grouped = 0;
  // A layer-major pass's sub-pass (hold_prefill): the projections already staged for the node, the slots released
  // after the last sub-pass's use.
  const bool held = hold_.pair == f.mapped && hold_.pipe && ps.sub >= 0;
  for (int k = 0; k < 3; ++k) {
    if (k == 1 && !separate) continue;
    const auto& projection = k == 0 ? f.mapped->gate : k == 1 ? f.mapped->up : f.mapped->down;
    const size_t slot = size_t(prompt_slot(separate, k, prefill_ring_.capacity(2) != 0));
    const auto& mat = projection.prompt;
    std::optional<StagingRing<3>::Lease> lease;
    if (held) {
      if (!hold_.waited[slot]) hold_.pipe->wait(slot);
      hold_.waited[slot] = true;
    } else {
      lease.emplace(prefill_ring_, slot, launch.st, [&](uint8_t*, size_t, cudaStream_t copy) {
        for (const auto& plane : projection.planes) plane.upload(copy);
      });
      lease->wait();
    }
    if (k < 2 && separate) {
      // moe_layer's: each projection writes I raw rows of its own dtype into one half of [R, K, 2I], then SwiGLU.
      grouped = moe_gate_up(b.h, H, mat, b.moe_idx, R, K, I, H, f.act, false, b.moe_gu + (k ? I : 0), 2 * I, sc,
                            launch);
      if (k) swiglu(b.moe_gu, 2 * I, I, b.moe_act, I, R * K, launch.st);
    } else if (!k) {
      grouped = moe_gate_up(b.h, H, mat, b.moe_idx, R, K, I, H, f.act, fused, fused ? b.moe_act : b.moe_gu,
                            fused ? I : 2 * I, sc, launch);
      if (!fused)
        moe_act_rows(b.moe_gu, 2 * I, I, f.act, b.moe_idx, b.moe_act, I, R * K, launch.st,
                     moe_situ_exact(launch, R, mat));
    } else {
      moe_down(b.moe_act, I, mat, b.moe_idx, b.moe_w, R, K, H, I, out, H, accumulate, sc, launch, nullptr, grouped,
               f.down_b);
    }
    if (lease) lease->release();
    else if (ps.sub + 1 == ps.subs && hold_.pipe->pending(slot)) hold_.pipe->release(slot);
  }
}

ExpertAddressSpace::Plane& ExpertAddressSpace::describe_plane(int weight, size_t bytes, size_t experts, size_t hot,
                                                             size_t layer_max_stride) {
  granule_ = vmm_granularity();
  // A small gain plane takes its exact number of bytes using the model allocator.
  auto& plane = planes_.emplace_back();
  plane.weight = weight;
  plane.stride = bytes / experts;
  plane.layer_max_stride = layer_max_stride ? layer_max_stride : plane.stride;
  if (bytes < granule_ && (movable_ ? plane.layer_max_stride >= (granule_ + experts - 1) / experts : hot != 0))
    return plane;
  const size_t total = size_add(bytes, granule_ - 1) / granule_ * granule_;
  const size_t slots = movable_ ? hot : mapped_layer_resident_slots(plane.layer_max_stride, experts, hot, granule_);
  const size_t device = mapped_plane_device_pages(total / granule_, plane.stride, experts, slots, granule_) * granule_;
  plane.hot.resize(total / granule_);
  std::fill_n(plane.hot.begin(), device / granule_, 1);
  return plane;
}

void ExpertAddressSpace::describe_weight(int weight, size_t experts, size_t hot, size_t layer_max_stride,
                                         size_t payload, size_t scales, size_t gains) {
  if (std::any_of(planes_.begin(), planes_.end(), [weight](const Plane& p) { return p.weight == weight; })) return;
  auto& data = describe_plane(weight, payload, experts, hot, layer_max_stride);
  const size_t stride = data.stride;
  for (size_t bytes : {scales, gains}) {
    if (!bytes) continue;
    auto& plane = describe_plane(weight, bytes, experts, hot, layer_max_stride);
    plane.is_scale = true;
    plane.payload_stride = stride;
  }
}

void ExpertAddressSpace::describe_move_step(int weight, int step) {
  const int prefix_step = std::max(1, step);
  auto [it, added] = move_steps_.try_emplace(weight, prefix_step);
  if (!added && it->second != prefix_step) throw std::invalid_argument("shared experts disagree on the residency grid");
}

void* ExpertAddressSpace::allocate(flyx_bmodel* model, int weight, size_t bytes, size_t experts, size_t hot,
                                   size_t layer_max_stride) {
  if (!bytes) return nullptr;
  movable_ = !model->opt.layer_residency.empty();
  Plane* planned = nullptr;
  if (preordered_load_) {
    for (auto& p : planes_) {
      if (p.weight == weight && !p.data) {
        planned = &p;
        break;
      }
    }
    if (!planned || planned->stride != bytes / experts)
      throw std::logic_error("mapped expert allocation disagrees with its load plan");
  }
  auto& plane = planned ? *planned : describe_plane(weight, bytes, experts, hot, layer_max_stride);
  if (plane.hot.empty()) {
    plane.data = model->alloc<uint8_t>(bytes);
    return plane.data;
  }
  const size_t device = std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)) * granule_;
  const size_t total = plane.hot.size() * granule_;
  if (auto step = move_steps_.find(weight); step != move_steps_.end()) {
    std::vector<size_t> cuts{0, device, total};
    for (size_t prefix = size_t(step->second); prefix < experts; prefix += size_t(step->second))
      cuts.push_back(granule_ * mapped_plane_device_pages(plane.hot.size(), plane.stride, experts, prefix, granule_));
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::vector<WeightPages::Placement> placement;
    placement.reserve(cuts.size() - 1);
    for (size_t i = 1; i < cuts.size(); ++i) {
      const bool resident = cuts[i] <= device;
      // GPU handles follow the prefix grid. Their optional host caches
      // can lend individual pages to a wider temporary cold prefix.
      placement.push_back({cuts[i] - cuts[i - 1], resident, false, resident});
    }
    if (device) device_room(device, pieces_floor());
    plane.paged = std::make_unique<WeightPages>();
    plane.paged->bind(placement);
    plane.data = plane.paged->data();
  } else {
    const auto placement = planned ? std::span<const uint8_t>(plane.hot) : std::span<const uint8_t>{};
    plane.data = static_cast<uint8_t*>(expert_pages(bytes, device, &plane.memory, placement));
    if (!plane.data) throw std::runtime_error("mapped expert pages unavailable");
  }
  model->bytes = size_add(model->bytes, device);
  const size_t pinned = total - device;
  model->pinned_bytes = size_add(model->pinned_bytes, pinned);
  model->host_bytes = size_add(
      model->host_bytes, size_add(pinned, size_mul(plane.hot.size(), sizeof(uint8_t) + sizeof(unsigned long long))));
  return plane.data;
}

bool ExpertAddressSpace::ensure_move_streams(flyx_bmodel* model) {
  if (std::none_of(planes_.begin(), planes_.end(), [](const Plane& plane) { return bool(plane.paged); })) return false;
  // Once each: CudaStream::create makes a new stream on every call, and the one it replaced would leak.
  if (!static_cast<cudaStream_t>(move_stream_)) move_stream_.create();
  if (model->opt.expert_hybrid && !static_cast<cudaStream_t>(adapt_stream_)) adapt_stream_.create();
  return true;
}

void ExpertAddressSpace::cache_movable_pages(flyx_bmodel* model, size_t pinned_headroom,
                                             std::optional<uint64_t> admitted_room) {
  struct Cache {
    WeightPages* plane;
    size_t index, expert_end;
  };
  std::vector<Cache> order;
  for (auto& plane : planes_) {
    if (!plane.paged) continue;
    for (size_t i = 0; i < plane.paged->chunks().size(); ++i) {
      const auto& chunk = plane.paged->chunks()[i];
      if (chunk.resident())
        order.push_back({plane.paged.get(), i, (chunk.offset + chunk.bytes) / plane.stride});
    }
  }
  if (!ensure_move_streams(model)) return;
  const uint64_t before = query_pinned_budget(model->opt);
  DevicePieces headroom;
  // The session's paged storage and the canonical pool use the same driver
  // allocation. A cudaHostAlloc probe does not reserve this WDDM quota.
  // Keep the same minimum reserve as pinned_left for WDDM's later session
  // allocations, whose plan can require more pages than the open-time quote.
#ifdef _WIN32
  pinned_headroom = size_add(pinned_headroom, size_t(512) << 20);
#endif
  try {
    if (!expert_pages(std::max(pinned_headroom, granule_), 0, &headroom)) return;
    CK(cudaMemset(reinterpret_cast<void*>(headroom.va), 0, headroom.bytes));
    CK(cudaDeviceSynchronize());
  } catch (const OutOfHostMemory&) {
    return;
  }
  std::stable_sort(order.begin(), order.end(), [](const Cache& a, const Cache& b) { return a.expert_end > b.expert_end; });
  uint64_t room = query_pinned_budget(model->opt);
  const uint64_t held = size_add(model->pinned_bytes, headroom.bytes);
  if (model->opt.pinned_host_mb >= 0) room -= std::min(room, held);
  else room = std::min(room, before - std::min<uint64_t>(before, headroom.bytes));
  if (admitted_room) room = std::min(room, *admitted_room - std::min(*admitted_room, held));
  for (const auto& item : order) {
    const size_t bytes = item.plane->chunks()[item.index].bytes;
    if (bytes > room) continue;
    try {
      item.plane->pin(item.index);
    } catch (const OutOfHostMemory&) {
      break;  // the OS can tighten its live budget while the weights are loading
    }
    room -= bytes;
    model->pinned_bytes += bytes;
    model->host_bytes = size_add(model->host_bytes, bytes);
  }
}

void* ExpertAddressSpace::rows(flyx_bmodel* model, int weight, size_t bytes, size_t experts) {
  if (!bytes) return nullptr;
  granule_ = vmm_granularity();  // the step of the moves' copies
  auto& plane = planes_.emplace_back();
  plane.weight = weight;
  plane.stride = bytes / experts;
  plane.data = model->alloc<uint8_t>(bytes);
  return plane.data;
}

void ExpertAddressSpace::describe_layer(flyx_bmodel* model, int gate, int down, int resident, size_t n,
                                        const std::array<const flyx_tensor_view*, 4>& views, int up,
                                        const flyx_tensor_view* up_view, const uint16_t* expert_prior) {
  verbose_ = model->verbose != 0;
  exact_layer_counts_ = !model->opt.layer_gpu_experts.empty();
  if (up >= 0 && !ups_.emplace(gate, up).second && ups_.at(gate) != up)
    throw std::logic_error("a mapped layer's gate with two separately stored ups");
  auto [it, added] = histograms_.try_emplace({gate, down}, n);
  auto& h = it->second;
  h.planned = resident;
  if (added) {
    profiles_enabled_ = model->opt.expert_adapt && model->opt.expert_profile != "0";
    if (profiles_enabled_) {
      profile_ = expert_profile_folder(model->opt.expert_profile);
      learned_cache_ = !profile_.empty() && model->opt.strata_profile == strata_profile::Mode::automatic;
      if (expert_prior && std::any_of(expert_prior, expert_prior + n, [](uint16_t v) { return v != 0; }))
        h.prior.assign(expert_prior, expert_prior + n);
      if (verbose_ && model->opt.profile) {
        const uint64_t router = fingerprint_tensor(fingerprint_tensor(kFingerprintSeed, views[0], true), views[1], true);
        std::fprintf(stderr, "flyx-cuda: expert router %d %d %016llx\n", gate, down,
                     static_cast<unsigned long long>(router));
      }
    }
    if (!profile_.empty()) {
      for (size_t i = 0; i < views.size(); ++i)
        fingerprint_ = fingerprint_tensor(fingerprint_, views[i], i < 2);
      fingerprint_ = fingerprint_tensor(fingerprint_, up_view, false);  // none where gate|up is one stored tensor
    }
  }
}

void ExpertAddressSpace::attach(flyx_bmodel* model, MoeBlock& block, int gate, int down, int resident,
                                const std::array<const flyx_tensor_view*, 4>& views, int up,
                                const flyx_tensor_view* up_view, const uint16_t* expert_prior,
                                std::shared_ptr<const PagedExpertLayer> deferred) {
  const size_t n = block.n_experts;
  describe_layer(model, gate, down, resident, n, views, up, up_view, expert_prior);
  auto& h = histograms_.at({gate, down});
  if (!h.device) {
    h.device = model->alloc<uint32_t>(2 * n);
    h.slots = model->alloc<int>(n);
    h.resident = model->alloc<uint8_t>(n);
    CK(cudaMemset(h.device, 0, 2 * n * sizeof(uint32_t)));
    CK(cudaMemcpy(h.slots, h.order.slot.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    model->host_bytes += n * (3 * sizeof(uint32_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t));
    if ((!movable_ || model->opt.expert_hybrid) && model->opt.expert_adapt && !scratch_)
      scratch_ = model->alloc<uint8_t>(vmm_granularity());
  }
  {
    auto projection = [&](int weight, const ExpertMat& mat, MappedExpertPair::Projection& result) {
      result.mat = mat;
      size_t payload_stride = 0;
      for (const auto& plane : planes_) {
        if (plane.weight != weight) continue;
        const size_t bytes = plane.stride * block.n_experts;
        const void* addr = plane.data;
        if (addr == mat.w || addr == mat.q || addr == mat.blk.data) {
          result.payload = bytes;
          payload_stride = plane.stride;
        }
        if (addr == mat.s || addr == mat.blk.scales) result.scales = bytes;
        if (addr == mat.blk.e8) result.e8 = bytes;
      }
      for (auto& plane : planes_) {
        if (plane.weight != weight) continue;
        const void* addr = plane.data;
        if (addr == mat.s || addr == mat.blk.scales || addr == mat.blk.e8 || addr == mat.rs) {
          plane.is_scale = true;
          plane.payload_stride = payload_stride;
        }
      }
    };
    auto& mapped = pairs_.emplace_back();
    // A deferred layer allocated no plane (expert_pack=publish): its templates match none, its sizes stay 0.
    mapped.deferred = std::move(deferred);
    if (mapped.deferred) mapped.deferred_resident = resident;
    projection(gate, block.gate_up, mapped.gate);
    projection(down, block.down, mapped.down);
    if (up >= 0) {
      projection(up, block.up, mapped.up);
      mapped.separate = true;
    }
    if (mapped.deferred) {
      // Gather sizing outlives migration, including on a load with no separate projection planes.
      auto size_projection = [](MappedExpertPair::Projection& dst, const PagedExpertProjection& p) {
        dst.payload = p.shape.payload;
        dst.scales = p.shape.scales;
      };
      size_projection(mapped.gate, mapped.deferred->gate_up);
      size_projection(mapped.down, mapped.deferred->down);
      if (mapped.separate) size_projection(mapped.up, mapped.deferred->up);
    }
    size_t max_stride = 0;
    for (const auto& plane : planes_)
      if (holds({gate, down}, plane.weight)) max_stride = std::max(max_stride, plane.stride);
    for (auto& plane : planes_)
      if (holds({gate, down}, plane.weight))
        plane.layer_max_stride = std::max(plane.layer_max_stride, max_stride);
    mapped.weights = {gate, down};
    mapped.hidden = block.hidden;
    mapped.top_k = block.top_k;
    mapped.situ_beta = moe_situ_beta(block.act);
    mapped.situ_linear_beta = moe_situ_linear_beta(block.act);
    mapped.base_act = moe_act_base(block.act);
    mapped.owner = this;
    mapped.gather = h.gather;
    mapped.resident = h.resident;
    mapped.biased = block.act.bias || block.down_b;
    block.mapped = &mapped;
    h.top_k = block.top_k;
    ++h.visits;
    h.biased = h.biased || mapped.biased;
    const bool cold_routes = expects_cold_route(block.n_experts, block.n_experts - resident, block.top_k);
    h.gather[0] = false;
    h.gather[1] = cold_routes && !h.biased;
    const int configured = model->opt.expert_prefill_min;
    if (model->opt.keep_expert_archive && (cold_routes || movable_ || (exact_layer_counts_ && model->opt.expert_adapt)))
      mapped.stage_min_rows =
          std::max(2, configured < 0 ? rows_per_expert_route(block.n_experts, block.top_k) : configured);
  }

  block.route_histogram = h.device;
  block.route_slots = h.slots;
  publish_residency({gate, down}, h);
}

// A wrong entry costs speed only: a gathered round reads an expert it takes for resident through its mapped pages.
void ExpertAddressSpace::publish_residency(std::pair<int, int> pair, Histogram& h) const {
  std::vector<uint8_t> resident(h.order.slot.size());
  for (size_t slot = 0; slot < resident.size(); ++slot) resident[slot] = this->resident(pair, slot) ? 1 : 0;
  std::vector<uint8_t> logical_resident(h.order.slot.size(), 0);
  for (size_t e = 0; e < logical_resident.size(); ++e) {
    const int slot = h.order.slot[e];
    if (slot >= 0 && size_t(slot) < resident.size()) logical_resident[e] = resident[size_t(slot)];
  }
  // Snapshot any live device counters as the new unit's baseline rather than zeroing h.device:
  // planner-OFF record_decode() tracks monotonic h.decode[i] - h.recorded[i] deltas and would
  // wrap unsigned subtraction if publish_residency cleared h.device behind its back.
  if (h.router_unit.needs_residency_reset(logical_resident) && h.device && !resident.empty()) {
    std::vector<uint32_t> live(resident.size() * 2, 0);
    CK(cudaMemcpy(live.data(), h.device, live.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<uint64_t> live_total(resident.size(), 0);
    for (size_t e = 0; e < resident.size(); ++e) {
      live_total[e] = uint64_t(live[e]) + uint64_t(live[resident.size() + e]);
    }
    h.router_unit.on_residency_published(logical_resident, &live_total);
  } else {
    h.router_unit.on_residency_published(logical_resident);
  }
  CK(cudaMemcpy(h.resident, resident.data(), resident.size(), cudaMemcpyHostToDevice));
  if (!h.cpu_ok) return;
  for (const auto& layer : pairs_)
    if (layer.weights == pair) {
      for (size_t slot = 0; slot < resident.size(); ++slot) resident[slot] = cpu_readable(layer, slot, false) ? 1 : 0;
      CK(cudaMemcpy(h.cpu_ok, resident.data(), resident.size(), cudaMemcpyHostToDevice));
      if (h.cpu_ok_down) {
        for (size_t slot = 0; slot < resident.size(); ++slot) resident[slot] = cpu_readable(layer, slot, true) ? 1 : 0;
        CK(cudaMemcpy(h.cpu_ok_down, resident.data(), resident.size(), cudaMemcpyHostToDevice));
      }
    }
}

// Every page of the expert's gate|up (and down when whole_pair) payload is host memory the CPU's workers may read,
// and so are its block scales (their mapped pages, or the host copy of a plane in device memory).
bool ExpertAddressSpace::cpu_readable(const MappedExpertPair& layer, size_t slot, bool whole_pair, int target) const {
  auto mat_readable = [&](const ExpertMat& mat, const void* cpu_scales) {
    const uint8_t* data = mat.packed() ? mat.blk.data : mat.q;
    const auto* scales = mat.packed() ? reinterpret_cast<const uint8_t*>(mat.blk.scales) : mat.s;
    bool payload = false, scale = cpu_scales && cpu_scales != static_cast<const void*>(scales);
    for (const auto& plane : planes_) {
      if (plane.data != data && plane.data != scales) continue;
      if (plane.data == scales && scale) continue;  // the host copy
      if (plane.hot.empty() || !plane.host_reads) return false;
      const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
      if (target >= 0) {
        const auto hot = mapped_plane_device_pages(plane.hot.size(), plane.stride, size_t(mat.n_experts),
                                                    size_t(target), granule_);
        if (first < hot) return false;
      } else {
        for (size_t p = first; p <= last; ++p)
          if (plane.hot[p]) return false;
      }
      (plane.data == scales ? scale : payload) = true;
    }
    return payload && scale && cpu_scales;
  };
  return mat_readable(layer.gate.mat, layer.cpu_scales) &&
         (!layer.separate || mat_readable(layer.up.mat, layer.up_cpu_scales)) &&
         (!whole_pair || (layer.hybrid_down && mat_readable(layer.down.mat, layer.down_cpu_scales)));
}

// plan_lowered serializes writers with the model graph mutex. A sequence freezes its row capacity
// before sizing its arena and uses ordinary mapped loads for a wider plan lowered later.
void ExpertAddressSpace::note_rows(int rows) {
  if (rows >= 1 && rows <= FLYX_MAX_ROWS && rows > planned_rows()) max_rows_.store(rows, std::memory_order_relaxed);
}

int ExpertAddressSpace::up_weight(std::pair<int, int> layer) const {
  const auto it = ups_.find(layer.first);
  return it != ups_.end() ? it->second : -1;
}

bool ExpertAddressSpace::holds(std::pair<int, int> layer, int weight) const {
  if (weight == layer.first || weight == layer.second) return true;
  const auto it = ups_.find(layer.first);
  return it != ups_.end() && it->second == weight;
}

bool ExpertAddressSpace::resident(std::pair<int, int> pair, size_t slot) const {
  for (const auto& plane : planes_) {
    if (plane.hot.empty() || !holds(pair, plane.weight)) continue;
    const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
    for (size_t p = first; p <= last; ++p)
      if (!plane.hot[p]) return false;
  }
  return true;
}

size_t ExpertAddressSpace::host_bytes(std::pair<int, int> pair, size_t slot) const {
  size_t bytes = 0;
  for (const auto& plane : planes_) {
    if (plane.hot.empty() || !holds(pair, plane.weight)) continue;
    const size_t begin = slot * plane.stride, end = begin + plane.stride;
    for (size_t p = begin / granule_; p < plane.hot.size() && p * granule_ < end; ++p)
      if (!plane.hot[p]) bytes += std::min(end, (p + 1) * granule_) - std::max(begin, p * granule_);
  }
  return bytes;
}

int ExpertAddressSpace::layer_resident_experts(const MappedExpertPair& layer) const {
  if (layer.deferred) return 0;  // No physical expert pages before the load publish.
  std::shared_lock<std::shared_mutex> pages(pages_mu_);
  const auto it = histograms_.find(layer.weights);
  const int n = layer.gate.mat.n_experts;
  if (it == histograms_.end() || n <= 0 || it->second.order.slot.size() != size_t(n)) return -1;
  int hot = 0;
  for (int e = 0; e < n; ++e) {
    const int slot = it->second.order.slot[size_t(e)];
    if (slot < 0 || slot >= n) return -1;
    if (resident(layer.weights, size_t(slot))) ++hot;
  }
  return hot;
}

int ExpertAddressSpace::layer_device_page_bytes(const MappedExpertPair& layer, int count, uint64_t* out,
                                               uint64_t* unbacked) const {
  if (layer.deferred) return 1;  // no pages until packed
  std::shared_lock<std::shared_mutex> pages(pages_mu_);
  const int n = layer.gate.mat.n_experts;
  if ((!exact_layer_counts_ && !movable_) || count < 0 || count > n) return 1;
  std::vector<size_t> counts, strides;
  size_t bytes = 0, unbacked_bytes = 0;
  for (const Plane& plane : planes_) {
    if (plane.hot.empty() || !holds(layer.weights, plane.weight)) continue;
    const size_t resident = movable_
        ? mapped_plane_device_pages(plane.hot.size(), plane.stride, size_t(n), size_t(count), granule_)
        : exact_plane_device_pages(plane.hot.size(), plane.stride, plane.layer_max_stride,
                                   size_t(n), size_t(count), granule_);
    if (plane.paged) {
      const size_t offset = resident * granule_;
      const auto chunks = plane.paged->chunks();
      const auto boundary = std::lower_bound(chunks.begin(), chunks.end(), offset,
                                            [](const auto& chunk, size_t value) { return chunk.offset < value; });
      if (offset != plane.paged->bytes() && (boundary == chunks.end() || boundary->offset != offset)) return 1;
      if (unbacked) unbacked_bytes = size_add(unbacked_bytes, plane.paged->unbacked_prefix_bytes(offset));
    }
    counts.push_back(resident);
    strides.push_back(plane.stride);
    bytes = size_add(bytes, size_mul(resident, granule_));
  }
  if (counts.empty() || leading_resident_experts(counts, strides, size_t(n), granule_) != size_t(count)) return 1;
  *out = bytes;
  if (unbacked) *unbacked = unbacked_bytes;
  return 0;
}

int ExpertAddressSpace::layer_prefill_copy_bytes(const MappedExpertPair& layer, int count, int32_t* min_rows,
                                                 uint64_t bytes[3]) const {
  if (layer.deferred) return 1;  // no planes to stage from
  std::shared_lock<std::shared_mutex> pages(pages_mu_);
  const int experts = layer.gate.mat.n_experts;
  if ((!exact_layer_counts_ && !movable_) || count < 0 || count > experts || layer.stage_min_rows == INT_MAX) return 1;
  *min_rows = layer.stage_min_rows;
  const std::array<const MappedExpertPair::Projection*, 3> projections{&layer.gate, &layer.up, &layer.down};
  for (size_t k = 0; k < projections.size(); ++k) {
    bytes[k] = 0;
    for (const auto& prompt : projections[k]->planes) {
      if (!prompt.bytes) continue;
      const auto plane = std::find_if(planes_.begin(), planes_.end(),
                                      [&](const Plane& p) { return &p.hot == prompt.hot; });
      if (plane == planes_.end()) return 1;
      const size_t resident = exact_plane_device_pages(plane->hot.size(), plane->stride, plane->layer_max_stride,
                                                         size_t(experts), size_t(count), granule_);
      // Match PromptPlane::upload, including the fallback that copies a whole projection plane.
      const size_t copied = prompt.view.va ? prompt.bytes - std::min(prompt.bytes, size_mul(resident, granule_))
                                           : prompt.bytes;
      bytes[k] = size_add(bytes[k], copied);
    }
  }
  return 0;
}

int ExpertAddressSpace::layer_expert_host_copy(const MappedExpertPair& layer, int expert) const {
  if (layer.deferred) return -1;  // no copy anywhere until packed
  std::shared_lock<std::shared_mutex> pages(pages_mu_);
  const int n = layer.gate.mat.n_experts;
  const auto it = histograms_.find(layer.weights);
  if (it == histograms_.end() || expert < 0 || expert >= n || it->second.order.slot.size() != size_t(n)) return -1;
  const int slot = it->second.order.slot[size_t(expert)];
  if (slot < 0 || slot >= n) return -1;
  bool any_paged = false;
  for (const auto& plane : planes_) {
    if (!holds(layer.weights, plane.weight)) continue;
    if (plane.hot.empty()) continue;  // wholly device-resident small plane (no host copy)
    any_paged = true;
    const size_t first = size_t(slot) * plane.stride / granule_;
    const size_t last = (size_t(slot + 1) * plane.stride - 1) / granule_;
    if (plane.paged) {
      const auto chunks = plane.paged->chunks();
      for (size_t i = 0; i < chunks.size(); ++i) {
        const auto& chunk = chunks[i];
        if (chunk.offset >= (last + 1) * granule_) break;
        if (chunk.offset + chunk.bytes > first * granule_ && !plane.paged->has_host(i)) return 0;
      }
    } else {
      for (size_t p = first; p <= last; ++p)
        if (plane.hot[p]) return 0;
    }
  }
  return any_paged ? 1 : 0;
}

int ExpertAddressSpace::layer_router_hits(const MappedExpertPair& layer, uint64_t* out_distinct, uint64_t* out_rows,
                                          uint64_t* per_expert, int32_t n_per_expert) const {
  if (layer.deferred) return -1;  // no residency to split its hits by until packed
  std::shared_lock<std::shared_mutex> pages(pages_mu_);
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = histograms_.find(layer.weights);
  const int n = layer.gate.mat.n_experts;
  if (it == histograms_.end() || n <= 0 || !it->second.device || it->second.order.slot.size() != size_t(n)) return -1;
  const Histogram& h = it->second;
  std::vector<uint32_t> live(size_t(n) * 2, 0);
  if (cudaMemcpy(live.data(), h.device, live.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
  return h.router_unit.summarize(
      h.order.slot, live.data(), live.data() + size_t(n),
      [&](size_t slot) { return resident(layer.weights, slot); }, out_distinct, out_rows, per_expert, n_per_expert);
}

void ExpertAddressSpace::select_gather(bool r1_only) {
  int kept = 0, classes = 0;
  bool changed = false;
  auto set_flag = [&](std::atomic<bool>& flag, bool value) {
    if (flag.exchange(value, std::memory_order_relaxed) != value) changed = true;
  };
  for (auto& [pair, h] : histograms_) {
    // The hybrid's kernels in a layer's rounds of each row class where a visit, its routes on host experts as often as
    // the layer's routes go to the CPU's now, is expected to save more with them than they cost (hybrid_visit_gain).
    if (!r1_only && h.hybrid_layer) {
      const MappedExpertPair* layer = h.hybrid_layer;
      uint64_t total = 0, host = 0;
      for (size_t i = 0; i < h.order.scores.size(); ++i) {
        total += h.order.scores[i];
        if (cpu_readable(*layer, h.order.slot[i])) host += h.order.scores[i];
      }
      for (int wide = 0; wide < 2 && total; ++wide) {
        const int pairs = std::min((wide ? kHybridTakeWideRows : 1) * h.top_k, layer->gate.mat.n_experts);
        const double gain =
            hybrid_visit_gain(layer->hybrid_take[wide], layer->hybrid_value[wide], pairs, double(host) / double(total));
        set_flag(h.hybrid[wide], gain > 0);
      }
      for (int wide = 0; wide < 2; ++wide) kept += h.hybrid[wide].load(), ++classes;
    }
    // Each layer gathers from its own share of rows with a host expert (kGatherRowShare) for multi-row rounds, and from
    // its expected cold routes per row against the load-time measured single-row gather saving/overhead (measure_reads)
    // for single-row decode rounds: its recent decode rows where it has some, else its routing scores, else uniform
    // slot occupancy on cold start.  One model-wide share against half the rows turned gathering off in every layer
    // once a well-placed profile brought it under, though rows still read host experts 40 to 50% of the time: a
    // server's next new session then decoded at half speed (IQ3_XXS at 71 of 128, 48.1 -> 20.1 tok/s; RTX 5070 Ti,
    // PCIe 5.0 x16, Core Ultra 7 265F).  On multi-session servers with an empty profile (RTX 5070 Ti, PCIe 5.0 x16, Core
    // Ultra 7 265K), against that rule, always and never: Q2_K_XL 96 141.3 tok/s (126.1, 141.8, 122.1), Q2_K_XL 112
    // 166.3 (158.0, 150.8, 161.3: some layers gather, others not), IQ3_XXS 71 101.5 (101.5, 100.0, 55.9); from 30%
    // of the rows IQ3_XXS fell to 97.4.
    double share = -1, cold_routes = 0;
    if (h.observed_rows > 0) {
      share = h.observed_host_rows / h.observed_rows;
      cold_routes = h.observed_cold_routes / h.observed_rows;
    } else {
      uint64_t total = 0, cold = 0;
      size_t cold_slots = 0;
      for (size_t i = 0; i < h.order.scores.size(); ++i) {
        const bool is_cold = !resident(pair, h.order.slot[i]);
        cold_slots += is_cold;
        total += h.order.scores[i];
        if (is_cold) cold += h.order.scores[i];
      }
      if (total > 0) {
        share = host_row_share(double(total), double(cold), h.top_k);
        cold_routes = double(h.top_k) * double(cold) / double(total);
      } else if (!h.order.slot.empty()) {
        cold_routes = double(h.top_k) * double(cold_slots) / double(h.order.slot.size());
      }
    }
    if (!r1_only && share >= 0) set_flag(h.gather[1], !h.biased && share >= kGatherRowShare);
    const bool r1 = r1_gather_save_per_cold_ > 0 && cold_routes * r1_gather_save_per_cold_ >= r1_gather_overhead_;
    set_flag(h.gather[0], !h.biased && r1);
  }
  if (changed) gather_gen_.fetch_add(1, std::memory_order_relaxed);
  if (verbose_) {
    int on_r1 = 0, on = 0;
    for (auto& [_, h] : histograms_) {
      on_r1 += h.gather[0].load(std::memory_order_relaxed);
      on += h.gather[1].load(std::memory_order_relaxed);
    }
    if (on_r1 != gathering_r1_)
      std::fprintf(stderr, "flyx-cuda: single-row rounds gather host experts in %d of %zu layers\n", on_r1,
                   histograms_.size());
    gathering_r1_ = on_r1;
    if (!r1_only) {
      if (on != gathering_)
        std::fprintf(stderr, "flyx-cuda: verification rounds gather host experts in %d of %zu layers\n", on,
                     histograms_.size());
      gathering_ = on;
    }
  }
  if (!r1_only && verbose_ && classes && kept != hybrid_kept_)
    std::fprintf(stderr, "flyx-cuda: hybrid cold experts: rounds with the hybrid's kernels in %d of %d layer row "
                         "classes (where a visit is expected to save more than they cost)\n", kept, classes);
  if (!r1_only) hybrid_kept_ = kept;
}

void ExpertAddressSpace::count_resident(size_t routes) {
  std::lock_guard lock(mutex_);
  full_routes_ += routes;
}
// Base placement keeps the device counters until its next observation.
// Record only the increment since the last request; a prefix-only turn can leave both counters intact.
bool ExpertAddressSpace::record_decode(std::pair<int, int> pair, Histogram& h) {
  const auto hybrid_layer = verbose_ && h.cpu_ok
                                ? std::find_if(pairs_.begin(), pairs_.end(),
                                               [&](const MappedExpertPair& layer) { return layer.weights == pair; })
                                : pairs_.end();
  bool changed = false;
  // The CPU path's residents for the same routes: the layer's planned count, first by heat (else the prior).
  std::vector<char> cpu_hot(h.decode.size(), 0);
  if (h.planned > 0) {
    const bool heated = std::any_of(h.heat.begin(), h.heat.end(), [](uint64_t v) { return v != 0; });
    std::vector<int> order(h.decode.size());
    std::iota(order.begin(), order.end(), 0);
    auto score = [&](int e) -> uint64_t {
      return heated ? h.heat[size_t(e)] : size_t(e) < h.prior.size() ? uint64_t(h.prior[size_t(e)]) : 0;
    };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score(a) > score(b); });
    for (int k = 0; k < std::min<int>(h.planned, int(order.size())); ++k) cpu_hot[size_t(order[size_t(k)])] = 1;
  }
  for (size_t i = 0; i < h.decode.size(); ++i) {
    const uint32_t delta = h.decode[i] - h.recorded[i];
    // A user request's decode routes as the placement served them (decode_counts: the plan chooser's).
    decode_routes_ += delta;
    if (delta && !resident(pair, h.order.slot[i])) {
      decode_cold_ += delta;
      if (verbose_) {
        request_host_routes_ += delta;
        request_host_bytes_ += delta * uint64_t(host_bytes(pair, h.order.slot[i]));
        if (hybrid_layer != pairs_.end() && cpu_readable(*hybrid_layer, h.order.slot[i])) request_cpu_routes_ += delta;
      }
    }
    if (delta && h.planned > 0 && !cpu_hot[i]) decode_cpu_cold_ += delta;
    h.heat[i] = add_routes(h.heat[i], delta);
    h.unsaved[i] = add_routes(h.unsaved[i], delta);
    changed |= delta != 0;
  }
  h.recorded = h.decode;
  return changed;
}

void ExpertAddressSpace::observe(bool between_requests) {
  uint64_t visited = full_routes_, resident = full_routes_;
  full_routes_ = 0;
  double sampled_rows = 0;
  for (auto& [pair, h] : histograms_) {
    const size_t n = h.order.scores.size();
    CK(cudaMemcpy(h.order.counts.data(), h.device, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.decode.data(), h.device + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
      h.router_unit.record_drained(i, uint64_t(h.order.counts[i]) + uint64_t(h.decode[i]));
    CK(cudaMemset(h.device, 0, 2 * n * sizeof(uint32_t)));
    if (user_started_) record_decode(pair, h);
    std::fill(h.recorded.begin(), h.recorded.end(), 0);
    uint64_t count = 0, cold = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t decode = h.decode[i];
      if (between_requests) {
        h.order.scores[i] = h.heat[i];
        pending_ |= decode != 0;
      } else if (user_started_ || !warm_start_) {
        h.order.scores[i] = h.order.scores[i] / 2 + uint64_t(h.order.counts[i]) + decode;
        pending_ |= h.order.counts[i] != 0 || decode != 0;
      }
      if (!decode) continue;
      count += decode;
      const bool hot = this->resident(pair, h.order.slot[i]);
      if (!hot) cold += decode;
    }
    if (count) {
      visited += count;
      resident += count - cold;
      // The histogram contains marginal slot frequencies. Estimate the chance that at least
      // one of the row's K slots is remote, using the placement that actually served the round.
      const double rows = double(count) / h.top_k;
      const double host_rows = rows * host_row_share(double(count), double(cold), h.top_k);
      sampled_rows += rows;
      if (user_started_ || !warm_start_) {
        h.observed_rows = 0.5 * h.observed_rows + rows;
        h.observed_host_rows = 0.5 * h.observed_host_rows + host_rows;
        h.observed_cold_routes = 0.5 * h.observed_cold_routes + double(cold);
      }
    }
  }
  CK(cudaStreamSynchronize(nullptr));  // the last histogram reset precedes the next nonblocking reader stream
  if (sampled_rows && (user_started_ || !warm_start_)) observed_rows_ = 0.5 * observed_rows_ + sampled_rows;
  hits_ += resident;
  slots_ += visited;
  if (verbose_ && visited)
    std::fprintf(stderr, "flyx-cuda: session decode expert cache hit rate %.2f%% (%llu/%llu routed slots)\n",
                 100. * resident / visited, static_cast<unsigned long long>(resident),
                 static_cast<unsigned long long>(visited));
}

void ExpertAddressSpace::rank_experts(bool upload) {
  std::vector<ExpertProfileLayer> layers;
  layers.reserve(histograms_.size());
  std::map<int, int> uses;
  size_t budget = 0;
  for (const auto& plane : planes_) budget += std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)) * granule_;
  for (auto& [pair, h] : histograms_) {
    ++uses[pair.first];
    ++uses[pair.second];
    if (const auto up = ups_.find(pair.first); up != ups_.end()) ++uses[up->second];
    size_t bytes = 0;
    for (const auto& plane : planes_)
      if (!plane.hot.empty() && holds(pair, plane.weight)) bytes += plane.stride;
    layers.push_back({h.order.scores, bytes, size_t(h.planned)});
  }
  const auto resident = rank_profile_residency(layers, budget, exact_layer_counts_);

  // Group a layer's hot experts before moving pages. Neighbours then share device pages even
  // when an expert or its scale plane is smaller than the driver's mapping granularity.
  size_t layer = 0;
  for (auto& [pair, h] : histograms_) {
    const int desired = int(resident[layer++]);
    const auto up = ups_.find(pair.first);
    if (uses[pair.first] != 1 || uses[pair.second] != 1 || (up != ups_.end() && uses[up->second] != 1)) continue;
    auto exchange = [&](int a, int b) {
      if (!upload) return;
      // Every plane of the layer, its separately stored up and its experts' rows included: the slots the routes map to
      // move whole.
      for (const auto& plane : planes_) {
        if (!holds(pair, plane.weight)) continue;
        for (size_t i = 0; i < plane.stride; i += granule_) {
          const size_t n = std::min(granule_, plane.stride - i);
          auto* x = plane.data + size_t(a) * plane.stride + i;
          auto* y = plane.data + size_t(b) * plane.stride + i;
          copy_page_bytes(scratch_, x, n, nullptr);
          copy_page_bytes(x, y, n, nullptr);
          copy_page_bytes(y, scratch_, n, nullptr);
        }
      }
    };
    size_t changed = h.order.update(desired, h.order.scores.data(), exchange, true);
    if (!exact_layer_counts_ && desired > 0) {
      // A multi-expert payload page straddling slot `desired - 1` shares its page score with the slots right after
      // `desired`.  Pack the next highest-scoring experts into that boundary page so promote(Load) never evicts a
      // payload page backing slot `desired - 1` in favor of a later unsorted host page.
      size_t padded = size_t(desired);
      for (const auto& plane : planes_) {
        if (plane.hot.empty() || plane.is_scale || !plane.stride || !holds(pair, plane.weight)) continue;
        const size_t last_pg = (size_t(desired) * plane.stride - 1) / granule_;
        const size_t pg_end_slots = std::min(h.order.id.size(), ((last_pg + 1) * granule_ + plane.stride - 1) / plane.stride);
        padded = std::max(padded, pg_end_slots);
      }
      if (padded > size_t(desired)) changed += h.order.update(int(padded), h.order.scores.data(), exchange, true);
    }
    if (changed && upload)
      CK(cudaMemcpy(h.slots, h.order.slot.data(), h.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
  if (upload) CK(cudaStreamSynchronize(nullptr));
}

std::pair<std::vector<ExpertAddressSpace::Page>, std::vector<ExpertAddressSpace::Page>>
ExpertAddressSpace::rank_pages(bool priced) {
  // Exact placement owns each layer's page count. Adaptive expert order can still change within its slots.
  if (exact_layer_counts_) return {};
  std::vector<Page> device, host;
  size_t order = 0;
  auto payload_hot = [&](int weight, size_t slot) {
    bool found = false;
    for (const auto& p : planes_) {
      if (p.weight != weight || p.is_scale || p.hot.empty()) continue;
      found = true;
      const size_t first = slot * p.stride / granule_, last = ((slot + 1) * p.stride - 1) / granule_;
      for (size_t pg = first; pg <= last; ++pg)
        if (!p.hot[pg]) return false;
    }
    return found;
  };
  for (auto& plane : planes_) {
    std::vector<uint64_t> scores;
    // A priced page's demand in the decode's terms: each expert's share of its layer's routes by the bytes of it the
    // page holds, by the routes a token takes there: the page's bytes a decoded row reads.
    double total = 0, read = 0;
    int routes = 1;  // a token's routes through the plane's layer: top_k at each of the program's visits to it
    for (const auto& [pair, h] : histograms_)
      if (holds(pair, plane.weight)) {
        scores.resize(h.order.id.size());
        for (size_t slot = 0; slot < scores.size(); ++slot) scores[slot] += h.order.scores[h.order.id[slot]];
        for (const auto s : h.order.scores) total += double(s);
        routes = h.top_k * h.visits;
        read = read_ms_per_byte(h);
      }
    // Priced: the ms a decoded row spends reading the page from host memory.
    const double per_route = !priced ? 1 : total > 0 ? routes * read / total : 0;
    for (size_t p = 0; p < plane.hot.size(); ++p) {
      const size_t start = p * granule_, end = std::min(start + granule_, scores.size() * plane.stride);
      double demand = 0;
      if (plane.is_scale && !priced) {
        // Unpriced (Load): a scale page packs many experts per granule; keep it on device whenever its hottest expert
        // clears the global payload cutoff so resident payloads remain whole across all planes.
        double peak = 0;
        for (size_t offset = start; offset < end;) {
          const size_t e = offset / plane.stride;
          peak = std::max(peak, double(scores[e]));
          offset = std::min(end, (e + 1) * plane.stride);
        }
        demand = peak * double(granule_);
      } else {
        for (size_t offset = start; offset < end;) {
          const size_t e = offset / plane.stride;
          const size_t next = std::min(end, (e + 1) * plane.stride);
          // Priced: evicting a scale page whose paired payload is on device breaks full residency for that expert
          // (forcing full-payload gather or host stalls), so count its payload stride beside its scale bytes.
          const size_t eff =
              (next - offset) +
              (plane.is_scale && plane.payload_stride && payload_hot(plane.weight, e) ? plane.payload_stride : 0);
          demand += double(scores[e]) * double(eff);
          offset = next;
        }
      }
      (plane.hot[p] ? device : host).push_back({demand * per_route, order++, &plane, p});
    }
  }
  auto less = [](const Page& a, const Page& b) {
    return a.frequency != b.frequency ? a.frequency < b.frequency : a.order < b.order;
  };
  std::sort(device.begin(), device.end(), less);
  std::sort(host.rbegin(), host.rend(), less);
  return {std::move(device), std::move(host)};
}

void ExpertAddressSpace::promote(Placement mode, double rows) {
  const auto started = std::chrono::steady_clock::now();
  // The CPU's workers leave the pages alone while expert contents and backings move (a visit rung and not answered is
  // refused), and take visits again once the residency, theirs included, is published.
  struct Quiet {
    ExpertAddressSpace* space;
    HybridPool* pool;
    Quiet(ExpertAddressSpace* s, HybridPool* p) : space(s), pool(p) {
      if (pool) pool->quiesce();
    }
    ~Quiet() {
      if (!pool) return;
      if (!space->movable_) space->refresh_scale_copies();
      pool->resume();
    }
  } quiet(this, hybrid_.get());
  if (movable_) {
    if (mode != Placement::Load && rows > 0) {
      measure_copies();
      const size_t swapped = copy_ms_per_byte_ > 0 ? exchange_experts(rows) : 0;
      if (swapped)
        for (auto& [pair, h] : histograms_) publish_residency(pair, h);
      select_gather(warm_start_ && !observed_rows_);
      if (verbose_ && mode == Placement::ColdPrompt)
        std::fprintf(stderr,
                     "flyx-cuda: paged prompt adaptation in %.3f ms, %.3f MB of experts swapped (%zu bytes, %.0f expected decode rows)\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                     double(swapped) / 1e6, swapped, rows);
    }
    return;
  }
  // Load: every move the scores ask for. Otherwise the moves the expected decode rows repay (moves_that_pay).
  const bool priced = mode != Placement::Load;
  if (priced && rows > 0) measure_copies();
  const bool pays = !priced || (rows > 0 && copy_ms_per_byte_ > 0);
  size_t swapped = 0;
  if (mode == Placement::Load) rank_experts(true);
  else if (mode == Placement::ColdPrompt && pays) swapped = exchange_experts(rows);
  const auto paged = std::chrono::steady_clock::now();
  auto [device, host] = rank_pages(priced);
  // A tie retains the existing backing.
  size_t limit = 0;
  while (limit < std::min(device.size(), host.size()) && host[limit].frequency > device[limit].frequency) ++limit;
  auto gains = [&](size_t from, size_t to) {  // ms a row each pair saves
    std::vector<double> g;
    for (size_t i = from; i < to; ++i) g.push_back(host[i].frequency - device[i].frequency);
    return g;
  };
  // Before a pair's cost is measured, its copies' bytes: two pages over the link; the first pair then measures it.
  if (priced) limit = pays ? moves_that_pay(gains(0, limit), rows, pair_ms_ > 0 ? pair_ms_ : 2 * double(granule_) *
                                                                                                copy_ms_per_byte_)
                           : 0;
  // Testing (expert_move_pairs_for_test): at least that many pairs, the best by their saving even where it is none.
  const size_t forced =
      mode == Placement::Load
          ? 0
          : std::min({size_t(g_forced_pairs.load(std::memory_order_relaxed)), device.size(), host.size()});
  limit = std::max(limit, forced);
  size_t exchanged = 0;  // the pairs whose backings changed places: device[k] and host[k], k < exchanged
  std::string refusal;
  // The pairs from `exchanged` to `to`; false where the driver refused a remap part way: the pair it refused and the
  // one before it in this batch (its prompt views may be half done) mapped as the tables say, and the pairs not
  // exchanged keep their backing, so the bytes the scratch copies swapped go back too.
  auto exchange = [&](size_t to) {
    const size_t from = exchanged;
    for (size_t k = from; k < to; ++k) {
      auto &a = device[k], &b = host[k];
      copy_expert_pages(a.plane->memory, a.index, b.plane->memory, b.index, scratch_);
    }
    if (to > from) CK(cudaStreamSynchronize(nullptr));  // scratch copies complete before either backing is unmapped
    try {
      while (exchanged < to) {
        auto &a = device[exchanged], &b = host[exchanged];
        exchange_expert_backing(a.plane->memory, a.index, b.plane->memory, b.index);
        a.plane->hot[a.index] = 0;
        b.plane->hot[b.index] = 1;
        ++exchanged;
        if (hybrid_) {
          // The page now host memory takes the CPU's reads again (a remap drops them); the one now device memory none.
          if (a.plane->host_reads && !grant_host_reads(a.plane->memory, a.index)) a.plane->host_reads = false;
          hybrid_->set_readable(a.plane->data, a.index, a.plane->host_reads);
          hybrid_->set_readable(b.plane->data, b.index, false);
        }
        // Rounds keep their original VA. Refresh the prompt aliases at the same quiescent boundary.
        for (auto* view : a.plane->views)
          replace_expert_view_page(view->view, a.index, view->slot->handles[view->first + a.index]);
        for (auto* view : b.plane->views)
          replace_expert_view_page(view->view, b.index, b.plane->memory.handles[b.index]);
      }
    } catch (const PageMoveRefused& e) {
      std::vector<std::pair<Plane*, size_t>> touched;
      for (size_t k = exchanged > from ? exchanged - 1 : from; k < std::min(exchanged + 1, to); ++k) {
        touched.emplace_back(device[k].plane, device[k].index);
        touched.emplace_back(host[k].plane, host[k].index);
      }
      if (!remap(touched))
        throw std::runtime_error(std::string("mapped expert pages: ") + e.what() + ", and mapping them back failed");
      for (size_t k = exchanged; k < to; ++k)
        copy_expert_pages(device[k].plane->memory, device[k].index, host[k].plane->memory, host[k].index, scratch_);
      CK(cudaStreamSynchronize(nullptr));
      refusal = e.what();
      return false;
    }
    return true;
  };
  auto ms_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  // A pair's cost is averaged over the exchanges actually performed, including a load that exchanges pages.
  // A pair timed alone carries a batch's fixed cost too (its fence and the driver's first calls: 1.2 to
  // 2.3 ms against 1.1 ms a pair in a batch, NVFP4 on an RTX 5070 Ti): it prices the rest only before anything else
  // was timed, and weighs as one pair after.
  auto timed = [&](double ms, size_t pairs) {
    pair_time_ += ms;
    pairs_timed_ += double(pairs);
    pair_ms_ = pair_time_ / pairs_timed_;
  };
  if (priced && limit && !(pair_ms_ > 0)) {
    // The first pair alone, timed: what the rest are priced at.
    const auto t = std::chrono::steady_clock::now();
    if (exchange(1)) {
      timed(ms_since(t), 1);
      limit = std::max(1 + moves_that_pay(gains(1, limit), rows, pair_ms_), forced);
    }
  }
  if (refusal.empty()) {
    const auto batch = std::chrono::steady_clock::now();
    const size_t from = exchanged;
    if (exchange(limit) && limit > from) timed(ms_since(batch), limit - from);
  }
  if (exchanged) {
    for (auto& [pair, h] : histograms_) publish_residency(pair, h);
    CK(cudaStreamSynchronize(nullptr));
  }
  if (exchanged || swapped)
    for (auto& plane : planes_) plane.lent_pages.clear();
  // Neither a cached slot frequency nor a startup calibration round describes verification of
  // a user reply. Keep the loader's verification gather choice until the warm placement has served real rows;
  // single-row gather flags still track the updated residency.
  if (mode != Placement::Load) {
    select_gather(warm_start_ && !observed_rows_);
    // what a switch's re-placement would take (switch_counts)
    redistribute_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    redistributed_ += exchanged;
  }
  if (verbose_ && priced)
    std::fprintf(stderr,
                 "flyx-cuda: redistributed %zu expert pages %s in %.1f ms, %.1f MB of experts swapped in %.1f of them: "
                 "the moves %.0f decode rows repay (a page pair %.2f ms; a host page read in place %.3f ms, copied "
                 "%.3f ms)\n",
                 exchanged, mode == Placement::BetweenRequests ? "between requests" : "at quiescence", ms_since(started),
                 double(swapped) / 1e6, std::chrono::duration<double, std::milli>(paged - started).count(), rows, pair_ms_,
                 (read_ms_per_byte_ > 0 ? read_ms_per_byte_ : copy_ms_per_byte_) * double(granule_),
                 copy_ms_per_byte_ * double(granule_));
  else if (verbose_)
    std::fprintf(stderr, "flyx-cuda: redistributed %zu expert pages at quiescence in %.1f ms\n", exchanged,
                 ms_since(started));
  if (!refusal.empty()) throw PageMoveRefused(refusal);
}

bool ExpertAddressSpace::remap(const std::vector<std::pair<Plane*, size_t>>& touched) {
  for (const auto& [plane, pg] : touched) {
    if (!remap_expert_page(plane->memory, pg, plane->memory.handles[pg])) return false;
    for (auto* view : plane->views)  // a host page reads through the prompt slot, a device page itself
      if (!remap_expert_page(view->view, pg,
                             plane->hot[pg] ? plane->memory.handles[pg] : view->slot->handles[view->first + pg]))
        return false;
    if (hybrid_) {
      if (!plane->hot[pg] && plane->host_reads && !grant_host_reads(plane->memory, pg)) plane->host_reads = false;
      hybrid_->set_readable(plane->data, pg, !plane->hot[pg] && plane->host_reads);
    }
  }
  return true;
}

bool ExpertAddressSpace::moves_due() {
  if (!moves_wait_) return true;
  --moves_wait_;
  return false;
}

void ExpertAddressSpace::move_refused(const PageMoveRefused& e) {
  ++refused_moves_;
  moves_wait_ = (1u << std::min(refused_moves_ - 1, 10u)) - 1;
  std::fprintf(stderr, "flyx-cuda: expert pages stay where they were (%s); the next try after %u more request "
               "boundaries\n", e.what(), moves_wait_);
}

bool ExpertAddressSpace::exchange_paged_plane(const Plane& plane, std::span<const SlotSwap> swaps,
                                               uint8_t* host_scratch, WeightSwapTiming& timing) {
  std::vector<WeightPages::Exchange> slots;
  for (const auto& swap : swaps)
    if (holds(swap.weights, plane.weight)) slots.push_back({size_t(swap.a) * plane.stride, size_t(swap.b) * plane.stride});
  if (slots.empty()) return false;
  if (plane.paged) {
    plane.paged->exchange_slots(slots, plane.stride, adapt_stream_, timing);
    return true;
  }
  const auto scale = std::find_if(scale_copies_.begin(), scale_copies_.end(),
                                  [&](const ScaleCopy& copy) { return copy.device == plane.data; });
  if (scale != scale_copies_.end()) {
    // No copy reads a scale mirror until the complete permutation is in place. Repeated slots upload once.
    auto* host = reinterpret_cast<uint8_t*>(scale->address);
    std::vector<size_t> touched;
    touched.reserve(2 * slots.size());
    for (const auto [a, b] : slots) {
      for (size_t offset = 0; offset < plane.stride; offset += granule_)
        timing.swap_host(host + a + offset, host + b + offset, host_scratch, std::min(granule_, plane.stride - offset));
      touched.push_back(a);
      touched.push_back(b);
    }
    std::sort(touched.begin(), touched.end());
    touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
    for (size_t at = 0; at < touched.size();) {
      const size_t start = touched[at++];
      size_t end = start + plane.stride;
      while (at < touched.size() && touched[at] == end) {
        ++at;
        end += plane.stride;
      }
      timing.copy(plane.data + start, host + start, end - start, cudaMemcpyHostToDevice, adapt_stream_);
    }
    return true;
  }
  for (const auto [a, b] : slots)
    for (size_t i = 0; i < plane.stride; i += granule_) {
      const size_t n = std::min(granule_, plane.stride - i);
      auto* x = plane.data + a + i;
      auto* y = plane.data + b + i;
      timing.copy(scratch_, x, n, cudaMemcpyDeviceToDevice, adapt_stream_);
      timing.copy(x, y, n, cudaMemcpyDeviceToDevice, adapt_stream_);
      timing.copy(y, scratch_, n, cudaMemcpyDeviceToDevice, adapt_stream_);
    }
  return true;
}

size_t ExpertAddressSpace::exchange_experts(double rows, std::vector<SlotSwap>* restoring) {
  const auto started = std::chrono::steady_clock::now();
  std::map<int, int> uses;
  for (const auto& [pair, h] : histograms_) {
    ++uses[pair.first];
    ++uses[pair.second];
    if (const auto up = ups_.find(pair.first); up != ups_.end()) ++uses[up->second];
  }
  // A slot's host share: the part of an expert's paged bytes P there that is host memory, which a route to it reads
  // over the link.  Swapping expert e in the slot with the larger share for f saves a row r (s_e - s_f) / S times the
  // two slots' shares' difference of P at the layer's read cost (read_ms_per_byte; S the layer's scores, r a row's
  // routes there: top_k at each visit): partly resident slots (a page shared with a neighbour, a plane's pages
  // resident where another's are not) count for what they hold.  It costs the expert's bytes B (P and those of its
  // small planes in model memory) at the swaps' measured rate (before any is measured, two crossings of the link at
  // the copy rate: one expert in, one out), so it pays over `rows` rows from (s_e - s_f) x share difference >=
  // S B swap / (r P read rows).
  const double swap = swap_ms_per_byte_ > 0 ? swap_ms_per_byte_ : 2 * copy_ms_per_byte_;
  size_t bytes = 0;
  size_t swapped_slots = 0;
  std::vector<SlotSwap> immediate;
  auto& planned_swaps = restoring ? *restoring : immediate;
  for (auto& [pair, h] : histograms_) {
    const auto up = ups_.find(pair.first);
    if (uses[pair.first] != 1 || uses[pair.second] != 1 || (up != ups_.end() && uses[up->second] != 1)) continue;
    size_t expert = 0, paged = 0;
    for (const auto& plane : planes_)
      if (holds(pair, plane.weight)) {  // every plane of the layer, a separately stored up and rows included
        expert += plane.stride;
        if (!plane.hot.empty()) paged += plane.stride;
      }
    double total = 0;
    for (const auto s : h.order.scores) total += double(s);
    const double least =
        std::ceil(total * double(expert) * swap / (h.top_k * h.visits * double(paged) * read_ms_per_byte(h) * rows));
    if (!(total > 0) || !paged || !(least < 1e18)) continue;
    std::vector<double> share(h.order.slot.size());
    for (const auto& plane : planes_) {
      if (plane.hot.empty() || !holds(pair, plane.weight)) continue;
      const size_t restored = restoring ? granule_ * mapped_plane_device_pages(
          plane.hot.size(), plane.stride, share.size(), size_t(h.planned), granule_) : 0;
      for (size_t slot = 0; slot < share.size(); ++slot) {
        const size_t begin = slot * plane.stride, end = begin + plane.stride;
        size_t host = 0;
        if (restoring) {
          if (end > restored) host = end - std::max(restored, begin);
        } else {
          for (size_t p = begin / granule_; p < plane.hot.size() && p * granule_ < end; ++p)
            if (!plane.hot[p]) host += std::min(end, (p + 1) * granule_) - std::max(begin, p * granule_);
        }
        share[slot] += double(host);
      }
    }
    for (double& host : share) host /= double(paged);
    const size_t swaps = h.order.exchange_by_share(share, h.order.scores.data(), [&](int a, int b) {
      if (movable_) {
        planned_swaps.push_back({pair, a, b});
        return;
      }
      for (const auto& plane : planes_) {
        if (!holds(pair, plane.weight)) continue;
        for (size_t i = 0; i < plane.stride; i += granule_) {
          const size_t n = std::min(granule_, plane.stride - i);
          const size_t offset_a = size_t(a) * plane.stride + i, offset_b = size_t(b) * plane.stride + i;
          auto* x = plane.data + offset_a;
          auto* y = plane.data + offset_b;
          copy_page_bytes(scratch_, x, n, nullptr);
          copy_page_bytes(x, y, n, nullptr);
          copy_page_bytes(y, scratch_, n, nullptr);
        }
      }
    }, std::max(1.0, least));
    if (swaps && !movable_)
      CK(cudaMemcpy(h.slots, h.order.slot.data(), h.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
    bytes += swaps * expert;
    swapped_slots += 2 * swaps;
  }
  if (!movable_) {
    CK(cudaStreamSynchronize(nullptr));
  } else if (!immediate.empty()) {
    WeightSwapTiming timing;
    timing.plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::vector<uint8_t> host_scratch(granule_);
    try {
      for (const auto& plane : planes_) exchange_paged_plane(plane, immediate, host_scratch.data(), timing);
      timing.wait(adapt_stream_);
    } catch (...) {
      cudaStreamSynchronize(adapt_stream_);
      throw;
    }
    for (const auto& [pair, h] : histograms_)
      if (std::any_of(immediate.begin(), immediate.end(), [&](const SlotSwap& swap) { return swap.weights == pair; }))
        CK(cudaMemcpy(h.slots, h.order.slot.data(), h.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (verbose_) timing.report(swapped_slots);
  }
  if (bytes && !restoring) {
    const double rate =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count() / double(bytes);
    swap_ms_per_byte_ = swap_ms_per_byte_ > 0 ? 0.5 * swap_ms_per_byte_ + 0.5 * rate : rate;
  }
  return bytes;
}

double ExpertAddressSpace::read_ms_per_byte(const Histogram& h) const {
  // A round that gathers copies each host expert it routes to once (at the copy rate, for all its rows); the
  // others read host pages in place, at the rate the load measured (measure_reads), the copy rate where it did not.
  if (h.gather[planned_rows() > 1].load(std::memory_order_relaxed) || !(read_ms_per_byte_ > 0))
    return copy_ms_per_byte_;
  return read_ms_per_byte_;
}

void ExpertAddressSpace::measure_copies() {
  if (copy_ms_per_byte_ > 0 || !scratch_) return;
  std::vector<const uint8_t*> pages;  // up to eight host pages, taken from the planes in turn
  for (size_t round = 0; pages.size() < 8; ++round) {
    bool more = false;
    for (const auto& plane : planes_) {
      size_t seen = 0;
      for (size_t p = 0; p < plane.hot.size() && pages.size() < 8; ++p)
        if (!plane.hot[p] && seen++ == round) {
          pages.push_back((plane.paged ? plane.paged->host_data() : plane.data) + p * granule_);
          more = true;
          break;
        }
    }
    if (!more) break;
  }
  if (pages.empty()) return;
  copy_page_bytes(scratch_, pages[0], granule_, nullptr);  // the kernel's module loaded outside the sample
  CudaEvent begin, end;
  begin.create(cudaEventDefault);
  end.create(cudaEventDefault);
  CK(cudaEventRecord(begin, nullptr));
  for (const auto* page : pages) copy_page_bytes(scratch_, page, granule_, nullptr);
  CK(cudaEventRecord(end, nullptr));
  CK(cudaEventSynchronize(end));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, begin, end));
  if (ms > 0) copy_ms_per_byte_ = double(ms) / double(pages.size() * granule_);
}

double ExpertAddressSpace::expected_rows(int decode_limit, cudaStream_t stream, int context_room) const {
  const auto session = stream ? sessions_learned_.find(stream) : sessions_learned_.end();
  const double replies =
      session != sessions_learned_.end() && session->second.rows >= 0 ? session->second.rows : learned_.rows;
  return expected_decode_rows(replies, mix_rows_, decode_limit, context_room, planned_rows());
}

std::filesystem::path ExpertAddressSpace::learned_file() const {
  char name[48];
  std::snprintf(name, sizeof(name), "learned-%016llx.txt", static_cast<unsigned long long>(fingerprint_));
  return profile_ / name;
}

void ExpertAddressSpace::save_learned() noexcept {
  std::lock_guard saving(save_mu_);
  std::string text;
  std::filesystem::path file;
  try {
    std::lock_guard lock(mutex_);
    if (!learned_due_ || !learned_cache_) return;
    learned_due_ = false;
    text = encode_learned(learned_);
    file = learned_file();
  } catch (...) {
    return;
  }
  // Written whole through a unique sibling temp file and renamed into place: a reader never sees half of it,
  // missing parent directories are created, wide paths stay intact on Windows, and a failure keeps the last file.
  if (!interfaces::write_file_atomic(file, text)) {
    std::lock_guard lock(mutex_);
    learned_due_ = true;
  }
}

std::map<int, std::pair<int, int>> ExpertAddressSpace::split_at(int experts) const {
  std::map<int, std::pair<int, int>> hot;
  auto paged = [&](int weight) {
    return std::any_of(planes_.begin(), planes_.end(),
                       [&](const Plane& p) { return p.weight == weight && !p.hot.empty(); });
  };
  for (const auto& g : split_) {
    auto cold = mapped_cold_split(g.experts, g.routed, g.layers.size(), experts);
    std::vector<size_t> with;
    size_t spare = 0, held = 0;
    for (size_t i = 0; i < g.layers.size(); ++i) {
      const auto up = ups_.find(g.layers[i].first);
      if (paged(g.layers[i].first) || paged(g.layers[i].second) || (up != ups_.end() && paged(up->second))) {
        with.push_back(i);
        held += size_t(cold[i]);
      } else {
        spare += size_t(cold[i]);
        cold[i] = 0;
      }
    }
    // A layer the load gave no host pages keeps every expert; the group's cold ones then spread evenly over the layers
    // with host pages (mapped_cold_split's rule over the layers that can take them), none past every expert.
    if (spare && !with.empty()) {
      const size_t total = held + spare, m = with.size();
      for (size_t k = 0; k < m; ++k)
        cold[with[k]] = int(std::min(size_t(g.experts), total / m + (k < total % m ? 1 : 0)));
    }
    for (size_t i = 0; i < g.layers.size(); ++i) {
      hot[g.layers[i].first] = hot[g.layers[i].second] = {g.experts - cold[i], g.experts};
      if (const auto up = ups_.find(g.layers[i].first); up != ups_.end()) hot[up->second] = hot[g.layers[i].first];
    }
  }
  return hot;
}

int ExpertAddressSpace::cold_routes(int rows, double* out, int n_out) {
  std::lock_guard lock(mutex_);  // the scores are written under it (observe, promote)
  if (histograms_.empty() || split_.empty() || n_out <= 0 || rows <= 0) return 0;
  int most = 0;
  for (const auto& g : split_) most = std::max(most, g.experts);
  const int n = std::min(n_out, most + 1);
  // Each mapped layer's experts in the placement's order (its scores, most first): tail[k], the experts past the k
  // first that `rows` rows route to, each expert taken by a row as often as top_k times its share of the scores (no
  // score yet: an even share).
  struct Layer {
    std::vector<double> tail;
    int visits = 0;  // a token's visits of the layer (a program can visit one layer's weights twice)
  };
  std::map<int, Layer> layers;  // by its gate|up weight, split_at's key
  for (const auto& mapped : pairs_) ++layers[mapped.weights.first].visits;
  for (const auto& [pair, h] : histograms_) {
    std::vector<uint64_t> scores(h.order.scores.begin(), h.order.scores.end());
    std::sort(scores.begin(), scores.end(), std::greater<>());
    const size_t e = scores.size();
    double total = 0;
    for (const uint64_t v : scores) total += double(v);
    Layer& l = layers[pair.first];
    l.tail.assign(e + 1, 0.0);
    for (size_t k = e; k-- > 0;) {
      const double share = total > 0 ? double(scores[k]) / total : 1.0 / double(e);
      const double taken = std::min(1.0, double(h.top_k) * share);  // a row's chance to route to this expert
      l.tail[k] = l.tail[k + 1] + (rows == 1 ? taken : 1.0 - std::pow(1.0 - taken, double(rows)));
    }
  }
  for (int experts = 0; experts < n; ++experts) {
    const auto hot = split_at(experts);
    double routes = 0;
    for (const auto& [gate, l] : layers) {
      if (l.tail.empty()) continue;
      const auto it = hot.find(gate);
      const int top = int(l.tail.size()) - 1, kept = it == hot.end() ? top : std::clamp(it->second.first, 0, top);
      routes += double(l.visits) * l.tail[size_t(kept)];
    }
    out[experts] = routes;
  }
  return n;
}

int ExpertAddressSpace::set_resident(flyx_bmodel* model, int experts, flyx_residency_cost* out) {
  if (paged_released_) return 2;
  const auto started = std::chrono::steady_clock::now();
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  // Never with residency changes off (no scratch page: expert_adapt=0) or after pages failed; only at quiescence: an
  // open request's rounds read the pages (request_boundary counts them).
  if (failed_ || !scratch_) return 2;
  if (requests_ != 0 && !(requests_ == 1 && prefill_barrier_.load(std::memory_order_acquire))) return 1;
  if (experts < 0) return 0;  // asked only (set_expert_residency's -1): a change would run now
  CK(cudaDeviceSynchronize());  // what idle sessions still have queued drains before a backing moves
  struct Quiet {  // the CPU's workers leave the pages alone meanwhile (as promote's)
    ExpertAddressSpace* space;
    HybridPool* pool;
    Quiet(ExpertAddressSpace* s, HybridPool* p) : space(s), pool(p) {
      if (pool) pool->quiesce();
    }
    ~Quiet() {
      if (!pool) return;
      space->refresh_scale_copies();
      pool->resume();
    }
  } quiet(this, hybrid_.get());
  uint32_t moved = 0;
  bool short_of_room = false;
  std::string room_why;  // which room was short: the device's or the host's (the pinned budget's)
  // The host pages a shrink may add: the pinned budget's room, as the load's plan fitted its pages to it (an explicit
  // pinned_host_mb net of this model's pins, else the live budget, already net of them).  A page past it stops the
  // change as the driver's refusal does, the pages before it standing.
  uint64_t pin_room = query_pinned_budget(model->opt);
  if (model->opt.pinned_host_mb >= 0) pin_room -= std::min<uint64_t>(pin_room, model->pinned_bytes);
  std::pair<Plane*, size_t> moving{nullptr, SIZE_MAX};  // the page being moved, if any
  std::string refusal;
  // A plane's pages on the device at a split by the load's aligned formula: every plane of a layer covers the same
  // complete resident slots (mapped_layer_resident_slots / mapped_plane_device_pages); every page where the layer
  // keeps every expert (the load's model memory), the last expert's tail among them.
  auto formula = [&](const std::map<int, std::pair<int, int>>& split, int n, const Plane& plane) {
    const auto it = split.find(plane.weight);
    const auto [hot, all] = it != split.end() ? it->second : std::pair<int, int>{n, INT_MAX};
    if (hot >= all) return plane.hot.size();
    const size_t slots =
        mapped_layer_resident_slots(plane.layer_max_stride, size_t(all), size_t(std::max(hot, 0)), granule_);
    return mapped_plane_device_pages(plane.hot.size(), plane.stride, size_t(all), slots, granule_);
  };
  // Each plane takes the formula's change between the split its pages were set to (the load's at first) and this one,
  // from the pages it holds: a warm start's placement across layers (promote) and the exchanges since keep their
  // difference from the formula, so the same split moves no page and a change and its way back return every plane's
  // pages (setting each plane to the formula's count undid that placement).  Pages a change stopped part way moved
  // (stopped_pages_) are no part of that difference, and what a plane's range cut off a target (clamped_pages_: every
  // page at every expert, none at none) still is: the way back from the most experts restores the placement.
  if (count_ < 0) count_ = model->opt.gpu_experts;
  if (stopped_pages_.size() != planes_.size()) stopped_pages_.assign(planes_.size(), 0);
  if (clamped_pages_.size() != planes_.size()) clamped_pages_.assign(planes_.size(), 0);
  const auto split = split_at(experts), was = split_at(count_);
  std::vector<size_t> targets(planes_.size(), 0), had(planes_.size(), 0);
  std::vector<int64_t> wanted(planes_.size(), 0);
  for (size_t i = 0; i < planes_.size(); ++i) {
    const Plane& plane = planes_[i];
    if (plane.hot.empty()) continue;
    had[i] = size_t(std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)));
    wanted[i] = int64_t(formula(split, experts, plane)) - int64_t(formula(was, count_, plane)) + int64_t(had[i]) +
                clamped_pages_[i] - stopped_pages_[i];
    targets[i] = size_t(std::clamp<int64_t>(wanted[i], 0, int64_t(plane.hot.size())));
  }
  try {
#ifdef _WIN32
    // A retry may ask for the unchanged split. Finish any retained cleanup even when no plane moves.
    if (model->opt.expert_relocate_batch) relocation_staging_.release();
#endif
    // The planes giving pages back first: their room is the device's for the ones taking pages.
    for (const bool giving : {true, false}) {
      for (size_t i = 0; i < planes_.size(); ++i) {
        Plane& plane = planes_[i];
        if (plane.hot.empty()) continue;  // a small plane in model memory: always resident
        const size_t target = targets[i];
        const size_t have = size_t(std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)));
        if (target == have || (target < have) != giving) continue;
        // A page's demand: its experts' scores by the bytes of them it holds (or peak expert score for scale planes).
        std::vector<uint64_t> scores;
        for (const auto& [pair, h] : histograms_)
          if (holds(pair, plane.weight)) {
            scores.resize(h.order.id.size());
            for (size_t slot = 0; slot < scores.size(); ++slot) scores[slot] += h.order.scores[h.order.id[slot]];
          }
        const bool shrink = target < have;
        const size_t n = shrink ? have - target : target - have;
        std::vector<std::pair<size_t, bool>> chosen;  // (page, came from plane.lent_pages LIFO)
        chosen.reserve(n);
        std::vector<uint8_t> queued(plane.hot.size(), 0);
        if (!shrink && !plane.lent_pages.empty()) {
          // Drop any stale entries already resident while preserving LIFO eviction order.
          plane.lent_pages.erase(std::remove_if(plane.lent_pages.begin(), plane.lent_pages.end(),
                                                [&](size_t pg) { return pg >= plane.hot.size() || plane.hot[pg] != 0; }),
                                 plane.lent_pages.end());
          for (auto it = plane.lent_pages.rbegin(); it != plane.lent_pages.rend() && chosen.size() < n; ++it) {
            if (!queued[*it]) {
              queued[*it] = 1;
              chosen.emplace_back(*it, true);
            }
          }
        }
        if (chosen.size() < n) {
          std::vector<std::pair<double, size_t>> pages_by;  // (demand, page) of the side that moves
          for (size_t pg = 0; pg < plane.hot.size(); ++pg) {
            if (bool(plane.hot[pg]) != shrink || queued[pg]) continue;
            const size_t start = pg * granule_, end = std::min(start + granule_, scores.size() * plane.stride);
            double demand = 0;
            if (plane.is_scale) {
              double peak = 0;
              for (size_t offset = start; offset < end;) {
                const size_t e = offset / plane.stride;
                peak = std::max(peak, double(scores[e]));
                offset = std::min(end, (e + 1) * plane.stride);
              }
              demand = peak * double(granule_);
            } else {
              for (size_t offset = start; offset < end;) {
                const size_t e = offset / plane.stride;
                const size_t next = std::min(end, (e + 1) * plane.stride);
                demand += double(scores[e]) * double(next - offset);
                offset = next;
              }
            }
            pages_by.emplace_back(demand, pg);
          }
          // Shrink: the coldest device pages leave (ties from the tail so cold-start planes stay prefix-aligned);
          // grow: the hottest remaining host pages come (ties from the front).
          std::sort(pages_by.begin(), pages_by.end(), [shrink](const auto& a, const auto& b) {
            if (a.first != b.first) return shrink ? a.first < b.first : a.first > b.first;
            return shrink ? a.second > b.second : a.second < b.second;
          });
          for (size_t k = 0; k < pages_by.size() && chosen.size() < n; ++k)
            chosen.emplace_back(pages_by[k].second, false);
        }
        auto publish = [&](size_t pg, bool from_lent) {
          plane.hot[pg] = shrink ? 0 : 1;
          if (shrink) {
            plane.lent_pages.push_back(pg);
          } else if (from_lent && !plane.lent_pages.empty() && plane.lent_pages.back() == pg) {
            plane.lent_pages.pop_back();
          }
          ++moved;
          if (shrink) {
            model->bytes -= std::min(model->bytes, granule_);
            model->pinned_bytes = size_add(model->pinned_bytes, granule_);
          } else {
            model->bytes = size_add(model->bytes, granule_);
            model->pinned_bytes -= std::min<size_t>(model->pinned_bytes, granule_);
          }
          if (hybrid_) {
            // A page now host memory takes the CPU's reads again (a remap drops them); one now device memory none.
            if (shrink && plane.host_reads && !grant_host_reads(plane.memory, pg)) plane.host_reads = false;
            hybrid_->set_readable(plane.data, pg, shrink && plane.host_reads);
          }
          // The prompt aliases follow (promote's rule): a host page reads through the prompt slot, a device page
          // itself.
          for (auto* view : plane.views)
            replace_expert_view_page(view->view, pg,
                                     shrink ? view->slot->handles[view->first + pg] : plane.memory.handles[pg]);
        };
#ifdef _WIN32
        if (model->opt.expert_relocate_batch) {
          // The pages the pinned budget holds move (the serial loop's stop, by count); past them the change stops.
          size_t fit = chosen.size();
          if (shrink && pin_room != UINT64_MAX) fit = std::min<size_t>(fit, size_t(pin_room / granule_));
          std::vector<size_t> pages;
          pages.reserve(fit);
          for (size_t i = 0; i < fit; ++i) pages.push_back(chosen[i].first);
          if (shrink && pin_room != UINT64_MAX) pin_room -= uint64_t(fit) * granule_;
          moving = {&plane, SIZE_MAX};
          relocate_expert_pages(plane.memory, pages, !shrink, &model->lent_pages, relocation_staging_, moving.second,
                                [&](size_t index) { publish(chosen[index].first, chosen[index].second); });
          if (fit < chosen.size())
            throw OutOfHostMemory("the pinned host memory budget holds no more expert pages");
          continue;
        }
#endif
        for (const auto& [pg, from_lent] : chosen) {
          if (shrink && pin_room < granule_)
            throw OutOfHostMemory("the pinned host memory budget holds no more expert pages");
          if (shrink && pin_room != UINT64_MAX) pin_room -= granule_;
          moving = {&plane, pg};
          relocate_expert_page(plane.memory, pg, !shrink, &model->lent_pages);
          publish(pg, from_lent);
        }
      }
    }
  } catch (const OutOfDeviceMemory& e) {
    short_of_room = true;  // refused before a page moved (relocate_expert_page's room check): the pages so far stand
    room_why = std::string("the device short of room for a page (") + e.what() + ")";
  } catch (const OutOfHostMemory& e) {
    short_of_room = true;  // a host page refused, before its page moved: the same
    room_why = std::string("the host short of room for a page (") + e.what() + ")";
  } catch (const PageMoveRefused& e) {
    // The page the driver refused mapped as the tables say (its old backing, or the new one with its views half done);
    // the pages moved before it stand.
    if (moving.second != SIZE_MAX && !remap({moving})) {
      failed_ = true;
      throw std::runtime_error(std::string("mapped expert pages: ") + e.what() + ", and mapping it back failed");
    }
    refusal = e.what();
  } catch (...) {
    failed_ = true;  // a backing half moved: the placement is no longer what the tables say
    throw;
  }
  if (refusal.empty() && !short_of_room) {
    count_ = experts;
    std::fill(stopped_pages_.begin(), stopped_pages_.end(), 0);
    for (size_t i = 0; i < planes_.size(); ++i) clamped_pages_[i] = wanted[i] - int64_t(targets[i]);
  } else {
    for (size_t i = 0; i < planes_.size(); ++i)
      if (!planes_[i].hot.empty())
        stopped_pages_[i] +=
            int64_t(std::count(planes_[i].hot.begin(), planes_[i].hot.end(), uint8_t(1))) - int64_t(had[i]);
  }
  // The pages moved reported before the tables are published, which can fail as the copy that stopped the change did:
  // the caller then still knows the pages moved (a way back), and the next change publishes them.  Until then the
  // tables name an expert's old place, which picks a path (gather, the CPU's share, which asks the pages' host reads
  // itself), never where a page is read: every page at its own address.
  out->pages = moved;
  out->bytes = uint64_t(moved) * granule_;
  if (moved || unpublished_) {
    unpublished_ = true;
    for (auto& [pair, h] : histograms_) publish_residency(pair, h);
    CK(cudaStreamSynchronize(nullptr));
    unpublished_ = false;
    // promote's rule: on a warm start the loader's verification gather (and hybrid) choice stands until real rows
    // were served; single-row gather flags still track the updated residency.
    select_gather(warm_start_ && !observed_rows_);
  }
  out->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: %u expert pages moved for %d resident experts a layer in %.1f ms\n", moved,
                 experts, out->ms);
  if (!refusal.empty()) return fail("expert residency: " + refusal + "; the pages moved before it stand");
  if (short_of_room)
    return fail_oom("expert residency: " + room_why + "; the " + std::to_string(moved) +
                    " pages moved before it stand");
  return 0;
}

bool ExpertAddressSpace::allows_exact_moves() const {
  return !paged_released_ && movable_ && !failed_;
}

int ExpertAddressSpace::expert_move_room(flyx_expert_move_room* out) const {
  std::shared_lock pages(pages_mu_);
  if (!out || !allows_exact_moves()) return 1;
  *out = {};
  if (donor_remap_bytes_) {
    out->donor_ms_per_byte = donor_remap_ms_ / double(donor_remap_bytes_);
    out->donor_samples = donor_samples_;
  }
  bool pooled = false;
  for (const auto& plane : planes_) {
    if (!plane.paged) continue;
    pooled = true;
    out->bytes += plane.paged->reclaimable_pinned_bytes();
  }
  return pooled ? 0 : 1;
}

void ExpertAddressSpace::move_exact(flyx_bmodel* model,
                                   std::span<const std::pair<const MappedExpertPair*, int>> target,
                                   flyx_layer_residency_cost& cost, std::span<const WeightPages::Change> dense,
                                   std::span<WeightPages* const> dense_donors) {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  if (!allows_exact_moves()) throw std::invalid_argument("this expert backing does not support exact moves");
  struct TableChange {
    Histogram* histogram;
    std::vector<uint8_t> before, after;
    RouterHitUnitTracker router_unit;
    std::vector<uint8_t> cpu_before, cpu_after, down_before, down_after;
    std::vector<int> slots_before;
  };
  std::vector<WeightPages::Change> moves(dense.begin(), dense.end());
  std::vector<TableChange> tables;
  std::map<std::pair<int, int>, int> counts;
  for (const auto& [pair, count] : target) {
    auto [it, inserted] = counts.emplace(pair->weights, count);
    if (!inserted) {
      if (it->second != count) throw std::invalid_argument("shared experts require matching residency");
      continue;
    }
    auto& h = histograms_.at(pair->weights);
    const size_t e = h.order.slot.size();
    if (count < 0 || size_t(count) > e) throw std::invalid_argument("expert count outside this layer");
    size_t complete = e;
    for (auto& p : planes_) {
      if (p.hot.empty() || !holds(pair->weights, p.weight)) continue;
      const size_t keep = mapped_plane_device_pages(p.hot.size(), p.stride, e, size_t(count), granule_);
      complete = std::min(complete, size_mul(keep, granule_) / p.stride);
      if (!p.paged) throw std::logic_error("exact expert plane was not bound to fixed weight pages");
      const size_t current = size_t(std::count(p.hot.begin(), p.hot.end(), uint8_t(1)));
      if (current == keep) continue;
      const auto chunks = p.paged->chunks();
      auto boundary = [&](size_t pages) {
        const size_t offset = pages * granule_;
        if (offset == p.paged->bytes()) return chunks.size();
        const auto at = std::lower_bound(chunks.begin(), chunks.end(), offset,
                                         [](const auto& chunk, size_t value) { return chunk.offset < value; });
        if (at == chunks.end() || at->offset != offset)
          throw std::invalid_argument("expert count splits a physical handle on its residency grid");
        return size_t(at - chunks.begin());
      };
      moves.push_back({p.paged.get(), boundary(std::min(current, keep)), boundary(std::max(current, keep)),
                       keep > current, FLYX_WEIGHT_ROUTED_EXPERT});
    }
    if (complete != size_t(count))
      throw std::invalid_argument("expert count cannot be represented by mapped pages");
    TableChange table{&h, std::vector<uint8_t>(e), std::vector<uint8_t>(e), h.router_unit, {}, {}, {}, {}, {}};
    for (size_t slot = 0; slot < e; ++slot) {
      table.before[slot] = resident(pair->weights, slot);
      table.after[slot] = slot < size_t(count);
    }
    auto cpu_masks = [&](bool down, std::vector<uint8_t>& before, std::vector<uint8_t>& after) {
      before.resize(e);
      after.resize(e);
      for (size_t slot = 0; slot < e; ++slot) {
        const auto& reader = h.hybrid_layer ? *h.hybrid_layer : *pair;
        before[slot] = cpu_readable(reader, slot, down);
        after[slot] = cpu_readable(reader, slot, down, count);
      }
    };
    if (h.cpu_ok) cpu_masks(false, table.cpu_before, table.cpu_after);
    if (h.cpu_ok_down) cpu_masks(true, table.down_before, table.down_after);
    tables.push_back(std::move(table));
  }
  const bool adapt_on_restore = hybrid_ && !failed_ && scratch_ && move_due_.load(std::memory_order_acquire) &&
      move_rows_ > 0 && (sessions_ == 1 || requests_ == 1) && counts.size() == histograms_.size() &&
      std::all_of(counts.begin(), counts.end(), [&](const auto& entry) {
        return histograms_.at(entry.first).planned == entry.second;
      }) && std::all_of(moves.begin(), moves.end(), [](const auto& move) { return move.to_device; });
  if (adapt_on_restore)
    for (auto& table : tables) table.slots_before = table.histogram->order.slot;

  // Reserve VRAM first, then plan the permutation against the restored layout. Exchange each plane before
  // the restore DMA reads its pinned backing. The next plane's exchange uses a separate stream.
  std::vector<SlotSwap> swaps;
  std::vector<const Plane*> exchanged;
  std::vector<uint8_t> host_scratch(adapt_on_restore ? granule_ : 0);
  WeightSwapTiming adapt_timing;
  CudaEvent adapt_start, adapt_end, adapt_ready;
  bool adapted = false;
  bool restore_failed = false;
  double adapt_ms = 0, calibration_ms = 0;
  size_t adapt_bytes = 0;
  std::function<void()> prepare;
  std::function<void(WeightPages*)> prepare_plane;
  if (adapt_on_restore) prepare = [&] {
    const auto began = std::chrono::steady_clock::now();
    try {
      measure_copies();
      const auto calibrated = std::chrono::steady_clock::now();
      calibration_ms = std::chrono::duration<double, std::milli>(calibrated - began).count();
      if (copy_ms_per_byte_ > 0) adapt_bytes = exchange_experts(move_rows_, &swaps);
      exchanged.reserve(planes_.size());
      adapt_timing.plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - calibrated).count();
      if (!swaps.empty()) {
        adapt_start.create(cudaEventDefault);
        adapt_end.create(cudaEventDefault);
        adapt_ready.create();
        CK(cudaEventRecord(adapt_start, adapt_stream_));
      }
      adapted = true;
    } catch (...) {
      failed_ = model->residency_failed = true;
      throw;
    }
    adapt_ms = calibration_ms + adapt_timing.plan_ms;
  };
  if (adapt_on_restore) prepare_plane = [&](WeightPages* restoring) {
    if (swaps.empty()) return;
    const auto began = std::chrono::steady_clock::now();
    bool queued = false;
    try {
      for (const auto& plane : planes_) {
        if (restoring && plane.paged.get() != restoring) continue;
        if (std::find(exchanged.begin(), exchanged.end(), &plane) != exchanged.end()) continue;
        if (exchange_paged_plane(plane, swaps, host_scratch.data(), adapt_timing)) {
          exchanged.push_back(&plane);
          queued = true;
        }
      }
      // Adaptation only touches the pinned aliases being restored and the live device ranges staying in place.
      // The new object mappings can be installed while these transfers run. Only the restore copy needs the wait.
      if (restoring && queued) {
        CK(cudaEventRecord(adapt_ready, adapt_stream_));
        CK(cudaStreamWaitEvent(move_stream_, adapt_ready, 0));
      }
      if (!restoring) {
        CK(cudaEventRecord(adapt_end, adapt_stream_));
        CK(cudaStreamWaitEvent(move_stream_, adapt_end, 0));
      }
    } catch (...) {
      cudaStreamSynchronize(adapt_stream_);
      restore_failed = true;
      throw;
    }
    adapt_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
  };
  size_t published = 0;
  auto publish = [&] {
    try {
      for (auto& table : tables) {
        auto& h = *table.histogram;
        const size_t e = h.order.slot.size();
        std::vector<uint8_t> logical(e);
        for (size_t expert = 0; expert < e; ++expert) logical[expert] = table.after[size_t(h.order.slot[expert])];
        if (table.router_unit.needs_residency_reset(logical)) {
          std::vector<uint32_t> live(2 * e);
          CK(cudaMemcpy(live.data(), h.device, live.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          std::vector<uint64_t> live_total(e);
          for (size_t expert = 0; expert < e; ++expert)
            live_total[expert] = uint64_t(live[expert]) + live[e + expert];
          table.router_unit.on_residency_published(logical, &live_total);
        }
        ++published;
        if (!swaps.empty())
          CK(cudaMemcpy(h.slots, h.order.slot.data(), e * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(table.histogram->resident, table.after.data(), table.after.size(), cudaMemcpyHostToDevice));
        if (!table.cpu_after.empty())
          CK(cudaMemcpy(table.histogram->cpu_ok, table.cpu_after.data(), table.cpu_after.size(), cudaMemcpyHostToDevice));
        if (!table.down_after.empty())
          CK(cudaMemcpy(table.histogram->cpu_ok_down, table.down_after.data(), table.down_after.size(),
                        cudaMemcpyHostToDevice));
      }
    } catch (...) {
      while (published) {
        const auto& table = tables[--published];
        restore_failed |= cudaMemcpy(table.histogram->resident, table.before.data(), table.before.size(),
                                     cudaMemcpyHostToDevice) != cudaSuccess;
        if (!table.cpu_before.empty())
          restore_failed |= cudaMemcpy(table.histogram->cpu_ok, table.cpu_before.data(), table.cpu_before.size(),
                                       cudaMemcpyHostToDevice) != cudaSuccess;
        if (!table.down_before.empty())
          restore_failed |= cudaMemcpy(table.histogram->cpu_ok_down, table.down_before.data(), table.down_before.size(),
                                       cudaMemcpyHostToDevice) != cudaSuccess;
        if (!swaps.empty())
          restore_failed |= cudaMemcpy(table.histogram->slots, table.slots_before.data(),
                                       table.slots_before.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess;
      }
      throw;
    }
  };
  WeightPageTiming timing[2][FLYX_WEIGHT_KINDS]{};
  std::vector<WeightPages*> pool;
  for (auto& plane : planes_)
    if (plane.paged) pool.push_back(plane.paged.get());
  pool.insert(pool.end(), dense_donors.begin(), dense_donors.end());
  struct ResumeHybrid {
    HybridPool* pool;
    ~ResumeHybrid() { if (pool) pool->resume(); }
  } resume{hybrid_.get()};
  // A visit that timed out on the GPU may still be reading the host alias.
  if (resume.pool) resume.pool->quiesce();
  try {
    WeightPages::move(moves, pool, move_stream_, timing, publish, &restore_failed, prepare, prepare_plane);
  } catch (...) {
    if (adapted && !restore_failed && !swaps.empty()) {
      try {
        WeightSwapTiming traffic;
        std::reverse(swaps.begin(), swaps.end());
        for (const auto* plane : exchanged) exchange_paged_plane(*plane, swaps, host_scratch.data(), traffic);
        traffic.wait(adapt_stream_);
        for (const auto& swap : swaps) {
          auto& order = histograms_.at(swap.weights).order;
          std::swap(order.slot[size_t(order.id[swap.a])], order.slot[size_t(order.id[swap.b])]);
          std::swap(order.id[swap.a], order.id[swap.b]);
        }
      } catch (...) {
        cudaStreamSynchronize(adapt_stream_);
        restore_failed = true;
      }
    }
    if (restore_failed) failed_ = model->residency_failed = true;
    throw;
  }
  if (adapted) {
    move_due_.store(false, std::memory_order_release);
    refused_moves_ = 0;
    if (adapt_bytes) {
      float pipeline_ms = 0;
      CK(cudaEventElapsedTime(&pipeline_ms, adapt_start, adapt_end));
      if (verbose_)
        std::fprintf(stderr, "flyx-cuda: paged adapt stream_ms=%.3f submit_wall_ms=%.3f\n", pipeline_ms, adapt_ms);
      adapt_ms = std::max(adapt_ms, calibration_ms + adapt_timing.plan_ms + double(pipeline_ms));
      const double rate = adapt_ms / double(adapt_bytes);
      swap_ms_per_byte_ = swap_ms_per_byte_ > 0 ? 0.5 * (swap_ms_per_byte_ + rate) : rate;
    }
    if (verbose_) {
      if (!swaps.empty()) {
        adapt_timing.report(swaps.size() * 2);
        std::fprintf(stderr, "flyx-cuda: paged adapt calibration_ms=%.3f planes=%zu\n", calibration_ms, exchanged.size());
      }
      std::fprintf(stderr, "flyx-cuda: paged prompt adaptation before restore swapped %zu bytes in %.3f ms "
                           "(%.0f expected decode rows)\n", adapt_bytes, adapt_ms, move_rows_);
    }
  }
  for (const auto& move : moves) {
    if (move.kind != FLYX_WEIGHT_ROUTED_EXPERT) continue;
    if (!move.to_device) deferred_host_maps_.store(true, std::memory_order_release);
    auto plane = std::find_if(planes_.begin(), planes_.end(), [&](const Plane& p) { return p.paged.get() == move.plane; });
    for (size_t i = move.first; i < move.end; ++i) {
      const auto& chunk = move.plane->chunks()[i];
      std::fill_n(plane->hot.begin() + chunk.offset / granule_, chunk.bytes / granule_, uint8_t(move.to_device));
      if (hybrid_ && plane->host_reads)
        for (size_t pg = chunk.offset / granule_; pg < (chunk.offset + chunk.bytes) / granule_; ++pg)
          hybrid_->set_readable(plane->data, pg, !move.to_device);
      if (move.to_device) model->bytes += chunk.bytes;
      else model->bytes -= chunk.bytes;
    }
  }
  WeightPages::report(model, timing, cost);
  const auto& donors = timing[false][FLYX_WEIGHT_ROUTED_EXPERT];
  if (donors.copied && donors.donor_remap > 0) {
    donor_remap_ms_ += donors.donor_remap;
    donor_remap_bytes_ += donors.copied;
    ++donor_samples_;
  }
  for (auto& table : tables) table.histogram->router_unit = std::move(table.router_unit);
  if (adapted) select_gather(warm_start_ && !observed_rows_);
}

std::shared_lock<std::shared_mutex> ExpertAddressSpace::reading() {
  wait_for_adapt();
  std::shared_lock lock(pages_mu_);
  if (failed_) throw std::runtime_error("mapped expert placement failed");
  prefill_barrier_.store(false, std::memory_order_release);
  return lock;
}

void ExpertAddressSpace::report_first_decode_routes(int rounds) const {
  const auto start = std::chrono::steady_clock::now();
  // The submitting round already holds the shared page lock.
  std::lock_guard lock(mutex_);
  if (requests_ != 1) return;
  uint64_t routes = 0, hits = 0;
  for (const auto& [pair, h] : histograms_) {
    const size_t n = h.order.slot.size();
    std::vector<uint32_t> counts(n);
    CK(cudaMemcpy(counts.data(), h.device + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (size_t e = 0; e < n; ++e) {
      routes += counts[e];
      if (resident(pair, h.order.slot[e])) hits += counts[e];
    }
  }
  std::fprintf(stderr, "flyx-cuda: first %d decode rounds routed hits=%llu routes=%llu sample_ms=%.3f\n",
               rounds, static_cast<unsigned long long>(hits), static_cast<unsigned long long>(routes),
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

// Before any request has ended, the prompt-end ranking starts from a neutral equal-weight mixture of the prompt's
// routes and the prior (lambda = 0.5, docs/design/weight-offload.md).  As soon as the first request completes,
// fit_prompt_mixture replaces this prior with the maximum-likelihood lambda for that prompt length (persisted per
// session and per machine).
constexpr double kUnfittedPromptWeight = 0.5;

void ExpertAddressSpace::rank_by_prompt(cudaStream_t stream) {
  double rows = 0;
  size_t layers = 0;
  for (auto& [_, h] : histograms_) {
    const size_t n = h.order.scores.size();
    double prompt = 0, prior = 0;
    for (size_t e = 0; e < n; ++e) {
      prompt += double(h.order.counts[e]);
      prior += double(h.heat[e]);
    }
    if (h.top_k > 0) rows += prompt / (h.top_k * h.visits), ++layers;
    h.mix_prompt.assign(n, prompt > 0 ? 0.0 : 1.0 / double(n));
    h.mix_prior.assign(n, 1.0 / double(n));  // no prior nor decode yet: every expert alike
    for (size_t e = 0; e < n; ++e) {
      if (prompt > 0) h.mix_prompt[e] = double(h.order.counts[e]) / prompt;
      if (prior > 0) h.mix_prior[e] = double(h.heat[e]) / prior;
    }
  }
  mix_rows_ = layers ? rows / double(layers) : 0;
  mix_due_ = true;
  const auto session = sessions_learned_.find(stream);
  const double own = session != sessions_learned_.end() ? session->second.mixture.at(mix_rows_, -1) : -1;
  const double lambda = own >= 0 ? own : learned_.mixture.at(mix_rows_, kUnfittedPromptWeight);
  for (auto& [_, h] : histograms_) {
    // The routes behind both (the prior's and the prompt's), so that the scores keep the routes' scale that later
    // observations add counts to, alike in every layer (each sees every row's top_k routes).
    double routes = 0;
    for (size_t e = 0; e < h.heat.size(); ++e) routes += double(h.heat[e]) + double(h.order.counts[e]);
    for (size_t e = 0; e < h.order.scores.size(); ++e)
      h.order.scores[e] =
          uint64_t(std::llround(routes * (lambda * h.mix_prompt[e] + (1 - lambda) * h.mix_prior[e])));
    pending_ = true;
  }
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: a %.0f-row prompt ranks experts at %.3f its routes, %.3f the prior (%s)\n",
                 mix_rows_, lambda, 1 - lambda,
                 own >= 0                                 ? "fitted to the session's requests before"
                 : learned_.mixture.at(mix_rows_, -1) < 0 ? "no request fitted yet"
                                                          : "fitted to this machine's requests before");
}

void ExpertAddressSpace::fit_prompt_mixture(cudaStream_t stream) {
  if (!mix_due_) return;
  mix_due_ = false;
  std::vector<double> prompt, prior;
  std::vector<uint32_t> decode;
  double rows = 0;
  size_t layers = 0;
  for (auto& [_, h] : histograms_) {
    if (h.mix_prompt.size() != h.decode.size()) continue;
    prompt.insert(prompt.end(), h.mix_prompt.begin(), h.mix_prompt.end());
    prior.insert(prior.end(), h.mix_prior.begin(), h.mix_prior.end());
    decode.insert(decode.end(), h.decode.begin(), h.decode.end());
    double routes = 0;
    for (const auto d : h.decode) routes += d;
    if (h.top_k > 0) rows += routes / (h.top_k * h.visits), ++layers;
  }
  if (!layers) return;
  rows /= double(layers);
  const double expected = expected_rows(-1, stream);
  const double fit = fit_mixture(prompt, prior, decode);
  for (auto* l : {&learned_, &sessions_learned_[stream]}) {
    l->rows = l->rows < 0 ? rows : 0.5 * l->rows + 0.5 * rows;
    l->mixture.learn(mix_rows_, fit);
  }
  learned_due_ = true;
  if (verbose_)
    std::fprintf(stderr,
                 "flyx-cuda: %.0f decode rows (%.0f expected) fit the %.0f-row prompt's weight at %.3f; such prompts' "
                 "now %.3f\n",
                 rows, expected, mix_rows_, fit, sessions_learned_[stream].mixture.at(mix_rows_, kUnfittedPromptWeight));
}

void ExpertAddressSpace::finish_prompt(cudaStream_t stream, int decode_limit, int context_room) {
  if (paged_released_) return;
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  // One session, or one request among resident sessions: a server keeps a session for each conversation it has
  // served but runs one request at a time, and a short reply's session (a "Hello") must not freeze the placement every
  // later request decodes with (2,899 prompt rows then 256 tokens, NVFP4, 71 experts per layer, DSpark w3: 61.2 tok/s
  // with a second session resident against 86.0 placed, the --sessions 1 rate).  The others are idle: what they still
  // have queued drains first, and their later submissions wait on pages_mu_, as a request starting now waits on mutex_.
  const bool sole = sessions_ == 1 || requests_ == 1;
  if (failed_ || !scratch_ || !sole || (warm_start_ && !user_started_)) return;  // failed_: its tables no longer hold
  if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
  else CK(cudaDeviceSynchronize());
  try {
    observe();
    if (user_started_ || !warm_start_) rank_by_prompt(stream);
    // The moves wait for the request's first round (start_rounds): the first token goes out without them, and a reply
    // that ends with it moves nothing.
    if (pending_ && moves_due()) {
      move_rows_ = expected_rows(decode_limit, stream, context_room);
      move_due_.store(true, std::memory_order_release);
      pending_ = false;
    }
  } catch (...) {
    failed_ = true;
    throw;
  }
}

void ExpertAddressSpace::start_rounds(cudaStream_t stream) {
  if (paged_released_) return;
  if (deferred_host_maps_.load(std::memory_order_acquire)) {
    auto pages = reading();
    std::lock_guard lock(mutex_);
    if (deferred_host_maps_.load(std::memory_order_relaxed)) {
      try {
        for (auto& plane : planes_)
          if (plane.paged) plane.paged->map_host_on_read();
      } catch (...) {
        failed_ = true;
        throw;
      }
      deferred_host_maps_.store(false, std::memory_order_release);
    }
  }
  if (!move_due_.load(std::memory_order_acquire)) return;
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  if (!move_due_.exchange(false) || failed_ || !scratch_ || !(sessions_ == 1 || requests_ == 1)) return;
  if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
  else CK(cudaDeviceSynchronize());
  try {
    // Beside other sessions a warm placement keeps its gather choice: the rows observed since the profile's placement
    // (a short reply's) are no measure of where the next rounds read cold weights, and choosing again from them took
    // warm Q2_K_XL's round graph from 1,679 kernels to 1,274 and its decode from 132.6 to 96.1 tok/s, at the same
    // hit rate.
    std::vector<std::pair<std::atomic<bool>*, bool>> held;
    if (warm_start_ && sessions_ > 1)
      for (auto& [_, h] : histograms_) {
        held.emplace_back(&h.gather[0], h.gather[0].load(std::memory_order_relaxed));
        held.emplace_back(&h.gather[1], h.gather[1].load(std::memory_order_relaxed));
      }
    try {
      promote(Placement::ColdPrompt, move_rows_);
      refused_moves_ = 0;
    } catch (const PageMoveRefused& e) {
      move_refused(e);
      pending_ = true;  // a later boundary tries again
    }
    bool restored = false;
    for (auto [gather, value] : held)
      if (gather->exchange(value, std::memory_order_relaxed) != value) restored = true;
    if (restored) gather_gen_.fetch_add(1, std::memory_order_relaxed);
  } catch (...) {
    failed_ = true;
    throw;
  }
}

void ExpertAddressSpace::read_in_place(const MappedExpertPair& pair) {
  if (!deferred_host_maps_.load(std::memory_order_acquire)) return;
  // The caller holds the shared page lock across submission. Serialize the
  // lazy installation between readers, before they queue an in-place kernel.
  std::lock_guard lock(mutex_);
  if (failed_) throw std::runtime_error("mapped expert placement failed");
  try {
    for (auto& plane : planes_)
      if (plane.paged && holds(pair.weights, plane.weight)) plane.paged->map_host_on_read();
  } catch (...) {
    failed_ = true;
    throw;
  }
}

void ExpertAddressSpace::open() {
  if (paged_released_) {
    std::lock_guard lock(mutex_);
    ++sessions_;
    return;
  }
  wait_for_adapt();
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  if (failed_) throw std::runtime_error("mapped expert placement failed");
  if (!movable_ && !sessions_ && pending_ && scratch_ && moves_due()) {
    try {
      promote(Placement::ColdPrompt, expected_rows(-1, nullptr));
      pending_ = false;
      refused_moves_ = 0;
    } catch (const PageMoveRefused& e) {
      move_refused(e);  // pending_ stays: a later boundary tries again
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  ++sessions_;
}

void ExpertAddressSpace::close(const flyx_seq* seq) noexcept {
  if (paged_released_) {
    std::lock_guard lock(mutex_);
    if (sessions_ > 0) --sessions_;
    return;
  }
  wait_for_adapt();
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  --sessions_;
  if (seq) sessions_learned_.erase(seq->st);
  try {
    if (seq) CK(cudaStreamSynchronize(seq->st));
    if (sessions_ == 0 && !failed_) observe();
  } catch (...) {
    failed_ = true;
  }
}

void ExpertAddressSpace::schedule_paged_adapt(double rows) {
  if (!(rows > 0)) return;
  int device = 0;
  CK(cudaGetDevice(&device));
  std::lock_guard lock(adapt_mu_);
  adapt_thread_ = std::jthread([this, device, rows] {
    try {
      CK(cudaSetDevice(device));
      std::unique_lock pages(pages_mu_);
      std::lock_guard lock(mutex_);
      if (!failed_ && requests_ == 0) {
        CK(cudaDeviceSynchronize());
        promote(Placement::BetweenRequests, rows);
      }
    } catch (const std::exception& e) {
      failed_ = true;
      std::fprintf(stderr, "flyx-cuda: paged expert adaptation failed: %s\n", e.what());
    }
  });
}

void ExpertAddressSpace::wait_for_adapt(bool report_move) {
  if (!movable_ || !hybrid_ || !scratch_) return;
  const auto start = std::chrono::steady_clock::now();
  std::lock_guard lock(adapt_mu_);
  if (adapt_thread_.joinable()) adapt_thread_.join();
  // Each exchange completes its copies in stream order. No host-to-host swap waits for a device reader.
  if (report_move && hybrid_ && verbose_)
    std::fprintf(stderr, "flyx-cuda: paged pending host sync slots=0 bytes=0 sync_ms=%.3f\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
}

bool ExpertAddressSpace::request_boundary(int begin, cudaStream_t stream) {
  if (paged_released_) return true;
  if (!scratch_) return begin != 2;
  if (begin != 2) wait_for_adapt();
  if (begin == 2) {
    // Prefill quiescence barrier: when this is the sole open request and no rounds are in flight, permit
    // set_expert_residency to return temporarily lent experts while preserving user_started_ and move_due_.  Not set
    // (false) with another request open: its rounds read the pages.
    std::lock_guard lock(mutex_);
    if (failed_) throw std::runtime_error("mapped expert placement failed");
    if (requests_ != 1) return false;
    prefill_barrier_.store(true, std::memory_order_release);
    return true;
  }
  if (begin != 0) {
    // A request's start only counts it (mutex_): no page moves, so the sessions' submissions in flight, which hold
    // pages_mu_ shared, need not drain first, nor new ones wait behind a writer.
    std::lock_guard lock(mutex_);
    if (failed_) throw std::runtime_error("mapped expert placement failed");
    prefill_barrier_.store(false, std::memory_order_release);
    user_started_ = true;
    // Idle sessions do not contribute routes. Overlapping requests share the histogram.
    mix_due_ = false;  // a fit is for the request whose prompt end ranked (and the decode counts would mix two)
    move_due_.store(false, std::memory_order_relaxed);  // moves are for a sole request's own rounds
    ++requests_;
    return true;
  }
  // Whether this boundary recorded counts for the profile file, merged once both locks are released: its I/O and
  // another engine's lock on it must never hold up the sessions' submissions.
  bool save = false;
  double paged_adapt_rows = 0;
  {
    std::unique_lock pages(pages_mu_);
    std::lock_guard lock(mutex_);
    prefill_barrier_.store(false, std::memory_order_release);
    if (--requests_ || failed_) return true;
    move_due_.store(false, std::memory_order_relaxed);  // the request ended before a round: nothing to repay
    const auto started = std::chrono::steady_clock::now();
    try {
      // A request can leave speculative work queued. Raw backend callers can also enqueue from another thread.
      // Hold the submission lock through the fence, the exchanges, and publication of the resident mask.
      if (movable_ && hybrid_) {
        if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
        else CK(cudaDeviceSynchronize());
        observe(true);
        fit_prompt_mixture(stream);
        if (pending_ && moves_due()) paged_adapt_rows = expected_rows(-1, stream);
        save = !profile_.empty();
        pending_ = false;
      } else if (sessions_ == 1 || !warm_start_) {
        if (profile_.empty() && !mix_due_) return true;
        // On a cache miss, also retain the base's frozen multi-session placement for this load.
        // Other idle sessions can still have speculative work queued on their own streams.
        if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
        else CK(cudaDeviceSynchronize());
        bool changed = false;
        for (auto& [pair, h] : histograms_) {
          const size_t n = h.decode.size();
          CK(cudaMemcpy(h.decode.data(), h.device + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          if (record_decode(pair, h) && !profile_.empty()) changed = true;
        }
        fit_prompt_mixture(stream);
        save = changed;
        if (verbose_)
          std::fprintf(stderr, "flyx-cuda: expert profile recording %.1f ms\n",
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
      } else {
        CK(cudaDeviceSynchronize());
        pending_ = false;
        observe(true);
        fit_prompt_mixture(stream);
        if (pending_ && moves_due()) {
          try {
            promote(Placement::BetweenRequests, expected_rows(-1, nullptr));
            refused_moves_ = 0;
          } catch (const PageMoveRefused& e) {
            move_refused(e);
          }
          save = !profile_.empty();
          if (verbose_)
            std::fprintf(stderr, "flyx-cuda: between-request expert maintenance %.1f ms\n",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        }
        pending_ = false;
      }
      if (verbose_ && request_host_routes_)
        std::fprintf(stderr, "flyx-cuda: decode expert weights: %llu cold routes, %llu CPU-readable gate/up routes, "
                             "%llu host-resident bytes\n",
                     (unsigned long long)request_host_routes_, (unsigned long long)request_cpu_routes_,
                     (unsigned long long)request_host_bytes_);
      request_host_bytes_ = request_cpu_routes_ = request_host_routes_ = 0;
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  if (save) save_profile();
  if (learned_cache_) save_learned();
  if (paged_adapt_rows > 0) schedule_paged_adapt(paged_adapt_rows);
  return true;
}

std::vector<ProfileLayer> ExpertAddressSpace::profile_layers() const {
  std::vector<ProfileLayer> layers;
  for (const auto& [weights, h] : histograms_) layers.push_back({weights, h.unsaved});
  return layers;
}

// Merges the unsaved counts (profile_layers) into the profile file, then takes them off the counts still unsaved: the
// file's totals plus what other boundaries recorded since are the lifetime counts.  One merge at a time, its snapshot
// taken inside (save_mu_): two request ends that each took the counts before either had taken them off would merge
// them twice.  On contention or an I/O failure they stay unsaved for the next boundary.
bool ExpertAddressSpace::save_profile() {
  std::lock_guard saving(save_mu_);
  std::vector<ProfileLayer> taken;
  {
    std::lock_guard lock(mutex_);
    taken = profile_layers();
  }
  auto totals = taken;
  if (!merge_expert_profile(expert_profile_file(profile_, fingerprint_), fingerprint_, &totals)) return false;
  std::lock_guard lock(mutex_);
  size_t i = 0;
  for (auto& [_, h] : histograms_) {
    const auto& saved = taken[i].scores;
    const auto& total = totals[i++].scores;
    for (size_t e = 0; e < h.unsaved.size(); ++e) {
      h.unsaved[e] -= std::min(h.unsaved[e], saved[e]);
      h.heat[e] = add_routes(add_routes(total[e], h.unsaved[e]), has_prior_ ? h.prior[e] * kPriorWeight : 0);
    }
  }
  return true;
}

bool ExpertAddressSpace::read_profile() {
  if (!profiles_enabled_ || histograms_.empty()) return false;
  auto layers = profile_layers();
  if (!profile_.empty()) {
    load_expert_profile(expert_profile_file(profile_, fingerprint_), fingerprint_, &layers);
    if (learned_cache_) {
      if (load_learned_file(learned_file(), &learned_) && verbose_ && learned_.rows >= 0)
        std::fprintf(stderr, "flyx-cuda: this machine's earlier requests: %.0f decode rows a reply\n", learned_.rows);
    }
  }
  uint64_t local_slots = 0;
  for (const auto& layer : layers)
    for (const auto n : layer.scores) local_slots = add_routes(local_slots, n);
  has_prior_ = std::all_of(histograms_.begin(), histograms_.end(), [](const auto& entry) {
    return !entry.second.prior.empty();
  });
  if (!has_prior_ && !local_slots) return false;
  size_t i = 0;
  for (auto& [_, h] : histograms_) {
    h.heat = std::move(layers[i++].scores);
    // The planner's read of the same file (profile_scores): the blend heat takes below, normalized.
    h.profile_blend = profile_planner_scores(h.heat, has_prior_ ? std::span<const uint16_t>(h.prior)
                                                                  : std::span<const uint16_t>(), kPriorWeight);
    h.profile_local = 0;
    for (const uint64_t n : h.heat) h.profile_local = add_routes(h.profile_local, n);
    if (has_prior_)
      for (size_t e = 0; e < h.heat.size(); ++e) h.heat[e] = add_routes(h.heat[e], h.prior[e] * kPriorWeight);
    h.order.scores = h.heat;
  }
  warm_start_ = true;
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: loaded %s decode expert profile (%llu local routed slots)\n",
                 has_prior_ ? (local_slots ? "blended" : "default") : "local",
                 static_cast<unsigned long long>(local_slots));
  return true;
}

void ExpertAddressSpace::prepare_load() {
  preordered_load_ = true;
  if (!read_profile()) return;
  // Plan the same swaps as promote(Load), while they are still just changes to slot and backing tables.
  rank_experts(false);
  // Exact placement preallocates each layer's backing. The profile only changes its expert IDs.
  if (exact_layer_counts_) return;
  auto [device, host] = rank_pages(false);
  size_t exchanged = 0;
  while (exchanged < std::min(device.size(), host.size()) &&
         host[exchanged].frequency > device[exchanged].frequency) {
    auto& a = device[exchanged];
    auto& b = host[exchanged];
    a.plane->hot[a.index] = 0;
    b.plane->hot[b.index] = 1;
    ++exchanged;
  }
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: planned initial backing for %zu expert page pairs before upload\n", exchanged);
}

std::span<const int> ExpertAddressSpace::load_order(int weight) const {
  if (preordered_load_ && warm_start_)
    for (const auto& [pair, h] : histograms_)
      if (holds(pair, weight) && !std::is_sorted(h.order.id.begin(), h.order.id.end())) return h.order.id;
  return {};
}

void ExpertAddressSpace::load_profile() {
  // An exact layout uses one fixed physical slot order for every placement: the planner that picks its residents
  // reads the profile (profile_scores), nothing here ranks by it.  A preordered load read it already (prepare_load).
  if (movable_) {
    if (!preordered_load_) read_profile_blend();
    return;
  }
  if (preordered_load_ || !read_profile()) return;
  CK(cudaDeviceSynchronize());
  if (exact_layer_counts_) {
    rank_experts(true);
    return;
  }
  try {
    promote(Placement::Load);
  } catch (const PageMoveRefused& e) {
    move_refused(e);  // the profile's placement in part: the pages that moved stand, request boundaries move more
    pending_ = true;
  }
}

// The file read_profile reads, of the same fingerprint and layers, read only into profile_local and profile_blend: the
// planner picks a movable layout's residents, and what the placement here ranks by stays as a load without the file
// leaves it (heat and order: the paged gather's prices read order's scores; warm_start_: the calibration's gating).
void ExpertAddressSpace::read_profile_blend() {
  if (!profile_recording() || histograms_.empty()) return;
  std::vector<ProfileLayer> layers;
  layers.reserve(histograms_.size());
  for (const auto& [weights, h] : histograms_) layers.push_back({weights, std::vector<uint64_t>(h.unsaved.size(), 0)});
  const auto file = expert_profile_file(profile_, fingerprint_);
  const bool read = load_expert_profile(file, fingerprint_, &layers);
  // read_profile's has_prior_: the model's prior joins the blend only where every layer has one.
  const bool every_prior = std::all_of(histograms_.begin(), histograms_.end(), [](const auto& entry) {
    return !entry.second.prior.empty();
  });
  uint64_t local_slots = 0;
  size_t with_routes = 0;
  {
    std::lock_guard lock(mutex_);
    size_t i = 0;
    for (auto& [_, h] : histograms_) {
      const auto& local = layers[i++].scores;
      h.profile_local = 0;
      for (const uint64_t n : local) h.profile_local = add_routes(h.profile_local, n);
      h.profile_blend = profile_planner_scores(
          local, every_prior ? std::span<const uint16_t>(h.prior) : std::span<const uint16_t>(), kPriorWeight);
      if (h.profile_blend.empty()) continue;
      local_slots = add_routes(local_slots, h.profile_local);
      ++with_routes;
    }
  }
  if (verbose_)
    std::fprintf(stderr,
                 "flyx-cuda: %s decode expert profile %s for the planner (%llu local routed slots in %zu of %zu "
                 "layers)\n",
                 !read ? "no" : !local_slots ? "empty" : every_prior ? "loaded blended" : "loaded local",
                 file.filename().string().c_str(), static_cast<unsigned long long>(local_slots), with_routes,
                 histograms_.size());
}

bool ExpertAddressSpace::profile_scores(std::pair<int, int> weights, double* out, size_t n) const {
  if (!movable_ || !out || !n) return false;
  std::lock_guard lock(mutex_);
  const auto it = histograms_.find(weights);
  if (it == histograms_.end() || it->second.profile_blend.size() != n) return false;
  std::copy(it->second.profile_blend.begin(), it->second.profile_blend.end(), out);
  return true;
}

// record_decode's accounting for the paged runtime's window (its counts and heat; none of the request's placement
// statistics, which the unified planner keeps itself).
bool ExpertAddressSpace::add_profile_routes(std::pair<int, int> weights, std::span<const uint64_t> routes) {
  std::lock_guard lock(mutex_);
  const auto it = histograms_.find(weights);
  if (it == histograms_.end() || it->second.unsaved.size() != routes.size()) return false;
  Histogram& h = it->second;
  bool added = false;
  for (size_t e = 0; e < routes.size(); ++e) {
    if (!routes[e]) continue;
    h.heat[e] = add_routes(h.heat[e], routes[e]);
    h.unsaved[e] = add_routes(h.unsaved[e], routes[e]);
    added = true;
  }
  return added;
}

// The decode half of each counter whose planes did not move (its blocks still count into h.device): read after the
// caller's fence, each against what the last window left in recorded.  Throws on a failed read (the caller's
// recorder stops; nothing here was changed for that layer).
uint64_t ExpertAddressSpace::record_unmigrated_profile(bool baseline_only) {
  std::lock_guard lock(mutex_);
  uint64_t routes = 0;
  for (auto& [_, h] : histograms_) {
    if (h.profile_migrated || !h.device) continue;
    const size_t n = h.recorded.size();
    std::vector<uint32_t> cur(n);
    if (cudaMemcpy(cur.data(), h.device + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
      throw std::runtime_error("expert profile: reading a mapped layer's decode routes failed");
    if (!baseline_only) {
      std::vector<uint64_t> delta(n);
      routes += decode_window_routes(h.recorded, cur, &delta);
      for (size_t e = 0; e < n; ++e) {
        h.heat[e] = add_routes(h.heat[e], delta[e]);
        h.unsaved[e] = add_routes(h.unsaved[e], delta[e]);
      }
    }
    h.recorded = std::move(cur);
  }
  return routes;
}

void ExpertAddressSpace::refresh_scale_copies() noexcept {
  if (scale_copies_.empty()) return;
  constexpr size_t kPage = 4096;
  const bool synced = cudaDeviceSynchronize() == cudaSuccess;
  for (auto& copy : scale_copies_) {
    const bool ok =
        synced && cudaMemcpy(copy.address, copy.device, copy.bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    const auto* base = reinterpret_cast<const uint8_t*>(copy.address);
    if (!ok)  // a copy that could not be taken again is no longer the CPU's to read
      for (size_t p = 0; p < (copy.bytes + kPage - 1) / kPage; ++p) hybrid_->set_readable(base, p, false);
  }
}

namespace {
const char* hybrid_type_name(int dtype);

// What a take table measured on this machine depends on: the GPU (its UUID), the PCI slot it is in and its driver, the
// CPU and the workers and instruction set it runs, and how long a round waits for them.
std::string hybrid_machine(int threads, CpuIsa isa, int wait_us, const std::string& brand) {
  int device = 0, driver = 0;
  cudaDeviceProp p{};
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&p, device) != cudaSuccess) return "";
  cudaDriverGetVersion(&driver);
  std::string s = p.name;
  char part[96];
  for (unsigned char b : p.uuid.bytes) {
    std::snprintf(part, sizeof(part), "%02x", unsigned(b));
    s += part;
  }
  std::snprintf(part, sizeof(part), "|%04x:%02x:%02x|%d|", unsigned(p.pciDomainID), unsigned(p.pciBusID),
                unsigned(p.pciDeviceID), driver);
  s += part;
  s += brand;
  std::snprintf(part, sizeof(part), "|%d|%d|%d|cold_fast_v1", threads, int(isa), wait_us);
  return s + part;
}
}  // namespace

void ExpertAddressSpace::start_hybrid(flyx_bmodel* model) {
  const auto& o = model->opt;
  if (!o.expert_hybrid || pairs_.empty() || hybrid_) return;
  for (const auto& layer : pairs_)  // bind defers no layer under expert_hybrid (deferred_moe_layer)
    if (layer.deferred) throw std::logic_error("expert_hybrid beside experts deferred to their paged groups");
  if (movable_)
    for (auto& plane : planes_)
      if (plane.paged) plane.paged->enable_cpu_access();
  // The fast whole-expert dots cap the SIMD from expert_simd (cold_fast_isa); the pool refuses the rest.
  const CpuIsa widest = cold_fast_isa();
  const CpuIsa isa =
      o.expert_simd >= 512 ? widest : o.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2) : CpuIsa::scalar;
  try {
    hybrid_ = std::make_unique<HybridPool>(o.expert_hybrid_threads > 0 ? o.expert_hybrid_threads
                                                                       : hybrid_pool_threads(o), isa);
  } catch (const std::system_error& e) {
    // The hybrid only shares the GPU's work, the same bits either way: without workers the GPU computes it all.
    std::fprintf(stderr, "flyx-cuda: expert_hybrid off: its CPU workers could not start (%s)\n", e.what());
    return;
  }
  const MappedExpertPair* widest_layer = nullptr;
  HybridScratchShape scratch_shape;
  int down_worker_K = 0;
  {
    std::unique_lock pages(pages_mu_);
    std::lock_guard lock(mutex_);
    for (auto& layer : pairs_) {
      const ExpertMat& g = layer.gate.mat;
      // The fast path computes all 9 hybrid block types (cold_split_dot_type) in aligned whole blocks; every other
      // block type stays on the GPU (refused). GGML blocks on 8-bit inputs (dp4a rounds), NVFP4 with q8 rounds
      // (moe_nvfp4_rounds=q8 -> FLYX_DT_GGML_NVFP4), and NVFP4 vector rounds (moe_nvfp4_rounds=vec -> FLYX_DT_NVFP4).
      const int rounds = nvfp4_rounds_of(model->opt.kernels);
      auto mat_dtype = [&](const ExpertMat& m) -> int {
        if (m.packed()) return m.blk.q8 ? m.blk.dtype : 0;
        if (m.q && m.s) return rounds == kNvfp4RoundsQ8 ? FLYX_DT_GGML_NVFP4 : rounds == kNvfp4RoundsVec ? FLYX_DT_NVFP4 : 0;
        return 0;
      };
      const int dtype = mat_dtype(g);
      const int up_dtype = layer.separate ? mat_dtype(layer.up.mat) : dtype;
      const int align = cold_split_block_align(dtype);
      const int up_align = cold_split_block_align(up_dtype);
      if (!layer.base_act || layer.biased || !cold_split_dot_type(dtype) ||
          (layer.separate &&
           (!cold_split_dot_type(up_dtype) || cold_split_f32_input(up_dtype) != cold_split_f32_input(dtype) ||
            layer.up.mat.N != g.N || up_align <= 0 || layer.hidden % up_align)) ||
          align <= 0 || layer.hidden % align || layer.hidden > kColdSplitMaxK)
        continue;
      // Its gate|up (or gate and up, plus down for expert_hybrid >= 1) payload and scale planes: the host reads of
      // their host pages, and the workers' map of them.  A scale plane small enough to sit in device memory leaves the
      // CPU a host copy; a payload plane that small keeps the layer's experts the GPU's.
      auto grant_mat = [&](const ExpertMat& mat, const void** cpu_scales) {
        const uint8_t* payload = mat.packed() ? mat.blk.data : mat.q;
        const auto* scales = mat.packed() ? reinterpret_cast<const uint8_t*>(mat.blk.scales) : mat.s;
        bool payload_ok = false, scales_ok = false;
        for (auto& plane : planes_) {
          if (plane.data != payload && plane.data != scales) continue;
          if (plane.hot.empty()) {
            if (plane.data != scales) continue;
            if (movable_) {
              const auto prior = std::find_if(scale_copies_.begin(), scale_copies_.end(),
                                              [&](const ScaleCopy& copy) { return copy.device == plane.data; });
              if (prior != scale_copies_.end()) {
                *cpu_scales = prior->address;
                scales_ok = true;
                continue;
              }
            }
            const size_t bytes = plane.stride * size_t(mat.n_experts);
            auto& copy = scale_copies_.emplace_back();
            copy.device = plane.data;
            copy.bytes = bytes;
            uint16_t* mirror;
            if (movable_) {
              mirror = model->host_pinned<uint16_t>((bytes + 1) / 2);
            } else {
              copy.host.resize((bytes + 1) / 2);
              mirror = copy.host.data();
            }
            copy.address = mirror;
            CK(cudaDeviceSynchronize());  // the weights' uploads, on streams of their own, are done
            CK(cudaMemcpy(mirror, plane.data, bytes, cudaMemcpyDeviceToHost));
            constexpr size_t kPage = 4096;
            const auto* base = reinterpret_cast<const uint8_t*>(mirror);
            const size_t pages = (bytes + kPage - 1) / kPage;
            hybrid_->add_plane(base, pages, kPage);
            for (size_t p = 0; p < pages; ++p) hybrid_->set_readable(base, p, true);
            *cpu_scales = mirror;
            scales_ok = true;
            continue;
          }
          bool granted = true;
          if (!plane.paged)
            for (size_t p = 0; p < plane.hot.size() && granted; ++p)
              if (!plane.hot[p]) granted = grant_host_reads(plane.memory, p);
          plane.host_reads = granted;
          hybrid_->add_plane(plane.data, plane.hot.size(), granule_);
          for (size_t p = 0; p < plane.hot.size(); ++p) hybrid_->set_readable(plane.data, p, granted && !plane.hot[p]);
          if (plane.data == scales) {
            scales_ok = granted;
            if (granted) *cpu_scales = scales;
          } else {
            payload_ok = granted;
          }
        }
        return payload_ok && scales_ok;
      };
      if (!grant_mat(g, &layer.cpu_scales) || (layer.separate && !grant_mat(layer.up.mat, &layer.up_cpu_scales)))
        continue;
      auto track_gu_scratch = [&](int dt) {
        if (cold_split_f32_input(dt)) {
          scratch_shape.need_f32 = true;
        } else {
          scratch_shape.need_q8 = true;
          if (dt == FLYX_DT_GGML_Q4_K) scratch_shape.need_f32 = true;
        }
        if (dt != FLYX_DT_GGML_Q8_0 && dt != FLYX_DT_GGML_NVFP4)
          scratch_shape.worker_K = std::max(scratch_shape.worker_K, layer.hidden);
      };
      scratch_shape.max_K = std::max(scratch_shape.max_K, layer.hidden);
      track_gu_scratch(dtype);
      if (layer.separate) track_gu_scratch(up_dtype);
      // Whole pairs (gate|up + SiTU/SwiGLU + down): CPU's down supports cold_hybrid_down_type (GGML_NVFP4, Q8_0,
      // Q4_K, IQ3_XXS) whenever gate|up takes 8-bit inputs (regardless of moe_situ mode).
      if (o.expert_hybrid >= 1 && !cold_split_f32_input(dtype) && (!layer.separate || up_dtype == dtype)) {
        const ExpertMat& d = layer.down.mat;
        const bool down_nvfp4 = !d.packed() && d.q && d.s && rounds == kNvfp4RoundsQ8;
        const int down_dtype = d.packed() ? d.blk.dtype : down_nvfp4 ? FLYX_DT_GGML_NVFP4 : 0;
        const int down_align = cold_split_block_align(down_dtype);
        const int I = layer.separate ? g.N : g.N / 2;
        if (cold_hybrid_down_type(down_dtype) && (down_nvfp4 || (d.packed() && d.blk.q8)) &&
            (layer.separate || g.N == 2 * I) && I > 0 && down_align > 0 && I % down_align == 0 &&
            I <= kColdSplitMaxK && grant_mat(d, &layer.down_cpu_scales)) {
          layer.hybrid_down = true;
          scratch_shape.max_down_I = std::max(scratch_shape.max_down_I, I);
          if (down_dtype != FLYX_DT_GGML_Q8_0 && down_dtype != FLYX_DT_GGML_NVFP4)
            down_worker_K = std::max(down_worker_K, I);
        }
      }
      auto& h = histograms_.at(layer.weights);
      if (!h.cpu_ok) h.cpu_ok = model->alloc<uint8_t>(h.order.slot.size());
      layer.cpu_ok = h.cpu_ok;
      publish_residency(layer.weights, h);
      const int gu_N = layer.separate ? 2 * g.N : g.N;
      hybrid_K_ = std::max(hybrid_K_, layer.hidden);
      hybrid_N_ = std::max(hybrid_N_, gu_N);
      const int widest_N =
          widest_layer ? (widest_layer->separate ? 2 * widest_layer->gate.mat.N : widest_layer->gate.mat.N) : 0;
      if (!widest_layer || gu_N * layer.hidden > widest_N * widest_layer->hidden) widest_layer = &layer;
    }
  }
  if (!widest_layer) {
    if (verbose_) std::fprintf(stderr, "flyx-cuda: hybrid cold experts: no layer the CPU computes\n");
    hybrid_.reset();
    return;
  }
  const int gu_worker_K = scratch_shape.worker_K;
  scratch_shape.worker_K = std::max(gu_worker_K, down_worker_K);
  bool scratch_ok = hybrid_->reserve_scratch(scratch_shape);
  if (!scratch_ok && scratch_shape.max_down_I > 0) {
    for (auto& layer : pairs_) layer.hybrid_down = false;
    scratch_shape.max_down_I = 0;
    scratch_shape.worker_K = gu_worker_K;
    if (verbose_)
      std::fprintf(stderr, "flyx-cuda: whole-expert hybrid scratch unavailable; keeping gate|up hand-off\n");
    scratch_ok = hybrid_->reserve_scratch(scratch_shape);
  }
  if (!scratch_ok) {
    if (verbose_) std::fprintf(stderr, "flyx-cuda: hybrid scratch unavailable; keeping cold experts on GPU\n");
    for (auto& layer : pairs_) layer.cpu_ok = nullptr, layer.cpu_ok_down = nullptr, layer.hybrid_down = false;
    hybrid_.reset();
    return;
  }
  if (scratch_shape.max_down_I > 0) {
    hybrid_down_ = true;
    std::unique_lock pages(pages_mu_);
    std::lock_guard lock(mutex_);
    for (auto& layer : pairs_) {
      if (!layer.hybrid_down) continue;
      auto& h = histograms_.at(layer.weights);
      if (!h.cpu_ok_down) h.cpu_ok_down = model->alloc<uint8_t>(h.order.slot.size());
      layer.cpu_ok_down = h.cpu_ok_down;
      publish_residency(layer.weights, h);
      hybrid_N_ = std::max(hybrid_N_, layer.down.mat.N);
    }
  }
  model->host_bytes = size_add(model->host_bytes, hybrid_->scratch_bytes());
  const char* isa_name = isa == CpuIsa::avx512 ? "AVX-512" : isa == CpuIsa::avx2 ? "AVX2" : "scalar";
  // The table a visit's take stays within, and the online share's start (of 255): by default every candidate within
  // reach and half of them at first; a share asked for, that share and all of it; the measured tables, all of them.
  const int share = std::min(o.expert_hybrid_share, 100);
  int start = 255, ceiling = 255;
  bool spin_first = false;
  const bool timed = share == -3 && !model->ddr.points.empty();
  if (timed) {
    // Balance cold bytes at c/(c+g). The joint GPU rate and CPU-alone rate bound the
    // possible overlap: the CPU also reads while resident GPU work runs. Convert that
    // upper bound to the handoff's gate|up fraction; measured rounds choose within it.
    const auto& points = model->ddr.points;
    const auto* point = &points.front();
    for (const auto& p : points) if (p.cpu_threads <= hybrid_->threads()) point = &p;
    double max_share = 0, max_gate_fraction = 0;
    for (const auto& layer : pairs_) if (layer.cpu_ok) {
      const double gate = double(layer.gate.payload + layer.gate.scales) +
                          (layer.separate ? double(layer.up.payload + layer.up.scales) : 0.);
      if (gate <= 0) continue;
      const double fraction = gate / (gate + layer.down.payload + layer.down.scales);
      max_gate_fraction = std::max(max_gate_fraction, fraction);
      max_share = std::max(max_share, point->cpu_alone / (point->gpu_read + point->cpu_alone) / fraction);
    }
    ceiling = int(std::ceil(255 * std::min(1., max_share)));
    // Consider the two measured pool sizes bracketing the initial share. Start spinning only
    // when even the better GPU rate loses more traffic than the most eligible layer can
    // displace. A gap in the measured curve then cannot prematurely suppress useful work.
    const double initial_share = std::min(128, ceiling) / 255.;
    const double threads = hybrid_->threads() * initial_share;
    double gpu = points.back().gpu_read;
    for (size_t i = 1; i < points.size(); ++i) {
      const auto& lo = points[i - 1];
      const auto& hi = points[i];
      if (threads > hi.cpu_threads) continue;
      gpu = std::max(lo.gpu_read, hi.gpu_read);
      break;
    }
    spin_first = gpu < points.front().gpu_read * (1 - initial_share * max_gate_fraction);
  }
  if (share != -2) {
    const HybridTake take = hybrid_share_take(share >= 0 ? share * 10 : 1000);
    for (auto& layer : pairs_)
      if (layer.cpu_ok) layer.hybrid_take[0] = layer.hybrid_take[1] = take;
    if (share < 0) start = std::min(128, ceiling);
  } else {
    measured_takes(model, isa);
  }
  // The online take: a share of a visit's candidates, a layer and row class each, which the workers tune from each
  // visit's wait (HybridPool::tune): more while the CPU answers before the GPU looks, less while the GPU waits.
  // ModelAllocations is a base of flyx_bmodel, so offload (and HybridPool's workers) destroys before host_allocs frees.
  uint8_t* device = nullptr;
  uint8_t* shares = model->host_pinned<uint8_t>(kHybridSlots, &device);
  std::memset(shares, start, kHybridSlots);
  int index = 0;
  for (auto& layer : pairs_)
    if (layer.cpu_ok && index < kHybridSlots / 2) {
      layer.hybrid_share = static_cast<const volatile uint8_t*>(device);
      layer.hybrid_index = index++;
    }
  // Where every layer that can hands whole pairs too (the exact SiTU: hybrid_down_), the take chooses the mode with
  // the share unless expert_hybrid_mode=fixed; it starts in expert_hybrid's.
  const bool both_modes = hybrid_down_ && o.expert_hybrid_mode == 0;
  hybrid_->tune(shares, start, ceiling, timed, spin_first, hybrid_down_ && o.expert_hybrid >= 2, both_modes);
  if (verbose_ && both_modes)
    std::fprintf(stderr, "flyx-cuda: hybrid modes: gate|up or whole pairs, chosen online (from %s)\n",
                 o.expert_hybrid >= 2 ? "whole pairs" : "gate|up");
  if (verbose_ && timed)
    std::fprintf(stderr, "flyx-cuda: hybrid time per committed token, %d workers, DDR share ceiling %d/255, initial cap %d/255\n",
                 hybrid_->threads(), ceiling, spin_first ? 0 : ceiling);
  else if (verbose_ && (share == -1 || share == -3))
    std::fprintf(stderr, "flyx-cuda: hybrid cold experts: %d CPU workers (%s), a share of a visit's host experts tuned "
                         "online from half\n", hybrid_->threads(), isa_name);
  else if (verbose_ && share >= 0)
    std::fprintf(stderr, "flyx-cuda: hybrid cold experts: %d CPU workers (%s), at most %d%% of a visit's host experts "
                         "(expert_hybrid_share), tuned online below it\n", hybrid_->threads(), isa_name, share);
  else if (verbose_)
    std::fprintf(stderr, "flyx-cuda: hybrid cold experts: %d CPU workers (%s), the measured take tuned online below "
                         "it\n", hybrid_->threads(), isa_name);
}

// expert_hybrid_share=-2: what pays, measured.  For each gate|up shape the CPU takes, on one of its layers, a round's
// visit with the GPU alone against with some of its host experts handed over, for rounds of one row and of
// kHybridTakeWideRows; from the cache where this machine measured these shapes before (expert_hybrid_cache), else
// measured and kept there.  The layers take their shape's tables and values, and their histograms the expected-gain
// look at each placement (select_gather).
void ExpertAddressSpace::measured_takes(flyx_bmodel* model, CpuIsa isa) {
  const auto& o = model->opt;
  std::vector<HybridTakeEntry> shapes;
  std::vector<MappedExpertPair*> first_layer;
  auto packed_match = [](const MappedExpertPair& layer) {
    return layer.gate.mat.packed() &&
           (!layer.separate || (layer.up.mat.packed() && layer.up.mat.blk.dtype == layer.gate.mat.blk.dtype));
  };
  auto shape_of = [&](const MappedExpertPair& layer) {
    const ExpertMat& g = layer.gate.mat;
    const int N = layer.separate ? 2 * g.N : g.N;
    for (size_t i = 0; i < shapes.size(); ++i)
      if (shapes[i].matches(g.blk.dtype, N, layer.hidden, layer.separate)) return int(i);
    return -1;
  };
  for (auto& layer : pairs_) {
    // The calibration replays 8-bit rounds: NVFP4 layers keep no table here (they hand the CPU none with -2).
    if (!layer.cpu_ok || !packed_match(layer) || shape_of(layer) >= 0) continue;
    HybridTakeEntry e;
    e.dtype = layer.gate.mat.blk.dtype;
    e.N = layer.separate ? 2 * layer.gate.mat.N : layer.gate.mat.N;
    e.K = layer.hidden;
    e.separate = layer.separate;
    for (int slot = 0; slot < layer.gate.mat.n_experts; ++slot) e.host += !device_resident(layer, size_t(slot));
    shapes.push_back(e);
    first_layer.push_back(&layer);
  }
  if (shapes.empty()) return;
  const auto folder = hybrid_cache_folder(o.expert_hybrid_cache);
  const char* tuning = gemm_tuning_name(o.kernels.tuning);
  const HybridCacheKernel kernel{o.fusion, o.kernels.moe_dp4a, tuning ? tuning : "defaults"};
  const uint64_t key =
      hybrid_cache_key(hybrid_machine(hybrid_->threads(), isa, o.expert_hybrid_wait_us, o.cpu_brand), kernel, shapes);
  const auto file = folder.empty() ? folder : hybrid_cache_file(folder, key);
  std::vector<HybridTakeEntry> cached;
  bool hit = !folder.empty() && load_hybrid_takes(file, key, &cached) && cached.size() == shapes.size();
  for (size_t i = 0; hit && i < shapes.size(); ++i)
    hit = cached[i].matches(shapes[i].dtype, shapes[i].N, shapes[i].K, shapes[i].separate) &&
          cached[i].host == shapes[i].host;
  if (hit) {
    shapes = cached;
    if (verbose_)
      std::fprintf(stderr, "flyx-cuda: hybrid cold experts: the take tables this machine measured (%s)\n",
                   file.string().c_str());
  } else {
    for (size_t i = 0; i < shapes.size(); ++i) {
      std::string note[2];
      for (int wide = 0; wide < 2; ++wide)
        shapes[i].take[wide] = calibrate_take(model, *first_layer[i], wide ? kHybridTakeWideRows : 1,
                                              &shapes[i].value[wide], &note[wide]);
      if (verbose_)
        std::fprintf(stderr, "flyx-cuda: hybrid cold experts: %s gate|up, the CPU's take by candidates: 1 row %s; %d rows "
                             "%s\n", hybrid_type_name(shapes[i].dtype), note[0].c_str(), kHybridTakeWideRows,
                     note[1].c_str());
    }
    if (!folder.empty() && !save_hybrid_takes(file, key, shapes) && verbose_)
      std::fprintf(stderr, "flyx-cuda: hybrid cold experts: could not keep the take tables in %s\n",
                   file.string().c_str());
  }
  for (auto& layer : pairs_) {
    if (!layer.cpu_ok || !packed_match(layer)) continue;
    const int i = shape_of(layer);
    if (i < 0) continue;
    for (int wide = 0; wide < 2; ++wide) {
      layer.hybrid_take[wide] = shapes[size_t(i)].take[wide];
      layer.hybrid_value[wide] = shapes[size_t(i)].value[wide];
    }
    // Whether its rounds take the hybrid's kernels at all: the placements decide, from the layer's routes (select_gather).
    auto& h = histograms_.at(layer.weights);
    if (!h.hybrid_layer) h.hybrid_layer = &layer;
    layer.hybrid_pays = h.hybrid;
  }
}

bool ExpertAddressSpace::device_resident(const MappedExpertPair& layer, size_t slot) const {
  auto mat_res = [&](const ExpertMat& m) {
    const uint8_t* data = m.packed() ? m.blk.data : m.q;
    for (const auto& plane : planes_) {
      if (plane.data != data) continue;
      if (plane.hot.empty()) return true;
      const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
      for (size_t p = first; p <= last; ++p)
        if (!plane.hot[p]) return false;
      return true;
    }
    return false;
  };
  return mat_res(layer.gate.mat) && (!layer.separate || mat_res(layer.up.mat));
}

namespace {
const char* hybrid_type_name(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return "IQ1_S";
    case FLYX_DT_GGML_IQ2_XXS: return "IQ2_XXS";
    case FLYX_DT_GGML_IQ2_XS: return "IQ2_XS";
    case FLYX_DT_GGML_IQ2_S: return "IQ2_S";
    case FLYX_DT_GGML_IQ3_XXS: return "IQ3_XXS";
    case FLYX_DT_GGML_Q4_K: return "Q4_K";
    case FLYX_DT_GGML_Q8_0: return "Q8_0";
    case FLYX_DT_GGML_NVFP4: return "NVFP4";
    default: return "?";
  }
}

// The median of a captured sequence's replays, in milliseconds (two replays first to warm it); before each, `before`.
template <class Launch, class Before>
double replay_ms(cudaStream_t st, Launch launch, Before before, int reps, std::string* why = nullptr) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  std::vector<float> ms;
  try {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int i = 0; i < reps + 2; ++i) {
      before(i);
      CK(cudaEventRecord(e0, st));
      CK(cudaGraphLaunch(exec, st));
      CK(cudaEventRecord(e1, st));
      CK(cudaEventSynchronize(e1));
      float t = 0;
      CK(cudaEventElapsedTime(&t, e0, e1));
      if (i >= 2) ms.push_back(t);
    }
  } catch (...) {
    ms.clear();
    if (why) {
      try {
        throw;
      } catch (const std::exception& e) {
        *why = e.what();
      } catch (...) {
        *why = "an unknown error";
      }
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &capturing) == cudaSuccess && capturing != cudaStreamCaptureStatusNone) {
      cudaGraph_t aborted = nullptr;
      cudaStreamEndCapture(st, &aborted);
      if (aborted) cudaGraphDestroy(aborted);
    }
    cudaGetLastError();
  }
  if (e0) cudaEventDestroy(e0);
  if (e1) cudaEventDestroy(e1);
  if (exec) cudaGraphExecDestroy(exec);
  if (graph) cudaGraphDestroy(graph);
  if (ms.empty()) return -1;
  std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
  return ms[ms.size() / 2];
}

// Minimum timing difference that load-time graph replays treat as real signal (measure_reads and calibrate_take):
// at least 3 us and 1% of the baseline visit time.
constexpr double kMeasureNoiseFloorMs = 0.003;
constexpr double kMeasureNoiseFloorRel = 0.01;
double measure_noise_floor(double baseline_ms) {
  return std::max(kMeasureNoiseFloorMs, kMeasureNoiseFloorRel * baseline_ms);
}
}  // namespace

// How many of a visit's candidates the CPU takes on this layer's gate|up for rounds of `rows` rows, by their count:
// for counts n up to the round's pairs, the visit's time (graph replays: its gate|up GEMM over n of the layer's host
// experts and as many of its resident ones as make the round's pairs) with the GPU alone, and with k of the n handed
// to the CPU (publish, the GEMM over the rest, wait, finish), k from 1 to kHybridMaxJobs.  The best k where it saves at least 1%
// and 3 us of the visit, else none; a count between two measured takes the lower one's.  The CPU's DDR reads, the GPU's
// reads of the same DDR over the link and the hybrid kernels' own time are all in what it measures.  None where it
// cannot measure.  value: what each count's take saves, and what the kernels cost a visit that hands none (the first
// count's visit with them and a take of none, against alone).  note: the measured counts' takes.
void ExpertAddressSpace::measure_reads(flyx_bmodel* model) {
  if ((!scratch_ && !model->opt.expert_gather) || pairs_.empty()) return;
  // A layer with experts whose pages (gate|up, or separate gate and up, and down) are all on the device and others
  // whose paging payload planes are all in host memory: decode reads a routed expert's every projection, and the down
  // GEMM reads its host bytes at its own rate (timing the gate|up GEMM alone priced NVFP4's host reads at about half
  // what a decoded token paid for them).  Where no layer has enough resident experts for an all-device reference
  // (e.g. ge=0), fall back to an all-host layer so single-row gather can still be compared against direct reads.
  // Classify slots by payload planes that actually page per expert (at least one host page): small scale planes
  // (1..3 granules) reach 100% device residency while payload planes still hold cold experts, which would otherwise
  // count on >= 1 for every slot and hide every host expert.  When at least top_k cold slots also have their scale
  // pages in host memory, prefer those so every timed host visit reads the same host byte count; otherwise fall back
  // to payload-cold slots.  In all cases, count each chosen host slot's actual host-resident bytes across both payload
  // and scale planes so read_ms_per_byte_ is not inflated by uncounted host scale reads (~6% on NVFP4).
  auto pages_on_host = [&](const Plane& plane, std::pair<int, int> weights) {
    if (!holds(weights, plane.weight) || plane.hot.empty() || plane.is_scale) return false;
    return std::any_of(plane.hot.begin(), plane.hot.end(), [](uint8_t h) { return !h; });
  };
  auto slot_all_on_host = [&](std::pair<int, int> weights, int slot) {
    bool any = false;
    for (const auto& plane : planes_) {
      if (plane.hot.empty() || !holds(weights, plane.weight)) continue;
      any = true;
      const size_t first = size_t(slot) * plane.stride / granule_,
                   last = (size_t(slot + 1) * plane.stride - 1) / granule_;
      for (size_t p = first; p <= last; ++p)
        if (plane.hot[p]) return false;
    }
    return any;
  };
  const MappedExpertPair* layer = nullptr;
  const MappedExpertPair* host_only_layer = nullptr;
  std::vector<int> host, full_host, device, fallback_host;
  double host_share = 0;
  bool have_both = false;
  for (const auto& candidate : pairs_) {
    if (candidate.deferred) continue;  // no experts to time until packed
    const ExpertMat& g = candidate.gate.mat;
    host.clear();
    full_host.clear();
    device.clear();
    for (int slot = 0; slot < g.n_experts; ++slot) {
      int on = 0, off = 0;
      for (const auto& plane : planes_) {
        if (!pages_on_host(plane, candidate.weights)) continue;
        const size_t first = size_t(slot) * plane.stride / granule_, last = (size_t(slot + 1) * plane.stride - 1) / granule_;
        for (size_t p = first; p <= last; ++p) (plane.hot[p] ? on : off) += 1;
      }
      if (off && !on) {
        host.push_back(slot);
        if (slot_all_on_host(candidate.weights, slot)) full_host.push_back(slot);
      }
      if (on && !off && resident(candidate.weights, size_t(slot))) device.push_back(slot);
    }
    if (int(full_host.size()) >= candidate.top_k) host = std::move(full_host);
    if (int(host.size()) >= candidate.top_k && int(device.size()) >= candidate.top_k) {
      layer = &candidate;
      have_both = true;
      const auto it = histograms_.find(candidate.weights);
      if (it != histograms_.end()) {
        double total = 0, cold = 0;
        for (size_t e = 0; e < it->second.order.scores.size(); ++e) {
          total += double(it->second.order.scores[e]);
          if (!resident(candidate.weights, size_t(it->second.order.slot[e]))) cold += double(it->second.order.scores[e]);
        }
        host_share = total > 0 ? cold / total : 0;
      }
      break;
    }
    if (!host_only_layer && int(host.size()) >= candidate.top_k) {
      host_only_layer = &candidate;
      fallback_host = host;
    }
  }
  if (!layer) {
    if (!host_only_layer || !model->opt.expert_gather) return;
    layer = host_only_layer;
    host = std::move(fallback_host);
    device.clear();
  }
  const ExpertMat& g = layer->gate.mat;
  const ExpertMat& d = layer->down.mat;
  const int K = layer->hidden, I = layer->separate ? g.N : g.N / 2, E = g.n_experts, top_k = layer->top_k;
  // The layer's SiTU or SwiGLU (MappedExpertPair's betas), as its rounds' fused kernels apply it; SwiGLU with no
  // biases on a layer of another activation (base_act false: the clamped SwiGLU), reading the same experts' weights.
  const MoeAct layer_act{layer->situ_beta > 0.f ? FLYX_MOE_SITU : FLYX_MOE_SWIGLU, layer->situ_beta,
                         layer->situ_linear_beta, nullptr};
  // The visit decode runs: one row, its top_k routes, as many of them on host experts as the placement's scores send
  // there (at least one), against the same visit with all on device experts: gate/up with activation, then down.
  const int n = have_both ? std::clamp(int(std::lround(top_k * host_share)), 1, top_k) : top_k;
  constexpr int kMeasureReps = 9;
  double host_route_bytes = 0;  // mean host-resident bytes per timed host route (payload and scales)
  if (!host.empty()) {
    size_t timed_routes = 0;
    for (int i = 2; i < kMeasureReps + 2; ++i)
      for (int p = 0; p < n; ++p) {
        host_route_bytes += double(host_bytes(layer->weights, host[(size_t(i) * n + p) % host.size()]));
        ++timed_routes;
      }
    if (timed_routes) host_route_bytes /= double(timed_routes);
  }
  // A layer with expert biases never gathers: its copies have no room in gather_bytes, and its single-row gather is not
  // timed (select_gather keeps it off whatever another layer's timing finds).
  const bool can_gather = model->opt.expert_gather && top_k <= E && !layer->biased;
  const bool use_overlap = can_gather && model->opt.expert_overlap && layer->resident && top_k <= kGatherPlanPairs;
  std::vector<void*> buffers;
  cudaStream_t st = nullptr;
  SideStream gs{};
  cudaEvent_t gather_gate = nullptr;
  auto dev = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    buffers.push_back(p);
    return p;
  };
  try {
    MoeScratch sc{};
    sc.chunk_rows = 1;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = static_cast<int*>(dev(size_t(top_k) * sizeof(int)));
    sc.tasks = static_cast<MoeTask*>(dev(size_t(top_k) * sizeof(MoeTask)));
    // Aliases separate gate/up raw output [top_k, 2I] and down's per-route outputs [top_k, K], as state.cpp does:
    // without down_buf, packed GGML skips 8-bit staging (can_q8) and NVFP4 falls back to serial down.
    const size_t gu_or_down = std::max(size_t(2) * size_t(I), size_t(K));
    sc.down_buf = static_cast<float*>(dev(size_t(top_k) * gu_or_down * sizeof(float)));
    float* gu = sc.down_buf;
    sc.n_tasks = static_cast<int*>(dev(sizeof(int)));
    sc.stage_elems = size_t(top_k) * std::max(K, I);  // either GEMM's rows staged
    auto* staged = static_cast<uint8_t*>(dev(sc.stage_elems * sizeof(bf16)));
    sc.q8_a = reinterpret_cast<int8_t*>(staged);
    sc.bf16_a = reinterpret_cast<bf16*>(staged);
    sc.q8_d = static_cast<float*>(dev(((sc.stage_elems + 31) / 32) * sizeof(float)));
    sc.q8_s = static_cast<float*>(dev(((sc.stage_elems + 15) / 16) * sizeof(float)));
    auto* x = static_cast<float*>(dev(size_t(K) * sizeof(float)));
    auto* ids = static_cast<int*>(dev(size_t(top_k) * sizeof(int)));
    auto* act = static_cast<float*>(dev(size_t(top_k) * I * sizeof(float)));
    auto* weights = static_cast<float*>(dev(size_t(top_k) * sizeof(float)));
    auto* y = static_cast<float*>(dev(size_t(K) * sizeof(float)));
    uint8_t* gathered = nullptr;
    int* gather_ids = nullptr;
    int* gather_slot = nullptr;
    if (can_gather) {
      gathered = static_cast<uint8_t*>(dev(gather_bytes(top_k)));
      gather_ids = static_cast<int*>(dev(size_t(top_k) * sizeof(int)));
      gather_slot = static_cast<int*>(dev(size_t(top_k) * sizeof(int)));
    }
    const std::vector<float> even(static_cast<size_t>(top_k), 1.f / float(top_k));
    CK(cudaMemcpy(weights, even.data(), even.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> xh(static_cast<size_t>(K));
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (auto& v : xh) v = normal(rng);
    CK(cudaMemcpy(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (use_overlap) {
      create_side(&gs);
      CK(create_event_flags(&gather_gate, cudaEventDisableTiming));
    }
    Launch L{st, nullptr, &model->opt.kernels, nullptr, nullptr};
    L.round_rows = true;
    const bool fused = model->opt.fusion;
    auto route_for = [&](int on_host, int i) {
      std::vector<int> route(static_cast<size_t>(top_k));
      for (int p = 0; p < top_k; ++p)
        route[size_t(p)] = p < on_host ? host[(size_t(i) * on_host + p) % host.size()]
                                       : device[(size_t(i) * (top_k - on_host) + p - on_host) % device.size()];
      CK(cudaMemcpy(ids, route.data(), route.size() * sizeof(int), cudaMemcpyHostToDevice));
    };
    auto direct_ms = [&](int on_host) {
      auto before = [&](int i) { route_for(on_host, i); };
      before(0);
      return replay_ms(st, [&] {
        int grouped = 0;
        bool down_q8_ready = false;
        bf16* act_bf16 = nullptr;
        if (layer->separate) {
          const bool sep_q8 = fused && moe_round_q8(g, 1, top_k, K, &sc, L) &&
                              moe_round_q8(layer->up.mat, 1, top_k, K, &sc, L);
          const bool sep_fuse = sep_q8 && g.blk.dtype == layer->up.mat.blk.dtype && g.N == I &&
                                layer->up.mat.N == I && layer->base_act && layer->situ_beta == 0.f &&
                                layer->situ_linear_beta == 0.f;
          if (sep_fuse) {
            act_bf16 = moe_round_bf16_down(d, 1, top_k, I, &sc, L) ? reinterpret_cast<bf16*>(act) : nullptr;
            grouped = moe_gate_up(x, K, g, ids, 1, top_k, I, K, MoeAct{}, true, act, I, &sc, L, false, act_bf16,
                                  nullptr, &layer->up.mat);
          } else if (sep_q8) {
            moe_stage_q8(x, K, K, 1, sc, moe_q8_mins(g) || moe_q8_mins(layer->up.mat), st);
            moe_gate_up(x, K, g, ids, 1, top_k, I, K, MoeAct{}, false, gu, 2 * I, &sc, L, true);
            grouped = moe_gate_up(x, K, layer->up.mat, ids, 1, top_k, I, K, MoeAct{}, false, gu + I, 2 * I, &sc, L,
                                  true);
            if (moe_round_q8_down(d, 1, top_k, I, &sc, L)) {
              swiglu_moe_q8(gu, 2 * I, I, top_k, sc, moe_q8_mins(d), st);
              down_q8_ready = true;
            } else {
              swiglu(gu, 2 * I, I, act, I, top_k, st);
            }
          } else {
            moe_gate_up(x, K, g, ids, 1, top_k, I, K, MoeAct{}, false, gu, 2 * I, &sc, L);
            grouped = moe_gate_up(x, K, layer->up.mat, ids, 1, top_k, I, K, MoeAct{}, false, gu + I, 2 * I, &sc, L);
            swiglu(gu, 2 * I, I, act, I, top_k, st);
          }
        } else if (fused) {
          act_bf16 = moe_round_q8(g, 1, top_k, K, &sc, L) && moe_round_bf16_down(d, 1, top_k, I, &sc, L)
                         ? reinterpret_cast<bf16*>(act)
                         : nullptr;
          grouped = moe_gate_up(x, K, g, ids, 1, top_k, I, K, layer_act, true, act, I, &sc, L, false, act_bf16);
        } else {
          grouped = moe_gate_up(x, K, g, ids, 1, top_k, I, K, layer_act, false, gu, 2 * I, &sc, L);
          situ_rows(gu, 2 * I, I, layer->situ_beta, layer->situ_linear_beta, act, I, top_k, st);
        }
        moe_down(act, I, d, ids, weights, 1, top_k, K, I, y, K, false, &sc, L, act_bf16, grouped, nullptr, nullptr, {},
                 down_q8_ready);
      }, before, kMeasureReps);
    };
    auto gather_ms = [&](int on_host) {
      auto before = [&](int i) { route_for(on_host, i); };
      before(0);
      return replay_ms(st, [&] {
        if (use_overlap) {
          gather_plan(ids, top_k, layer->resident, E, top_k, gather_ids, gather_slot, st);
          GatherPlanes gate_planes, down_planes;
          const ExpertMat gate_copies = layer->gate.copies(gathered, top_k, &gate_planes);
          const ExpertMat down_copies = layer->down.copies(gathered, top_k, &down_planes);
          auto copy_beside = [&](const GatherPlanes& planes, cudaEvent_t copied) {
            CK(cudaEventRecord(gs.fork, st));
            CK(cudaStreamWaitEvent(gs.st, gs.fork, 0));
            gather_copy(planes, ids, gather_slot, top_k, gs.st);
            CK(cudaEventRecord(copied, gs.st));
          };
          const BankRange in_place{0, E}, copied{E, top_k};
          bf16* act_bf16 = nullptr;
          if (layer->separate) {
            GatherPlanes up_planes;
            const ExpertMat up_copies = layer->up.copies(gathered, top_k, &up_planes);
            const bool gate_q8 = moe_round_q8(g, 1, top_k, K, &sc, L);
            const bool up_q8 = moe_round_q8(layer->up.mat, 1, top_k, K, &sc, L);
            copy_beside(gate_planes, gather_gate);
            if (gate_q8 || up_q8)
              moe_stage_q8(x, K, K, 1, sc, (gate_q8 && moe_q8_mins(g)) || (up_q8 && moe_q8_mins(layer->up.mat)), st);
            moe_bank_gate_up(x, K, g, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu, 2 * I, &sc, L, gate_q8,
                             nullptr, in_place);
            CK(cudaStreamWaitEvent(st, gather_gate, 0));
            moe_bank_gate_up(x, K, gate_copies, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu, 2 * I, &sc, L,
                             gate_q8, nullptr, copied);
            copy_beside(up_planes, gather_gate);
            moe_bank_gate_up(x, K, layer->up.mat, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu + I, 2 * I, &sc, L,
                             up_q8, nullptr, in_place);
            CK(cudaStreamWaitEvent(st, gather_gate, 0));
            moe_bank_gate_up(x, K, up_copies, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu + I, 2 * I, &sc, L,
                             up_q8, nullptr, copied);
            copy_beside(down_planes, gs.join);
            swiglu(gu, 2 * I, I, act, I, top_k, st);
          } else {
            const bool g_q8 = moe_round_q8(g, 1, top_k, K, &sc, L);
            if (fused && g_q8 && moe_round_bf16_down(d, 1, top_k, I, &sc, L))
              act_bf16 = reinterpret_cast<bf16*>(act);
            copy_beside(gate_planes, gather_gate);
            if (g_q8) moe_stage_q8(x, K, K, 1, sc, moe_q8_mins(g), st);
            if (fused) {
              moe_bank_gate_up(x, K, g, gather_ids, 1, top_k, I, K, layer_act, true, act, I, &sc, L, g_q8, act_bf16,
                               in_place);
              CK(cudaStreamWaitEvent(st, gather_gate, 0));
              moe_bank_gate_up(x, K, gate_copies, gather_ids, 1, top_k, I, K, layer_act, true, act, I, &sc, L, g_q8,
                               act_bf16, copied);
            } else {
              moe_bank_gate_up(x, K, g, gather_ids, 1, top_k, I, K, layer_act, false, gu, 2 * I, &sc, L, g_q8, nullptr,
                               in_place);
              CK(cudaStreamWaitEvent(st, gather_gate, 0));
              moe_bank_gate_up(x, K, gate_copies, gather_ids, 1, top_k, I, K, layer_act, false, gu, 2 * I, &sc, L,
                               g_q8, nullptr, copied);
            }
            copy_beside(down_planes, gs.join);
            if (!fused) situ_rows(gu, 2 * I, I, layer->situ_beta, layer->situ_linear_beta, act, I, top_k, st);
          }
          moe_bank_down(act, I, d, gather_ids, weights, 1, top_k, K, I, y, K, false, &sc, L, act_bf16, 0,
                        {in_place, true});
          CK(cudaStreamWaitEvent(st, gs.join, 0));
          moe_bank_down(act, I, down_copies, gather_ids, weights, 1, top_k, K, I, y, K, false, &sc, L, act_bf16, 0,
                        {copied, true});
          moe_sum_slots(sc.down_buf, weights, 1, top_k, K, y, false, st);
        } else {
          const ExpertMat gate_s = layer->gate.gather(gathered, ids, gather_ids, top_k, st);
          int grouped = 0;
          bf16* act_bf16 = nullptr;
          if (layer->separate) {
            moe_gate_up(x, K, gate_s, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu, 2 * I, &sc, L);
            const ExpertMat up_s = layer->up.gather(gathered, ids, gather_ids, top_k, st);
            grouped = moe_gate_up(x, K, up_s, gather_ids, 1, top_k, I, K, MoeAct{}, false, gu + I, 2 * I, &sc, L);
            swiglu(gu, 2 * I, I, act, I, top_k, st);
          } else if (fused) {
            act_bf16 = moe_round_q8(gate_s, 1, top_k, K, &sc, L) && moe_round_bf16_down(d, 1, top_k, I, &sc, L)
                           ? reinterpret_cast<bf16*>(act)
                           : nullptr;
            grouped =
                moe_gate_up(x, K, gate_s, gather_ids, 1, top_k, I, K, layer_act, true, act, I, &sc, L, false, act_bf16);
          } else {
            grouped = moe_gate_up(x, K, gate_s, gather_ids, 1, top_k, I, K, layer_act, false, gu, 2 * I, &sc, L);
            situ_rows(gu, 2 * I, I, layer->situ_beta, layer->situ_linear_beta, act, I, top_k, st);
          }
          const ExpertMat down_s = layer->down.gather(gathered, ids, gather_ids, top_k, st);
          moe_down(act, I, down_s, gather_ids, weights, 1, top_k, K, I, y, K, false, &sc, L, act_bf16, grouped);
        }
      }, before, kMeasureReps);
    };
    if (have_both) {
      const double none = direct_ms(0), some = direct_ms(n);
      if (none > 0 && some > none && host_route_bytes > 0) {
        read_ms_per_byte_ = (some - none) / (double(n) * host_route_bytes);
        measured_host_bytes_ = host_route_bytes;
      }
      double g_none = -1, g_some = -1;
      if (can_gather) {
        g_none = gather_ms(0);
        g_some = gather_ms(n);
        if (none > 0 && some > 0 && g_none > 0 && g_some > 0) {
          const double overhead = std::max(measure_noise_floor(none), g_none - none);
          const double slope_save = (some - none) - (g_some - g_none);
          if (slope_save >= measure_noise_floor(some)) {
            r1_gather_overhead_ = overhead;
            r1_gather_save_per_cold_ = slope_save / double(n);
          }
        }
      }
      if (verbose_) {
        std::fprintf(stderr, "flyx-cuda: decode reads host expert pages in place at %.1f GB/s (a one-row visit, %s "
                             "and down, %d of its %d routes on host experts: %.1f us against %.1f us; "
                             "%zu host slots, %.0f bytes per host route)\n",
                     read_ms_per_byte_ > 0 ? 1e-6 / read_ms_per_byte_ : 0.,
                     layer->separate ? "gate, up" : "gate|up", n, top_k, 1e3 * some, 1e3 * none, host.size(),
                     host_route_bytes);
        if (can_gather && g_none > 0 && g_some > 0)
          std::fprintf(stderr, "flyx-cuda: single-row gather %s: %.1f us against %.1f us at %d/%d host routes "
                               "(%.1f us against %.1f us all-device; save %.1f us/cold, overhead %.1f us)\n",
                       r1_gather_save_per_cold_ > 0 ? "measured" : "slower than direct", 1e3 * g_some, 1e3 * some, n,
                       top_k, 1e3 * g_none, 1e3 * none, 1e3 * r1_gather_save_per_cold_, 1e3 * r1_gather_overhead_);
      }
    } else if (can_gather) {
      const double some = direct_ms(top_k), g_some = gather_ms(top_k);
      const double floor = measure_noise_floor(some);
      if (some > 0 && g_some > 0 && some - g_some >= floor) {
        // Without an all-device layer to time, fixed gather overhead is unmeasured and falls back to the noise floor.
        r1_gather_overhead_ = floor;
        r1_gather_save_per_cold_ = (some - g_some) / double(top_k);
      }
      if (verbose_ && some > 0 && g_some > 0)
        std::fprintf(stderr, "flyx-cuda: single-row gather %s (all-host): %.1f us against %.1f us at %d/%d host routes "
                             "(save %.1f us/cold, overhead unmeasured, floor %.1f us)\n",
                     r1_gather_save_per_cold_ > 0 ? "measured" : "slower than direct", 1e3 * g_some, 1e3 * some, top_k,
                     top_k, 1e3 * r1_gather_save_per_cold_, 1e3 * floor);
    }
  } catch (const std::exception& e) {
    read_ms_per_byte_ = 0;  // priced at the copy rate instead
    measured_host_bytes_ = 0;
    r1_gather_overhead_ = 0;
    r1_gather_save_per_cold_ = 0;
    if (verbose_) std::fprintf(stderr, "flyx-cuda: decode's host reads not measured (%s)\n", e.what());
  }
  if (gather_gate) cudaEventDestroy(gather_gate);
  destroy_side(gs);
  if (st) cudaStreamDestroy(st);
  for (void* p : buffers) cudaFree(p);
  cudaGetLastError();
  {
    std::lock_guard lock(mutex_);
    select_gather(true);
  }
}

HybridTake ExpertAddressSpace::calibrate_take(flyx_bmodel* model, const MappedExpertPair& layer, int rows,
                                              HybridValue* value, std::string* note) {
  HybridTake take;
  *value = HybridValue{};
  const ExpertMat& g = layer.gate.mat;
  const ExpertMat* up = layer.separate ? &layer.up.mat : nullptr;
  const int K = layer.hidden, N = up ? 2 * g.N : g.N, I = N / 2, E = g.n_experts, top_k = layer.top_k, M = rows * top_k;
  std::vector<int> host, resident;
  for (int slot = 0; slot < E; ++slot) {
    if (cpu_readable(layer, size_t(slot)))
      host.push_back(slot);
    else if (device_resident(layer, size_t(slot)))
      resident.push_back(slot);
  }
  const std::vector<int> counts = rows == 1 ? std::vector<int>{1, 2, 3, 4, 6, 8} : std::vector<int>{2, 4, 8, 12, 16, 24};
  if (top_k <= 0 || M > kHybridPublishPairs || rows > kHybridMaxRows || N % 2) {
    if (note) *note = "not measured (a route shape the hybrid does not take)";
    return take;
  }
  const size_t p_row = cold_row_payload_bytes(g.blk.dtype, K),
               s_row = cold_row_scale_bytes(g.blk.dtype, K);
  // The visit's buffers: inputs and their staging, routed slots, output, a mailbox in mapped host memory.
  std::vector<void*> device;
  auto dev = [&](size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    device.push_back(p);
    return p;
  };
  HybridMailbox* box = nullptr;
  cudaStream_t st = nullptr;
  bool registered = false;
  std::string measured_note;
  try {
    MoeScratch sc{};
    sc.chunk_rows = rows;
    sc.max_experts = E;
    sc.max_top_k = top_k;
    sc.pairs = static_cast<int*>(dev(size_t(M) * sizeof(int)));
    sc.tasks = static_cast<MoeTask*>(dev(size_t(M) * sizeof(MoeTask)));
    sc.n_tasks = static_cast<int*>(dev(sizeof(int)));
    sc.stage_elems = size_t(M) * K;
    sc.q8_a = static_cast<int8_t*>(dev(sc.stage_elems));
    sc.q8_d = static_cast<float*>(dev(sc.stage_elems / 32 * sizeof(float)));
    sc.q8_s = static_cast<float*>(dev(sc.stage_elems / 16 * sizeof(float)));
    auto* x = static_cast<float*>(dev(size_t(rows) * K * sizeof(float)));
    auto* ids = static_cast<int*>(dev(size_t(M) * sizeof(int)));
    auto* ids_out = static_cast<int*>(dev(size_t(M) * sizeof(int)));
    auto* gu = static_cast<float*>(dev(size_t(M) * N * sizeof(float)));
    // The kernels a round runs: with fusion on (the default), gate|up with SiTU in one GEMM writing the activation (I
    // wide), and the finish's fused form; else the raw gate|up (N wide).
    const bool fused = model->opt.fusion;
    const int ld = fused ? I : N;
    auto* visit = static_cast<HybridVisit*>(dev(sizeof(HybridVisit)));
    CK(cudaMemset(visit, 0, sizeof(HybridVisit)));
    std::vector<float> xh(size_t(rows) * K);
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (auto& v : xh) v = normal(rng);
    CK(cudaMemcpy(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice));
    HybridMailbox layout{};
    const size_t box_bytes = hybrid_mailbox_layout(K, N, &layout);
    CK(cudaHostAlloc(reinterpret_cast<void**>(&box), box_bytes, cudaHostAllocMapped));
    void* mapped = nullptr;
    CK(cudaHostGetDevicePointer(&mapped, box, 0));
    if (mapped != box) throw std::runtime_error("hybrid calibration: mapped host memory at another device address");
    box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->ds_at = layout.ds_at, box->out_at = layout.out_at,
    box->ld_out = layout.ld_out;
    box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
    box->doorbell = box->ticket = 0;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Launch L{st, nullptr, &model->opt.kernels, nullptr, nullptr};
    L.round_rows = true;
    moe_stage_q8(x, K, K, rows, sc, moe_q8_mins(g) || (up && moe_q8_mins(*up)), st);
    CK(cudaStreamSynchronize(st));
    hybrid_->add(box);
    registered = true;
    auto answered = [&] {  // the CPU has answered every visit rung so far (a late one before the next replay)
      hybrid_->wake();
      for (int i = 0; i < 50000 && (box->ticket & ~kHybridRefused) != box->doorbell; ++i)
        std::this_thread::sleep_for(std::chrono::microseconds(1));
    };
    const int wait_us = model->opt.expert_hybrid_wait_us;
    std::vector<std::pair<int, int>> chosen;  // (count, take)
    std::vector<float> saved;                 // what each chosen take saves a visit, us
    std::string failed;  // the first handed replay that did not run, and why
    for (int n : counts) {
      if (n > M || n > int(host.size()) || M - n > int(resident.size())) break;
      // Replay i routes host experts from a window at i * n over the layer's host slots (and resident ones likewise), so
      // no replay reads experts the one before left in a cache (the CPU's, or its L3 under the GPU's host reads): in
      // decode the experts change from token to token.
      auto route_for = [&](int i) {
        std::vector<int> route(static_cast<size_t>(M)), by_row(static_cast<size_t>(M));
        for (int p = 0; p < M; ++p)
          route[size_t(p)] = p < n ? host[(size_t(i) * n + p) % host.size()]
                                   : resident[(size_t(i) * (M - n) + p - n) % resident.size()];
        // Spread the host experts over the rows as routes do: pair p of row r is route[r + p * rows]-ordered.
        for (int p = 0; p < M; ++p) by_row[size_t((p % rows) * top_k + p / rows)] = route[size_t(p)];
        CK(cudaMemcpy(ids, by_row.data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice));
      };
      route_for(0);
      const double alone = replay_ms(
          st,
          [&] {
            if (up && !fused) {
              moe_gate_up(x, K, g, ids, rows, top_k, I, K, MoeAct{}, false, gu, ld, &sc, L, true);
              moe_gate_up(x, K, *up, ids, rows, top_k, I, K, MoeAct{}, false, gu + I, ld, &sc, L, true);
            } else {
              moe_gate_up(x, K, g, ids, rows, top_k, I, K, MoeAct{}, fused, gu, ld, &sc, L, true, nullptr, nullptr, up);
            }
          },
          route_for, 9);
      if (alone <= 0) break;
      int best_k = 0;
      double best = alone;
      std::string failure, each;  // each k's time, us
      auto handed_ms = [&](int k, std::string* why) {
        HybridPublish a;
        a.slots = ids;
        a.ids = ids;
        a.rows = rows;
        a.top_k = top_k;
        a.experts = E;
        a.cpu_ok = layer.cpu_ok;
        for (auto& v : a.take.k) v = uint8_t(k);
        a.q8_a = sc.q8_a;
        a.q8_d = sc.q8_d;
        a.K = K;
        a.N = N;
        a.dtype = g.blk.dtype;
        a.payload = g.blk.data;
        a.scales = layer.cpu_scales;
        a.expert_payload = size_t(g.N) * p_row;
        a.expert_scales = size_t(g.N) * s_row;
        a.gains = g.rs;
        if (up) {
          a.up_dtype = up->blk.dtype;
          a.up_payload = up->blk.data;
          a.up_scales = layer.up_cpu_scales;
          a.up_expert_payload = size_t(up->N) * cold_row_payload_bytes(up->blk.dtype, K);
          a.up_expert_scales = size_t(up->N) * cold_row_scale_bytes(up->blk.dtype, K);
          a.up_gains = up->rs;
        }
        a.box = box;
        a.box_K = box->K_max;
        a.box_N = box->N_max;
        a.visit = visit;
        a.ids_out = ids_out;
        HybridFinish f;
        f.box = box;
        f.visit = visit;
        f.q8_a = sc.q8_a;
        f.q8_d = sc.q8_d;
        f.q8_s = sc.q8_s;
        f.W = g.blk.data;
        f.D = g.blk.scales;
        f.RS = g.rs;
        if (up && fused) {
          f.W_up = up->blk.data;
          f.D_up = up->blk.scales;
          f.RS_up = up->rs;
        }
        f.N = g.N;
        f.I = I;
        f.K = K;
        f.top_k = top_k;
        f.out = gu;
        f.ld_out = ld;
        const int pairs = std::min(M, kHybridMaxJobs * rows);
        const BankRange range = rows > 1 ? BankRange{0, E} : BankRange{};
        return replay_ms(
            st,
            [&] {
              hybrid_publish(a, st);
              if (up && !fused) {
                moe_bank_gate_up(x, K, g, ids_out, rows, top_k, I, K, MoeAct{}, false, gu, ld, &sc, L, true, nullptr,
                                 range);
                moe_bank_gate_up(x, K, *up, ids_out, rows, top_k, I, K, MoeAct{}, false, gu + I, ld, &sc, L, true,
                                 nullptr, range);
                hybrid_wait(box, visit, wait_us, st);
                hybrid_finish(f, g.blk.dtype, false, pairs, st);
                HybridFinish fu = f;
                fu.W = up->blk.data;
                fu.D = up->blk.scales;
                fu.RS = up->rs;
                fu.N = up->N;
                fu.col_off = I;
                fu.out = gu + I;
                hybrid_finish(fu, up->blk.dtype, false, pairs, st);
              } else {
                moe_bank_gate_up(x, K, g, ids_out, rows, top_k, I, K, MoeAct{}, fused, gu, ld, &sc, L, true, nullptr,
                                 range, nullptr, up);
                hybrid_wait(box, visit, wait_us, st);
                hybrid_finish(f, g.blk.dtype, fused, pairs, st);
              }
            },
            [&](int i) { answered(); route_for(i); }, 9, why);
      };
      if (chosen.empty()) {  // the kernels in a visit that hands none: what a round pays where its table hands none
        const double idle = handed_ms(0, nullptr);
        if (idle > 0) value->idle_us = float(std::max(0.0, idle - alone) * 1e3), value->measured = true;
      }
      for (int k = 1; k <= std::min(n, kHybridMaxJobs); ++k) {
        const double handed = handed_ms(k, &failure);
        if (handed <= 0 && failed.empty()) failed = failure;
        if (handed > 0 && handed < best) best = handed, best_k = k;
        each += (k > 1 ? "/" : "") + (handed > 0 ? std::to_string(int(handed * 1e3 + 0.5)) : std::string("-"));
      }
      const bool pays = best_k && alone - best >= measure_noise_floor(alone);
      chosen.emplace_back(n, pays ? best_k : 0);
      saved.push_back(pays ? float((alone - best) * 1e3) : 0.f);
      char buf[96];
      std::snprintf(buf, sizeof(buf), "%s%d:%d (%.0f us alone; k=1..: %s)", chosen.size() > 1 ? ", " : "", n,
                    pays ? best_k : 0, alone * 1e3, each.c_str());
      measured_note += buf;
    }
    answered();
    if (!failed.empty()) measured_note += "; a handed visit did not run: " + failed;
    if (value->measured) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "; the kernels %.1f us in a visit that hands none", value->idle_us);
      measured_note += buf;
    }
    for (size_t i = 0; i < chosen.size(); ++i) {
      const int from = chosen[i].first, to = i + 1 < chosen.size() ? chosen[i + 1].first : kHybridTakeEntries;
      for (int n = from; n < to && n < kHybridTakeEntries; ++n) {
        take.k[n] = uint8_t(std::min(chosen[i].second, n));
        value->save_us[n] = take.k[n] ? saved[i] : 0.f;
      }
    }
  } catch (const std::exception& e) {
    take = HybridTake{};
    *value = HybridValue{};
    measured_note = std::string("not measured: ") + e.what();
  }
  if (registered) hybrid_->remove(box);
  if (st) cudaStreamDestroy(st);
  if (box) cudaFreeHost(box);
  for (void* p : device) cudaFree(p);
  cudaGetLastError();
  if (note) *note = measured_note.empty() ? "none measured" : measured_note;
  return take;
}

void ExpertAddressSpace::report(FILE* out) const {
  if (paged_released_) return;
  if (verbose_ && slots_)
    std::fprintf(out, "flyx-cuda: decode expert cache hit rate %.2f%% (%llu/%llu routed slots)\n",
                 100. * hits_ / slots_, static_cast<unsigned long long>(hits_),
                 static_cast<unsigned long long>(slots_));
}

std::vector<double> ExpertAddressSpace::layer_prior_scores(const MappedExpertPair& layer) const {
  std::lock_guard lock(mutex_);
  const auto it = histograms_.find(layer.weights);
  if (it == histograms_.end()) return {};
  const Histogram& h = it->second;
  const size_t E = h.order.scores.size();
  if (E == 0) return {};
  std::vector<double> out(E, 0.0);
  double sum = 0.0;
  for (size_t i = 0; i < E; ++i) {
    const double v = double(h.order.scores[i]);
    out[i] = v;
    sum += v;
  }
  if (!(sum > 0.0) && h.prior.size() == E) {
    for (size_t i = 0; i < E; ++i) {
      const double v = double(h.prior[i]);
      out[i] = v;
      sum += v;
    }
  }
  if (!(sum > 0.0)) return {};
  for (double& v : out) v /= sum;
  return out;
}

ExpertAddressSpace::PagedGroupLayout ExpertAddressSpace::describe_paged_group(const MappedExpertPair& pair,
                                                                              int group_experts) const {
  if (pair.deferred) {  // never opened: the description's geometry, the pair's choices
    PagedGroupLayout lo = paged_group_layout(*pair.deferred, group_experts);
    lo.biased = pair.biased;
    lo.gather_r1 = pair.gather_for(1);
    lo.gather_multi = pair.gather_for(2);
    return lo;
  }
  // The strides, offsets and refusals are paged_group_geometry's, which the load computes from the model description
  // before any open (paged_expert_layout.h): here from the opened matrices and their mapped planes.
  auto shape = [](const MappedExpertPair::Projection& p) {
    const ExpertMat& m = p.mat;
    PagedProjectionShape s;
    s.experts = m.n_experts;
    s.rows = m.N;
    s.payload = p.payload;
    s.scales = p.scales;
    s.data = m.w || m.q || m.blk.data;
    s.scale_plane = m.s || m.blk.scales;
    s.e8 = p.e8 || m.blk.e8;
    s.rs = m.rs != nullptr;
    return s;
  };
  const PagedProjectionShape gu = shape(pair.gate), dn = shape(pair.down);
  PagedProjectionShape up;
  const bool up_mapped = pair.separate && up_weight(pair.weights) >= 0;
  if (up_mapped) up = shape(pair.up);
  const PagedGroupGeometry g =
      paged_group_geometry(group_experts, gu, pair.separate, up_mapped ? &up : nullptr, dn, pair.biased);
  auto group_template = [group_experts](const ExpertMat& mat) {
    ExpertMat t = mat;
    t.n_experts = group_experts;
    if (t.blk.data) t.blk.rows = group_experts * t.N;
    return t;
  };
  PagedGroupLayout lo;
  lo.gu_template = group_template(pair.gate.mat);
  lo.dn_template = group_template(pair.down.mat);
  lo.gu_data_stride = g.gu.data;
  lo.gu_scales_stride = g.gu.scales;
  lo.dn_data_stride = g.dn.data;
  lo.dn_scales_stride = g.dn.scales;
  lo.biased = pair.biased;
  lo.gather_r1 = pair.gather_for(1);
  lo.gather_multi = pair.gather_for(2);
  if (g.separate) {
    lo.separate = true;
    lo.up_template = group_template(pair.up.mat);
    lo.up_data_stride = g.up.data;
    lo.up_scales_stride = g.up.scales;
  }
  const PagedGroupOffsets& o = g.offsets;
  lo.gu_data_off = o.gu_data;
  lo.gu_scales_off = o.gu_scales;
  lo.gu_rs_off = o.gu_rs;
  lo.up_data_off = o.up_data;
  lo.up_scales_off = o.up_scales;
  lo.up_rs_off = o.up_rs;
  lo.dn_data_off = o.dn_data;
  lo.dn_scales_off = o.dn_scales;
  lo.dn_rs_off = o.dn_rs;
  lo.has_rs = o.has_rs;
  lo.group_bytes = o.bytes;
  return lo;
}

void ExpertAddressSpace::PagedGroupLayout::bind(PagedExpertGroup& pg, uint8_t* base, int count) const {
  if (described && (count <= 0 || !base))
    throw std::invalid_argument("PagedGroupLayout::bind: a described group needs its object and its experts");
  auto place = [&](ExpertMat& mat, const ExpertMat& tmpl, const ExpertMatPlanes& planes, size_t data_off,
                   size_t scales_off, size_t rs_off) {
    // The opened layer's templates: every plane they point at moves to the object (rs where the group has one).
    const ExpertMatPlanes p = described ? planes : ExpertMatPlanes::of(tmpl);
    mat = tmpl;
    mat.n_experts = count;
    if (p.blk_data) mat.blk.rows = count * mat.N;
    if (described) {
      // groups carry payload, scales and per-expert scales; E8M0 exponents never (paged_group_layout refuses them)
      if (p.blk_e8) throw std::logic_error("PagedGroupLayout::bind: a group carries no E8M0 exponent plane");
      if (p.rs && !has_rs) throw std::logic_error("PagedGroupLayout::bind: per-expert scales the group does not hold");
      mat.w = nullptr, mat.q = nullptr, mat.s = nullptr, mat.rs = nullptr;
      mat.blk.data = nullptr, mat.blk.scales = nullptr, mat.blk.e8 = nullptr;
    }
    if (p.w) mat.w = reinterpret_cast<bf16*>(base + data_off);
    if (p.q) mat.q = base + data_off;
    if (p.blk_data) mat.blk.data = base + data_off;
    if (p.s) mat.s = base + scales_off;
    if (p.blk_scales) mat.blk.scales = reinterpret_cast<const uint16_t*>(base + scales_off);
    if (has_rs && p.rs) mat.rs = reinterpret_cast<float*>(base + rs_off);
  };
  place(pg.gate_up, gu_template, gu_planes, gu_data_off, gu_scales_off, gu_rs_off);
  place(pg.down, dn_template, dn_planes, dn_data_off, dn_scales_off, dn_rs_off);
  if (separate) place(pg.up, up_template, up_planes, up_data_off, up_scales_off, up_rs_off);
  else pg.up = ExpertMat{};
}

void ExpertAddressSpace::copy_group_to_host(const MappedExpertPair& pair, const PagedGroupLayout& lo, int first_expert,
                                            int count, uint8_t* dst, size_t dst_bytes, cudaStream_t stream) const {
  if (pair.deferred)
    throw std::logic_error("ExpertAddressSpace::copy_group_to_host: a deferred layer's experts were never loaded "
                           "(expert_pack=publish packs them from the file)");
  if (lo.group_bytes > dst_bytes)
    throw std::out_of_range("ExpertAddressSpace::copy_group_to_host: destination buffer too small");
  if (lo.separate != pair.separate || (lo.separate && up_weight(pair.weights) < 0))
    throw std::logic_error(
        "ExpertAddressSpace::copy_group_to_host: layout and layer disagree on a separately stored up");
  std::vector<int> slot_map;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto hit = histograms_.find(pair.weights);
    if (hit != histograms_.end() && hit->second.order.slot.size() == size_t(pair.gate.mat.n_experts)) {
      slot_map = hit->second.order.slot;
    }
  }
  bool is_identity = true;
  if (!slot_map.empty()) {
    for (int i = 0; i < count; ++i) {
      const int le = first_expert + i;
      if (le >= 0 && size_t(le) < slot_map.size() && slot_map[size_t(le)] != le) {
        is_identity = false;
        break;
      }
    }
  }
  auto copy_slice = [&](const Plane* found_pl, const void* base_ptr, size_t src_off, size_t dst_off, size_t len) {
    if (found_pl) {
      if (found_pl->paged) {
        found_pl->paged->copy_range_to(src_off, dst + dst_off, len, stream);
        return;
      }
      CK(cudaMemcpyAsync(dst + dst_off, found_pl->data + src_off, len, cudaMemcpyDefault, stream));
      return;
    }
    CK(cudaMemcpyAsync(dst + dst_off, static_cast<const uint8_t*>(base_ptr) + src_off, len, cudaMemcpyDefault, stream));
  };
  auto copy_ptr = [&](int weight, const void* base_ptr, size_t stride, size_t dst_off) {
    if (!base_ptr || !stride) return;
    const Plane* found_pl = nullptr;
    for (const auto& pl : planes_) {
      if (pl.weight == weight && pl.data == base_ptr) {
        found_pl = &pl;
        break;
      }
    }
    if (is_identity || slot_map.empty()) {
      copy_slice(found_pl, base_ptr, size_mul(size_t(first_expert), stride), dst_off, size_mul(size_t(count), stride));
      return;
    }
    // Un-permute from MappedExperts physical slot order back to logical expert ID order [first_expert .. +count).
    for (int i = 0; i < count; ++i) {
      const int le = first_expert + i;
      const int phys = (le >= 0 && size_t(le) < slot_map.size()) ? slot_map[size_t(le)] : le;
      copy_slice(found_pl, base_ptr, size_mul(size_t(phys), stride), dst_off + size_mul(size_t(i), stride), stride);
    }
  };
  auto data_of = [](const ExpertMat& m) -> const void* {
    if (m.w) return m.w;
    return m.q ? static_cast<const void*>(m.q) : static_cast<const void*>(m.blk.data);
  };
  auto scales_of = [](const ExpertMat& m) -> const void* {
    return m.s ? static_cast<const void*>(m.s) : static_cast<const void*>(m.blk.scales);
  };
  const ExpertMat& gu = pair.gate.mat;
  const ExpertMat& dn = pair.down.mat;
  copy_ptr(pair.weights.first, data_of(gu), lo.gu_data_stride, lo.gu_data_off);
  copy_ptr(pair.weights.first, scales_of(gu), lo.gu_scales_stride, lo.gu_scales_off);
  copy_ptr(pair.weights.second, data_of(dn), lo.dn_data_stride, lo.dn_data_off);
  copy_ptr(pair.weights.second, scales_of(dn), lo.dn_scales_stride, lo.dn_scales_off);
  if (lo.has_rs) {
    if (gu.rs) copy_ptr(pair.weights.first, gu.rs, sizeof(float), lo.gu_rs_off);
    if (dn.rs) copy_ptr(pair.weights.second, dn.rs, sizeof(float), lo.dn_rs_off);
  }
  if (lo.separate) {
    // The separately stored up's planes: its own weight's pages, in the layer's slot order (the routes map every
    // plane of the layer, the up's included, to one slot).
    const ExpertMat& up = pair.up.mat;
    const int up_w = up_weight(pair.weights);
    copy_ptr(up_w, data_of(up), lo.up_data_stride, lo.up_data_off);
    copy_ptr(up_w, scales_of(up), lo.up_scales_stride, lo.up_scales_off);
    if (lo.has_rs && up.rs) copy_ptr(up_w, up.rs, sizeof(float), lo.up_rs_off);
  }
}

void ExpertAddressSpace::reset_order_identity(const MappedExpertPair& pair) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = histograms_.find(pair.weights);
  if (it == histograms_.end()) return;
  auto& h = it->second;
  const size_t n = h.order.slot.size();
  for (size_t e = 0; e < n; ++e) {
    h.order.slot[e] = int(e);
    h.order.id[e] = int(e);
  }
  if (h.slots && n > 0) {
    CK(cudaMemcpy(h.slots, h.order.slot.data(), n * sizeof(int), cudaMemcpyHostToDevice));
  }
}

void ExpertAddressSpace::release_prefill_ring(flyx_bmodel* model) {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  paged_released_ = true;
  release_prefill();
  if (prefill_ring_.stream()) CK(cudaStreamSynchronize(prefill_ring_.stream()));
  for (auto& pair : pairs_) {
    pair.stage_min_rows = INT_MAX;
    auto clear_plane = [](MappedExpertPair::PromptPlane& p) {
      p.view.release();
      p.slot = nullptr;
      p.first = p.bytes = 0;
      p.hot = nullptr;
      p.source = nullptr;
      p.paged = nullptr;
      p.dest = nullptr;
    };
    for (auto& p : pair.gate.planes) clear_plane(p);
    for (auto& p : pair.up.planes) clear_plane(p);
    for (auto& p : pair.down.planes) clear_plane(p);
  }
  for (size_t i = 0; i < prefill_backing_.size(); ++i) {
    if (prefill_backing_[i].va) {
      const size_t b = prefill_backing_[i].mapped;
      prefill_backing_[i].release();
      model->bytes = model->bytes >= b ? model->bytes - b : 0;
    }
  }
}

void ExpertAddressSpace::release_resident_host_caches(flyx_bmodel* model) {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  size_t total_freed = 0;
  for (auto& pl : planes_) {
    if (pl.paged) total_freed += pl.paged->release_resident_host_caches();
  }
  if (total_freed > 0) {
    model->host_bytes = model->host_bytes >= total_freed ? model->host_bytes - total_freed : 0;
    const size_t prev = model->pinned_bytes.load(std::memory_order_relaxed);
    model->pinned_bytes.store(prev >= total_freed ? prev - total_freed : 0, std::memory_order_relaxed);
  }
}

size_t ExpertAddressSpace::paged_migratable_host_bytes() const { return paged_migratable_pinned_bytes(); }

size_t ExpertAddressSpace::paged_migratable_device_bytes(const flyx_bmodel* model) const {
  std::lock_guard lock(mutex_);
  size_t total = 0;
  for (size_t i = 0; i < prefill_backing_.size(); ++i) {
    if (prefill_backing_[i].va) {
      total += prefill_backing_[i].mapped;
    }
  }
  for (const auto& pl : planes_) {
    if (pl.paged) {
      for (const auto& ch : pl.paged->chunks()) {
        if (ch.resident()) total += ch.bytes;
      }
    } else if (pl.memory.va) {
      total += size_t(std::count(pl.hot.begin(), pl.hot.end(), uint8_t(1))) * granule_;
    } else if (pl.data && model) {
      if (auto it = model->allocs.find(pl.data); it != model->allocs.end()) {
        total += it->second;
      }
    }
  }
  return total;
}

size_t ExpertAddressSpace::paged_migratable_pinned_bytes() const {
  std::lock_guard lock(mutex_);
  size_t total = 0;
  for (const auto& pl : planes_) {
    if (pl.paged) {
      total += pl.paged->pinned_bytes();
    } else if (pl.memory.va) {
      const size_t dev_b = size_t(std::count(pl.hot.begin(), pl.hot.end(), uint8_t(1))) * granule_;
      const size_t total_b = pl.hot.size() * granule_;
      if (total_b > dev_b) total += (total_b - dev_b);
    }
  }
  return total;
}

void ExpertAddressSpace::release_layer_planes(flyx_bmodel* model, const MappedExpertPair& pair) {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  paged_released_ = true;
  if (const auto it = histograms_.find(pair.weights); it != histograms_.end()) it->second.profile_migrated = true;
  for (auto& pl : planes_) {
    if (!holds(pair.weights, pl.weight)) continue;
    pl.views.clear();
    if (pl.paged) {
      size_t dev_b = 0;
      for (const auto& ch : pl.paged->chunks())
        if (ch.resident()) dev_b += ch.bytes;
      const size_t pin_b = pl.paged->pinned_bytes();
      pl.paged->clear();
      pl.paged.reset();
      model->bytes = model->bytes >= dev_b ? model->bytes - dev_b : 0;
      model->host_bytes = model->host_bytes >= pin_b ? model->host_bytes - pin_b : 0;
      const size_t prev = model->pinned_bytes.load(std::memory_order_relaxed);
      model->pinned_bytes.store(prev >= pin_b ? prev - pin_b : 0, std::memory_order_relaxed);
    } else if (pl.memory.va) {
      const size_t dev_b = size_t(std::count(pl.hot.begin(), pl.hot.end(), uint8_t(1))) * granule_;
      const size_t total_b = pl.hot.size() * granule_;
      const size_t pin_b = total_b >= dev_b ? total_b - dev_b : 0;
      pl.memory.release();
      model->bytes = model->bytes >= dev_b ? model->bytes - dev_b : 0;
      model->host_bytes = model->host_bytes >= pin_b ? model->host_bytes - pin_b : 0;
      const size_t prev = model->pinned_bytes.load(std::memory_order_relaxed);
      model->pinned_bytes.store(prev >= pin_b ? prev - pin_b : 0, std::memory_order_relaxed);
    } else if (pl.data) {
      if (auto it = model->allocs.find(pl.data); it != model->allocs.end()) {
        model->release(it->first, it->second);
      }
    }
    pl.data = nullptr;
    pl.hot.clear();
    pl.lent_pages.clear();
  }
}

} // namespace flyx::cuda
