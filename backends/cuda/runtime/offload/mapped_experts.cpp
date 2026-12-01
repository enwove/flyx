// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/mapped_experts.h"

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"

#include <algorithm>
#include <numeric>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>
#include <tuple>

namespace flyx::cuda {

// Each embedded training slot contributes two pseudo-slots. The file contains only local observations.
constexpr uint64_t kPriorWeight = 2;

size_t MappedExpertPair::Projection::gather_bytes(int pairs) const {
  return checkpoint_align(size_mul(pairs, payload / mat.n_experts)) +
         checkpoint_align(size_mul(pairs, scales / mat.n_experts)) + pairs * sizeof(float);
}

size_t ExpertAddressSpace::gather_bytes(int pairs) const {
  size_t max = 0;
  for (const auto& layer : pairs_)
    max = std::max({max, layer.gate.gather_bytes(pairs), layer.down.gather_bytes(pairs)});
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
  const size_t data = payload / mat.n_experts, scale = scales / mat.n_experts;
  const size_t scale_at = checkpoint_align(size_mul(data, pairs));
  const size_t gains_at = scale_at + checkpoint_align(size_mul(scale, pairs));
  auto staged = mat;
  copy(staged.w, data, 0);
  copy(staged.q, data, 0);
  copy(staged.blk.data, data, 0);
  copy(staged.s, scale, scale_at);
  copy(staged.blk.scales, scale, scale_at);
  copy(staged.rs, sizeof(float), gains_at);
  staged.n_experts = pairs;
  if (staged.blk.data) staged.blk.rows = pairs * staged.N;
  return staged;
}

void MappedExpertPair::PromptPlane::upload(cudaStream_t stream) const {
  if (!bytes) return;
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

void ExpertAddressSpace::init_prefill(flyx_bmodel* model, const std::array<size_t, 2>& slots) {
  std::array<uint8_t*, 2> backing{};
  for (size_t i = 0; i < slots.size(); ++i) {
    backing[i] = static_cast<uint8_t*>(expert_pages(slots[i], slots[i], &prefill_backing_[i]));
    if (backing[i]) model->bytes = size_add(model->bytes, slots[i]);
  }
  prefill_ring_.allocate(model, slots, false, nullptr, backing);
  for (auto& pair : pairs_) {
    if (pair.stage_min_rows == INT_MAX) continue;
    for (size_t i = 0; i < slots.size(); ++i) {
      auto& projection = i ? pair.down : pair.gate;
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
        first = size_add(first, it->hot.size());
        if (first > slots[i] / granule_) throw std::logic_error("expert projection exceeds prefill slot");
        if (backing[i]) {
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
    }
  }
}

void ExpertAddressSpace::prefill(const Pass& ps, const MoeBlock& f, const MoeScratch* sc, float* out, bool accumulate,
                                 bool fused) {
  const auto& b = ps.v.b;
  const auto& launch = ps.v.L;
  const int H = f.hidden, I = f.inter, K = f.top_k, R = ps.rows;
  int grouped = 0;
  for (int i = 0; i < 2; ++i) {
    const auto& projection = i ? f.mapped->down : f.mapped->gate;
    const auto& mat = projection.prompt;
    StagingRing<2>::Lease lease(prefill_ring_, i, launch.st, [&](uint8_t*, size_t, cudaStream_t copy) {
      for (const auto& plane : projection.planes) plane.upload(copy);
    });
    lease.wait();
    if (!i) {
      grouped = moe_gate_up(b.h, H, mat, b.moe_idx, R, K, I, H, f.situ_beta, f.situ_linear_beta, fused,
                            fused ? b.moe_act : b.moe_gu, fused ? I : 2 * I, sc, launch);
      if (!fused)
        situ_rows(b.moe_gu, 2 * I, I, f.situ_beta, f.situ_linear_beta, b.moe_act, I, R * K, launch.st,
                  moe_situ_exact(launch, R, mat));
    } else {
      moe_down(b.moe_act, I, mat, b.moe_idx, b.moe_w, R, K, H, I, out, H, accumulate, sc, launch, nullptr, grouped);
    }
    lease.release();
  }
}

void* ExpertAddressSpace::allocate(flyx_bmodel* model, int weight, size_t bytes, size_t experts, size_t hot) {
  if (!bytes) return nullptr;
  granule_ = vmm_granularity();
  // A small gain plane takes its exact number of bytes using the model allocator.
  auto& plane = planes_.emplace_back();
  plane.weight = weight;
  plane.stride = bytes / experts;
  if (bytes < granule_ && hot) {
    plane.data = model->alloc<uint8_t>(bytes);
    return plane.data;
  }
  const size_t device = size_mul(hot, plane.stride) / granule_ * granule_;
  auto* address = expert_pages(bytes, device, &plane.memory);
  if (!address) throw std::runtime_error("mapped expert pages unavailable");
  plane.hot.resize(plane.memory.bytes / granule_);
  std::fill_n(plane.hot.begin(), device / granule_, 1);
  model->bytes = size_add(model->bytes, device);
  const size_t pinned = plane.memory.bytes - device;
  model->pinned_bytes = size_add(model->pinned_bytes, pinned);
  model->host_bytes = size_add(
      model->host_bytes, size_add(pinned, size_mul(plane.hot.size(), sizeof(uint8_t) + sizeof(unsigned long long))));
  plane.data = static_cast<uint8_t*>(address);
  return address;
}

void ExpertAddressSpace::attach(flyx_bmodel* model, MoeBlock& block, int gate, int down, int resident,
                                const std::array<const flyx_tensor_view*, 4>& views) {
  verbose_ = model->verbose != 0;
  const size_t n = block.n_experts;
  auto [it, added] = histograms_.try_emplace({gate, down}, n);
  auto& h = it->second;
  h.planned = resident;
  if (added) {
    profiles_enabled_ = model->opt.expert_adapt && model->opt.expert_profile != "0";
    if (profiles_enabled_) {
      profile_ = expert_profile_folder(model->opt.expert_profile);
      const uint64_t router = fingerprint_tensor(fingerprint_tensor(kFingerprintSeed, views[0], true), views[1], true);
      h.prior = default_expert_scores(router, n);
      if (verbose_ && model->opt.profile)
        std::fprintf(stderr, "flyx-cuda: expert router %d %d %016llx\n", gate, down,
                     static_cast<unsigned long long>(router));
    }
    if (!profile_.empty())
      for (size_t i = 0; i < views.size(); ++i)
        fingerprint_ = fingerprint_tensor(fingerprint_, views[i], i < 2);
    h.device = model->alloc<uint32_t>(2 * n);
    h.slots = model->alloc<int>(n);
    h.resident = model->alloc<uint8_t>(n);
    CK(cudaMemset(h.device, 0, 2 * n * sizeof(uint32_t)));
    CK(cudaMemcpy(h.slots, h.order.slot.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    model->host_bytes += n * (3 * sizeof(uint32_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t));
    if (model->opt.expert_adapt && !scratch_) scratch_ = model->alloc<uint8_t>(vmm_granularity());
  }
  {
    auto projection = [&](int weight, const ExpertMat& mat, MappedExpertPair::Projection& result) {
      result.mat = mat;
      for (const auto& plane : planes_) {
        if (plane.weight != weight) continue;
        const size_t bytes = plane.stride * block.n_experts;
        const void* addr = plane.data;
        if (addr == mat.w || addr == mat.q || addr == mat.blk.data) result.payload = bytes;
        if (addr == mat.s || addr == mat.blk.scales) result.scales = bytes;
      }
    };
    auto& mapped = pairs_.emplace_back();
    projection(gate, block.gate_up, mapped.gate);
    projection(down, block.down, mapped.down);
    mapped.weights = {gate, down};
    mapped.hidden = block.hidden;
    mapped.top_k = block.top_k;
    mapped.owner = this;
    mapped.gather = &h.gather;
    mapped.resident = h.resident;
    block.mapped = &mapped;
    h.top_k = block.top_k;
    h.gather = expects_cold_route(block.n_experts, block.n_experts - resident, block.top_k);
    const int configured = model->opt.expert_prefill_min;
    if (model->opt.keep_expert_archive && h.gather)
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
bool ExpertAddressSpace::cpu_readable(const MappedExpertPair& layer, size_t slot, bool whole_pair) const {
  auto mat_readable = [&](const ExpertMat& mat, const void* cpu_scales) {
    const uint8_t* data = mat.packed() ? mat.blk.data : mat.q;
    const auto* scales = mat.packed() ? reinterpret_cast<const uint8_t*>(mat.blk.scales) : mat.s;
    bool payload = false, scale = cpu_scales && cpu_scales != static_cast<const void*>(scales);
    for (const auto& plane : planes_) {
      if (plane.data != data && plane.data != scales) continue;
      if (plane.data == scales && scale) continue;  // the host copy
      if (plane.hot.empty() || !plane.host_reads) return false;
      const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
      for (size_t p = first; p <= last; ++p)
        if (plane.hot[p]) return false;
      (plane.data == scales ? scale : payload) = true;
    }
    return payload && scale && cpu_scales;
  };
  return mat_readable(layer.gate.mat, layer.cpu_scales) &&
         (!whole_pair || (layer.hybrid_down && mat_readable(layer.down.mat, layer.down_cpu_scales)));
}

// plan_lowered serializes writers with the model graph mutex. A sequence freezes its row capacity
// before sizing its arena and uses ordinary mapped loads for a wider plan lowered later.
void ExpertAddressSpace::note_rows(int rows) {
  if (rows > 1 && rows <= FLYX_MAX_ROWS && rows > planned_rows()) max_rows_.store(rows, std::memory_order_relaxed);
}

bool ExpertAddressSpace::resident(std::pair<int, int> pair, size_t slot) const {
  for (const auto& plane : planes_) {
    if (plane.hot.empty() || (plane.weight != pair.first && plane.weight != pair.second)) continue;
    const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
    for (size_t p = first; p <= last; ++p)
      if (!plane.hot[p]) return false;
  }
  return true;
}

void ExpertAddressSpace::select_gather() {
  int kept = 0, classes = 0;
  for (auto& [pair, h] : histograms_) {
    // The hybrid's kernels in a layer's rounds of each row class where a visit, its routes on host experts as often as
    // the layer's routes go to the CPU's now, is expected to save more with them than they cost (hybrid_visit_gain).
    if (const MappedExpertPair* layer = h.hybrid_layer) {
      uint64_t total = 0, host = 0;
      for (size_t i = 0; i < h.order.scores.size(); ++i) {
        total += h.order.scores[i];
        if (cpu_readable(*layer, h.order.slot[i])) host += h.order.scores[i];
      }
      for (int wide = 0; wide < 2 && total; ++wide) {
        const int pairs = std::min((wide ? kHybridTakeWideRows : 1) * h.top_k, layer->gate.mat.n_experts);
        const double gain =
            hybrid_visit_gain(layer->hybrid_take[wide], layer->hybrid_value[wide], pairs, double(host) / double(total));
        h.hybrid[wide] = gain > 0;
      }
      for (int wide = 0; wide < 2; ++wide) kept += h.hybrid[wide].load(), ++classes;
    }
    // Each layer gathers from its own share of rows with a host expert (kGatherRowShare): its recent decode rows where it
    // has some, else its routing scores.  One model-wide share against half the rows turned gathering off in every
    // layer once a well-placed profile brought it under, though rows still read host experts 40 to 50% of the time:
    // a server's next new session then decoded at half speed (IQ3_XXS at 71 of 128, 48.1 -> 20.1 tok/s; RTX 5070 Ti,
    // PCIe 5.0 x16, Core Ultra 7 265F).  On multi-session servers with an empty profile (RTX 5070 Ti, PCIe 5.0 x16, Core
    // Ultra 7 265K), against that rule, always and never: Q2_K_XL 96 141.3 tok/s (126.1, 141.8, 122.1), Q2_K_XL 112
    // 166.3 (158.0, 150.8, 161.3: some layers gather, others not), IQ3_XXS 71 101.5 (101.5, 100.0, 55.9); from 30%
    // of the rows IQ3_XXS fell to 97.4.
    double share;
    if (h.observed_rows > 0) {
      share = h.observed_host_rows / h.observed_rows;
    } else {
      uint64_t total = 0, cold = 0;
      for (size_t i = 0; i < h.order.scores.size(); ++i) {
        total += h.order.scores[i];
        if (!resident(pair, h.order.slot[i])) cold += h.order.scores[i];
      }
      if (!total) continue;
      share = host_row_share(double(total), double(cold), h.top_k);
    }
    h.gather = share >= kGatherRowShare;
  }
  if (verbose_) {
    int on = 0;
    for (auto& [_, h] : histograms_) on += h.gather.load();
    if (on != gathering_)
      std::fprintf(stderr, "flyx-cuda: verification rounds gather host experts in %d of %zu layers\n", on,
                   histograms_.size());
    gathering_ = on;
  }
  if (verbose_ && classes && kept != hybrid_kept_)
    std::fprintf(stderr, "flyx-cuda: hybrid cold experts: rounds with the hybrid's kernels in %d of %d layer row "
                         "classes (where a visit is expected to save more than they cost)\n", kept, classes);
  hybrid_kept_ = kept;
}

void ExpertAddressSpace::count_resident(size_t routes) {
  std::lock_guard lock(mutex_);
  full_routes_ += routes;
}
// Base placement keeps the device counters until its next observation.
// Record only the increment since the last request; a prefix-only turn can leave both counters intact.
bool ExpertAddressSpace::record_decode(std::pair<int, int> pair, Histogram& h) {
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
    if (delta && !resident(pair, h.order.slot[i])) decode_cold_ += delta;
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
    CK(cudaMemset(h.device, 0, 2 * n * sizeof(uint32_t)));
    if (user_started_) record_decode(pair, h);
    std::fill(h.recorded.begin(), h.recorded.end(), 0);
    const bool prompt_prior = has_prior_ && sole_requests_ == 2 && !between_requests;
    if (between_requests) h.lifetime_scores = has_prior_;
    if (prompt_prior && h.order.observe_prompt(h.decode, h.heat, h.lifetime_scores)) h.lifetime_scores = false;
    uint64_t count = 0, cold = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t decode = h.decode[i];
      if (between_requests) {
        h.order.scores[i] = h.heat[i];
        pending_ |= decode != 0;
      } else if (user_started_ || !warm_start_) {
        if (!prompt_prior) h.order.scores[i] = h.order.scores[i] / 2 + uint64_t(h.order.counts[i]) + decode;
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

void ExpertAddressSpace::rank_experts(bool all) {
  struct Candidate {
    Histogram* layer;
    size_t bytes;
    double density;
  };
  std::vector<Candidate> candidates;
  std::map<int, int> uses;
  size_t budget = 0;
  for (const auto& plane : planes_) budget += std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)) * granule_;
  for (auto& [pair, h] : histograms_) {
    ++uses[pair.first];
    ++uses[pair.second];
    h.desired = 0;
    size_t bytes = 0;
    for (const auto& plane : planes_)
      if (!plane.hot.empty() && (plane.weight == pair.first || plane.weight == pair.second)) bytes += plane.stride;
    if (bytes)
      for (const auto score : h.order.scores) candidates.push_back({&h, bytes, double(score) / bytes});
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const auto& a, const auto& b) { return a.density > b.density; });
  for (const auto& c : candidates)
    if (c.bytes <= budget) {
      ++c.layer->desired;
      budget -= c.bytes;
    }

  // Group a layer's hot experts before moving pages. Neighbours then share device pages even
  // when an expert or its scale plane is smaller than the driver's mapping granularity.
  for (auto& [pair, h] : histograms_) {
    if (uses[pair.first] != 1 || uses[pair.second] != 1) continue;
    const auto changed = h.order.update(int(h.desired), h.order.scores.data(), [&](int a, int b) {
      for (const auto& plane : planes_) {
        if (plane.weight != pair.first && plane.weight != pair.second) continue;
        for (size_t i = 0; i < plane.stride; i += granule_) {
          const size_t n = std::min(granule_, plane.stride - i);
          auto* x = plane.data + size_t(a) * plane.stride + i;
          auto* y = plane.data + size_t(b) * plane.stride + i;
          copy_page_bytes(scratch_, x, n, nullptr);
          copy_page_bytes(x, y, n, nullptr);
          copy_page_bytes(y, scratch_, n, nullptr);
        }
      }
    }, all);
    if (changed)
      CK(cudaMemcpy(h.slots, h.order.slot.data(), h.order.slot.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
  CK(cudaStreamSynchronize(nullptr));
}

void ExpertAddressSpace::promote(Placement mode) {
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
      space->refresh_scale_copies();
      pool->resume();
    }
  } quiet(this, hybrid_.get());
  if (mode != Placement::BetweenRequests) rank_experts(mode == Placement::Load);
  struct Page {
    double frequency;
    size_t order;
    Plane* plane;
    size_t index;
  };
  std::vector<Page> device, host;
  size_t order = 0;
  for (auto& plane : planes_) {
    std::vector<uint64_t> scores;
    for (const auto& [pair, h] : histograms_)
      if (plane.weight == pair.first || plane.weight == pair.second) {
        scores.resize(h.order.id.size());
        for (size_t slot = 0; slot < scores.size(); ++slot) scores[slot] += h.order.scores[h.order.id[slot]];
      }
    for (size_t p = 0; p < plane.hot.size(); ++p) {
      const size_t start = p * granule_, end = std::min(start + granule_, scores.size() * plane.stride);
      double demand = 0;
      for (size_t offset = start; offset < end;) {
        const size_t e = offset / plane.stride;
        const size_t next = std::min(end, (e + 1) * plane.stride);
        demand += double(scores[e]) * (next - offset);
        offset = next;
      }
      (plane.hot[p] ? device : host).push_back({demand, order++, &plane, p});
    }
  }
  auto less = [](const Page& a, const Page& b) {
    return a.frequency != b.frequency ? a.frequency < b.frequency : a.order < b.order;
  };
  std::sort(device.begin(), device.end(), less);
  std::sort(host.rbegin(), host.rend(), less);
  // Bound adaptation traffic; a tie retains the existing backing.
  // Between requests only physical pages move, in pairs. Cap the bytes as well as the
  // number of remaps (16 MiB on each side for the usual 2 MiB driver granule).
  size_t budget = order;
  if (mode == Placement::ColdPrompt) budget = (order + 7) / 8;
  if (mode == Placement::BetweenRequests) budget = std::min<size_t>(8, (16u << 20) / granule_);
  const size_t limit = std::min({device.size(), host.size(), budget});
  size_t i = 0;
  for (; i < limit && host[i].frequency > device[i].frequency; ++i) {
    auto &a = device[i], &b = host[i];
    copy_expert_pages(a.plane->memory, a.index, b.plane->memory, b.index, scratch_);
  }
  if (i) CK(cudaStreamSynchronize(nullptr));  // scratch copies complete before either backing is unmapped
  for (size_t j = 0; j < i; ++j) {
    auto &a = device[j], &b = host[j];
    exchange_expert_backing(a.plane->memory, a.index, b.plane->memory, b.index);
    a.plane->hot[a.index] = 0;
    b.plane->hot[b.index] = 1;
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
  if (i) {
    for (auto& [pair, h] : histograms_) publish_residency(pair, h);
    CK(cudaStreamSynchronize(nullptr));
  }
  // Neither a cached slot frequency nor a startup calibration round describes verification of
  // a user reply. Keep the loader's gather choice until the warm placement has served real rows.
  if (mode != Placement::Load && (!warm_start_ || observed_rows_)) select_gather();
  if (mode != Placement::Load) {  // what a switch's re-placement would take (switch_counts)
    redistribute_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    redistributed_ += i;
  }
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: redistributed %zu expert pages %s in %.1f ms\n", i,
                 mode == Placement::BetweenRequests ? "between requests" : "at quiescence",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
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
      if (paged(g.layers[i].first) || paged(g.layers[i].second)) {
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
    for (size_t i = 0; i < g.layers.size(); ++i)
      hot[g.layers[i].first] = hot[g.layers[i].second] = {g.experts - cold[i], g.experts};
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
  const auto started = std::chrono::steady_clock::now();
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  // Only at quiescence: an open request's rounds read the pages (request_boundary counts them).
  if (requests_ != 0 || failed_ || !scratch_) return 1;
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
  const auto split = split_at(experts);
  // A plane's pages on the device at the split: floor(hot x stride), as the load sizes it; every page where the layer
  // keeps every expert (the load's model memory), the last expert's tail among them.
  auto target_of = [&](const Plane& plane) {
    const auto it = split.find(plane.weight);
    const auto [hot, all] = it != split.end() ? it->second : std::pair<int, int>{experts, INT_MAX};
    if (hot >= all) return plane.hot.size();
    return std::min(plane.hot.size(), size_mul(size_t(std::max(hot, 0)), plane.stride) / granule_);
  };
  try {
    // The planes giving pages back first: their room is the device's for the ones taking pages.
    for (const bool giving : {true, false}) {
      for (auto& plane : planes_) {
        if (plane.hot.empty()) continue;  // a small plane in model memory: always resident
        const size_t target = target_of(plane);
        const size_t have = size_t(std::count(plane.hot.begin(), plane.hot.end(), uint8_t(1)));
        if (target == have || (target < have) != giving) continue;
        // A page's demand: its experts' scores by the bytes of them it holds (promote's).
        std::vector<uint64_t> scores;
        for (const auto& [pair, h] : histograms_)
          if (plane.weight == pair.first || plane.weight == pair.second) {
            scores.resize(h.order.id.size());
            for (size_t slot = 0; slot < scores.size(); ++slot) scores[slot] += h.order.scores[h.order.id[slot]];
          }
        std::vector<std::pair<double, size_t>> pages_by;  // (demand, page) of the side that moves
        const bool shrink = target < have;
        for (size_t pg = 0; pg < plane.hot.size(); ++pg) {
          if (bool(plane.hot[pg]) != shrink) continue;
          const size_t start = pg * granule_, end = std::min(start + granule_, scores.size() * plane.stride);
          double demand = 0;
          for (size_t offset = start; offset < end;) {
            const size_t e = offset / plane.stride;
            const size_t next = std::min(end, (e + 1) * plane.stride);
            demand += double(scores[e]) * double(next - offset);
            offset = next;
          }
          pages_by.emplace_back(demand, pg);
        }
        // Shrink: the coldest device pages leave; grow: the hottest host pages come.  Ties by page order.
        std::sort(pages_by.begin(), pages_by.end(), [shrink](const auto& a, const auto& b) {
          if (a.first != b.first) return shrink ? a.first < b.first : a.first > b.first;
          return a.second < b.second;
        });
        const size_t n = shrink ? have - target : target - have;
        for (size_t k = 0; k < n && k < pages_by.size(); ++k) {
          const size_t pg = pages_by[k].second;
          relocate_expert_page(plane.memory, pg, !shrink);
          plane.hot[pg] = shrink ? 0 : 1;
          if (shrink) {
            model->bytes -= std::min(model->bytes, granule_);
            model->pinned_bytes = size_add(model->pinned_bytes, granule_);
          } else {
            model->bytes = size_add(model->bytes, granule_);
            model->pinned_bytes -= std::min(model->pinned_bytes, granule_);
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
          ++moved;
        }
      }
    }
  } catch (const OutOfDeviceMemory&) {
    short_of_room = true;  // refused before a page moved (relocate_expert_page's room check): the pages so far stand
  } catch (const OutOfHostMemory&) {
    short_of_room = true;  // a host page refused, before its page moved: the same
  } catch (...) {
    failed_ = true;  // a backing half moved: the placement is no longer what the tables say
    throw;
  }
  if (moved) {
    for (auto& [pair, h] : histograms_) publish_residency(pair, h);
    CK(cudaStreamSynchronize(nullptr));
    select_gather();
  }
  out->pages = moved;
  out->bytes = uint64_t(moved) * granule_;
  out->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: %u expert pages moved for %d resident experts a layer in %.1f ms\n", moved,
                 experts, out->ms);
  return short_of_room ? FLYX_ERR_OOM : 0;
}

std::shared_lock<std::shared_mutex> ExpertAddressSpace::reading() {
  std::shared_lock lock(pages_mu_);
  if (failed_) throw std::runtime_error("mapped expert placement failed");
  return lock;
}

void ExpertAddressSpace::finish_prompt(cudaStream_t stream) {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  // One session, or one request among resident sessions: a server keeps a session for each conversation it has
  // served but runs one request at a time, and a short reply's session (a "Hello") must not freeze the placement every
  // later request decodes with (2,899 prompt rows then 256 tokens, NVFP4, 71 experts per layer, DSpark w3: 61.2 tok/s
  // with a second session resident against 86.0 placed, the --sessions 1 rate).  The others are idle: what they still
  // have queued drains first, and their later submissions wait on pages_mu_, as a request starting now waits on mutex_.
  const bool sole = sessions_ == 1 || requests_ == 1;
  if (!scratch_ || !sole || (warm_start_ && !user_started_)) return;
  if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
  else CK(cudaDeviceSynchronize());
  try {
    // Beside other sessions a warm placement keeps its gather choice: the rows observed since the profile's placement
    // (a short reply's) are no measure of where the next rounds read cold weights, and choosing again from them took
    // warm Q2_K_XL's round graph from 1,679 kernels to 1,274 and its decode from 132.6 to 96.1 tok/s, at the same
    // hit rate.
    std::vector<std::pair<std::atomic<bool>*, bool>> held;
    if (warm_start_ && sessions_ > 1)
      for (auto& [_, h] : histograms_) held.emplace_back(&h.gather, h.gather.load());
    observe();
    if (pending_) promote(Placement::ColdPrompt);
    for (auto [gather, value] : held) gather->store(value);
    pending_ = false;
  } catch (...) {
    failed_ = true;
    throw;
  }
}

void ExpertAddressSpace::open() {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  if (failed_) throw std::runtime_error("mapped expert placement failed");
  if (!sessions_ && pending_ && scratch_) {
    try {
      promote(Placement::ColdPrompt);
    } catch (...) {
      failed_ = true;
      throw;
    }
    pending_ = false;
  }
  ++sessions_;
}

void ExpertAddressSpace::close(const flyx_seq* seq) noexcept {
  std::unique_lock pages(pages_mu_);
  std::lock_guard lock(mutex_);
  --sessions_;
  try {
    if (seq) CK(cudaStreamSynchronize(seq->st));
    if (sessions_ == 0 && !failed_) observe();
  } catch (...) {
    failed_ = true;
  }
}

void ExpertAddressSpace::request_boundary(bool begin, cudaStream_t stream) {
  if (!scratch_) return;
  if (begin) {
    // A request's start only counts it (mutex_): no page moves, so the sessions' submissions in flight, which hold
    // pages_mu_ shared, need not drain first, nor new ones wait behind a writer.
    std::lock_guard lock(mutex_);
    if (failed_) throw std::runtime_error("mapped expert placement failed");
    user_started_ = true;
    // Idle sessions do not contribute routes. Overlapping requests share the histogram.
    sole_requests_ = requests_ == 0 ? std::min(sole_requests_ + 1, 2u) : 0;
    ++requests_;
    return;
  }
  // The counts this boundary takes for the profile file, merged once both locks are released: its I/O and another
  // engine's lock on it must never hold up the sessions' submissions.
  std::vector<ProfileLayer> taken;
  {
    std::unique_lock pages(pages_mu_);
    std::lock_guard lock(mutex_);
    if (--requests_ || failed_) return;
    const auto started = std::chrono::steady_clock::now();
    try {
      // A request can leave speculative work queued. Raw backend callers can also enqueue from another thread.
      // Hold the submission lock through the fence, the exchanges, and publication of the resident mask.
      if (sessions_ == 1 || !warm_start_) {
        if (profile_.empty()) return;
        // On a cache miss, also retain the base's frozen multi-session placement for this load.
        // Other idle sessions can still have speculative work queued on their own streams.
        if (sessions_ == 1) CK(cudaStreamSynchronize(stream));
        else CK(cudaDeviceSynchronize());
        bool changed = false;
        for (auto& [pair, h] : histograms_) {
          const size_t n = h.decode.size();
          CK(cudaMemcpy(h.decode.data(), h.device + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
          changed |= record_decode(pair, h);
        }
        if (changed) taken = profile_layers();
        if (verbose_)
          std::fprintf(stderr, "flyx-cuda: expert profile recording %.1f ms\n",
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
      } else {
        CK(cudaDeviceSynchronize());
        pending_ = false;
        observe(true);
        if (pending_) {
          promote(Placement::BetweenRequests);
          if (!profile_.empty()) taken = profile_layers();
          if (verbose_)
            std::fprintf(stderr, "flyx-cuda: between-request expert maintenance %.1f ms\n",
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        }
        pending_ = false;
      }
    } catch (...) {
      failed_ = true;
      throw;
    }
  }
  if (!taken.empty()) save_profile(std::move(taken));
}

std::vector<ProfileLayer> ExpertAddressSpace::profile_layers() const {
  std::vector<ProfileLayer> layers;
  for (const auto& [weights, h] : histograms_) layers.push_back({weights, h.unsaved});
  return layers;
}

// Merges the unsaved counts a request boundary took (profile_layers) into the profile file, then takes them off the
// counts still unsaved: the file's totals plus what other boundaries recorded since are the lifetime counts.  On
// contention or an I/O failure they stay unsaved for the next boundary.
void ExpertAddressSpace::save_profile(std::vector<ProfileLayer> taken) {
  auto totals = taken;
  if (!merge_expert_profile(expert_profile_file(profile_, fingerprint_), fingerprint_, &totals)) return;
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
}

void ExpertAddressSpace::load_profile() {
  if (!profiles_enabled_ || histograms_.empty()) return;
  auto layers = profile_layers();
  if (!profile_.empty()) load_expert_profile(expert_profile_file(profile_, fingerprint_), fingerprint_, &layers);
  uint64_t local_slots = 0;
  for (const auto& layer : layers)
    for (const auto n : layer.scores) local_slots = add_routes(local_slots, n);
  has_prior_ = std::all_of(histograms_.begin(), histograms_.end(), [](const auto& entry) {
    return !entry.second.prior.empty();
  });
  if (!has_prior_ && !local_slots) return;
  size_t i = 0;
  for (auto& [_, h] : histograms_) {
    h.heat = std::move(layers[i++].scores);
    if (has_prior_)
      for (size_t e = 0; e < h.heat.size(); ++e) h.heat[e] = add_routes(h.heat[e], h.prior[e] * kPriorWeight);
    h.order.scores = h.heat;
    h.lifetime_scores = has_prior_;
  }
  warm_start_ = true;
  CK(cudaDeviceSynchronize());
  promote(Placement::Load);
  if (verbose_)
    std::fprintf(stderr, "flyx-cuda: loaded %s decode expert profile (%llu local routed slots)\n",
                 has_prior_ ? (local_slots ? "blended" : "default") : "local",
                 static_cast<unsigned long long>(local_slots));
}

void ExpertAddressSpace::refresh_scale_copies() noexcept {
  if (scale_copies_.empty()) return;
  constexpr size_t kPage = 4096;
  const bool synced = cudaDeviceSynchronize() == cudaSuccess;
  for (auto& copy : scale_copies_) {
    const bool ok =
        synced && cudaMemcpy(copy.host.data(), copy.device, copy.bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    const auto* base = reinterpret_cast<const uint8_t*>(copy.host.data());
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
  std::snprintf(part, sizeof(part), "|%d|%d|%d", threads, int(isa), wait_us);
  return s + part;
}
}  // namespace

void ExpertAddressSpace::start_hybrid(flyx_bmodel* model) {
  const auto& o = model->opt;
  if (o.expert_hybrid <= 0 || pairs_.empty() || hybrid_) return;
  const CpuIsa widest = cpu_gate_up_isa();
  const CpuIsa isa =
      o.expert_simd >= 512 ? widest : o.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2) : CpuIsa::scalar;
  hybrid_ = std::make_unique<HybridPool>(o.expert_hybrid_threads > 0 ? o.expert_hybrid_threads
                                                                     : hybrid_pool_threads(o), isa);
  const MappedExpertPair* widest_layer = nullptr;
  {
    std::unique_lock pages(pages_mu_);
    std::lock_guard lock(mutex_);
    for (auto& layer : pairs_) {
      const ExpertMat& g = layer.gate.mat;
      // GGML blocks on 8-bit inputs (dp4a rounds), or NVFP4 with its rounds on the vector kernels
      // (moe_nvfp4_rounds=vec) or on 8-bit inputs (q8: FLYX_DT_GGML_NVFP4): the GPU kernels the CPU reproduces
      // (cpu_gate_up.h); the tensor-core rounds (mma) it cannot.
      const int rounds = nvfp4_rounds_of(model->opt.kernels);
      const bool nvfp4 = !g.packed() && g.q && g.s && rounds != kNvfp4RoundsMma;
      const int dtype = g.packed() ? g.blk.dtype : rounds == kNvfp4RoundsQ8 ? FLYX_DT_GGML_NVFP4 : FLYX_DT_NVFP4;
      if (!(nvfp4 || (g.packed() && g.blk.q8)) || !cpu_gate_up_type(dtype) || layer.hidden % 256) continue;
      // Its gate|up (and down for expert_hybrid >= 2) payload and scale planes: the host reads of their host pages, and
      // the workers' map of them.  A scale plane small enough to sit in device memory leaves the CPU a host copy; a
      // payload plane that small keeps the layer's experts the GPU's.
      auto grant_mat = [&](const ExpertMat& mat, const void** cpu_scales) {
        const uint8_t* payload = mat.packed() ? mat.blk.data : mat.q;
        const auto* scales = mat.packed() ? reinterpret_cast<const uint8_t*>(mat.blk.scales) : mat.s;
        bool payload_ok = false, scales_ok = false;
        for (auto& plane : planes_) {
          if (plane.data != payload && plane.data != scales) continue;
          if (plane.hot.empty()) {
            if (plane.data != scales) continue;
            const size_t bytes = plane.stride * size_t(mat.n_experts);
            auto& copy = scale_copies_.emplace_back();
            copy.device = plane.data;
            copy.bytes = bytes;
            copy.host.resize((bytes + 1) / 2);
            CK(cudaDeviceSynchronize());  // the weights' uploads, on streams of their own, are done
            CK(cudaMemcpy(copy.host.data(), plane.data, bytes, cudaMemcpyDeviceToHost));
            constexpr size_t kPage = 4096;
            const auto* base = reinterpret_cast<const uint8_t*>(copy.host.data());
            const size_t pages = (bytes + kPage - 1) / kPage;
            hybrid_->add_plane(base, pages, kPage);
            for (size_t p = 0; p < pages; ++p) hybrid_->set_readable(base, p, true);
            *cpu_scales = copy.host.data();
            scales_ok = true;
            continue;
          }
          bool granted = true;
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
      if (!grant_mat(g, &layer.cpu_scales)) continue;
      if (o.expert_hybrid >= 1 && o.kernels.moe_situ == kSituExact && !cpu_gate_up_f32(dtype)) {
        const ExpertMat& d = layer.down.mat;
        const bool down_nvfp4 = !d.packed() && d.q && d.s && rounds == kNvfp4RoundsQ8;
        const int down_dtype = d.packed() ? d.blk.dtype : down_nvfp4 ? FLYX_DT_GGML_NVFP4 : 0;
        const int I = g.N / 2;
        if ((down_dtype == FLYX_DT_GGML_NVFP4 || down_dtype == FLYX_DT_GGML_Q8_0) &&
            (down_nvfp4 || (d.packed() && d.blk.q8)) && g.N == 2 * I && I > 0 && I % 32 == 0 &&
            grant_mat(d, &layer.down_cpu_scales)) {
          layer.hybrid_down = true;
          hybrid_down_ = true;
          hybrid_N_ = std::max(hybrid_N_, d.N);
        }
      }
      auto& h = histograms_.at(layer.weights);
      h.cpu_ok = model->alloc<uint8_t>(h.order.slot.size());
      layer.cpu_ok = h.cpu_ok;
      if (layer.hybrid_down) {
        h.cpu_ok_down = model->alloc<uint8_t>(h.order.slot.size());
        layer.cpu_ok_down = h.cpu_ok_down;
      }
      publish_residency(layer.weights, h);
      hybrid_K_ = std::max(hybrid_K_, layer.hidden);
      hybrid_N_ = std::max(hybrid_N_, g.N);
      if (!widest_layer || g.N * layer.hidden > widest_layer->gate.mat.N * widest_layer->hidden) widest_layer = &layer;
    }
  }
  if (!widest_layer) {
    if (verbose_) std::fprintf(stderr, "flyx-cuda: hybrid cold experts: no layer the CPU computes\n");
    hybrid_.reset();
    return;
  }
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
      const double gate = double(layer.gate.payload + layer.gate.scales);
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
  void* shares = nullptr;
  CK(cudaHostAlloc(&shares, kHybridSlots, cudaHostAllocMapped));
  std::memset(shares, start, kHybridSlots);
  hybrid_share_.host = static_cast<uint8_t*>(shares);
  void* device = nullptr;
  CK(cudaHostGetDevicePointer(&device, shares, 0));
  int index = 0;
  for (auto& layer : pairs_)
    if (layer.cpu_ok && index < kHybridSlots / 2) {
      layer.hybrid_share = static_cast<const volatile uint8_t*>(device);
      layer.hybrid_index = index++;
    }
  // Where every layer that can hands whole pairs too (the exact SiTU: hybrid_down_), the take chooses the mode with
  // the share unless expert_hybrid_mode=fixed; it starts in expert_hybrid's.
  const bool both_modes = hybrid_down_ && o.expert_hybrid_mode == 0;
  hybrid_->tune(hybrid_share_.host, start, ceiling, timed, spin_first, hybrid_down_ && o.expert_hybrid >= 2, both_modes);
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
  auto shape_of = [&](const MappedExpertPair& layer) {
    const ExpertMat& g = layer.gate.mat;
    for (size_t i = 0; i < shapes.size(); ++i)
      if (shapes[i].dtype == g.blk.dtype && shapes[i].N == g.N && shapes[i].K == layer.hidden) return int(i);
    return -1;
  };
  for (auto& layer : pairs_) {
    // The calibration replays 8-bit rounds: NVFP4 layers keep no table here (they hand the CPU none with -2).
    if (!layer.cpu_ok || !layer.gate.mat.packed() || shape_of(layer) >= 0) continue;
    HybridTakeEntry e;
    e.dtype = layer.gate.mat.blk.dtype;
    e.N = layer.gate.mat.N;
    e.K = layer.hidden;
    for (int slot = 0; slot < layer.gate.mat.n_experts; ++slot) e.host += !device_resident(layer, size_t(slot));
    shapes.push_back(e);
    first_layer.push_back(&layer);
  }
  const auto folder = hybrid_cache_folder(o.expert_hybrid_cache);
  const uint64_t key =
      hybrid_cache_key(hybrid_machine(hybrid_->threads(), isa, o.expert_hybrid_wait_us, o.cpu_brand), shapes);
  const auto file = folder.empty() ? folder : hybrid_cache_file(folder, key);
  std::vector<HybridTakeEntry> cached;
  bool hit = !folder.empty() && load_hybrid_takes(file, key, &cached) && cached.size() == shapes.size();
  for (size_t i = 0; hit && i < shapes.size(); ++i)
    hit = cached[i].dtype == shapes[i].dtype && cached[i].N == shapes[i].N && cached[i].K == shapes[i].K &&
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
    if (!layer.cpu_ok) continue;
    const int i = shape_of(layer);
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
  const ExpertMat& g = layer.gate.mat;
  for (const auto& plane : planes_) {
    if (plane.data != g.blk.data) continue;
    if (plane.hot.empty()) return true;
    const size_t first = slot * plane.stride / granule_, last = ((slot + 1) * plane.stride - 1) / granule_;
    for (size_t p = first; p <= last; ++p)
      if (!plane.hot[p]) return false;
    return true;
  }
  return false;
}

namespace {
const char* hybrid_type_name(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return "IQ1_S";
    case FLYX_DT_GGML_IQ2_XXS: return "IQ2_XXS";
    case FLYX_DT_GGML_IQ2_XS: return "IQ2_XS";
    case FLYX_DT_GGML_IQ2_S: return "IQ2_S";
    case FLYX_DT_GGML_IQ3_XXS: return "IQ3_XXS";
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
}  // namespace

// How many of a visit's candidates the CPU takes on this layer's gate|up for rounds of `rows` rows, by their count:
// for counts n up to the round's pairs, the visit's time (graph replays: its gate|up GEMM over n of the layer's host
// experts and as many of its resident ones as make the round's pairs) with the GPU alone, and with k of the n handed
// to the CPU (publish, the GEMM over the rest, wait, finish), k from 1 to kHybridMaxJobs.  The best k where it saves at least 1%
// and 3 us of the visit, else none; a count between two measured takes the lower one's.  The CPU's DDR reads, the GPU's
// reads of the same DDR over the link and the hybrid kernels' own time are all in what it measures.  None where it
// cannot measure.  value: what each count's take saves, and what the kernels cost a visit that hands none (the first
// count's visit with them and a take of none, against alone).  note: the measured counts' takes.
HybridTake ExpertAddressSpace::calibrate_take(flyx_bmodel* model, const MappedExpertPair& layer, int rows,
                                              HybridValue* value, std::string* note) {
  HybridTake take;
  *value = HybridValue{};
  const ExpertMat& g = layer.gate.mat;
  const int K = layer.hidden, N = g.N, I = N / 2, E = g.n_experts, top_k = layer.top_k, M = rows * top_k;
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
  const size_t blocks = size_t(K) / 256, stride = size_t(cpu_gate_up_stride(g.blk.dtype));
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
    box->x_at = layout.x_at, box->dx_at = layout.dx_at, box->out_at = layout.out_at, box->ld_out = layout.ld_out;
    box->rows = layout.rows, box->K_max = layout.K_max, box->N_max = layout.N_max;
    box->doorbell = box->ticket = 0;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Launch L{st, nullptr, &model->opt.kernels, nullptr, nullptr};
    L.round_rows = true;
    moe_stage_q8(x, K, K, rows, sc, false, st);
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
          st, [&] { moe_gate_up(x, K, g, ids, rows, top_k, I, K, 0.f, 0.f, fused, gu, ld, &sc, L, true); }, route_for, 9);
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
        a.expert_payload = size_t(N) * blocks * stride;
        a.expert_scales = size_t(N) * blocks * size_t(cpu_gate_up_scale_bytes(g.blk.dtype));
        a.gains = g.rs;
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
        f.N = N;
        f.I = I;
        f.K = K;
        f.top_k = top_k;
        f.out = gu;
        f.ld_out = ld;
        return replay_ms(
            st,
            [&] {
              hybrid_publish(a, st);
              moe_bank_gate_up(x, K, g, ids_out, rows, top_k, I, K, 0.f, 0.f, fused, gu, ld, &sc, L, true, nullptr,
                               rows > 1 ? BankRange{0, E} : BankRange{});
              hybrid_wait(box, visit, wait_us, st);
              hybrid_finish(f, g.blk.dtype, fused, std::min(M, kHybridMaxJobs * rows), st);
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
      const bool pays = best_k && alone - best >= std::max(0.003, 0.01 * alone);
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
  if (verbose_ && slots_)
    std::fprintf(out, "flyx-cuda: decode expert cache hit rate %.2f%% (%llu/%llu routed slots)\n",
                 100. * hits_ / slots_, static_cast<unsigned long long>(hits_),
                 static_cast<unsigned long long>(slots_));
}

} // namespace flyx::cuda
