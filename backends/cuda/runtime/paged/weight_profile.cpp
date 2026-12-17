// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace flyx::cuda::paged {

bool paged_layer_profile_weights(const flyx_bmodel* m, int block_index, std::pair<int, int>* out) {
  if (!m || !out) return false;
  if (m->paged_weights) {
    const PagedWeightsState& st = *m->paged_weights;
    for (const auto& el : st.expert_layers) {
      if (std::find(el.moe_blocks.begin(), el.moe_blocks.end(), block_index) == el.moe_blocks.end()) continue;
      const auto it = st.profile.weights_by_phys.find(el.physical_layer);
      if (it == st.profile.weights_by_phys.end()) return false;
      *out = it->second;
      return true;
    }
  }
  // A skeleton load before its planes are paged (the planner's seed, read at the load's resource manifest): the key
  // bind_skeleton gave the block's physical layer, which the binding keeps (weights_by_phys above).
  if (const SkeletonData* sk = m->skeleton.get()) {
    for (size_t p = 0; p < sk->phys_wls.size(); ++p)
      for (int wl : sk->phys_wls[p])
        for (int bi : m->weight_layers[size_t(wl)].blocks) {
          if (bi != block_index) continue;
          const auto it = sk->expert_weight_keys.find(int(p));
          if (it == sk->expert_weight_keys.end()) return false;
          *out = it->second;
          return true;
        }
  }
  return false;
}

namespace {

// Every expert layer's decode half (route_histogram[E, 2E): the rounds' routes, layers.cpp's ps.round half; the
// prompt passes' half is never read) into out, by expert_layers index, with the counter each was read from: queued
// on `stream` behind its work into the recorder's own pinned buffer (the gather's hist cache is left alone), one fence.
bool read_decode_halves(PagedWeightsState& st, cudaStream_t stream, std::vector<std::vector<uint32_t>>* out,
                        std::vector<const uint32_t*>* hists) {
  PagedProfileRecorder& rec = st.profile;
  size_t total = 0;
  for (const auto& el : st.expert_layers)
    if (el.route_histogram && el.n_experts > 0) total += size_t(el.n_experts);
  if (total > rec.pinned_cap) {
    if (rec.pinned) (void)cudaFreeHost(rec.pinned);
    rec.pinned = nullptr;
    rec.pinned_cap = 0;
    if (cuda_alloc_pinned(&rec.pinned, total * sizeof(uint32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    rec.pinned_cap = total;
  }
  size_t at = 0;
  for (const auto& el : st.expert_layers) {
    if (!el.route_histogram || el.n_experts <= 0) continue;
    const size_t n = size_t(el.n_experts);
    if (cudaMemcpyAsync(rec.pinned + at, el.route_histogram + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess)
      return false;
    at += n;
  }
  if (at && cudaStreamSynchronize(stream) != cudaSuccess) return false;
  out->assign(st.expert_layers.size(), {});
  hists->assign(st.expert_layers.size(), nullptr);
  at = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    if (!el.route_histogram || el.n_experts <= 0) continue;
    const size_t n = size_t(el.n_experts);
    (*out)[li].assign(rec.pinned + at, rec.pinned + at + n);
    (*hists)[li] = el.route_histogram;
    at += n;
  }
  return true;
}

}  // namespace

// The window opens when the first request after the migration begins and closes when the last open one ends: what
// ran between windows (load calibration, probes, timing rounds) and every prompt pass stay out, a mid-decode replan
// crosses no boundary, overlapping requests are recorded once, and a request open across the migration is not
// recorded at all.  The counters are cumulative (never cleared after the migration), so the window is their
// difference; ExpertAddressSpace's merge (save_profile) writes it into the same v2 file the legacy placement keeps.
void profile_request_boundary(flyx_bmodel* m, const void* seq, cudaStream_t stream, bool begin) noexcept {
  DecodeExpertProfile* profile = m ? m->expert_profile() : nullptr;
  if (!seq || !has_paged_weights(m) || !profile) return;
  DecodeExpertProfile& prof = *profile;
  if (!prof.profile_recording()) return;
  PagedWeightsState& st = *m->paged_weights;
  PagedProfileRecorder& rec = st.profile;
  uint64_t routes = 0;
  size_t layers = 0;
  try {
    std::lock_guard lock(rec.mu);
    if (rec.failed) return;
    {
      // A sequence freed with its request open (an isolated failure's: no end follows) leaves the window.
      std::lock_guard seqs(m->active_seqs_mu);
      std::erase_if(rec.open, [&](const void* p) {
        return std::find(m->active_seqs.begin(), m->active_seqs.end(), p) == m->active_seqs.end();
      });
    }
    const bool was_open = std::find(rec.open.begin(), rec.open.end(), seq) != rec.open.end();
    if (begin) {
      if (was_open) return;
      if (rec.open.empty()) {
        if (!read_decode_halves(st, stream, &rec.base, &rec.base_hist))
          throw std::runtime_error("reading the decode routes at a request's start failed");
      }
      rec.open.push_back(seq);
      return;
    }
    if (!was_open) return;
    std::erase(rec.open, seq);
    if (!rec.open.empty()) return;
    size_t live = 0;
    {
      std::lock_guard seqs(m->active_seqs_mu);
      live = m->active_seqs.size();
    }
    if ((live > 1 ? cudaDeviceSynchronize() : cudaStreamSynchronize(stream)) != cudaSuccess)
      throw std::runtime_error("fencing the requests' rounds failed");
    std::vector<std::vector<uint32_t>> cur;
    std::vector<const uint32_t*> hists;
    if (!read_decode_halves(st, stream, &cur, &hists))
      throw std::runtime_error("reading the decode routes at the last request's end failed");
    std::set<std::pair<int, int>> recorded;
    for (size_t li = 0; li < cur.size(); ++li) {
      if (!hists[li] || li >= rec.base.size() || rec.base_hist[li] != hists[li] ||
          rec.base[li].size() != cur[li].size())
        continue;
      const auto key = rec.weights_by_phys.find(st.expert_layers[li].physical_layer);
      if (key == rec.weights_by_phys.end() || !recorded.insert(key->second).second) continue;
      std::vector<uint64_t> delta(cur[li].size());
      const uint64_t window = decode_window_routes(rec.base[li], cur[li], &delta);
      if (window && prof.add_profile_routes(key->second, delta)) {
        routes += window;
        ++layers;
      }
    }
    rec.base = std::move(cur);
    rec.base_hist = std::move(hists);
  } catch (const std::exception& e) {
    (void)cudaGetLastError();
    std::lock_guard lock(rec.mu);
    rec.failed = true;
    if (m->verbose) std::fprintf(stderr, "flyx-cuda: expert profile recording stopped: %s\n", e.what());
    return;
  } catch (...) {
    (void)cudaGetLastError();
    std::lock_guard lock(rec.mu);
    rec.failed = true;
    return;
  }
  if (!routes) return;
  bool merged = false;
  try {
    merged = prof.flush_profile();
  } catch (...) {
  }
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: expert profile recorded %llu decode routes in %zu layers, %s\n",
                 static_cast<unsigned long long>(routes), layers,
                 merged ? "merged" : "kept for the next request's end (the file was busy or not written)");
}


}  // namespace flyx::cuda::paged
