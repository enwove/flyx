// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A decode pool laid out anew at random, publish after publish (backends/cuda/runtime/paged/phase_swaps.cpp,
// phase_retire.cpp): weights enter, leave and change places in the mapped pool, some held twice, some with their only
// copy there, in packed pools (a ring of moves has no free range to go through), pools with gaps, and pools shifted by
// less than a move's own length.  After every publish each resident the pool calls valid holds its bytes, every word of
// them, and so does the host copy of each weight that left.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "tests/common/check.h"

using namespace flyx::cuda::paged;
using namespace flyx::interfaces;
using flyx::test::check;

namespace {

using Rng = std::mt19937_64;

size_t pick(Rng& rng, size_t lo, size_t hi) { return std::uniform_int_distribution<size_t>(lo, hi)(rng); }
bool chance(Rng& rng, double p) { return std::bernoulli_distribution(p)(rng); }

// Word `i` of weight `id`.
uint32_t word_of(int id, size_t i) { return uint32_t(id + 1) * 0x9E3779B9u + uint32_t(i) * 0x85EBCA6Bu; }

size_t wrong_words(const void* bytes, int id, size_t n_bytes) {
  const auto* w = static_cast<const uint32_t*>(bytes);
  size_t wrong = 0;
  for (size_t i = 0; i < n_bytes / 4; ++i) wrong += w[i] != word_of(id, i);
  return wrong;
}

class Pool {
 public:
  Pool(Rng& rng, int weights) : rng_(rng), rt_(/*device=*/-1, kAllObjectClasses) {
    for (int i = 0; i < weights; ++i) {
      ResourceObject o;
      o.name = "w" + std::to_string(i);
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, i / 4};
      o.part = i % 4;
      o.expert_first = uint32_t(i % 4);
      o.expert_count = 1;
      // Most a few MiB, a few past half the 16 MiB bounce and past all of it.
      o.bytes = (chance(rng_, 0.15) ? pick(rng_, 9 << 18, 18 << 18) : pick(rng_, 20 << 10, 5 << 18)) * 4;
      o.key = default_object_key(o.kind, o.owner, o.part);
      m_.add_object(o);
    }
    m_.visits = 1;
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "decode";
    st.visit = 0;
    st.physical_layer = 0;
    st.rows = 1;
    for (const auto& o : m_.objects) st.uses.push_back({o.id, 0, o.bytes, Access::read, 0, 0, 0, 0});
    m_.steps.push_back(std::move(st));

    const flyx::plan::WalkPlan load = flyx::plan::floor_plan(m_);
    const auto walked = flyx::plan::walk(m_, load);
    check(walked.valid, "pool: the load's plan");
    rt_.place(flyx::plan::flatten_resource_plan(m_, walked, request(ManifestPhase::prefill), 0, nullptr, &load)
                  .make_layout());
    for (const auto& o : m_.objects) {
      const int tid = rt_.find_object_by_key(o.key);
      tids_.push_back(tid);
      rt_.objects().ensure_host_backing_range(tid, 0, size_t(o.bytes), HostTier::pinned);
      auto* w = reinterpret_cast<uint32_t*>(rt_.objects().get(tid).host_ptr());
      for (size_t i = 0; i < size_t(o.bytes) / 4; ++i) w[i] = word_of(o.id, i);
      rt_.objects().add_host_valid_range(tid, 0, size_t(o.bytes));
    }
  }

  // Publishes a decode plan with a layout drawn from the last one, then checks every weight.
  void step(const std::string& what) {
    flyx::plan::PoolLayout next = draw();
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m_);
    wp.keep.assign(m_.objects.size(), flyx::plan::Keep::host_read);
    wp.ownership.assign(m_.objects.size(), flyx::plan::OwnershipPolicy::single_copy);
    wp.host_tier.resize(m_.objects.size());
    for (auto& tier : wp.host_tier)
      tier = int8_t(chance(rng_, 0.7) ? FLYX_RES_HOST_PINNED : FLYX_RES_HOST_PAGEABLE);
    for (const auto& slot : next.slots) {
      wp.keep[size_t(slot.object_id)] = flyx::plan::Keep::resident;
      if (slot.dual_copy) wp.ownership[size_t(slot.object_id)] = flyx::plan::OwnershipPolicy::keep_host_for_streaming;
      else wp.host_tier[size_t(slot.object_id)] = int8_t(FLYX_RES_HOST_NONE);
    }
    const auto walked = flyx::plan::walk(m_, wp);
    check(walked.valid, what + ": the plan");
    const auto flat = flyx::plan::flatten_resource_plan(m_, walked, request(ManifestPhase::decode), 0, nullptr, &wp,
                                                        nullptr, &next);
    rt_.enter_decode(*flat.c_pass());
    last_ = std::move(next);
    check_weights(what);
  }

  size_t moves() const { return moves_; }

 private:
  static ManifestRequest request(ManifestPhase phase) {
    ManifestRequest r;
    r.phase = phase;
    r.rows = r.pass_rows = 1;
    return r;
  }

  // Residents and their order: the last layout's with a few swapped, entered and left, all in a new order, or as they
  // were, shifted by a little.
  flyx::plan::PoolLayout draw() {
    std::vector<int> order;
    for (const auto& s : last_.slots) order.push_back(s.object_id);
    const double how = std::uniform_real_distribution<double>(0, 1)(rng_);
    size_t front = 0;
    if (order.empty() || how < 0.35) {
      order.resize(m_.objects.size());
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng_);
      order.resize(pick(rng_, order.size() / 3, order.size()));
    } else if (how < 0.75) {
      std::vector<int> out;
      for (const auto& o : m_.objects)
        if (std::find(order.begin(), order.end(), o.id) == order.end()) out.push_back(o.id);
      std::shuffle(out.begin(), out.end(), rng_);
      for (int k = int(pick(rng_, 0, 3)); k > 0 && !out.empty(); --k, out.pop_back())
        order[pick(rng_, 0, order.size() - 1)] = out.back();
      for (int k = int(pick(rng_, 0, 4)); k > 0; --k)
        std::swap(order[pick(rng_, 0, order.size() - 1)], order[pick(rng_, 0, order.size() - 1)]);
    } else {
      front = pick(rng_, 1, 512) * flyx::plan::kPoolSlotAlignment;
    }
    const double gaps = chance(rng_, 0.5) ? 0.0 : 0.2;
    flyx::plan::PoolLayout l;
    uint64_t at = front;
    for (const int id : order) {
      if (chance(rng_, gaps)) at += pick(rng_, 1, 8192) * flyx::plan::kPoolSlotAlignment;
      const uint64_t bytes = m_.objects[size_t(id)].bytes;
      l.slots.push_back({id, at, bytes, chance(rng_, 0.25)});
      if (l.slots.back().dual_copy) l.dual_copy_bytes += bytes;
      l.end_bytes = at + bytes;
      at = flyx::plan::align_pool_slot(l.end_bytes);
    }
    l.dual_copy_boundary = l.dual_copy_bytes ? l.end_bytes : 0;
    for (const auto& s : l.slots)
      for (const auto& p : last_.slots) moves_ += s.object_id == p.object_id && s.offset != p.offset;
    return l;
  }

  void check_weights(const std::string& what) {
    std::vector<uint8_t> resident(m_.objects.size(), 0), bytes;
    for (const auto& slot : last_.slots) {
      const int id = slot.object_id, tid = tids_[size_t(id)];
      resident[size_t(id)] = 1;
      const ObjectRecord& rec = rt_.objects().get(tid);
      const bool valid = rt_.is_pool_contents_valid(tid, size_t(slot.bytes));
      check(valid || rec.host_range_valid(0, size_t(slot.bytes)), what + ": a resident with no copy left");
      if (!valid) {  // as the weight binding fills it
        uint8_t* const to = rt_.resident_load_target(tid, rec.host_ptr(), size_t(slot.bytes));
        (void)rt_.lanes().h2d([&](cudaStream_t lane) {
          CK(cudaMemcpyAsync(to, rec.host_ptr(), size_t(slot.bytes), cudaMemcpyHostToDevice, lane));
        });
        rt_.lanes().sync(FenceStream::kH2DCritical);
        rt_.mark_pool_contents_valid(tid, rec.resident_pool_offset, size_t(slot.bytes));
      }
    }
    bytes.resize(size_t(last_.end_bytes));
    CK(cudaMemcpy(bytes.data(), rt_.objects().stream_arena_ptr(), bytes.size(), cudaMemcpyDeviceToHost));
    for (const auto& slot : last_.slots)
      check(wrong_words(bytes.data() + slot.offset, slot.object_id, size_t(slot.bytes)) == 0,
            what + ": a resident's words");
    for (const auto& o : m_.objects) {
      const ObjectRecord& rec = rt_.objects().get(tids_[size_t(o.id)]);
      const bool has_host = rec.has_host_backing() && rec.host_range_valid(0, size_t(o.bytes));
      if (!resident[size_t(o.id)]) check(has_host, what + ": a weight off the device has its host copy");
      if (has_host) check(wrong_words(rec.host_ptr(), o.id, size_t(o.bytes)) == 0, what + ": a host copy's words");
    }
  }

  Rng& rng_;
  PagedRuntime rt_;
  ResourceManifest m_;
  std::vector<int> tids_;
  flyx::plan::PoolLayout last_;
  size_t moves_ = 0;
};

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  const char* asked = std::getenv("FLYX_OPS_SEED");
  const uint64_t first = asked ? std::strtoull(asked, nullptr, 10) : 1;
  const int seeds = asked ? 1 : 12;
  size_t moves = 0;
  for (int k = 0; k < seeds; ++k) {
    const uint64_t seed = first + uint64_t(k);
    Rng rng(seed);
    Pool pool(rng, int(pick(rng, 6, 24)));
    for (int i = 0; i < 16; ++i) pool.step("seed " + std::to_string(seed) + " publish " + std::to_string(i));
    moves += pool.moves();
  }
  std::printf("%d pools, %zu changed places\n", seeds, moves);
  return flyx::test::finish("phase_swaps_test");
}
