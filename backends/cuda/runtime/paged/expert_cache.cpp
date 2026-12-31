// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/expert_cache.h"

#include "backends/cuda/runtime/paged/weight_publish.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace flyx::cuda::paged {

namespace {

constexpr size_t kAlign = 64;
size_t aligned(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// What a seeding writes and a sync reads back of a cache, one after the other at `base` (the device's address or the
// mirror's); a layer's expert_slot lies apart.
struct Image {
  ExpertCacheHead* head = nullptr;
  ExpertCacheName* slot_expert = nullptr;
  uint32_t* slot_used = nullptr;
  uint8_t* slot_reused = nullptr;
  uint8_t** slot_base = nullptr;
  ExpertCacheLayerTables* layers = nullptr;
  size_t bytes = 0;
};

Image image_of(uint8_t* base, const ExpertCache& c) {
  Image im;
  size_t at = 0;
  auto take = [&](auto*& p, size_t n) {
    using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
    if (base) p = reinterpret_cast<T*>(base + at);
    at += aligned(n * sizeof(T));
  };
  take(im.head, 1);
  take(im.slot_expert, size_t(c.most_slots));
  take(im.slot_used, size_t(c.most_slots));
  take(im.slot_reused, size_t(c.most_slots));
  take(im.slot_base, size_t(c.most_slots));
  take(im.layers, c.layers.size());
  im.bytes = at;
  return im;
}

// A layer's part of the image: its expert_slot, then its experts' due.
size_t due_at(int experts) { return aligned(size_t(experts) * sizeof(int32_t)); }
size_t layer_image_bytes(int experts) { return due_at(experts) + aligned(size_t(experts) * sizeof(uint32_t)); }

// Room for evictions in one pass. Fills into vacant slots need no staging.
// Three for every two layers: docs/design/weight-offload.md, "Why these defaults".
int room_experts(const ExpertCache& c) { return std::max(8, int(c.layers.size()) * 3 / 2); }

// Whether a layer's experts are objects of their own, all of one size a copy can move in whole 16 bytes.
bool swappable(const ExpertLayer& el) {
  if (el.group_experts != 1 || el.n_experts < 2 || el.n_experts > kExpertCacheExperts ||
      el.groups.size() != size_t(el.n_experts) || el.moe_blocks.empty())
    return false;
  const size_t bytes = el.groups.front().slab_bytes;
  if (!bytes || bytes % 16) return false;
  for (size_t e = 0; e < el.groups.size(); ++e)
    if (el.groups[e].count != 1 || el.groups[e].first_expert != int(e) || el.groups[e].slab_bytes != bytes) return false;
  return true;
}

// Whether decode rounds read this matrix's experts (inputs of K) through the layer's group tables (moe_layer): the
// blocks' rounds on 8-bit inputs, MXFP4's on bf16 ones, NVFP4's, and bf16 rows' rounds.  Any other round reads each
// group at its own address (paged_groups), where a cached layer's experts are not.
bool rounds_read_tables(const ExpertMatFormat& w, int K, bool biased, const Launch& round) {
  if (w.planes.blk_data) {
    if (w.mat.blk.mxfp8) return false;
    return w.mat.blk.bf16 ? w.mat.blk.dtype == FLYX_DT_GGML_MXFP4 : w.mat.blk.q8;
  }
  if (w.planes.w) return true;
  if (!w.planes.q) return false;
  return moe_nvfp4_rounds_kind(round, 1) == kNvfp4RoundsQ8 ? K % 32 == 0 : !biased && K % 64 == 0;
}

bool rounds_read_tables(const flyx_bmodel* m, const MoeBlock& moe) {
  Launch round{};
  round.opt = &m->opt.kernels;
  round.round_rows = true;
  const bool biased = moe.act.bias || moe.down_b;
  const std::vector<ExpertMatFormat> mats = expert_formats(moe);  // gate|up (or the gate), down, the up stored apart
  for (size_t i = 0; i < mats.size(); ++i)
    if (!rounds_read_tables(mats[i], i == 1 ? moe.inter : moe.expert_in(), biased, round)) return false;
  return !moe.lora && round.opt->moe_tables;
}

bool layer_takes_cache(const flyx_bmodel* m, const ExpertLayer& el) {
  return std::all_of(el.moe_blocks.begin(), el.moe_blocks.end(), [&](int b) {
    const auto& moe = std::get<MoeBlock>(m->blocks[size_t(b)]);
    return moe.paged_group_bases_dev && moe.paged_group_experts == 1 && rounds_read_tables(m, moe);
  });
}

}  // namespace

ExpertCacheState::~ExpertCacheState() {
  if (turn) (void)cudaEventDestroy(turn);
}

void alloc_expert_cache(flyx_bmodel* m, PagedWeightsState& st) {
  ExpertCacheState& c = st.expert_cache;
  if (!m || st.from_test || !m->opt.expert_cache || c.device) return;
  c.layers.resize(st.expert_layers.size());
  size_t masks = 0, splits = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ExpertLayer& el = st.expert_layers[li];
    if (!swappable(el)) continue;
    const size_t bytes = el.groups.front().slab_bytes;
    int at = 0;
    while (at < int(c.caches.size()) && (c.caches[size_t(at)].bytes != bytes ||
                                         c.caches[size_t(at)].most_slots + el.n_experts > kExpertCacheSlots))
      ++at;
    if (at == int(c.caches.size())) c.caches.emplace_back().bytes = bytes;
    ExpertCache& cache = c.caches[size_t(at)];
    c.layers[li].cache = at;
    c.layers[li].tables.layer = int(cache.layers.size());
    cache.layers.push_back(int(li));
    cache.most_slots += el.n_experts;
    c.layers[li].image_at = c.image_bytes;
    c.image_bytes += layer_image_bytes(el.n_experts);
    if (layer_splits_misses(m, st, li)) {
      masks += aligned(size_t(el.n_experts));
      ++splits;
    }
  }
  if (!c.image_bytes) return;
  prepare_expert_cache();
  for (ExpertCache& cache : c.caches) {
    cache.image_at = c.image_bytes;
    c.image_bytes += image_of(nullptr, cache).bytes;
  }
  c.host = m->host_pinned<uint8_t>(c.image_bytes);
  c.places = m->host_pinned<const uint8_t*>(c.layers.size() * kExpertCacheExperts);
  std::memset(c.host, 0, c.image_bytes);
  CK(create_event_flags(&c.turn, cudaEventDisableTiming));
  uint8_t* const device = m->alloc<uint8_t>(c.image_bytes + masks);
  uint8_t* mask = device + c.image_bytes;
  // A late CPU visit can outlive a round. The mark belongs to the layer across every sequence's plans,
  // including plans that never split their own misses. Never overwrite it when reseeding the cache.
  uint32_t* mapped = nullptr;
  uint32_t* busy = m->host_pinned<uint32_t>(splits, &mapped);
  if (busy != mapped) throw std::runtime_error("expert cache: mapped host memory at another device address");
  ExpertCacheVisit* visit = m->alloc<ExpertCacheVisit>(c.layers.size());
  for (const ExpertCache& cache : c.caches) {
    const Image im = image_of(device + cache.image_at, cache), mirror = image_of(c.host + cache.image_at, cache);
    const int room_count = room_experts(cache);
    ExpertCacheMove* const moves = m->alloc<ExpertCacheMove>(size_t(cache.most_slots));
    uint8_t* const room = m->alloc<uint8_t>(size_t(room_count) * cache.bytes);
    for (size_t at = 0; at < cache.layers.size(); ++at) {
      const ExpertLayer& el = st.expert_layers[size_t(cache.layers[at])];
      ExpertCacheLayer& l = c.layers[size_t(cache.layers[at])];
      ExpertCacheTables& t = l.tables;
      if (layer_splits_misses(m, st, size_t(cache.layers[at]))) {
        l.handed = mask;
        mask += aligned(size_t(el.n_experts));
        *busy = 0;
        t.cpu_busy = busy++;
      }
      t.due = reinterpret_cast<uint32_t*>(device + l.image_at + due_at(el.n_experts));
      mirror.layers[at] = {reinterpret_cast<int32_t*>(device + l.image_at), t.due, el.dev_bases.get(),
                           el.dev_hosts.get(), el.dev_resident.get()};
      t.head = im.head;
      t.slot_expert = im.slot_expert;
      t.slot_used = im.slot_used;
      t.slot_reused = im.slot_reused;
      t.slot_base = im.slot_base;
      t.layers = im.layers;
      t.moves = moves;
      t.room = room;
      t.visit = visit++;
      t.experts = el.n_experts;
      t.most_slots = cache.most_slots;
      t.room_experts = room_count;
      t.bytes = cache.bytes;
      t.ahead = el.layout.down.at.data_off;
      l.prompt_seen.assign(size_t(el.n_experts), 0);
    }
  }
  c.device = device;
}

bool seed_expert_cache_layer(WeightPublish& pub, size_t li) {
  PagedWeightsState& st = pub.st;
  ExpertCacheState& c = st.expert_cache;
  if (li >= c.layers.size() || !c.layers[li].tables.head) return false;
  ExpertCacheLayer& l = c.layers[li];
  const ExpertLayer& el = st.expert_layers[li];
  ExpertCache& cache = c.caches[size_t(l.cache)];
  const int E = el.n_experts;
  if (!layer_takes_cache(pub.m, el)) return false;
  for (int e = 0; e < E; ++e) {
    const int tid = el.groups[size_t(e)].tid;
    const ObjectRecord& rec = pub.tbl.get(tid);
    const bool resident = pub.resident(tid);
    // A streamed group is on device for its step only. It cannot lend that address to the cache.
    if (!resident &&
        (pub.streamed(tid) || !pub.rt.is_host_read_object(tid) || rec.compute_target == FLYX_RES_COMPUTE_CPU))
      return false;
    // Every copy in host memory is one the GPU reads there.  A resident may have none, or lose its own with this bind
    // (ResidentWeights::release_hosts).
    if (resident && (!rec.has_host_backing() || (rec.release_host_on_move && !pub.rt.is_dual_copy_host(tid)))) continue;
    if (!rec.is_host_gpu_accessible() || !rec.host_range_valid(0, rec.logical_bytes)) return false;
  }
  // (a cache whose layers the device holds whole has nothing to bring in)
  const bool any_cold = std::any_of(cache.layers.begin(), cache.layers.end(), [&](int at) {
    const auto& groups = st.expert_layers[size_t(at)].groups;
    return std::any_of(groups.begin(), groups.end(),
                       [&](const ExpertGroupEntry& ge) { return !pub.resident(ge.tid); });
  });
  if (!any_cold) return false;

  // How lately each expert was routed to: the prompt's own routes (read once a bind, for the first layer that takes the
  // cache), then the last sync's order, then the routing prior.
  if (!st.hist_cached_for_gather) {
    st.hist_cached_for_gather = fetch_route_histograms(st);
    ++c.route_reads;
  }
  const uint32_t* prompt = nullptr;
  if (st.hist_cached_for_gather && st.host_hist_pinned.data && li < st.hist_offsets.size() && el.route_histogram)
    prompt = st.host_hist_pinned.data + st.hist_offsets[li];
  std::unordered_map<int, uint32_t> used;  // by object
  for (const ExpertCache::Slot& s : cache.last_slots)
    if (!s.vacant && s.name.layer == l.tables.layer) used[s.tid] = s.used;
  const bool prior = int(el.prior_scores.size()) == E;
  for (int e = 0; e < E; ++e) {
    ExpertCache::Slot s;
    if (prompt) s.routed = prompt[e] - std::exchange(l.prompt_seen[size_t(e)], prompt[e]);
    s.tid = el.groups[size_t(e)].tid;
    if (!pub.resident(s.tid)) continue;
    s.name = {uint16_t(l.tables.layer), uint16_t(e)};
    s.base = pub.tbl.current_device_base_ptr(s.tid);
    // A cache slot need not start full. The final prefill may already have restored it. Otherwise keep reading a
    // pinned mirror until the router gives this space to an expert. Never defer an object's only copy.
    const ObjectRecord& rec = pub.tbl.get(s.tid);
    if (!pub.demand.empty() && pub.demand[size_t(s.tid)] && rec.is_pool_resident() && !rec.release_host_on_move &&
        rec.is_host_gpu_accessible() && rec.host_range_valid(0, rec.logical_bytes) &&
        !pub.rt.is_pool_contents_valid(s.tid, rec.logical_bytes)) {
      s.vacant = true;
      c.deferred_bytes += rec.logical_bytes;
      *pub.demand[size_t(s.tid)] = FLYX_EXPERT_VACANT;
    }
    if (const auto it = used.find(s.tid); it != used.end()) s.used = it->second;
    s.prior = prior ? el.prior_scores[size_t(e)] : 0.0;
    cache.slots.push_back(s);
  }
  l.live = true;
  ++c.live_layers;
  return true;
}

bool expert_cache_live(const PagedWeightsState& st, size_t li) {
  return li < st.expert_cache.layers.size() && st.expert_cache.layers[li].live;
}

uint8_t* expert_cache_handed(const PagedWeightsState& st, size_t li) {
  return expert_cache_live(st, li) ? st.expert_cache.layers[li].handed : nullptr;
}

bool upload_expert_cache(flyx_bmodel* m, PagedWeightsState& st) {
  ExpertCacheState& c = st.expert_cache;
  if (!c.live_layers) return false;
  for (ExpertCacheLayer& l : c.layers) {
    if (!l.tables.head) continue;
    std::fill_n(reinterpret_cast<int32_t*>(c.host + l.image_at), l.tables.experts, kExpertCacheHost);
    std::fill_n(reinterpret_cast<uint32_t*>(c.host + l.image_at + due_at(l.tables.experts)), l.tables.experts, 0u);
  }
  for (ExpertCache& cache : c.caches) {
    // the coldest first: a slot's place is its age
    std::stable_sort(cache.slots.begin(), cache.slots.end(), [](const ExpertCache::Slot& a, const ExpertCache::Slot& b) {
      return std::tie(a.routed, a.used, a.prior) < std::tie(b.routed, b.used, b.prior);
    });
    const Image im = image_of(c.host + cache.image_at, cache);
    ExpertCacheHead head;
    head.slots = int(cache.slots.size());
    head.layers = uint32_t(std::count_if(cache.layers.begin(), cache.layers.end(),
                                         [&](int li) { return c.layers[size_t(li)].live; }));
    head.tick = uint32_t(cache.slots.size());
    head.vacant = int(std::count_if(cache.slots.begin(), cache.slots.end(), [](const auto& s) { return s.vacant; }));
    *im.head = cache.seen = head;
    std::fill_n(im.slot_reused, cache.slots.size(), uint8_t(0));
    for (size_t s = 0; s < cache.slots.size(); ++s) {
      ExpertCache::Slot& slot = cache.slots[s];
      im.slot_base[s] = slot.base;
      if (slot.vacant) {
        im.slot_expert[s] = {UINT16_MAX, 0};
        im.slot_used[s] = 0;
        continue;
      }
      im.slot_expert[s] = slot.name;
      im.slot_used[s] = slot.used = uint32_t(s) + 1;
      const ExpertCacheLayer& l = c.layers[size_t(cache.layers[slot.name.layer])];
      reinterpret_cast<int32_t*>(c.host + l.image_at)[slot.name.expert] = int32_t(s);
    }
    c.live_slots += cache.slots.size();
    c.slot_bytes += cache.slots.size() * cache.bytes;
  }
  (void)m->paged->lanes().h2d(
      [&](cudaStream_t s) { copy_on_stream(c.device, c.host, c.image_bytes, cudaMemcpyHostToDevice, s); });
  return true;
}

void retire_expert_cache(PagedWeightsState& st) noexcept {
  ExpertCacheState& c = st.expert_cache;
  for (ExpertCacheLayer& l : c.layers) l.live = false;
  for (ExpertCache& cache : c.caches) {
    if (!cache.slots.empty()) cache.last_slots = std::move(cache.slots);
    cache.slots.clear();
  }
  c.live_layers = 0;
  c.live_slots = c.slot_bytes = c.deferred_bytes = 0;
  c.moves.clear();
}

bool expert_cache_dirty(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->expert_cache.dirty;
}

namespace {

// The live layers' objects in the host places the rounds left their experts at (null: on the device alone).
void take_host_places(ObjectTable& tbl, PagedWeightsState& st, const ExpertCache& cache) {
  const ExpertCacheState& c = st.expert_cache;
  const auto place = [&](int tid) { return dense_host_ptr(tbl.get(tid), /*from_test=*/false); };
  const auto each = [&](auto&& f) {
    for (int li : cache.layers) {
      if (!c.layers[size_t(li)].live) continue;
      ExpertLayer& el = st.expert_layers[size_t(li)];
      for (int e = 0; e < el.n_experts; ++e) f(el, e, c.places[size_t(li) * kExpertCacheExperts + size_t(e)]);
    }
  };
  std::unordered_map<const uint8_t*, int> holder;  // a place's object
  each([&](ExpertLayer& el, int e, const uint8_t*) {
    const int tid = el.groups[size_t(e)].tid;
    if (const uint8_t* p = place(tid)) holder[p] = tid;
  });
  each([&](ExpertLayer& el, int e, const uint8_t* at) {
    const int tid = el.groups[size_t(e)].tid;
    const uint8_t* const had = place(tid);
    if (!at || at == had) return;
    const int other = holder.at(at);
    tbl.exchange_host_places(tid, other);
    holder[at] = tid;
    if (had) holder[had] = other;
  });
  each([&](ExpertLayer& el, int e, const uint8_t* at) {
    ExpertGroupEntry& ge = el.groups[size_t(e)];
    refresh_expert_group_host(ge, tbl.get(ge.tid), /*from_test=*/false);
    if (ge.host_ptr != at) throw std::logic_error("expert cache: a host place of two experts");
    el.last_hosts[size_t(e)] = at;
  });
}

// A move whose outbound copy was never launched returns to its host place, a direct fill to a vacancy.
void settle_moves(const ExpertCacheState& c, cudaStream_t st) {
  for (const ExpertCache& cache : c.caches)
    if (!cache.slots.empty()) expert_cache_settle(c.layers[size_t(cache.layers.front())].tables, st);
}

}  // namespace

void sync_expert_cache(flyx_bmodel* m) {
  if (!expert_cache_dirty(m)) return;
  PagedWeightsState& st = *m->paged_weights;
  ExpertCacheState& c = st.expert_cache;
  std::lock_guard<std::mutex> lock(c.mu);
  PagedRuntime& rt = *m->paged;
  rt.drain_evictions();  // (an eviction in flight names its object by id)
  (void)rt.lanes().d2h([&](cudaStream_t s) {
    CK(cudaStreamWaitEvent(s, c.turn, 0));  // (the last turn's end)
    settle_moves(c, s);
    copy_on_stream(c.host, c.device, c.image_bytes, cudaMemcpyDeviceToHost, s);
    for (size_t li = 0; li < c.layers.size(); ++li)
      if (c.layers[li].live)
        copy_on_stream(c.places + li * kExpertCacheExperts, st.expert_layers[li].dev_hosts.get(),
                       size_t(st.expert_layers[li].n_experts) * sizeof(const uint8_t*), cudaMemcpyDeviceToHost, s);
  });
  rt.lanes().sync(FenceStream::kD2H);
  ObjectTable& tbl = rt.objects();
  for (ExpertCache& cache : c.caches) {
    if (cache.slots.empty()) continue;
    const Image im = image_of(c.host + cache.image_at, cache);
    c.rounds += im.head->tick - cache.seen.tick;
    c.hits += im.head->hits - cache.seen.hits;
    c.fills += im.head->fills - cache.seen.fills;
    c.mapped += im.head->mapped - cache.seen.mapped;
    cache.seen = *im.head;
    // A slot at a time, the object at its pool bytes takes the name of the expert in them, and that expert's old object
    // the name it had.  Slots hold different experts, so an exchange undoes none before it.
    const auto entry = [&](ExpertCacheName n) -> ExpertGroupEntry& {
      return st.expert_layers[size_t(cache.layers.at(n.layer))].groups.at(n.expert);
    };
    std::unordered_map<int, size_t> slot_of;  // by object
    for (size_t s = 0; s < cache.slots.size(); ++s) slot_of[cache.slots[s].tid] = s;
    for (size_t s = 0; s < cache.slots.size(); ++s) {
      ExpertCache::Slot& slot = cache.slots[s];
      slot.used = ~(im.head->tick - im.slot_used[s]);  // (the later the larger, though the clock wraps round)
      const ExpertCacheName in = im.slot_expert[s], out = slot.name;
      // A vacancy keeps the planner's nominal assignment, which may itself move to another vacant slot as the
      // exchanges below close a permutation. Only the first completed fill makes these pool bytes readable.
      if (in.vacant()) continue;
      const bool filled = slot.vacant;
      if (filled) {
        rt.mark_runtime_populated(slot.tid, cache.bytes);
        st.resident_populated[slot.tid] = cache.bytes;
        slot.vacant = false;
      }
      ExpertGroupEntry &came = entry(in), &left = entry(out);
      const int in_tid = came.tid;
      const flyx_expert_move move{tbl.get(slot.tid).key, tbl.get(in_tid).key};
      if (in_tid == slot.tid) {
        if (filled) c.moves.push_back(move);
        continue;
      }
      tbl.exchange_names(slot.tid, in_tid);
      std::swap(came.tid, left.tid);
      slot.name = in;
      if (const auto it = slot_of.find(in_tid); it != slot_of.end()) cache.slots[it->second].name = out;
      c.moves.push_back(move);
    }
    take_host_places(tbl, st, cache);
    for (int li : cache.layers) {
      if (!c.layers[size_t(li)].live) continue;
      ExpertLayer& el = st.expert_layers[size_t(li)];
      const int32_t* const expert_slot = reinterpret_cast<const int32_t*>(c.host + c.layers[size_t(li)].image_at);
      el.resident_experts = 0;
      for (int e = 0; e < el.n_experts; ++e) {
        const int slot = expert_slot[e];
        el.last_bases[size_t(e)] = slot >= 0 ? im.slot_base[slot] : el.last_hosts[size_t(e)];
        el.last_resident[size_t(e)] = slot >= 0;
        el.resident_experts += slot >= 0;
      }
      el.baseline_bases = el.last_bases;
    }
  }
  c.dirty = c.needs_sync = false;
}

int take_expert_moves(flyx_bmodel* m, flyx_expert_move* out, uint32_t capacity, uint32_t* n) {
  *n = 0;
  if (!m->paged_weights) return 0;
  std::vector<flyx_expert_move>& moves = m->paged_weights->expert_cache.moves;
  *n = uint32_t(std::min<size_t>(moves.size(), capacity));
  std::copy_n(moves.begin(), *n, out);
  moves.erase(moves.begin(), moves.begin() + *n);
  return moves.empty() ? 0 : 1;
}

void read_expert_cache_stats(const flyx_bmodel* m, flyx_expert_cache_stats* out) {
  *out = {};
  out->enabled = m->opt.expert_cache &&
                 std::any_of(m->blocks.begin(), m->blocks.end(), [&](const auto& b) {
                   const auto* moe = std::get_if<MoeBlock>(&b);
                   return moe && moe->n_experts > 1 && rounds_read_tables(m, *moe);
                 });
  if (!m->paged_weights) return;
  const ExpertCacheState& c = m->paged_weights->expert_cache;
  out->layers = c.live_layers;
  out->slots = int32_t(c.live_slots);
  out->slot_bytes = c.slot_bytes;
  out->rounds = c.rounds;
  out->hits = c.hits;
  out->fills = c.fills;
  out->mapped = c.mapped;
  out->route_reads = c.route_reads;
}

void read_expert_cache_layers(const flyx_bmodel* m, flyx_expert_cache_layer* out, uint32_t capacity, uint32_t* n) {
  *n = 0;
  if (!m->paged_weights) return;
  const PagedWeightsState& st = *m->paged_weights;
  const ExpertCacheState& c = st.expert_cache;
  for (size_t li = 0; li < c.layers.size() && li < st.expert_layers.size(); ++li) {
    const ExpertCacheLayer& l = c.layers[li];
    const ExpertLayer& el = st.expert_layers[li];
    if (!l.tables.head || !layer_takes_cache(m, el)) continue;
    if (*n < capacity) out[*n] = {el.physical_layer, l.live ? 1 : 0};
    ++*n;
  }
}

ExpertCacheBlocks expert_cache_blocks(const flyx_bmodel* m, bool live_only, int mtp_steps) {
  ExpertCacheBlocks n;
  if (!m || !m->paged_weights) return n;
  const PagedWeightsState& st = *m->paged_weights;
  const ExpertCacheState& c = st.expert_cache;
  for (size_t li = 0; li < c.layers.size() && li < st.expert_layers.size(); ++li) {
    const ExpertCacheLayer& l = c.layers[li];
    const ExpertLayer& el = st.expert_layers[li];
    if (!(live_only ? l.live : l.tables.head && layer_takes_cache(m, el))) continue;
    const bool drafter = st.drafter_expert_layer >= 0 && el.physical_layer == st.drafter_expert_layer;
    const size_t launches = drafter ? size_t(std::max(mtp_steps, 0)) : 1;
    n.blocks += el.moe_blocks.size() * launches;
    // A reserved mask can outlive a decode policy. Only a published mask counts toward the captured graph.
    for (int b : el.moe_blocks) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(b)]);
      if (!(live_only ? moe.paged_cache_handed : l.handed)) continue;
      n.split += launches;
      // With streamed dense weights the MoE waits for its own node. Its split adds no side branch yet.
      if (moe.from_side && (!live_only || is_paged_block_dense_resident(m, b))) n.side += launches;
    }
  }
  return n;
}

ExpertCacheTurn::ExpertCacheTurn(flyx_bmodel* m, cudaStream_t st) {
  if (!m || !m->paged_weights || !m->paged_weights->expert_cache.live_layers) return;
  ExpertCacheState& c = m->paged_weights->expert_cache;
  lock_ = std::unique_lock<std::mutex>(c.mu);
  if (c.needs_sync) throw std::runtime_error("expert cache: failed handoff requires a sync before reuse");
  // The last turn's end, on its own stream (a stream since gone, or none yet: nothing to wait for).
  if (c.last != st) CK(cudaStreamWaitEvent(st, c.turn, 0));
  c.last = st;
  c.dirty = true;
  c_ = &c;
  st_ = st;
}

void ExpertCacheTurn::recover(const SideStream& in, const SideStream& out) {
  if (!c_) return;
  // Still under the turn's lock. Another sequence may take its turn before the exception reaches the caller.
  c_->needs_sync = true;
  for (const SideStream* side : {&in, &out}) {
    if (!side->st) continue;
    CK(cudaEventRecord(side->join, side->st));
    CK(cudaStreamWaitEvent(st_, side->join, 0));
  }
  settle_moves(*c_, st_);
  CK(cudaGetLastError());
  c_->needs_sync = false;
}

ExpertCacheTurn::~ExpertCacheTurn() {
  if (!c_) return;
  if (cudaEventRecord(c_->turn, st_) != cudaSuccess) {
    c_->needs_sync = true;
    (void)cudaGetLastError();
  }
}

void leave_expert_cache(flyx_bmodel* m, cudaStream_t st) noexcept {
  if (!m || !m->paged_weights) return;
  ExpertCacheState& c = m->paged_weights->expert_cache;
  std::lock_guard<std::mutex> lock(c.mu);
  if (c.last == st) c.last = nullptr;  // (its last turn recorded its end)
}

}  // namespace flyx::cuda::paged
