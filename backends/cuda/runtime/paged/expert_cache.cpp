// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/expert_cache.h"

#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace flyx::cuda::paged {

namespace {

constexpr size_t kAlign = 64;
size_t aligned(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// A layer's image: what a seeding writes and a sync reads back, one after the other at `base` (the device's address or
// the mirror's).
struct Image {
  ExpertCacheHead* head = nullptr;
  int32_t *slot_expert = nullptr, *expert_slot = nullptr;
  uint32_t *slot_used = nullptr, *expert_bonus = nullptr;
  uint8_t** slot_base = nullptr;
  size_t bytes = 0;
};

Image image_of(uint8_t* base, int experts) {
  Image im;
  size_t at = 0;
  auto take = [&](auto*& p, size_t n) {
    using T = std::remove_pointer_t<std::remove_reference_t<decltype(p)>>;
    p = reinterpret_cast<T*>(base + at);
    at += aligned(n * sizeof(T));
  };
  const size_t E = size_t(experts);
  take(im.head, 1);
  take(im.slot_expert, E);
  take(im.expert_slot, E);
  take(im.slot_used, E);
  take(im.expert_bonus, E);
  take(im.slot_base, E);
  im.bytes = at;
  return im;
}

size_t copy_list_bytes(int experts) { return aligned(sizeof(int32_t)) + aligned(size_t(experts) * sizeof(ExpertCacheCopy)); }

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
// blocks' rounds on 8-bit inputs, MXFP4's on bf16 ones, NVFP4's but the vector kernels', and bf16 rows' rounds.  Any
// other round reads each group at its own address (paged_groups), where a cached layer's experts are not.
bool rounds_read_tables(const ExpertMat& w, int K, bool biased, const Launch& round) {
  if (w.bf16_rows()) return true;
  if (!w.packed()) {
    const int kind = w.q ? moe_nvfp4_rounds_kind(round, 1) : kNvfp4RoundsVec;
    return kind == kNvfp4RoundsQ8 ? K % 32 == 0 : kind == kNvfp4RoundsMma && !biased && K % 64 == 0;
  }
  if (w.blk.mxfp8) return false;
  return w.blk.bf16 ? w.blk.dtype == FLYX_DT_GGML_MXFP4 : w.blk.q8;
}

bool rounds_read_tables(const flyx_bmodel* m, const MoeBlock& moe) {
  Launch round{};
  round.opt = &m->opt.kernels;
  round.round_rows = true;
  const bool biased = moe.act.bias || moe.down_b;
  return !moe.lora && round.opt->moe_tables && rounds_read_tables(moe.gate_up, moe.expert_in(), biased, round) &&
         rounds_read_tables(moe.down, moe.inter, biased, round) &&
         (!moe.separate_gate_up || rounds_read_tables(moe.up, moe.expert_in(), biased, round));
}

bool layer_takes_cache(const flyx_bmodel* m, const ExpertLayer& el) {
  return std::all_of(el.moe_blocks.begin(), el.moe_blocks.end(), [&](int b) {
    const auto& moe = std::get<MoeBlock>(m->blocks[size_t(b)]);
    return moe.paged_group_bases_dev && moe.paged_group_experts == 1 && rounds_read_tables(m, moe);
  });
}

// The most slots expert_cache_mb leaves a layer: its share of the bytes, by every layer with tables.
int64_t most_slots(const flyx_bmodel* m, const ExpertCacheState& c, const ExpertCacheLayer& l) {
  if (m->opt.expert_cache_mb <= 0) return INT32_MAX;
  int64_t cached_layers = 0;
  for (const ExpertCacheLayer& x : c.layers) cached_layers += x.tables.head != nullptr;
  return std::min<int64_t>(INT32_MAX, (int64_t(m->opt.expert_cache_mb) << 20) / cached_layers / int64_t(l.tables.bytes));
}

// The slots the options leave a layer with `residents` experts on the device: all of them but expert_cache_static's
// part, the hottest, which keeps its place, within most_slots.
int64_t slots_left(const flyx_bmodel* m, const ExpertCacheState& c, const ExpertCacheLayer& l, int64_t residents) {
  return std::min(residents - residents * m->opt.expert_cache_static / 100, most_slots(m, c, l));
}

// Whether the options leave a layer top-k slots at the most residents it can have (all of its experts but one).
bool slots_can_serve(const flyx_bmodel* m, const ExpertCacheState& c, const ExpertCacheLayer& l, const ExpertLayer& el) {
  return slots_left(m, c, l, int64_t(el.n_experts) - 1) >= std::max(1, el.top_k);
}

}  // namespace

ExpertCacheState::~ExpertCacheState() {
  if (turn) (void)cudaEventDestroy(turn);
}

void alloc_expert_cache(flyx_bmodel* m, PagedWeightsState& st) {
  ExpertCacheState& c = st.expert_cache;
  if (!m || st.from_test || m->opt.expert_cache_mb == 0 || c.device) return;
  c.layers.resize(st.expert_layers.size());
  size_t lists = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ExpertLayer& el = st.expert_layers[li];
    if (!swappable(el)) continue;
    c.layers[li].image_at = c.image_bytes;
    c.image_bytes += image_of(nullptr, el.n_experts).bytes;
    lists += copy_list_bytes(el.n_experts);
  }
  if (!c.image_bytes) return;
  c.host = m->host_pinned<uint8_t>(c.image_bytes);
  c.places = m->host_pinned<const uint8_t*>(c.layers.size() * kExpertCacheExperts);
  std::memset(c.host, 0, c.image_bytes);
  CK(create_event_flags(&c.turn, cudaEventDisableTiming));
  uint8_t* const device = m->alloc<uint8_t>(c.image_bytes + lists);
  uint8_t* list = device + c.image_bytes;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ExpertLayer& el = st.expert_layers[li];
    if (!swappable(el)) continue;
    ExpertCacheLayer& l = c.layers[li];
    const Image im = image_of(device + l.image_at, el.n_experts);
    l.tables.head = im.head;
    l.tables.slot_expert = im.slot_expert;
    l.tables.slot_used = im.slot_used;
    l.tables.slot_base = im.slot_base;
    l.tables.expert_slot = im.expert_slot;
    l.tables.expert_bonus = im.expert_bonus;
    l.tables.copies = reinterpret_cast<int32_t*>(list);
    l.tables.copy = reinterpret_cast<ExpertCacheCopy*>(list + aligned(sizeof(int32_t)));
    list += copy_list_bytes(el.n_experts);
    l.tables.bases = el.dev_bases;
    l.tables.hosts = el.dev_hosts;
    l.tables.resident = el.dev_resident;
    l.tables.experts = el.n_experts;
    l.tables.bytes = el.groups.front().slab_bytes;
    l.prompt_seen.assign(size_t(el.n_experts), 0);
  }
  c.device = device;
}

bool seed_expert_cache_layer(flyx_bmodel* m, PagedWeightsState& st, size_t li,
                             const std::vector<const uint8_t*>& bases, const std::vector<uint8_t>& resident,
                             bool cold) {
  ExpertCacheState& c = st.expert_cache;
  if (li >= c.layers.size() || !c.layers[li].tables.head) return false;
  ExpertCacheLayer& l = c.layers[li];
  const ExpertLayer& el = st.expert_layers[li];
  const int E = el.n_experts;
  const Image im = image_of(c.host + l.image_at, E);

  std::vector<int> order;  // the residents
  for (int e = 0; e < E; ++e) {
    const int tid = el.groups[size_t(e)].tid;
    const ObjectRecord& rec = m->paged->objects().get(tid);
    // Every copy in host memory is one the GPU reads there.  A resident may have none, or lose its own with this bind
    // (ResidentWeights::release_hosts).
    const bool alone = resident[size_t(e)] && (!rec.has_host_backing() ||
                                               (rec.release_host_on_move && !m->paged->is_dual_copy_host(tid)));
    cold &= alone || (rec.is_host_gpu_accessible() && rec.host_range_valid(0, rec.logical_bytes));
    if (resident[size_t(e)]) order.push_back(e);
  }
  const int64_t slots = slots_left(m, c, l, int64_t(order.size()));
  if (!cold || int(order.size()) >= E || slots < std::max(1, el.top_k) || !layer_takes_cache(m, el)) {
    *im.head = {};  // (no order to keep: the next plan with a cache starts from the prompt's routes)
    return false;
  }

  // How lately each expert was routed to, hottest first: the prompt's own routes (read once a bind, for the first
  // layer that takes the cache), then the last sync's order, then the routing prior.
  if (!st.hist_cached_for_gather) {
    st.hist_cached_for_gather = fetch_route_histograms(st);
    ++c.route_reads;
  }
  const uint32_t* prompt = nullptr;
  if (st.hist_cached_for_gather && st.host_hist_pinned.data && li < st.hist_offsets.size() && el.route_histogram)
    prompt = st.host_hist_pinned.data + st.hist_offsets[li];
  std::vector<uint32_t> routed(size_t(E), 0), used(size_t(E), 0);
  for (int e = 0; prompt && e < E; ++e) {
    routed[size_t(e)] = prompt[e] - l.prompt_seen[size_t(e)];
    l.prompt_seen[size_t(e)] = prompt[e];
  }
  for (int s = 0; s < im.head->slots; ++s)
    if (const int e = im.slot_expert[s]; e >= 0 && e < E) used[size_t(e)] = im.slot_used[s];
  const bool prior = int(el.prior_scores.size()) == E;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    if (routed[size_t(a)] != routed[size_t(b)]) return routed[size_t(a)] > routed[size_t(b)];
    if (used[size_t(a)] != used[size_t(b)]) return used[size_t(a)] > used[size_t(b)];
    return prior && el.prior_scores[size_t(a)] > el.prior_scores[size_t(b)];
  });

  ExpertCacheHead head;
  head.slots = int(slots);
  head.tick = uint32_t(slots);
  *im.head = head;
  l.seen = head;
  l.slot_tid.assign(size_t(slots), -1);
  for (int e = 0; e < E; ++e) {
    im.expert_slot[e] = resident[size_t(e)] ? kExpertCachePinned : kExpertCacheHost;
    im.slot_expert[e] = -1;
    im.slot_used[e] = 0;
    im.slot_base[e] = nullptr;
    im.expert_bonus[e] = 0;
  }
  if (prior && m->opt.expert_cache_prior > 0) {
    const double top = *std::max_element(el.prior_scores.begin(), el.prior_scores.end());
    for (int e = 0; top > 0 && e < E; ++e)
      im.expert_bonus[e] = uint32_t(double(m->opt.expert_cache_prior) * el.prior_scores[size_t(e)] / top);
  }
  for (int s = 0; s < int(slots); ++s) {
    const int e = order[order.size() - size_t(slots) + size_t(s)];  // hottest first
    im.expert_slot[e] = s;
    im.slot_expert[s] = e;
    im.slot_used[s] = uint32_t(slots) - uint32_t(s);
    im.slot_base[s] = const_cast<uint8_t*>(bases[size_t(e)]);
    l.slot_tid[size_t(s)] = el.groups[size_t(e)].tid;
  }
  l.live = true;
  ++c.live_layers;
  c.live_slots += size_t(slots);
  c.slot_bytes += size_t(slots) * l.tables.bytes;
  return true;
}

bool expert_cache_live(const PagedWeightsState& st, size_t li) {
  return li < st.expert_cache.layers.size() && st.expert_cache.layers[li].live;
}

bool upload_expert_cache(flyx_bmodel* m, PagedWeightsState& st) {
  ExpertCacheState& c = st.expert_cache;
  if (!c.live_layers) return false;
  (void)m->paged->lanes().h2d(
      [&](cudaStream_t s) { copy_on_stream(c.device, c.host, c.image_bytes, cudaMemcpyHostToDevice, s); });
  return true;
}

void retire_expert_cache(PagedWeightsState& st) noexcept {
  ExpertCacheState& c = st.expert_cache;
  for (ExpertCacheLayer& l : c.layers) l.live = false;
  c.live_layers = 0;
  c.live_slots = c.slot_bytes = 0;
  c.moves.clear();
}

bool expert_cache_dirty(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->expert_cache.dirty;
}

namespace {

// The layer's objects in the host places the rounds left its experts at (`at`, by expert: null, on the device alone).
void take_host_places(ObjectTable& tbl, ExpertLayer& el, const uint8_t* const* at) {
  const auto place = [&](int tid) { return dense_host_ptr(tbl.get(tid), /*from_test=*/false); };
  std::unordered_map<const uint8_t*, int> holder;  // a place's object
  for (const ExpertGroupEntry& ge : el.groups)
    if (const uint8_t* p = place(ge.tid)) holder[p] = ge.tid;
  for (int e = 0; e < el.n_experts; ++e) {
    const int tid = el.groups[size_t(e)].tid;
    const uint8_t* const had = place(tid);
    if (!at[e] || at[e] == had) continue;
    const int other = holder.at(at[e]);
    tbl.exchange_host_places(tid, other);
    holder[at[e]] = tid;
    if (had) holder[had] = other;
  }
  for (int e = 0; e < el.n_experts; ++e) {
    ExpertGroupEntry& ge = el.groups[size_t(e)];
    refresh_expert_group_host(ge, tbl.get(ge.tid), /*from_test=*/false);
    if (ge.host_ptr != at[e]) throw std::logic_error("expert cache: a host place of two experts");
    el.last_hosts[size_t(e)] = at[e];
  }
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
    copy_on_stream(c.host, c.device, c.image_bytes, cudaMemcpyDeviceToHost, s);
    for (size_t li = 0; li < c.layers.size(); ++li)
      if (c.layers[li].live)
        copy_on_stream(c.places + li * kExpertCacheExperts, c.layers[li].tables.hosts,
                       size_t(st.expert_layers[li].n_experts) * sizeof(const uint8_t*), cudaMemcpyDeviceToHost, s);
  });
  rt.lanes().sync(FenceStream::kD2H);
  ObjectTable& tbl = rt.objects();
  for (size_t li = 0; li < c.layers.size(); ++li) {
    ExpertCacheLayer& l = c.layers[li];
    if (!l.live) continue;
    ExpertLayer& el = st.expert_layers[li];
    const Image im = image_of(c.host + l.image_at, el.n_experts);
    c.rounds += im.head->tick - l.seen.tick;
    c.pinned += im.head->pinned - l.seen.pinned;
    c.hits += im.head->hits - l.seen.hits;
    c.fills += im.head->fills - l.seen.fills;
    c.mapped += im.head->mapped - l.seen.mapped;
    l.seen = *im.head;
    // A slot at a time, the object at its pool bytes takes the name of the expert in them, and that expert's old object
    // the name it had.  Slots hold different experts, so an exchange undoes none before it.
    for (size_t slot = 0; slot < l.slot_tid.size(); ++slot) {
      const int in = im.slot_expert[slot], tid = l.slot_tid[slot];
      if (in < 0 || in >= el.n_experts) throw std::logic_error("expert cache: a slot without an expert");
      const int out = int(tbl.get(tid).expert_first), in_tid = el.groups[size_t(in)].tid;
      if (in_tid == tid) continue;
      const flyx_expert_move move{tbl.get(tid).key, tbl.get(in_tid).key};
      tbl.exchange_names(tid, in_tid);
      std::swap(el.groups[size_t(in)].tid, el.groups[size_t(out)].tid);
      c.moves.push_back(move);
    }
    take_host_places(tbl, el, c.places + li * kExpertCacheExperts);
    for (int e = 0; e < el.n_experts; ++e) {
      const int slot = im.expert_slot[e];
      if (slot == kExpertCachePinned) continue;
      el.last_bases[size_t(e)] = slot >= 0 ? im.slot_base[slot] : el.last_hosts[size_t(e)];
      el.last_resident[size_t(e)] = slot >= 0;
    }
    el.baseline_bases = el.last_bases;
  }
  c.dirty = false;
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
  out->enabled = m->opt.expert_cache_mb != 0 &&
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
  out->pinned = c.pinned;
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
    if (!l.tables.head || !layer_takes_cache(m, el) || !slots_can_serve(m, c, l, el)) continue;
    if (*n < capacity)
      out[*n] = {el.physical_layer, int32_t(most_slots(m, c, l)), m->opt.expert_cache_static, l.live ? 1 : 0};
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
    if (!(live_only ? l.live : l.tables.head && layer_takes_cache(m, el) && slots_can_serve(m, c, l, el))) continue;
    const bool drafter = st.drafter_expert_layer >= 0 && el.physical_layer == st.drafter_expert_layer;
    const size_t launches = drafter ? size_t(std::max(mtp_steps, 0)) : 1;
    for (int b : el.moe_blocks) {
      n.blocks += launches;
      if (std::get<MoeBlock>(m->blocks[size_t(b)]).latent > 0) n.beside += launches;
    }
  }
  return n;
}

ExpertCacheTurn::ExpertCacheTurn(flyx_bmodel* m, cudaStream_t st) {
  if (!m || !m->paged_weights || !m->paged_weights->expert_cache.live_layers) return;
  ExpertCacheState& c = m->paged_weights->expert_cache;
  lock_ = std::unique_lock<std::mutex>(c.mu);
  // The last turn's end, on its own stream (a stream since gone, or none yet: nothing to wait for).
  if (c.last != st) CK(cudaStreamWaitEvent(st, c.turn, 0));
  c.last = st;
  c.dirty = true;
  c_ = &c;
  st_ = st;
}

ExpertCacheTurn::~ExpertCacheTurn() {
  if (!c_) return;
  // This turn's end, for the next one.  (It fails only where the device did, which every later call reports; a
  // destructor does not throw.)
  if (cudaEventRecord(c_->turn, st_) != cudaSuccess) (void)cudaGetLastError();
}

void leave_expert_cache(flyx_bmodel* m, cudaStream_t st) noexcept {
  if (!m || !m->paged_weights) return;
  ExpertCacheState& c = m->paged_weights->expert_cache;
  std::lock_guard<std::mutex> lock(c.mu);
  if (c.last == st) c.last = nullptr;  // (its last turn recorded its end)
}

}  // namespace flyx::cuda::paged
