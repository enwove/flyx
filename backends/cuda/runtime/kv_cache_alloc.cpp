// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/kv_cache_alloc.h"

#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/demand_slots.h"
#include "backends/cuda/runtime/kv_cache_rules.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/kv_slot_policy.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"
#include "backends/cuda/runtime/window_ring.h"
#include "core/interfaces/drafter_kv.h"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <variant>

namespace flyx::cuda {

namespace {

// What the caches of a session share while they are made.
struct SharedKv {
  explicit SharedKv(const flyx_bmodel* m) : visits(target_kv_visits(m)) {}

  const TargetKvVisits visits;
  std::map<size_t, int> tiered_of_row;  // caches in tiers so far, by bytes a position: their stagings alternate
  int layer = 0;                        // caches in tiers with a copy so far (KvTierPlan's layers)
  int hosted_copies = 0;                // of them, copies in host memory behind a staging
  int qsa_encoded_k_row = 0, qsa_encoded_v_row = 0;  // the widest rows packed on their way to a QSA layer's home
};

// One cache of the state table, stage by stage in the order its memory is taken.
class KvCacheBuilder {
 public:
  KvCacheBuilder(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan, SharedKv& shared)
      : m_(m), s_(s), plan_(plan), shared_(shared), index_(int(s->kv.size())), k_(m->states.kv[size_t(index_)]),
        mtp_(mtp_part(m, s, size_t(index_))), device_positions_(plan.device_positions[size_t(index_)]),
        visit_(shared.visits.of(size_t(index_), plan.target_ord[size_t(index_)])), positions_(s->cap) {}

  void build() {
    choose_ring();
    take_manifest_ring();
    if (b_.swa_ring) bound_by_ring();
    shape_qsa();
    describe();
    bind_slots();
    if (planes_.bound) {
      take_slots();
    } else if (tiered_cache(m_, k_)) {
      alloc_tiers();
    } else {
      alloc_whole();
    }
    b_.nkv = k_.nkv;
    if (k_.scaled()) alloc_scales();
    if (qsa_) alloc_qsa_home();
    if (mtp_.copy) {
      alloc_mtp_copy();
    } else if (mtp_.on) {
      alloc_mtp_window();
    }
    // Where it went (ABI 113): the slots' planes, a QSA layer's host store, tiers (a view past the device's part, the
    // dry build's too), else the arena.
    s_->kv_home.push_back(
        int8_t(paged::kv_home(s_->paged_kv_mode, planes_.bound, slot_eligible_, qsa_, b_.vk != nullptr)));
    s_->kv.push_back(b_);
  }

 private:
  void take_ring(int slots) {
    b_.ring = positions_ = slots;
  }

  // The ring of a cache whose rows read a window: swa_ring_slots', where it has fewer slots than positions.
  void take_window_ring() {
    if (const int ring = swa_ring_slots(m_, s_, size_t(index_))) {
      b_.swa_ring = true;
      take_ring(ring);
    }
  }

  void choose_ring() {
    if (mtp_.on) {
      // The MTP layer's cache at long contexts (mtp_part): its draft steps attend to its first sink positions and its
      // last window (and to every position through a copy, mtp.copy), which a ring of slots holds as a sliding-window
      // layer's does: its sink and window copied with every checkpoint, since later positions overwrite the window a
      // restore, a snapshot or a rewind goes back to.
      b_.window = mtp_.window;
      b_.sink = mtp_.sink;
      b_.lags = true;
      take_window_ring();  // option mtp_ring
    } else if (k_.window > 0) {
      take_window_ring();  // the target's and DSpark's: the window plus one prefill chunk or rollback span
    } else if (const DFlashBlock* dflash = dflash_window()) {
      take_dflash_ring(*dflash);
    } else if (long_dspark_layer()) {
      // A DSpark Full-attention layer at long contexts keeps a sliding ring, as mtp_window does for MTP: the exact full
      // context for shorter ones, bounded device memory at long ones.
      b_.window = m_->opt.kernels.mtp_window;
      take_window_ring();  // option mtp_ring
    }
  }

  // The DFlash2 block whose context K/V this cache is, where it reads a window.
  const DFlashBlock* dflash_window() const {
    const int at = m_->drafters.dflash_block();
    if (at < 0) return nullptr;
    const auto& d = block<DFlashBlock>(m_, at);
    return d.kv == index_ && d.window > 0 ? &d : nullptr;
  }

  // Sliding-window DFlash2 context K/V: a draft block at position p attends to [p - window + 1, p + B), while a prefill
  // pass writes up to s->rows_cap rows in parallel and rewinds may step back across FLYX_ROUND_SLOTS rounds of up to
  // wide_rows rows.  Keep at least window + extra slots so parallel prefill writes, mid-pass checkpoints, rejected
  // rows, and rewinds never clobber live window keys (dflash_ring_slots); older positions s->dring says are gone.
  void take_dflash_ring(const DFlashBlock& d) {
    const int ring = dflash_ring_slots(m_->opt.kernels.dflash_ring, d.window, d.block, s_->rows_cap, m_->wide_rows,
                                       s_->cap);
    if (ring <= 0) return;
    take_ring(ring);
    s_->dring.init(ring, d.window);
    // Only the window, independent of the prefill width, reply length and number of checkpoints.
    // Charge it to the session's pageable host budget, with no additional pinned allocation.
    if (!s_->capture_only) {
      const size_t rows = size_mul(k_.layers, d.window);
      const size_t data = size_mul(rows, kv_row_bytes(k_));
      const size_t scales = k_.scaled() ? size_mul(rows, size_mul(k_.nkv, sizeof(float))) : 0;
      s_->draft_replay = static_cast<uint8_t*>(s_->pageable_alloc_raw(size_mul(2, size_add(data, scales))));
    }
    s_->ring_snap_cap = std::min(s_->ring_snap_cap, std::max(s_->rows_cap, ring - d.window - d.block));
  }

  bool long_dspark_layer() const {
    const int window = m_->opt.kernels.mtp_window;
    if (!m_->drafters.has(DrafterKind::kDSpark) || !k_.draft || k_.layers != 1 || window <= 0 ||
        (long long)s_->cap <= 8ll * window)
      return false;
    const auto& ds = block<DSparkBlock>(m_, m_->drafters.block_of(DrafterKind::kDSpark));
    for (int j = 0; j < ds.layers(); ++j)
      if (block<DSparkLayer>(m_, ds.first_layer + j).kv == index_) return true;
    return false;
  }

  // Class 2 (paged K/V), a LIVE quote: a bound window cache's ring is the manifest's slot count (bind_kv.h
  // paged_kv_slots), not swa_ring_slots' sequence-width formula — the width varies with the widest permanent plan
  // lowered before this sequence existed, and the walk maps the manifest's ring. Slots at or past this sequence's cap
  // stay linear (a slot a position).  An OWNER session's ring is swa_ring_slots' (its manifests' own); a sequence that
  // binds no slots keeps its own (live_manifest_ring).
  void take_manifest_ring() {
    const int64_t slots = live_manifest_ring(m_, s_, size_t(index_), visit_);
    if (slots <= 0) return;
    b_.swa_ring = slots < s_->cap;
    b_.ring = b_.swa_ring ? int(slots) : 0;
    positions_ = b_.swa_ring ? int(slots) : s_->cap;
  }

  void bound_by_ring() {
    const int window = ring_window(b_, k_);
    // A checkpoint copies this ring's sink and window later (flyx_seq::ckp_late), while the launches after it
    // write its other slots: window_ring_room rows.  Not the MTP layer's, whose draft steps write inside that window.
    if (!b_.lags) {
      const int room = window_ring_room(b_.ring, b_.sink, window);
      s_->ckp_room = s_->ckp_room < 0 ? room : std::min(s_->ckp_room, room);
    }
    s_->ring_snap_cap = std::min(s_->ring_snap_cap, std::max(s_->rows_cap, b_.ring - window - b_.sink));
    // A temporary plan's passes (a prefill loan's) run as one only as far as the ring holds past the window, unless
    // the plan's pass ring takes the cache's wider passes (window_pass_ring): then as wide as the plan's buffers.
    if (!attn_window_ring(m_, index_)) return;
    const auto& rings = m_->need.pass_rings;
    const bool pass_ring =
        b_.sink == 0 && std::any_of(rings.begin(), rings.end(), [&](const PassRingCache& c) { return c.kv == index_; });
    s_->max_pass_rows = int(std::min<int64_t>(
        s_->max_pass_rows, window_ring_pass_rows(b_.ring, b_.sink, window, s_->rows_cap, pass_ring)));
  }

  // A QSA layer's K/V in host memory: on the device the positions below sink (every position a row that keeps all
  // its groups reads, the prompt's dense rows among them), the cache's slots (at least the most groups a tile reads:
  // one is always free), and the ring: the window before a pass, its rows, and a group.
  void shape_qsa() {
    const QsaShape shape = k_.sparse ? qsa_shape(m_, index_) : QsaShape{};
    qsa_ = !qsa_uses_paged(m_, s_, index_, visit_) && qsa_hosted(m_, s_, shape, device_positions_);
    if (!qsa_) return;
    QsaCache& c = b_.qsa;
    c.group = shape.group;
    c.keep = shape.keep;
    c.sink = kv_storage::qsa_sink(shape.group, shape.keep);
    c.host_store = qsa_store_resolve(m_->opt.qsa_host_store, k_.hd, k_.fmt);
    if (k_.nvfp4() && c.host_store != kQsaStoreExact)
      throw std::runtime_error("qsa_host_store other than auto/exact is not supported with --kv nvfp4 "
                               "(NVFP4 K/V is already 4-bit packed in host memory)");
    if (c.host_store && (k_.hd < 32 || k_.hd > 256 || (k_.hd & (k_.hd - 1)) != 0))
      throw std::runtime_error("qsa_host_store: power-of-two head dims 32 to 256");
    c.exact_window = c.host_store ? shape.keep * shape.group : 0;
    // The ring: the most rows a pass writes and two groups (the one before the pass's first position, and one the rows
    // of a round before it may have reached past it); in a round it holds the positions before the round that a prompt
    // pass's rows would take.
    const int rows = std::max(
        {s_->rows_cap, FLYX_ROUND_SLOTS * m_->wide_rows, m_->wide_rows, FLYX_MAX_ROWS, m_->drafters.tree_slots()});
    c.tail = (rows + c.exact_window + 3 * shape.group - 1) / shape.group * shape.group;
    // A pass of more rows than rows_cap would write past the ring's tail: a temporary plan's passes (a prefill
    // loan's) run as one only up to it here.
    s_->max_pass_rows = std::min(s_->max_pass_rows, s_->rows_cap);
    c.wide_rows = std::max(m_->wide_rows, FLYX_MAX_ROWS);
    c.window = m_->opt.qsa_window;
    // The slots: the cells the layout gives the device past sink and the ring (the fits size them as positions on the
    // device), never fewer than a row keeps (a tile's groups past them come into the session's spill cells), nor more
    // than the context's groups; qsa_slots=N instead (ablation).
    const long long given = device_positions_ >= 0 && device_positions_ < s_->max_ctx
                                ? ((long long)device_positions_ - c.sink - c.tail) / shape.group
                                : 0;
    c.slots = m_->opt.qsa_slots > 0 ? m_->opt.qsa_slots : int(std::min<long long>(given, s_->cap / shape.group + 1));
    c.slots = std::max(c.slots, shape.keep);
    c.protect = m_->opt.qsa_protect;
    c.nkv = k_.nkv;
    c.row = int(kv_row_bytes(k_));
    c.host_k_row = qsa_host_k_row(c.host_store, k_.nkv, k_.hd, k_.fmt);
    c.host_v_row = qsa_host_v_row(c.host_store, k_.nkv, k_.hd, k_.fmt);
    positions_ = b_.qsa_cells();
  }

  void describe() {
    b_.layer_slots = size_t(positions_);
    b_.layers = k_.layers;
    if (k_.draft) b_.lead_rows = interfaces::drafter_kv_lead_rows(m_->wide_rows);  // runner.cpp round_end
    b_.fmt = k_.fmt;
    b_.row = kv_row_bytes(k_);
    // A drafter's cache takes its draft tree's nodes past the round's rows (EAGLE-4's, at P->position - 1 + node:
    // eagle4_draft_tree): its demand planes map tree_slots() slots past a round's end, as s->cap keeps them past the
    // context.
    tree_pad_ = k_.draft ? m_->drafters.tree_slots() : 0;
  }

  // Class 2 (paged K/V): a target visit's planes, and a drafter cache's, are ObjectTable objects (bind_kv.h); the
  // cache's pointers are their fixed VAs and the walk's lists map them per step. A cache the manifest does not
  // cover (an MTP layer's, a QSA cache's cells, a strata copy's host tiers) keeps its allocation.
  // OWNER (ABI 113): the planes in the session's own layout, `positions` (s->cap, or swa_ring_slots' ring) the slots
  // every manifest of its requests declares, whatever the record states now: dry and real builds bind one layout,
  // and a longer owner after a shorter one binds the VA its key reserved (bind_kv.h own_layout).
  void bind_slots() {
    const bool own_layout = s_->paged_kv_mode == FLYX_PAGED_KV_OWNER;
    const bool drafter_planes = k_.drafter >= 0;
    // The one rule whether the cache binds the slots' planes, which seq_kv_geometry reports (kv_home).  A target cache
    // binds its visit's.  A drafter cache binds its drafter's planes, the cache's layers stacked in each, where the
    // model tree declares them (KvSpec::drafter) and they hold it as its kernels lay it out: an OWNER session's,
    // matching the format the model tree declares for that drafter (so draft_kv=16 or an unsupported-shape binary16
    // fallback keeps it in the session arena with no layout disagreement), a slot a position (no ring) and no draft
    // tree's nodes past the positions (tree_pad).
    slot_eligible_ = s_->allow_paged_kv &&
                     (drafter_planes ? own_layout && k_.fmt == drafter_tree_format() && b_.ring == 0 && tree_pad_ == 0
                                     : target_takes_slots());
    if (!slot_eligible_) return;
    const size_t scale_row = k_.scaled() ? size_t(k_.nkv) * sizeof(float) : 0;
    planes_ = drafter_planes ? paged::paged_drafter_kv_planes(m_, k_.drafter, int64_t(k_.layers) * positions_, b_.row,
                                                              k_.scaled(), scale_row, s_->session_id)
                             : paged::paged_kv_planes(m_, visit_, positions_, b_.row, k_.scaled(), scale_row,
                                                      b_.swa_ring, own_layout, s_->session_id);
  }

  // The format the model tree declares for a drafter's K/V: the target's for DFlash2 / DSpine, binary16 for DSpark.
  kv_storage::KvFormat drafter_tree_format() const {
    for (const Block& blk : m_->blocks)
      if (const auto* d = std::get_if<DFlashBlock>(&blk); d && d->kv == index_) return m_->kv_format;
    return kv_storage::KvFormat::binary16;
  }

  bool target_takes_slots() const {
    if (qsa_ || mtp_.on || k_.draft || k_.layers != 1) return false;
    return !(tiered_cache(m_, k_) && (plan_.strata || host_part()));
  }

  bool host_part() const { return device_positions_ >= 0 && device_positions_ < s_->cap; }

  void take_slots() {
    const bool own_layout = s_->paged_kv_mode == FLYX_PAGED_KV_OWNER;
    b_.k = planes_.k;
    b_.v = planes_.v;
    b_.paged_visit = visit_;
    b_.paged_read_visits = shared_.visits.readers[size_t(index_)];
    if (k_.drafter >= 0) b_.paged_drafter = k_.drafter;
    b_.paged_k_id = planes_.k_id;
    b_.paged_v_id = planes_.v_id;
    b_.paged_k_scale_off = planes_.k_scale_off;
    b_.paged_v_scale_off = planes_.v_scale_off;
    b_.paged_kv_hd = k_.hd;
    b_.device_positions = positions_;
    b_.cap = s_->cap;
    if (plan_.paged_draft && !k_.draft && k_.window == 0) {
      const paged::PagedKvDraft draft =
          paged::paged_kv_draft(m_, visit_, s_->cap, k_.nkv, k_.hd, 2, own_layout, s_->session_id);
      if (draft.bound) {
        b_.paged_draft_id = draft.id;
        b_.paged_draft_vq_off = draft.vq_off;
        b_.paged_draft_kqs_off = draft.kqs_off;
        b_.paged_draft_vqs_off = draft.vqs_off;
        b_.bits = 2;
        b_.words = draft.words;
        b_.grid = m_->opt.kernels.strata_grid;
      }
    }
    count_slots(b_.row);
  }

  // The paged pool owns these bytes; seq_size still prices the cache whole.
  void count_slots(size_t row) {
    if (!s_->dry) return;
    const size_t plane = size_t(k_.layers) * size_t(positions_) * row;
    s_->dry_bytes = size_add(s_->dry_bytes, checkpoint_align(plane));
    s_->dry_bytes = size_add(s_->dry_bytes, checkpoint_align(plane));
  }

  // In tiers where the layout says so; wholly on the device it takes plain memory (tiered_alloc).
  void alloc_tiers() {
    const int parity = m_->opt.kernels.stage_ahead ? shared_.tiered_of_row[b_.row]++ % 2 : 0;
    const int scale_floats = k_.scaled() ? k_.nkv : 0;  // the scales go where the positions go
    const bool pageable = plan_.keeps_copies() && host_part() && plan_.spills(shared_.layer);
    if (pageable)
      s_->max_pass_rows = std::min(s_->max_pass_rows, std::max(s_->rows_cap, plan_.spill_ring_rows - 64));
    const size_t counted = s_->dry_pageable_bytes;
    const size_t allocated = s_->pageable_allocs.size();
    const flyx_seq::Tiered k = s_->tiered_alloc(s_->cap, b_.row, 0, parity, scale_floats, pageable,
                                                plan_.spill_ring_rows, plan_.may_spill, device_positions_);
    const flyx_seq::Tiered v = s_->tiered_alloc(s_->cap, b_.row, 1, parity, scale_floats, pageable,
                                                plan_.spill_ring_rows, plan_.may_spill, device_positions_);
    b_.k = k.at;
    b_.vk = k.view;
    b_.v = v.at;
    b_.vv = v.view;
    b_.device_positions = std::min(k.device_rows, v.device_rows);
    b_.stage_rows = std::min(k.stage_rows, v.stage_rows);
    b_.vks = k.scales;
    b_.vvs = v.scales;
    b_.slot = k.slot;
    b_.cap = s_->cap;
    if (pageable && b_.vk) {
      b_.pageable = true;
      b_.k_page = k.page;
      b_.v_page = v.page;
      b_.page_ring_base = k.page_ring_base;
      b_.page_ring = k.page_ring;
      b_.page_safe = plan_.spill_ring_safe;
      s_->page_layers.push_back(index_);
      check_pageable_home(counted, allocated);
    }
    if (plan_.keeps_copies()) alloc_copy(plan_.copy_hosted[size_t(shared_.layer++)] != 0);
  }

  // Shadow accounting of a pageable home (reconcile_home_bytes): its planes as allocated since, dry or live.
  void check_pageable_home(size_t counted, size_t allocated) const {
    size_t planes = s_->dry_pageable_bytes - counted;
    for (size_t i = allocated; !s_->dry && i < s_->pageable_allocs.size(); ++i)
      planes += s_->pageable_allocs[i].second;
    paged::reconcile_home_bytes(paged::strata_page_home(b_), paged::HomeAllocated{planes, paged::kUnknownBytes},
                                m_->verbose, "Strata pageable home");
  }

  // The low-bit copy strata attention reads.
  void alloc_copy(bool hosted) {
    b_.bits = s_->kv_bits;
    b_.grid = m_->opt.kernels.strata_grid;
    b_.words = kv_storage::hosted_copy_words(strata_words(k_.hd, b_.bits), k_.hd, b_.bits,
                                             m_->opt.strata_compact && b_.vk && hosted && m_->opt.kernels.strata_mma);
    const size_t codes = size_t(strata_positions(s_->cap)) * k_.nkv * b_.words;  // whole tiles (0071)
    if (b_.vk) {  // with a staging: in the pool the stagings share (homes set by pool_finish)
      b_.q_bytes = codes * sizeof(uint32_t);
      b_.q_group = size_t(k_.nkv) * 16 * b_.words * sizeof(uint32_t);
      if (hosted) {
        b_.copy_hosted = true;
        ++shared_.hosted_copies;
      } else {
        b_.copy_off = s_->copy_bytes;
        s_->copy_bytes += 2 * b_.q_span();
      }
    } else {  // on the device
      b_.kq = s_->alloc<uint32_t>(codes);
      b_.vq = s_->alloc<uint32_t>(codes);
      // Only RelAttn derives its eager 2-bit codes from the already-rounded cache. Preserve the codes of
      // other attention kinds, which can encode values before rounding.
      b_.rebuild_private_draft = plan_.can_page_draft && !s_->allow_paged_kv && !k_.draft && k_.layers == 1 &&
                                 !k_.window && !b_.ring && !b_.pageable && b_.bits == 2 && b_.paged_k_id < 0;
    }
    const size_t grids = size_t(s_->cap) * k_.nkv;
    if (b_.copy_hosted) {  // a copy in host memory keeps its grids there, staged with its codes
      b_.kqs = s_->host_alloc<__half2>(grids);
      b_.vqs = s_->host_alloc<__half2>(grids);
    } else {
      b_.kqs = s_->alloc<__half2>(grids);
      b_.vqs = s_->alloc<__half2>(grids);
    }
    alloc_hot_pairs();
  }

  // The pairs re-read lately from positions that are not on the device.
  void alloc_hot_pairs() {
    const int hot = m_->opt.kernels.strata_hot;
    if (!(k_.scaled() || b_.pageable) || hot <= 0 || b_.device_positions >= s_->cap) return;
    while ((1 << b_.hot_bits) < hot) ++b_.hot_bits;
    b_.hot_tags = size_t(k_.nkv) << b_.hot_bits;
    b_.hot_tag = s_->alloc<int32_t>(b_.hot_tags);
    b_.hot_claim = s_->alloc<int32_t>(b_.hot_tags);
    b_.hot = s_->alloc<uint8_t>(b_.hot_tags * 4 * size_t(kv_storage::row_bytes(1, k_.hd, k_.fmt)));
    if (k_.scaled()) b_.hot_scale = s_->alloc<float>(b_.hot_tags * 4);
  }

  // A slot a position of the whole context, one layer's: mapped as the context grows.
  bool grows() const {
    return k_.layers == 1 && positions_ == s_->cap && !b_.swa_ring && !b_.ring && !qsa_;
  }
  void* grown(size_t stride, const char* name) {
    return alloc_demand(m_, s_, {.stride = stride, .slots = positions_, .pad = tree_pad_, .name = name});
  }

  void alloc_whole() {
    if (grows()) {
      b_.k = grown(b_.row, "linear kv K");
      b_.v = grown(b_.row, "linear kv V");
      return;
    }
    const size_t plane = size_mul(size_mul(size_t(k_.layers), size_t(positions_)), b_.row);
    b_.k = s_->alloc<uint8_t>(plane);
    b_.v = s_->alloc<uint8_t>(plane);
  }

  void alloc_scales() {
    const size_t row = size_t(k_.nkv) * sizeof(float);
    if (b_.pageable) {  // [0, device_positions) and the tail ring on the device; the rest in pageable memory
      b_.ks = s_->alloc<float>(size_t(b_.page_ring) * k_.nkv);
      b_.vs = s_->alloc<float>(size_t(b_.page_ring) * k_.nkv);
      const size_t rest = size_t(s_->cap - b_.device_positions) * row;
      b_.ks_page = static_cast<float*>(s_->pageable_alloc_raw(rest));
      b_.vs_page = static_cast<float*>(s_->pageable_alloc_raw(rest));
    } else if (b_.vk) {  // in tiers: the device part's on the device, every position's in host memory
      const size_t device = size_t(std::max(1, b_.device_positions)) * k_.nkv;
      b_.ks = s_->alloc<float>(device);
      b_.vs = s_->alloc<float>(device);
      b_.ks_host = s_->host_alloc<float>(size_t(s_->cap) * k_.nkv);
      b_.vs_host = s_->host_alloc<float>(size_t(s_->cap) * k_.nkv);
    } else if (planes_.bound) {  // paged planes of their own (bind_kv.h)
      b_.ks = planes_.ks;
      b_.vs = planes_.vs;
      count_slots(row);
    } else if (grows()) {
      b_.ks = static_cast<float*>(grown(row, "linear kv K scales"));
      b_.vs = static_cast<float*>(grown(row, "linear kv V scales"));
    } else {
      b_.ks = s_->alloc<float>(size_t(k_.layers) * positions_ * k_.nkv);
      b_.vs = s_->alloc<float>(size_t(k_.layers) * positions_ * k_.nkv);
    }
  }

  // Every position in host memory, and the cache's bookkeeping (qsa_cache.cu).
  void alloc_qsa_home() {
    QsaCache& c = b_.qsa;
    // The parts the pinned budget's split counted (qsa_home_bytes: one count for both).
    const paged::QsaHomeBytes home = paged::qsa_home_bytes(s_->cap, c.host_k_row, c.host_v_row, k_.nkv, k_.scaled());
    // Shadow accounting (reconcile_home_bytes): what the parts took of the dry count or the host arena; a part the
    // arena could not hold leaves the live count unmeasured.
    const size_t taken_before = s_->dry ? s_->dry_host_bytes : s_->host_arena_off;
    const size_t outside_before = s_->host_allocs.size();
    c.host_k = s_->host_alloc<uint8_t>(home.k);
    c.host_v = s_->host_alloc<uint8_t>(home.v);
    if (home.scale_floats) {
      c.host_ks = s_->host_alloc<float>(home.scale_floats);
      c.host_vs = s_->host_alloc<float>(home.scale_floats);
    }
    const bool measured = s_->dry || (s_->host_arena && s_->host_allocs.size() == outside_before);
    const size_t taken = (s_->dry ? s_->dry_host_bytes : s_->host_arena_off) - taken_before;
    paged::reconcile_home_bytes(
        paged::qsa_exact_home(c, s_->cap),
        paged::HomeAllocated{measured ? taken : paged::kUnknownBytes, paged::kUnknownBytes}, m_->verbose, "QSA home");
    if (c.packed_host()) {
      if (!(c.host_store == kQsaStoreK8V4 && k_.fp8()))
        shared_.qsa_encoded_k_row = std::max(shared_.qsa_encoded_k_row, c.host_k_row);
      shared_.qsa_encoded_v_row = std::max(shared_.qsa_encoded_v_row, c.host_v_row);
    }
    const int groups = s_->cap / c.group + 1;
    c.map = s_->alloc<int>(size_t(groups));
    c.owner = s_->alloc<int>(size_t(c.slots));
    c.stamp = s_->alloc<int>(size_t(c.slots));
    c.misses = s_->alloc<int>(size_t(kQsaCacheTile) * c.keep);
    c.placed = s_->alloc<int>(size_t(kQsaCacheTile) * c.keep);
    c.ctl = s_->alloc<QsaCtl>(1);
    if (m_->opt.qsa_reuse) c.last = s_->alloc<int>(size_t(groups));
    // The session's spill cells, which every QSA layer's tiles take in turn: a tile's groups, its rows' keep.
    const size_t cells = size_t(kQsaCacheTile) * m_->need.index_keep * c.group;
    s_->qsa_spill_kv_bytes = std::max(s_->qsa_spill_kv_bytes, cells * size_t(c.row));
    if (k_.scaled())
      s_->qsa_spill_scale_bytes = std::max(s_->qsa_spill_scale_bytes, cells * size_t(k_.nkv) * sizeof(float));
    if (m_->opt.qsa_trace > 0) {
      c.trace_cap = m_->opt.qsa_trace;
      c.trace = s_->alloc<int>(size_t(c.trace_cap) * (c.keep + 1));
    }
    if (!s_->dry && !s_->capture_only) {
      qsa_init(c, groups, s_->st);
      if (!s_->qsa_side.st) create_side(&s_->qsa_side);
      if (!s_->qsa_lane.stream()) s_->qsa_lane.create(paged::QsaStageLayout::kSlots, /*high_priority=*/false);
    }
    s_->qsa_layers.push_back(index_);
  }

  // Every position's copy (strata's layout), read by strata attention.
  void alloc_mtp_copy() {
    const auto& a = block<AttnBlock>(m_, block<MtpBlock>(m_, m_->drafters.block_of(DrafterKind::kMtp)).attn);
    b_.bits = m_->opt.kernels.mtp_copy;
    b_.words = strata_words(k_.hd, b_.bits);
    b_.grid = m_->opt.kernels.strata_grid;
    const DemandPlane codes{.stride = size_t(32) * size_t(k_.nkv) * size_t(b_.words) * sizeof(uint32_t),
                            .slots = strata_positions(s_->cap) / 32,
                            .group = 32,
                            .pad = 1,
                            .zero = true};
    const DemandPlane grids{.stride = size_t(k_.nkv) * sizeof(__half2), .slots = s_->cap, .pad = 32, .zero = true};
    const auto plane = [&](DemandPlane p, const char* name) {
      p.name = name;
      return alloc_demand(m_, s_, p);
    };
    b_.kq = static_cast<uint32_t*>(plane(codes, "mtp strata K"));
    b_.vq = static_cast<uint32_t*>(plane(codes, "mtp strata V"));
    b_.kqs = static_cast<__half2*>(plane(grids, "mtp strata K scales"));
    b_.vqs = static_cast<__half2*>(plane(grids, "mtp strata V scales"));
    s_->drafter.step.P_window = s_->alloc<DevParams>(1);
    // the last `window` positions' pairs, and none other (the ring has no others)
    StrataScratch& st = s_->drafter.step.mtp_strata;
    st.how.denom = 1 << 20;
    st.how.least = 0;
    st.how.recent = b_.window;
    st.how.most = b_.window / 2;
    st.slices = kMtpStrataSlices;
    strata_scratch(m_, s_, st, 1, a.nh, a.nkv, a.hd);
  }

  // The positions the MTP draft step gathers.
  void alloc_mtp_window() {
    const size_t rows = size_add(b_.sink, b_.window);
    const size_t heads = size_mul(rows, k_.nkv);
    const size_t bytes = size_mul(rows, b_.row);
    KvRef w;
    w.k = s_->alloc<uint8_t>(bytes);
    w.v = s_->alloc<uint8_t>(bytes);
    w.ks = k_.scaled() ? s_->alloc<float>(heads) : nullptr;
    w.vs = k_.scaled() ? s_->alloc<float>(heads) : nullptr;
    w.fmt = k_.fmt;
    s_->drafter.step.mtp_window = w;
    s_->drafter.step.P_window = s_->alloc<DevParams>(1);
  }

  const flyx_bmodel* const m_;
  flyx_seq* const s_;
  const KvTierPlan& plan_;
  SharedKv& shared_;
  const int index_;  // in the state table and in s->kv
  const KvSpec& k_;
  const MtpPart mtp_;
  const int device_positions_;  // the layout's, not yet what tiered_alloc gives
  const int visit_;

  KvBuf b_;
  int positions_;     // slots on the device: the cap, a ring's, or a QSA layer's cells
  int tree_pad_ = 0;  // slots a draft tree writes past the positions
  bool qsa_ = false;  // a QSA layer's K/V in host memory (KvBuf::qsa)
  bool slot_eligible_ = false;
  paged::PagedKvPlanes planes_;
};

// The buffers that pack rows on their way to the QSA layers' homes.
void alloc_qsa_encoders(flyx_seq* s, const SharedKv& shared) {
  if (shared.qsa_encoded_k_row <= 0 && shared.qsa_encoded_v_row <= 0) return;
  s->qsa_enc_cap = std::min(std::max(s->rows_cap, 1), 2048);
  if (shared.qsa_encoded_k_row > 0)
    s->qsa_enc_k = s->alloc<uint8_t>(size_t(s->qsa_enc_cap) * size_t(shared.qsa_encoded_k_row));
  if (shared.qsa_encoded_v_row > 0)
    s->qsa_enc_v = s->alloc<uint8_t>(size_t(s->qsa_enc_cap) * size_t(shared.qsa_encoded_v_row));
}

// The scratch of a round's strata attention: the widest round plan's rows.
void alloc_copy_scratch(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan) {
  if (const StrataShape& paged = plan.paged_copies; paged.nh > 0) {  // allocated once a copy is active
    s->paged_strata_nh = paged.nh;
    s->paged_strata_nkv = paged.nkv;
    s->paged_strata_hd = paged.hd;
    s->paged_strata_g_hd = paged.g_hd;
  }
  if (!plan.keeps_copies()) return;
  s->strata.how = strata_selection(m, s->kv_bits);
  // Its log-sum-exps take rows x query heads x half the context in binary16 (403 MB at 1M positions for 16 rows of
  // 24 heads): no more rows than a lowered round has (flyx_seq::check_strata_rows refuses a wider one).
  s->strata_rows = std::clamp(m->round_rows, 1, FLYX_MAX_ROWS);
  const StrataShape& own = plan.session_copies;
  strata_scratch(m, s, s->strata, s->strata_rows, own.nh, own.nkv, own.hd, own.g_hd);
}

}  // namespace

void alloc_kv_caches(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan) {
  SharedKv shared(m);
  s->max_pass_rows = m->prefill_launch_rows;
  s->kv_home.clear();
  for (size_t i = 0; i < m->states.kv.size(); ++i) KvCacheBuilder(m, s, plan, shared).build();
  alloc_qsa_encoders(s, shared);
  if (shared.hosted_copies > 0) copy_ring_geometry(m, s);  // the copy ring: chunks of the scan's splits
  s->pool_finish();                                        // the stagings and the copies' device home
  s->forget_hot();
  s->create_stage_lane();  // the copies to those caches' stagings
  alloc_copy_scratch(m, s, plan);
}

}  // namespace flyx::cuda
