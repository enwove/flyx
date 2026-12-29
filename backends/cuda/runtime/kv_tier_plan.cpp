// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/kv_tier_plan.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/kv_cache_rules.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"
#include "backends/cuda/variants/attention_rows.h"
#include "flyx/gemm_tables.inc"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <variant>

namespace flyx::cuda {

namespace {

class KvTierPlanner {
 public:
  KvTierPlanner(const flyx_bmodel* m, flyx_seq* s) : m_(m), s_(s), kv_(m->states.kv) {}

  KvTierPlan plan() {
    split_caches();
    choose_copies();
    size_stagings();
    host_copies();
    size_spilling();
    round_device_parts();
    plan_.spilled = layers_to_spill();
    return std::move(plan_);
  }

 private:
  bool host_part(size_t i) const { return plan_.device_positions[i] >= 0 && plan_.device_positions[i] < s_->cap; }

  void split_caches() {
    int ord = 0;
    for (size_t i = 0; i < kv_.size(); ++i) {
      plan_.target_ord.push_back(kv_[i].draft ? -1 : ord++);
      plan_.device_positions.push_back(paged::cache_device_positions(
          s_->device_positions_per_cache, plan_.target_ord[i], s_->device_positions, s_->cap));
      tiered_.push_back(tiered_cache(m_, kv_[i]));
      any_host_part_ = any_host_part_ || (tiered_[i] && host_part(i));
      if (tiered_[i])
        plan_.head_bytes = std::max(plan_.head_bytes, size_t(kv_storage::row_bytes(1, kv_[i].hd, kv_[i].fmt)));
    }
  }

  // Strata attention reads the caches in tiers through a low-bit copy.  Where the table holds paged copies
  // (ObjectClass::kv_draft) and no cache has a host part, the paged runtime owns both the exact K/V and the 2-bit
  // copies.  An explicit strata method on attention other than RelAttn, whose k_attn_prep quantizes the float32 K/V
  // before they are rounded, keeps the session's own copies, so that caches on the device and in tiers give the same
  // codes and logits.
  void choose_copies() {
    const bool own_codes = std::any_of(m_->blocks.begin(), m_->blocks.end(), [&](const Block& b) {
      const auto* a = std::get_if<AttnBlock>(&b);
      return a && a->kv >= 0 && size_t(a->kv) < kv_.size() && tiered_[size_t(a->kv)];
    });
    const bool asked = s_->kv_method == FLYX_KV_STRATA;
    plan_.can_page_draft = paged::has_paged_kv_draft(m_) && !any_host_part_ &&
                           !(asked && (s_->kv_bits != 2 || own_codes)) && m_->opt.pageable_kv != PageableKvMode::on;
    plan_.paged_draft = s_->allow_paged_kv && plan_.can_page_draft;
    plan_.strata = asked && !plan_.paged_draft;
    for (const Block& b : m_->blocks) {
      if (const auto* a = std::get_if<AttnBlock>(&b)) {
        take_block(size_t(a->kv), a->nh, a->nkv, a->hd, a->sinks != nullptr, a->rope != nullptr);
      } else if (const auto* r = std::get_if<RelAttnBlock>(&b)) {
        take_block(size_t(r->kv), r->nh, r->nkv, r->hd, false, false);
      }
    }
  }

  // Counts an attention block's heads for the copies it reads.  The copies' kernels take no attention sinks, nor
  // proportional rotary, and only the shapes they are compiled for (strata_takes).
  void take_block(size_t kv, int nh, int nkv, int hd, bool sinks, bool own_rotary) {
    const KvSpec& k = kv_[kv];
    if (plan_.paged_draft && !k.draft && k.layers == 1 && k.window == 0 && !sinks && !own_rotary &&
        strata_supported(nh, nkv, hd, 2)) {
      plan_.paged_copies.take(nh, nkv, hd);
    }
    if (!plan_.strata || !tiered_[kv]) return;
    if (sinks) throw std::runtime_error("strata attention: its low-bit copy's kernels take no attention sinks");
    if (own_rotary)
      throw std::runtime_error("strata attention: its low-bit copy takes no attention block with proportional rotary");
    if (!strata_supported(nh, nkv, hd, s_->kv_bits))
      throw std::runtime_error("strata attention: not compiled for " + std::to_string(nh) + " query heads of " +
                               std::to_string(hd) + " over " + std::to_string(nkv) + " KV heads at " +
                               std::to_string(s_->kv_bits) + " bits" + more_shapes());
    plan_.session_copies.take(nh, nkv, hd);
  }

  // With strata attention a prefill reads the keys past its stagings a window at a time, on the tensor-core kernel (the
  // option attention=split keeps the stagings as large as the host parts).
  void size_stagings() {
    if (!plan_.keeps_copies() || m_->opt.kernels.attention == kAttnSplit) return;
    s_->stage_window = m_->opt.kernels.stage_window;
    s_->stage_reach =
        s_->strata_from > 0
            ? s_->strata_from + std::max(FLYX_ROUND_SLOTS * FLYX_MAX_ROWS, FLYX_MAX_ROWS + m_->wide_rows)
            : 0;
  }

  // Which copies lie in host memory: the layout's choice, or copy_host of them, spread evenly over the layers, so that
  // each one's staging fills while the layers since the one before run.
  void host_copies() {
    s_->copies = plan_.keeps_copies() ? int(std::count(tiered_.begin(), tiered_.end(), true)) : 0;
    const int hosted = std::min(s_->copy_host, s_->copies);
    const int edge = hosted_edge(hosted);
    int layer = 0;
    for (size_t i = 0; i < kv_.size() && s_->copies > 0; ++i) {
      if (!tiered_[i]) continue;
      const int at = layer++;
      bool host;
      if (!s_->copy_host_per_cache.empty()) {
        host = plan_.target_ord[i] >= 0 && s_->copy_host_per_cache[size_t(plan_.target_ord[i])] != 0;
      } else {
        host = at < edge || at >= s_->copies - edge ||
               kv_storage::hosted_copy_at(at - edge, s_->copies - 2 * edge, hosted - 2 * edge);
      }
      plan_.copy_hosted.push_back(host);
    }
  }

  // Two host copies can stage during the draft.  With enough consecutive host layers, placing the copies on the device
  // further inside the pass reduces the waits for the next transfer: so many host layers at each end.
  int hosted_edge(int hosted) const {
    if (!m_->drafters.has(DrafterKind::kMtp) || !m_->opt.stage_dma || !m_->opt.kernels.stage_ahead) return 0;
    for (const auto& rule : tables::kStrataPlacement) {
      if (rule.sku != m_->opt.kernels.tuning || rule.copies != s_->copies || rule.host != hosted ||
          rule.bits != s_->kv_bits || s_->max_ctx < rule.min_capacity)
        continue;
      bool measured = true;  // on caches like these
      for (size_t i = 0; i < kv_.size(); ++i)
        measured = measured && (!tiered_[i] || (kv_[i].fp8() && kv_[i].nkv == rule.nkv && kv_[i].hd == rule.hd));
      if (measured) return rule.edge_host;
    }
    return 0;
  }

  // Pinned and pageable host memory (Windows bounds the pinned by its non-local budget):
  //   always pinned: the low-bit copies (every round copies them by DMA), checkpoints, arenas, the gather's bounce
  //   pinned while the budget lasts: as many layers' K/V in tiers as fit
  //   pageable: the other layers', behind a device ring of their latest positions and a cache of hot pairs
  void size_spilling() {
    const int recent = std::min(2048, std::max(256, m_->opt.kernels.strata_recent + 64));
    const int in_flight = std::max(32, FLYX_MAX_IN_FLIGHT * m_->wide_rows);
    plan_.spill_ring_safe = s_->cap >= 1024 ? std::max(recent, in_flight) : in_flight;
    const int rows = std::max({plan_.spill_ring_safe + m_->wide_rows + 64, s_->rows_cap + 64,
                               FLYX_ROUND_SLOTS * FLYX_MAX_ROWS + m_->wide_rows});
    plan_.spill_ring_rows = (rows + 63) / 64 * 64;

    if (!plan_.keeps_copies() || s_->copies == 0 || !any_host_part_ || m_->opt.pageable_kv == PageableKvMode::off)
      return;
    const int nkv = std::max(1, plan_.session_copies.nkv);
    const int stride = std::max(1, strata_selection(m_, s_->kv_bits).groups(s_->cap));
    plan_.may_spill = kv_storage::pageable_gather_bytes_head(FLYX_MAX_ROWS, nkv, plan_.head_bytes, stride) <=
                      kv_storage::kPageableBounceLimit;
    // The head of the gather's buffers as they are laid out (page_gather_layout_head at the same misses): each part
    // 256-aligned, the miss count's word in it.  The estimate above packs the parts, up to ~1 KiB less.
    const size_t misses = size_t(FLYX_MAX_ROWS) * size_t(nkv) * size_t(stride);
    gather_pinned_ = paged::page_gather_layout_head(misses, plan_.head_bytes).drains_at;
  }

  // Every cache in tiers keeps positions on the device up to a boundary of the mapping's granularity
  // (tiered_device_positions): a layer's scales, its pageable buffers and its tail ring are split there for K and V
  // both, and the sizes below count on it.
  void round_device_parts() {
    std::vector<int>& dev = plan_.device_positions;
    if (s_->device_positions_per_cache.empty()) {
      if (s_->device_positions >= 0 && s_->device_positions < s_->cap) {
        std::vector<size_t> rows;
        for (size_t i = 0; i < kv_.size(); ++i)
          if (tiered_[i]) rows.push_back(kv_row_bytes(kv_[i]));
        if (!rows.empty())
          s_->device_positions = tiered_device_positions(s_->device_positions, rows.data(), int(rows.size()),
                                                         vmm_granularity(), plan_.may_spill);
      }
      for (size_t i = 0; i < kv_.size(); ++i)
        if (!kv_[i].draft) dev[i] = s_->device_positions;
      return;
    }
    int least = INT32_MAX;
    for (size_t i = 0; i < kv_.size(); ++i) {
      if (!tiered_[i]) continue;
      if (host_part(i)) {
        const size_t row = kv_row_bytes(kv_[i]);
        dev[i] = tiered_device_positions(dev[i], &row, 1, vmm_granularity(), plan_.may_spill);
      }
      least = std::min(least, dev[i]);
    }
    if (std::count(tiered_.begin(), tiered_.end(), true) > 0) s_->device_positions = least;
  }

  int layers_to_spill() const {
    if (!plan_.may_spill) return 0;
    if (m_->opt.pageable_kv == PageableKvMode::on) return s_->copies;
    if (s_->pinned_budget == UINT64_MAX) return 0;
    // Pinned whatever spills: small stagings and arenas, the checkpoints (what the dry count and ensure_checkpoint_slot
    // take, rings of slots and ShortConvs included), QSA homes and low-bit copies.
    uint64_t always = size_add(32u << 20, size_mul(FLYX_CHECKPOINTS, checkpoint_slot_bytes(m_, s_)));
    const TargetKvVisits visits = target_kv_visits(m_);
    std::vector<SpillBytes> layers;
    for (size_t i = 0; i < kv_.size(); ++i) {
      always += qsa_home_pinned(i, visits.of(i, plan_.target_ord[i]));
      if (!tiered_[i]) continue;
      if (host_part(i)) always += copy_pinned(i, plan_.copy_hosted[layers.size()] != 0);
      layers.push_back(host_part(i) ? layer_bytes(i) : SpillBytes{});
    }
    return fewest_spilled(layers, always, gather_pinned_, s_->pinned_budget);
  }

  // A QSA cache's home in host memory: its allocation takes exactly these parts, never pageable.
  uint64_t qsa_home_pinned(size_t i, int visit) const {
    const KvSpec& k = kv_[i];
    const QsaShape shape = k.sparse ? qsa_shape(m_, int(i)) : QsaShape{};
    if (qsa_uses_paged(m_, s_, int(i), visit) || !qsa_hosted(m_, s_, shape, plan_.device_positions[i])) return 0;
    const int store = qsa_store_resolve(m_->opt.qsa_host_store, k.hd, k.fmt);
    return paged::qsa_home_bytes(s_->cap, qsa_host_k_row(store, k.nkv, k.hd, k.fmt),
                                 qsa_host_v_row(store, k.nkv, k.hd, k.fmt), k.nkv, k.scaled())
        .pinned();
  }

  // A low-bit copy's pinned bytes.  One on the device that reaches into the stagings' or the shared prefill slab's part
  // of the pool keeps a pinned home too (pool_finish).  Every one is counted: the split then never pins more than the
  // budget, at worst a layer more than needed is pageable.
  uint64_t copy_pinned(size_t i, bool hosted) const {
    const KvSpec& k = kv_[i];
    const int words = kv_storage::hosted_copy_words(strata_words(k.hd, s_->kv_bits), k.hd, s_->kv_bits,
                                                    m_->opt.strata_compact && hosted && m_->opt.kernels.strata_mma);
    const uint64_t codes = uint64_t(strata_positions(s_->cap)) * k.nkv * words * sizeof(uint32_t);
    const uint64_t grids = hosted ? uint64_t(s_->cap) * k.nkv * sizeof(__half2) : 0;
    return 2 * codes + 2 * grids;
  }

  SpillBytes layer_bytes(size_t i) const {
    const KvSpec& k = kv_[i];
    const size_t row = kv_row_bytes(k), granule = vmm_granularity();
    const size_t all = (size_t(s_->cap) * row + granule - 1) / granule * granule;
    const size_t device = tiered_device_bytes(plan_.device_positions[i], row, granule, true);
    SpillBytes b;
    b.pinned = 2 * uint64_t(all > device ? all - device : 0);
    if (k.scaled()) b.pinned += 2 * uint64_t(s_->cap) * k.nkv * sizeof(float);
    b.drain = paged::page_drain_bytes(kRing, m_->wide_rows, row, k.nkv, k.scaled()).total();
    return b;
  }

  const flyx_bmodel* const m_;
  flyx_seq* const s_;
  const std::vector<KvSpec>& kv_;
  std::vector<bool> tiered_;    // by cache
  bool any_host_part_ = false;  // a cache in tiers has positions in host memory
  uint64_t gather_pinned_ = 0;  // the gather's buffers once a layer spills, without the layers' drains
  KvTierPlan plan_;
};

}  // namespace

void StrataShape::take(int block_nh, int block_nkv, int block_hd) {
  nh = std::max(nh, block_nh);
  nkv = std::max(nkv, block_nkv);
  hd = std::max(hd, block_hd);
  g_hd = std::max(g_hd, block_nh / block_nkv * block_hd);
}

StrataSel strata_selection(const flyx_bmodel* m, int bits) {
  const KernelOptions& ko = m->opt.kernels;
  StrataSel how{};
  how.denom = ko.strata_denom >= 0 ? ko.strata_denom : kv_storage::strata_default_denom(bits);
  how.least = ko.strata_least;
  how.recent = ko.strata_recent;
  how.most = ko.strata_most;
  return how;
}

KvTierPlan plan_kv_tiers(const flyx_bmodel* m, flyx_seq* s) { return KvTierPlanner(m, s).plan(); }

}  // namespace flyx::cuda
