// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/kv_cache_rules.h"

#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/window_ring.h"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <variant>

namespace flyx::cuda {

size_t kv_row_bytes(const KvSpec& k) {
  return size_t(kv_storage::row_bytes(k.nkv, k.hd, k.fmt));
}

// The caches a drafter reads apart from the pass (kv_storage::tier_candidate's drafter_reads), by index in
// m->states.kv: a kv-shared MTP drafter's attention layers (KvSharedMtpBlock, blocks first_layer + 2 i; the drafter
// whose traits say shares_target_kv) read the target's caches in its draft steps a row at a time, at the position
// before the round's (stage_before(kb, -1, 1)).
static std::vector<bool> drafter_read_caches(const flyx_bmodel* m) {
  std::vector<bool> reads(m->states.kv.size());
  for (const Block& b : m->blocks) {
    const auto* g = std::get_if<KvSharedMtpBlock>(&b);
    if (!g || g->first_layer < 0) continue;
    for (int l = 0; l < g->layers; ++l) {
      const size_t at = size_t(g->first_layer) + 2 * size_t(l);
      if (at >= m->blocks.size()) break;
      if (const auto* a = std::get_if<AttnBlock>(&m->blocks[at]); a && a->kv >= 0 && size_t(a->kv) < reads.size())
        reads[size_t(a->kv)] = true;
    }
  }
  return reads;
}

bool tiered_cache(const flyx_bmodel* m, const KvSpec& k) {
  const std::vector<KvSpec>& kv = m->states.kv;
  const auto own = std::find_if(kv.begin(), kv.end(), [&](const KvSpec& c) { return &c == &k; });
  if (own == kv.end()) throw std::logic_error("cuda: tiered_cache of a cache not in the model's state table");
  const std::vector<bool> reads = drafter_read_caches(m);
  auto candidate = [&](size_t i) {
    return kv_storage::tier_candidate(kv[i].layers, kv[i].draft, kv[i].window, kv[i].sparse, reads[i]);
  };
  if (!candidate(size_t(own - kv.begin()))) return false;
  int n = 0;
  for (size_t i = 0; i < kv.size(); ++i) n += candidate(i) && kv_row_bytes(kv[i]) == kv_row_bytes(k);
  return n >= 2;
}

QsaShape qsa_shape(const flyx_bmodel* m, int kv) {
  for (const Block& blk : m->blocks)
    if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv && a->index_state >= 0 && a->group > 0)
      // a DSA layer's K/V stays on the device: no QsaCache (its selection reads a position anywhere)
      return a->index_mode == FLYX_INDEX_DSA ? QsaShape{} : paged::qsa_group_keep(a->group, a->budget);
  return {};
}

bool attn_window_ring(const flyx_bmodel* m, int kv) {
  for (const Block& blk : m->blocks)
    if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv && a->window > 0) return true;
  return false;
}

bool qsa_hosted(const flyx_bmodel* m, const flyx_seq* s, const QsaShape& q, int dev_pos_override) {
  if (q.group <= 0 || q.keep <= 0 || m->opt.qsa_host == 0) return false;
  if (s->max_ctx <= kv_storage::qsa_sink(q.group, q.keep)) return false;  // speculative padding cannot extend the context
  const int dp = dev_pos_override >= 0 ? dev_pos_override : s->device_positions;
  return m->opt.qsa_host == 1 || (dp >= 0 && dp < s->max_ctx);
}

bool qsa_uses_paged(const flyx_bmodel* m, const flyx_seq* s, int kv_idx, int paged_v) {
  if (!m || !s || !s->allow_paged_kv || m->opt.qsa_host == 1 || !m->paged) return false;
  if (kv_idx < 0 || size_t(kv_idx) >= m->states.kv.size() || paged_v < 0) return false;
  const KvSpec& k = m->states.kv[size_t(kv_idx)];
  if (k.draft || k.layers != 1) return false;
  return paged::has_paged_kv_visit(m, paged_v);
}

MtpPart mtp_part(const flyx_bmodel* m, const flyx_seq* s, size_t i) {
  const auto& ko = m->opt.kernels;
  MtpPart p;
  if (!m->drafters.has(DrafterKind::kMtp) || ko.mtp_window <= 0 || (long long)s->cap <= 8ll * ko.mtp_window) return p;
  const auto& a = block<AttnBlock>(m, block<MtpBlock>(m, m->drafters.block_of(DrafterKind::kMtp)).attn);
  if (int(i) != a.kv || a.dsa()) return p;
  p.on = true;
  p.copy = ko.mtp_copy > 0 && strata_supported(a.nh, a.nkv, a.hd, ko.mtp_copy);
  p.window = ko.mtp_window;
  p.sink = p.copy ? 0 : std::min(ko.mtp_sink, s->cap - p.window);
  return p;
}

SwaRing swa_ring_of(const flyx_bmodel* m, const flyx_seq* s, size_t i) {
  const KvSpec& k = m->states.kv[i];
  const auto& ko = m->opt.kernels;
  const bool long_ctx = ko.mtp_window > 0 && (long long)s->cap > 8ll * ko.mtp_window;
  SwaRing r;
  if (const MtpPart mp = mtp_part(m, s, i); mp.on) {
    if (!ko.mtp_ring) return r;
    r.window = mp.window;
    r.sink = mp.sink;
  } else if (k.window > 0) {
    r.window = k.window;
  } else if (m->drafters.has(DrafterKind::kDSpark) && k.draft && k.layers == 1 && long_ctx && ko.mtp_ring) {
    const auto& ds = block<DSparkBlock>(m, m->drafters.block_of(DrafterKind::kDSpark));
    for (int j = 0; j < ds.layers(); ++j)
      if (block<DSparkLayer>(m, ds.first_layer + j).kv == int(i)) r.window = ko.mtp_window;
  }
  r.slots = window_ring_slots(r.window, r.sink, s->rows_cap, m->wide_rows, s->cap);
  return r;
}
int swa_ring_slots(const flyx_bmodel* m, const flyx_seq* s, size_t i) { return swa_ring_of(m, s, i).slots; }

int64_t live_manifest_ring(const flyx_bmodel* m, const flyx_seq* s, size_t i, int visit) {
  const KvSpec& k = m->states.kv[i];
  if (!s->allow_paged_kv || s->paged_kv_mode != FLYX_PAGED_KV_LIVE) return -1;
  if (k.draft || k.window <= 0 || k.layers != 1 || mtp_part(m, s, i).on) return -1;
  const int64_t slots = paged::paged_kv_slots(m, visit, kv_row_bytes(k), k.scaled(),
                                              k.scaled() ? size_t(k.nkv) * sizeof(float) : 0);
  return slots > 0 ? slots : -1;
}

TargetKvVisits target_kv_visits(const flyx_bmodel* m) {
  TargetKvVisits out{std::vector<int>(m->states.kv.size(), -1), std::vector<std::vector<int>>(m->states.kv.size())};
  const std::vector<char> drafter = drafter_owned_blocks(m);
  int visit_ord = 0;
  auto target_cache = [&](int kv) {
    return kv >= 0 && size_t(kv) < out.owner.size() && !m->states.kv[size_t(kv)].draft;
  };
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& blk = m->blocks[i];
    if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      if (target_cache(r->kv)) out.owner[size_t(r->kv)] = visit_ord++;
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (drafter[i] || !target_cache(a->kv)) continue;
      if (a->kv_shared) out.readers[size_t(a->kv)].push_back(visit_ord++);
      else out.owner[size_t(a->kv)] = visit_ord++;
    } else if (std::holds_alternative<GdnBlock>(blk)) {
      ++visit_ord;
    }
  }
  return out;
}

}  // namespace flyx::cuda
