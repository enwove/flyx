// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/session/prefix_cache.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <tuple>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_PREFIX_SSE2 1
#else
#define FLYX_PREFIX_SSE2 0
#endif

namespace flyx {
namespace {

#if FLYX_PREFIX_SSE2
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
size_t common_text_simd(const char* pa, const char* pb, size_t n) noexcept {
  size_t i = 0;
  while (i + 64 <= n) {
    const __m128i e0 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + i)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + i)));
    const __m128i e1 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + i + 16)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + i + 16)));
    const __m128i e2 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + i + 32)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + i + 32)));
    const __m128i e3 = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + i + 48)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + i + 48)));
    if (_mm_movemask_epi8(_mm_and_si128(_mm_and_si128(e0, e1), _mm_and_si128(e2, e3))) != 0xFFFF) break;
    i += 64;
  }
  while (i + 16 <= n) {
    const __m128i eq = _mm_cmpeq_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pa + i)),
                                      _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb + i)));
    const unsigned diff = unsigned(_mm_movemask_epi8(eq)) ^ 0xFFFFu;
    if (diff != 0) return i + size_t(std::countr_zero(diff));
    i += 16;
  }
  while (i < n && pa[i] == pb[i]) ++i;
  return i;
}
#endif

size_t common_text(const std::string& a, const std::string& b) {
  const size_t n = std::min(a.size(), b.size());
  const char* pa = a.data();
  const char* pb = b.data();
#if FLYX_PREFIX_SSE2
  if (n >= 16) return common_text_simd(pa, pb, n);
#endif
  size_t i = 0;
  while (i + 8 <= n) {
    uint64_t wa, wb;
    std::memcpy(&wa, pa + i, 8);
    std::memcpy(&wb, pb + i, 8);
    if (wa != wb) break;
    i += 8;
  }
  while (i < n && pa[i] == pb[i]) ++i;
  return i;
}

bool same_image(const interfaces::RenderedImage& a, const interfaces::RenderedImage& b) {
  return a.image && b.image && a.image->sha256 == b.image->sha256 && a.image->detail == b.image->detail;
}

// Common text prefix clamped before the first differing rendered image (so identical text with different images
// never routes to the same resident session or claims a false shared history).
size_t common_rendered(const interfaces::RenderedChat& prompt, const std::string& history_text,
                       const std::vector<interfaces::RenderedImage>& history_images) {
  size_t c = common_text(prompt.text, history_text);
  if (prompt.images.empty() && history_images.empty()) return c;
  // Non-native Jinja path uses npos sentinel offsets: require ordered image prefix equality or clamp to 0.
  for (const auto& img : prompt.images)
    if (img.byte_offset == std::string::npos) {
      if (history_images.size() > prompt.images.size()) return 0;
      for (size_t i = 0; i < history_images.size(); ++i)
        if (!same_image(prompt.images[i], history_images[i])) return 0;
      return c;
    }
  for (const auto& img : history_images)
    if (img.byte_offset == std::string::npos) return 0;

  size_t i = 0;
  while (i < prompt.images.size() && i < history_images.size()) {
    const auto& pa = prompt.images[i];
    const auto& hb = history_images[i];
    if (pa.byte_offset >= c && hb.byte_offset >= c) break;
    if (pa.byte_end > c || hb.byte_end > c || pa.byte_offset != hb.byte_offset || pa.byte_end != hb.byte_end ||
        !same_image(pa, hb))
      return std::min(c, std::min(pa.byte_offset, hb.byte_offset));
    ++i;
  }
  if (i < prompt.images.size() && prompt.images[i].byte_offset < c) return prompt.images[i].byte_offset;
  if (i < history_images.size() && history_images[i].byte_offset < c) return history_images[i].byte_offset;
  return c;
}

// Shared rendered text shorter than this is a chat template's opening or a few words in common (a system prompt's
// first sentence), not a prefix that ties a request to a session: some 64 tokens of text at 3-5 bytes a token.
constexpr size_t kSharedText = 256;

// Whether `shared` bytes of rendered text a session's history shares with a prompt are a prefix worth that session:
// text past a template's opening (kSharedText), and, where the engine resumes a prompt only at a multiple of its
// prefill alignment (a recurrent state), tokens enough to reach one (the history's own tokens per byte).  A shorter
// prefix gives the prompt nothing of the session's to resume from.
bool shares_prefix(size_t shared, const Session& s, int prefill_align) {
  if (shared < kSharedText) return false;
  const size_t text = s.history_text().size(), tokens = s.history().size();
  if (prefill_align <= 1 || text == 0 || tokens == 0) return true;
  return double(tokens) * double(shared) >= double(prefill_align) * double(text);
}

uint64_t unmapped_bytes(uint64_t host, uint64_t host_mapped) { return host > host_mapped ? host - host_mapped : 0; }

}  // namespace

std::vector<PrefixCache::SlotInfo> PrefixCache::slots() const {
  std::vector<const Slot*> order;
  for (const auto& s : slots_) order.push_back(&s);
  std::sort(order.begin(), order.end(), [](const Slot* a, const Slot* b) { return a->used > b->used; });
  std::vector<SlotInfo> out;
  for (const Slot* slot : order) {
    const Session& s = *slot->s;
    out.push_back({slot->id, static_cast<int>(s.resident_tokens()), s.capacity(), s.bytes().device, s.bytes().host,
                   slot->owner});
  }
  return out;
}

Session* PrefixCache::history(const interfaces::RenderedChat& prompt, Choice* choice, uint64_t resume_assignment,
                              const std::string& key) const {
  *choice = {};
  choice->key = key;
  auto continuation = [&](int i, std::string reason) -> Session* {
    const Slot& slot = slots_[size_t(i)];
    choice->busy = slot.s->in_use();
    choice->id = slot.id;
    choice->reason = std::move(reason);
    if (!key.empty())
      choice->keyed = slot.owner == key   ? Choice::Keyed::kOwn
                      : slot.owner.empty() ? Choice::Keyed::kOther
                                           : Choice::Keyed::kAdopted;
    return slot.s.get();
  };
  // A replaced prewarm may have completed passes without publishing any conversation history yet.
  for (size_t i = 0; i < slots_.size(); ++i)
    if (slots_[i].used == resume_assignment)
      return continuation(static_cast<int>(i), "session " + std::to_string(slots_[i].id) + " (continues its prewarm)");
  std::vector<size_t> shared(slots_.size());
  for (size_t i = 0; i < slots_.size(); ++i)
    shared[i] = common_rendered(prompt, slots_[i].s->history_text(), slots_[i].s->history_images());
  // The best match by shared text with the published history of the slots `eligible` admits; and of the slots that
  // share that much, the one to take the place of: an idle one first, then the least recently used.
  struct Match {
    int best = -1, sibling = -1;
    size_t len = 0;
  };
  auto match = [&](auto&& eligible) {
    Match m;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (!eligible(i)) continue;
      const size_t c = shared[i];
      if (m.best < 0 || c > m.len) {
        m.best = m.sibling = static_cast<int>(i);
        m.len = c;
      } else if (c == m.len) {
        // A whole published history is a continuation even when a longer branch shares exactly that many bytes.
        if (c > 0 && c == slots_[i].s->history_text().size() && c < slots_[size_t(m.best)].s->history_text().size())
          m.best = static_cast<int>(i);
        const auto& sibling = slots_[size_t(m.sibling)];
        if (!slots_[i].s->in_use() && (sibling.s->in_use() || slots_[i].used < sibling.used))
          m.sibling = static_cast<int>(i);
      }
    }
    return m;
  };
  // A request continues a session when it shares that session's history up to
  // the end of its first user message, or at least half of the history after the system instructions.
  // This also recognizes a follow-up when a new question made the template drop the
  // earlier turns' thinking (the text then differs from there on, and the
  // session's kept checkpoint is where it resumes).  Two conversations that
  // only share a system prompt (an agent and its sub-agent) get separate
  // sessions, so neither evicts the other's state while slots are free.
  auto continues = [&](const Match& m) {
    if (m.best < 0) return false;
    const auto& h = slots_[size_t(m.best)].s->history_text();
    const bool same_start = prompt.first_user_end > 0 && m.len >= prompt.first_user_end;
    const size_t root = prompt.system_end;
    const bool shared_turns = m.len > root && m.len - root >= h.size() - m.len;
    return !h.empty() && (same_start || m.len == h.size() || shared_turns);
  };
  auto said = [&](const Match& m, const char* how) {
    return "session " + std::to_string(slots_[size_t(m.best)].id) + " (" + how + ")";
  };
  const Match all = match([](size_t) { return true; });
  if (key.empty()) {
    if (continues(all)) return continuation(all.best, said(all, "continues its history"));
  } else {
    // The key's own slots first.  Then the slots of no key, and another key's idle slot whose whole history this
    // prompt extends (nothing of that conversation is lost: it is the start of this one).
    const Match own = match([&](size_t i) { return slots_[i].owner == key; });
    if (continues(own)) return continuation(own.best, said(own, "continues its history"));
    const Match open = match([&](size_t i) {
      const Slot& slot = slots_[i];
      if (slot.owner.empty() || slot.owner == key) return true;
      const auto& h = slot.s->history_text();
      return !slot.s->in_use() && !h.empty() && shared[i] == h.size();
    });
    if (continues(open)) {
      const std::string& owner = slots_[size_t(open.best)].owner;
      return continuation(open.best, said(open, owner.empty() || owner == key
                                                    ? "continues its history"
                                                    : "continues the whole history of another session key"));
    }
  }
  if (all.best >= 0 && prompt.system_end && all.len >= prompt.system_end) choice->share = slots_[size_t(all.best)].id;
  if (key.empty()) {
    if (all.sibling >= 0 && shares_prefix(all.len, *slots_[size_t(all.sibling)].s, e_->prefill_align()))
      choice->sibling = slots_[size_t(all.sibling)].id;
    return nullptr;
  }
  // The slot to take the place of when none is free: an idle one of this key that shares a real prefix, else the
  // idle one of no key that shares the most (the least recently used of those).  Another key's slot is no sibling
  // (it goes by its age, after these), and a busy slot is never waited for.
  int sibling = -1;
  auto rank = [&](size_t i) { return std::make_tuple(slots_[i].owner == key, shared[i], ~slots_[i].used); };
  for (size_t i = 0; i < slots_.size(); ++i) {
    const Slot& slot = slots_[i];
    if (slot.s->in_use() || !shares_prefix(shared[i], *slot.s, e_->prefill_align()) ||
        !(slot.owner.empty() || slot.owner == key))
      continue;
    if (sibling < 0 || rank(i) > rank(size_t(sibling))) sibling = static_cast<int>(i);
  }
  if (sibling >= 0) choice->sibling = slots_[size_t(sibling)].id;
  return nullptr;
}

bool PrefixCache::cache_room(uint64_t pending_host, uint64_t pending_mapped, const SnapshotStore::Entry* restore) {
  if (!store_) return true;
  const uint64_t room = e_->host_room();
  const uint64_t available = room - std::min(room, e_->host_in_use());
  const uint64_t left_total = available - std::min(available, pending_host);
  // SnapshotStore allocates HostBuffer (cudaHostAlloc / new[]), never cuMemCreate(HOST), so cap it by pageable room too.
  const uint64_t pg_room = e_->host_pageable_room();
  const uint64_t pg_available = pg_room - std::min(pg_room, e_->host_unmapped_in_use());
  const uint64_t pending_unmapped = unmapped_bytes(pending_host, pending_mapped);
  const uint64_t left_pg = pg_available - std::min(pg_available, pending_unmapped);
  const uint64_t left = std::min(left_total, left_pg);
  // On an automatic-budget reload, the old store pieces were already missing from the free-RAM reading.
  const uint64_t budget = std::min(cache_limit_, left + std::min(cache_credit_, UINT64_MAX - left));
  // Disk-only store with zero RAM budget/reservation needs no budget change; keep its bounce pool warm.
  if (budget == 0 && store_->budget() == 0 && store_->reserved() == 0) return true;
  // Try to keep or spill the incoming checkpoint. If it cannot coexist with the sequence, admit it cold.
  if (!restore) {
    store_->set_budget(budget);
    return true;
  }
  if (store_->set_budget(budget, restore)) return true;
  store_->set_budget(budget);
  return false;
}

void PrefixCache::save_if_resident(Session& s, const SnapshotStore::Entry* restore) {
  if (!store_ || !store_->keeps() || !s.resident_tokens()) return;
  std::string why;
  s.save_to(*store_, &why, restore);
}

bool PrefixCache::release_idle_prefix(const Session* keep) {
  auto victim = slots_.end();
  for (auto it = slots_.begin(); it != slots_.end(); ++it) {
    if (it->s.get() == keep || it->s->in_use() || it->id == reserved_) continue;
    if (victim == slots_.end() || it->used < victim->used) victim = it;
  }
  if (victim == slots_.end()) return false;
  save_if_resident(*victim->s);
  slots_.erase(victim);
  cache_room(0);
  return true;
}

Session* PrefixCache::acquire(const plan::SessionPlan& requested, const std::vector<int32_t>& prompt,
                              const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err) {
  if (held_) {  // the GPU memory held at load (hold): back for the session this request takes
    held_.reset();
    cache_room(0);
  }
  const auto& plan = max_ == 1 ? e_->full_session() : requested;
  // Memoize the incoming prompt's best stored snapshot across park, release, and eviction retries;
  // invalidate only when store_ mutates (a session parks into it or an unprotected shrink evicts restore).
  bool restore_valid = false;
  const SnapshotStore::Entry* restore_cached = nullptr;
  auto invalidate_restore = [&] {
    restore_valid = false;
    restore_cached = nullptr;
  };
  auto restore = [&]() -> const SnapshotStore::Entry* {
    if (!store_ || prompt.empty()) return nullptr;
    if (!restore_valid) {
      restore_cached = nullptr;
      if (e_->api()->replay_head)
        restore_cached = store_->find(prompt, prompt.size(), prompt.size() - 1, &media, /*require_head=*/true);
      if (!restore_cached) restore_cached = store_->find(prompt, prompt.size() - 1, 0, &media);
      restore_valid = true;
    }
    return restore_cached;
  };
  auto park = [&](auto victim) {
    if (!store_ || !store_->keeps() || !victim->s->resident_tokens()) return;
    const uint64_t epoch = store_->mutation_epoch();
    save_if_resident(*victim->s, restore());
    if (store_->mutation_epoch() != epoch) invalidate_restore();
  };
  auto release = [&](auto victim) {
    if (victim->id == reserved_) reserved_ = 0;
    slots_.erase(victim);
    if (!cache_room(0, 0, restore())) invalidate_restore();
  };
  const std::string& key = choice->key;
  auto give = [&](Slot& slot) {
    if (slot.id == reserved_) {
      reserved_ = 0;
      choice->reason = "session " + std::to_string(slot.id) + " (reserved at load)";
    }
    if (!key.empty() && choice->keyed == Choice::Keyed::kNone)
      choice->keyed = slot.owner == key ? Choice::Keyed::kOwn : Choice::Keyed::kOther;
    slot.owner = key;
    choice->id = slot.id;
    choice->assignment = slot.used = ++clock_;
    return slot.s.get();
  };
  // A request with a key reclaims its own key's other slots last: they hold the state it is about to come back to.
  auto own = [&](const Slot& slot) { return !key.empty() && slot.owner == key; };
  auto by_id = [&](int id) {
    return std::find_if(slots_.begin(), slots_.end(), [&](const Slot& slot) { return slot.id == id; });
  };
  auto wait = [&](uint64_t room_device, uint64_t room_host, const flyx_seq_size& need) -> Session* {
    choice->pressure = true;
    choice->need_device = need.device;
    choice->need_host = need.host;
    choice->room_device = room_device;
    choice->room_host = room_host;
    return nullptr;
  };
  // A session left without a sequence (a request plan's move gave its state up: Session::abandon) holds nothing and
  // serves nothing: its slot goes, and its conversation is placed again as a new one.
  for (auto it = slots_.begin(); it != slots_.end();) {
    if (!it->s->seq() && !it->s->in_use()) {
      if (it->id == reserved_) reserved_ = 0;
      it = slots_.erase(it);
    } else {
      ++it;
    }
  }
  // A new conversation (no history of its own) takes the session reserved at load as a conversation takes its own.
  const int previous = choice->id ? choice->id : reserved_;
  auto preferred = by_id(previous);
  if (preferred != slots_.end() && preferred->s->capacity() >= plan.layout.max_ctx) return give(*preferred);

  const uint64_t need_unmapped = unmapped_bytes(plan.size.host, plan.size.host_mapped);
  for (;;) {
    const uint64_t device = e_->ledger().budget() ? e_->ledger().available() : UINT64_MAX - e_->ledger().used();
    const uint64_t host = e_->host_room() - std::min(e_->host_room(), e_->host_in_use());
    const uint64_t host_pg =
        e_->host_pageable_room() - std::min(e_->host_pageable_room(), e_->host_unmapped_in_use());
    const bool fits = device >= plan.size.device && host >= plan.size.host && host_pg >= need_unmapped;
    bool backend_oom = false;
    // The build's own bill where init refused an OFF reservation (kOffBudget): what room is measured against below,
    // in place of the requested (OWNER) bill the fits pre-check used.
    bool off_budget = false;
    plan::SessionPlan refused;
    if (size() < max_ && fits) {
      preferred = by_id(previous);
      // Park the growing history before the new host lease shrinks the cache. Keep its sequence live
      // through init, so an allocation failure can still reclaim an unrelated resident first.
      if (preferred != slots_.end()) park(preferred);
      if (!cache_room(plan.size.host, plan.size.host_mapped, restore())) invalidate_restore();
      auto session = std::make_unique<Session>(e_);
      Session::InitFailure failure;
      if (session->init(plan, err, &failure, &refused)) {
        if (preferred != slots_.end()) release(preferred);
        auto share = by_id(choice->share);
        if (share != slots_.end()) share->s->share_system_checkpoint(restore());
        session->set_store(store_);
        session->set_divergence_table(&divergence_);
        session->set_ckpt_value_stats(&ckpt_stats_);
        slots_.push_back({std::move(session), 0, next_id_++, {}});
        choice->reason = "new session " + std::to_string(slots_.back().id);
        return give(slots_.back());
      }
      if (!cache_room(0, 0, restore())) invalidate_restore();
      if (failure == Session::InitFailure::kError) return nullptr;
      backend_oom = failure == Session::InitFailure::kBackendOom || failure == Session::InitFailure::kHostOom;
      off_budget = failure == Session::InitFailure::kOffBudget;
      // A plain kBudget is a concurrent reservation winning room the pre-check saw: wait for it.  An OFF bill's
      // refusal is no race (the slots are held, the build takes its own memory): fall through to the idle reuse
      // below, measured at that bill, so a qualified idle session serves where a new one cannot be leased.
      if (!backend_oom && !off_budget)
        return wait(device, host < plan.size.host ? host : host_pg, plan.size);
    }

    auto sibling = by_id(choice->sibling);
    if (!backend_oom && sibling != slots_.end() && sibling->s->in_use()) {
      choice->busy = true;
      return nullptr;
    }
    auto reusable = [&](const Slot& slot) {
      return slot.s->capacity() == plan.layout.max_ctx ||
             (size() == max_ && fits && slot.s->capacity() >= plan.layout.max_ctx);
    };
    auto victim = slots_.end(), reuse = slots_.end();
    uint64_t possible_device = device, possible_host = host, possible_pg = host_pg;
    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
      if (it->s->in_use()) continue;
      const auto& bytes = it->s->bytes();
      const uint64_t unmapped = unmapped_bytes(bytes.host, bytes.host_mapped);
      possible_device += std::min(bytes.device, UINT64_MAX - possible_device);
      possible_host += std::min(bytes.host, UINT64_MAX - possible_host);
      possible_pg += std::min(unmapped, UINT64_MAX - possible_pg);
      if (reusable(*it) && (sibling == slots_.end() || it == sibling) &&
          (reuse == slots_.end() || std::make_pair(own(*it), it->used) < std::make_pair(own(*reuse), reuse->used)))
        reuse = it;
      // Release the growing conversation last. When its successor can coexist, init above commits first.  With a
      // key: the sibling first (its own stale state, or a keyless one sharing its prefix), its own key's slots last.
      auto order = [&](auto slot) {
        return std::make_tuple(slot->id == previous, key.empty() || slot == sibling ? 0 : 1 + int(own(*slot)),
                               slot->used);
      };
      if (victim == slots_.end() || order(it) < order(victim)) victim = it;
    }
    if (!backend_oom && reuse != slots_.end()) {
      const int id = reuse->id;
      preferred = by_id(previous);
      if (preferred != slots_.end()) {
        park(preferred);
        release(preferred);
      }
      auto& slot = *by_id(id);
      choice->reason = "session " + std::to_string(id) + " reused (" +
                       (choice->sibling ? "shares a prefix)" : "least recently used)");
      choice->park = store_ && store_->keeps() && slot.s->resident_tokens();
      return give(slot);
    }
    // Measure what the idle sessions could yield against the bill this build needs: the OFF bill where its
    // reservation was refused, else the requested one.  Below it, wait with every idle session intact; at or
    // above it, release a victim and retry (each release shrinks the slots, so the retry ends).
    const flyx_seq_size& need = off_budget ? refused.size : plan.size;
    const uint64_t need_pg = unmapped_bytes(need.host, need.host_mapped);
    if (possible_device < need.device || possible_host < need.host || possible_pg < need_pg)
      return wait(possible_device, possible_host < need.host ? possible_host : possible_pg, need);
    if (victim == slots_.end()) {
      if (!backend_oom) return wait(possible_device, possible_host < need.host ? possible_host : possible_pg, need);
      choice->refused_memory = true;
      return nullptr;
    }
    park(victim);
    release(victim);  // checkpoint and release both leases before retrying the allocator
  }
}

std::unique_ptr<Session> PrefixCache::make_initial(const plan::SessionPlan& plan, std::string* err) {
  if (!slots_.empty() || held_) return *err = "sessions already made", nullptr;
  cache_room(plan.size.host, plan.size.host_mapped);
  auto session = std::make_unique<Session>(e_);
  if (!session->init(plan, err)) {
    cache_room(0);
    return nullptr;
  }
  return session;
}

Session* PrefixCache::hold(const plan::SessionPlan& plan, std::string* err) {
  held_ = make_initial(plan, err);
  return held_.get();
}

Session* PrefixCache::reserve(const plan::SessionPlan& plan, std::string* err) {
  auto session = make_initial(plan, err);
  if (!session) return nullptr;
  session->set_store(store_);
  session->set_divergence_table(&divergence_);
  session->set_ckpt_value_stats(&ckpt_stats_);
  // Its use is a number no request's resume_assignment holds (history() matches those), the oldest of the slots.
  slots_.push_back({std::move(session), ++clock_, next_id_++, {}});
  reserved_ = slots_.back().id;
  return slots_.back().s.get();
}

void PrefixCache::clear() {
  for (auto& slot : slots_)
    if (!slot.s->in_use()) save_if_resident(*slot.s);
  slots_.clear();
  reserved_ = 0;
  held_.reset();
  cache_room(0);
}

}  // namespace flyx
