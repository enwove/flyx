// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/session/prefix_cache.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <tuple>

#include "core/os/os.h"
#include "core/plan/host_keep.h"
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
  choice->ranked = int(slots_.size() - (reserved_ != 0) + left_.size());
  auto comes_for = [&](const auto& conversation) {  // a Slot's, or a Left
    choice->came_for = rank(conversation.used);
    choice->last_used = conversation.used;
    choice->goes_on = conversation.prepared && choice->came_for == 1;
  };
  auto continuation = [&](int i, std::string reason) -> Session* {
    const Slot& slot = slots_[size_t(i)];
    comes_for(slot);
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
  auto continues_text = [&](size_t len, const std::string& h) {
    const bool same_start = prompt.first_user_end > 0 && len >= prompt.first_user_end;
    const size_t root = prompt.system_end;
    const bool shared_turns = len > root && len - root >= h.size() - len;
    return !h.empty() && (same_start || len == h.size() || shared_turns);
  };
  auto continues = [&](const Match& m) {
    return m.best >= 0 && continues_text(m.len, slots_[size_t(m.best)].s->history_text());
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
  // It continues none on the device: one that left, by the same rules?
  auto left = [&](auto&& eligible) {
    const Left* best = nullptr;
    size_t most = 0;
    for (const Left& gone : left_) {
      const size_t len = common_rendered(prompt, gone.text, gone.images);
      if (len > most && eligible(gone, len) && continues_text(len, gone.text)) best = &gone, most = len;
    }
    return best;
  };
  const Left* gone = key.empty() ? nullptr : left([&](const Left& g, size_t) { return g.owner == key; });
  if (!gone)
    gone = left([&](const Left& g, size_t len) { return key.empty() || g.owner.empty() || len == g.text.size(); });
  if (gone) comes_for(*gone);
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

PrefixCache::Room PrefixCache::room() const {
  const uint64_t host = e_->host_room(), pageable = e_->host_pageable_room();
  return {e_->ledger().budget() ? e_->ledger().available() : UINT64_MAX - e_->ledger().used(),
          host - std::min(host, e_->host_in_use()), pageable - std::min(pageable, e_->host_unmapped_in_use())};
}

bool PrefixCache::Room::holds(const flyx_seq_size& size) const {
  return device >= size.device && host >= size.host && pageable >= unmapped_bytes(size.host, size.host_mapped);
}

uint64_t PrefixCache::cache_budget(uint64_t pending_host, uint64_t pending_mapped) const {
  auto sat_add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  auto sat_sub = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
  const Room free = room();
  const uint64_t left_total = free.host - std::min(free.host, pending_host);
  // SnapshotStore allocates HostBuffer (cudaHostAlloc / new[]), never cuMemCreate(HOST), so cap it by pageable room too.
  const uint64_t left_pg = free.pageable - std::min(free.pageable, unmapped_bytes(pending_host, pending_mapped));
  const uint64_t left = std::min(left_total, left_pg);
  // On an automatic-budget reload, the old store pieces were already missing from the free-RAM reading.
  uint64_t budget = std::min(cache_limit_, left + std::min(cache_credit_, UINT64_MAX - left));
  const uint64_t store_ram = store_ ? store_->reserved() : 0;
  const uint64_t store_pinned = store_ ? store_->pinned_reserved() : 0;
  // Tighten against live OS host memory headroom when known (another process may have consumed RAM since load).
  // Add back the store's own current reservation before subtracting keep and pending_host so a healthy full cache
  // never evicts itself.
  const os::HostMemory mem = os::host_memory();
  if (mem.total > 0) {
    const plan::HostKeepProfile profile = e_->host_keep_profile();
    const uint64_t avail = plan::host_pinnable_available(mem, profile);
    const uint64_t keep =
        e_->options().ram_reserve >= 0 ? uint64_t(e_->options().ram_reserve) : plan::host_keep(mem, profile);
    const uint64_t total_avail = sat_add(avail, store_ram);
    const uint64_t live = sat_sub(sat_sub(total_avail, keep), pending_host);
    budget = std::min(budget, live);
  }
  // Tighten against live process pinned headroom when the backend reports a cap (Windows WDDM non-local segment).
  // api_->host_pinned() already returns pinned_cap with interfaces::pinned_left's reserve subtracted, and
  // pinned_usage already counts the store's own backend-owned pinned buffers.
  uint64_t pinned_usage = 0, pinned_cap = 0;
  if (e_->host_pinned(&pinned_usage, &pinned_cap) && pinned_cap > 0) {
    const uint64_t other_pinned = sat_sub(pinned_usage, store_pinned);
    const uint64_t pinned_room = sat_sub(sat_sub(pinned_cap, other_pinned), pending_host);
    budget = std::min(budget, pinned_room);
  }
  return budget;
}

bool PrefixCache::refresh_cache_budget(const SnapshotStore::Entry* restore) {
  return cache_room(0, 0, restore);
}

bool PrefixCache::has_room(const plan::SessionPlan& plan) const {
  return !reserved_ && !held_ && size() < max_ && room().holds(plan.size) &&
         (!store_ || cache_budget(plan.size.host, plan.size.host_mapped) >= store_->reserved());
}

bool PrefixCache::cache_room(uint64_t pending_host, uint64_t pending_mapped, const SnapshotStore::Entry* restore) {
  if (!store_) return true;
  const uint64_t budget = cache_budget(pending_host, pending_mapped);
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

void PrefixCache::save_if_resident(Session& s, const SnapshotStore::Entry** restore) {
  if (!store_ || !store_->keeps() || !s.resident_tokens()) return;
  const SnapshotStore::Entry* target = restore ? *restore : nullptr;
  if (!cache_room(0, 0, target)) {
    target = nullptr;
    if (restore) *restore = nullptr;
  }
  if (!store_->keeps()) return;
  std::string why;
  s.save_to(*store_, &why, target);
}

const SnapshotStore::Entry* PrefixCache::stored(const std::vector<int32_t>& prompt,
                                                const std::vector<interfaces::MediaSpan>& media) const {
  if (!store_ || prompt.empty()) return nullptr;
  if (e_->api()->replay_head)
    if (const auto* end = store_->find(prompt, prompt.size(), prompt.size() - 1, &media, /*require_head=*/true))
      return end;
  return store_->find(prompt, prompt.size() - 1, 0, &media);
}

bool PrefixCache::release_idle_prefix(const Session* keep, const SnapshotStore::Entry* restore) {
  const auto order = at_rest(keep);
  if (order.empty()) return false;
  const auto victim = std::find_if(slots_.begin(), slots_.end(),
                                   [&](const Slot& slot) { return slot.s.get() == order.front(); });
  save_if_resident(*victim->s, &restore);
  free_slot(victim);
  cache_room(0, 0, restore);
  return true;
}

std::vector<Session*> PrefixCache::at_rest(const Session* keep) const {
  std::vector<const Slot*> order;
  for (const Slot& slot : slots_)
    if (slot.s.get() != keep && !slot.s->in_use() && (keep || slot.id != reserved_)) order.push_back(&slot);
  auto rank = [this](const Slot* s) { return std::make_pair(s->id != reserved_, s->used); };
  std::sort(order.begin(), order.end(), [&](const Slot* a, const Slot* b) { return rank(a) < rank(b); });
  std::vector<Session*> out;
  for (const Slot* slot : order) out.push_back(slot->s.get());
  return out;
}

int PrefixCache::rank(uint64_t used) const {
  int newer = 0;
  for (const Slot& slot : slots_) newer += slot.id != reserved_ && slot.used > used;
  for (const Left& gone : left_) newer += gone.used > used;
  return newer + 1;
}

int PrefixCache::rank_beside(const Session* s, const Choice& choice) const {
  const auto slot = slot_of(s);
  if (slot == slots_.end() || slot->id == reserved_) return max_ + 1;
  const int now = rank(slot->used);
  // The request's own conversation moves to the first rank, past those before it.
  return choice.came_for > 0 && choice.came_for < now ? now : now + 1;
}

void PrefixCache::forget_oldest() {
  const auto past = [this](const Left& gone) { return rank(gone.used) > max_; };
  for (auto it = std::find_if(left_.begin(), left_.end(), past); it != left_.end();
       it = std::find_if(left_.begin(), left_.end(), past))
    left_.erase(it);
}

void PrefixCache::leaves(const Slot& s) {
  if (s.id == reserved_) return;
  Left gone{s.used, s.owner, s.prepared, s.s->history_text(), s.s->history_images()};
  for (auto& image : gone.images) {
    if (!image.image) continue;
    auto known = std::make_shared<interfaces::ImageInput>();
    known->sha256 = image.image->sha256;
    known->detail = image.image->detail;
    image.image = std::move(known);
  }
  left_.push_back(std::move(gone));
}

std::vector<PrefixCache::Slot>::iterator PrefixCache::free_slot(std::vector<Slot>::iterator s) {
  leaves(*s);
  if (s->id == reserved_) reserved_ = 0;
  return slots_.erase(s);
}

std::vector<PrefixCache::Slot>::const_iterator PrefixCache::slot_of(const Session* s) const {
  return std::find_if(slots_.begin(), slots_.end(), [&](const Slot& slot) { return slot.s.get() == s; });
}

const Session* PrefixCache::taken_over(size_t n, const Session* keep, int capacity, const Choice& choice) const {
  if (keep || reserved_) return nullptr;
  auto leaving = at_rest(keep);
  leaving.resize(std::min(n, leaving.size()));
  const Session* place = nullptr;
  for (const Session* s : leaving)
    if (s->capacity() >= capacity && (!place || slot_of(s)->id == choice.sibling)) place = s;
  return place;
}

void PrefixCache::make_way(size_t n, const Session* keep, int capacity, Choice* choice,
                           const SnapshotStore::Entry* restore) {
  auto leaving = at_rest(keep);
  leaving.resize(std::min(n, leaving.size()));
  const Session* const place = taken_over(n, keep, capacity, *choice);
  if (place) choice->place = slot_of(place)->id;
  for (Session* s : leaving) {
    if (s == place) continue;
    save_if_resident(*s, &restore);
    free_slot(slots_.begin() + (slot_of(s) - slots_.cbegin()));
  }
  cache_room(0, 0, restore);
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
    if (!restore_valid) restore_cached = stored(prompt, media);
    restore_valid = true;
    return restore_cached;
  };
  auto park = [&](auto victim) {
    if (!store_ || !store_->keeps() || !victim->s->resident_tokens()) return;
    const uint64_t epoch = store_->mutation_epoch();
    const SnapshotStore::Entry* target = restore();
    save_if_resident(*victim->s, &target);
    if (!target || store_->mutation_epoch() != epoch) invalidate_restore();
  };
  auto release = [&](auto victim) {
    free_slot(victim);  // the request's own conversation too: it is followed until give() has a session for it
    if (!cache_room(0, 0, restore())) invalidate_restore();
  };
  const std::string& key = choice->key;
  auto give = [&](Slot& slot) {
    if (slot.id == reserved_) {
      reserved_ = 0;
      choice->reason = "session " + std::to_string(slot.id) + " (made ahead)";
    }
    if (!key.empty() && choice->keyed == Choice::Keyed::kNone)
      choice->keyed = slot.owner == key ? Choice::Keyed::kOwn : Choice::Keyed::kOther;
    slot.owner = key;
    slot.prepared = choice->prepares;
    choice->id = slot.id;
    choice->assignment = slot.used = ++clock_;
    std::erase_if(left_, [&](const Left& gone) { return gone.used == choice->last_used; });
    forget_oldest();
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
  auto take_over = [&](Slot& slot, const char* why) {
    choice->reason = "session " + std::to_string(slot.id) + " reused (" + why + ")";
    choice->park = store_ && store_->keeps() && slot.s->resident_tokens();
    if (choice->park) {
      if (!cache_room(0, 0, restore())) invalidate_restore();
      choice->park = store_->keeps();
    }
    leaves(slot);
    return give(slot);
  };
  // The instructions a new conversation shares with another go to it through the store.
  auto share_instructions = [&] {
    if (auto share = by_id(choice->share); share != slots_.end()) share->s->share_system_checkpoint(restore());
  };
  if (auto place = by_id(choice->place); place != slots_.end()) {
    if (place->id != choice->share) share_instructions();
    return take_over(*place, "the weights take the room of a second one");
  }
  // A new conversation (no history of its own) takes the reserved session as a conversation takes its own.
  const int previous = choice->id ? choice->id : reserved_;
  auto preferred = by_id(previous);
  if (preferred != slots_.end() && preferred->s->capacity() >= plan.layout.max_ctx) {
    if (!choice->id) share_instructions();
    return give(*preferred);
  }

  for (;;) {
    const Room free = room();
    const uint64_t device = free.device, host = free.host, host_pg = free.pageable;
    const bool fits = free.holds(plan.size);
    bool backend_oom = false;
    if (size() < max_ && fits) {
      preferred = by_id(previous);
      // Park the growing history before the new host lease shrinks the cache. Keep its sequence live
      // through init, so an allocation failure can still reclaim an unrelated resident first.
      if (preferred != slots_.end()) park(preferred);
      if (!cache_room(plan.size.host, plan.size.host_mapped, restore())) invalidate_restore();
      auto session = std::make_unique<Session>(e_);
      Session::InitFailure failure;
      if (session->init(plan, err, &failure)) {
        if (preferred != slots_.end()) release(preferred);
        share_instructions();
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
      // kBudget is a concurrent reservation winning room the pre-check saw: wait for it.
      if (!backend_oom) return wait(device, host < plan.size.host ? host : host_pg, plan.size);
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
          (reuse == slots_.end() || std::make_tuple(it->id != reserved_, own(*it), it->used) <
                                        std::make_tuple(reuse->id != reserved_, own(*reuse), reuse->used)))
        reuse = it;
      // Release the growing conversation last, the reserved session, which holds none, first. When its successor can
      // coexist, init above commits first.  With a key: the sibling first (its own stale state, or a keyless one
      // sharing its prefix), its own key's slots last.
      auto order = [&](auto slot) {
        return std::make_tuple(slot->id == previous && slot->id != reserved_, slot->id != reserved_,
                               key.empty() || slot == sibling ? 0 : 1 + int(own(*slot)), slot->used);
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
      return take_over(*by_id(id), choice->sibling ? "shares a prefix" : "least recently used");
    }
    // Measure what the idle sessions could yield against the bill this build needs.  Below it, wait with every idle
    // session intact; at or above it, release a victim and retry (each release shrinks the slots, so the retry ends).
    const flyx_seq_size& need = plan.size;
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

std::unique_ptr<Session> PrefixCache::make_ahead(const plan::SessionPlan& plan, std::string* err) {
  if (reserved_ || held_ || size() >= max_) return *err = "a session is made ahead already, or no slot is free", nullptr;
  cache_room(plan.size.host, plan.size.host_mapped);
  auto session = std::make_unique<Session>(e_);
  if (!session->init(plan, err)) {
    cache_room(0);
    return nullptr;
  }
  return session;
}

Session* PrefixCache::hold(const plan::SessionPlan& plan, std::string* err) {
  held_ = make_ahead(plan, err);
  return held_.get();
}

Session* PrefixCache::reserve(const plan::SessionPlan& plan, std::string* err) {
  auto session = make_ahead(plan, err);
  if (!session) return nullptr;
  session->set_store(store_);
  session->set_divergence_table(&divergence_);
  session->set_ckpt_value_stats(&ckpt_stats_);
  // Its use is a number no request's resume_assignment holds (history() matches those).
  slots_.push_back({std::move(session), ++clock_, next_id_++, {}});
  reserved_ = slots_.back().id;
  return slots_.back().s.get();
}

Session* PrefixCache::reserved() const {
  for (const Slot& slot : slots_)
    if (slot.id == reserved_) return slot.s.get();
  return nullptr;
}

void PrefixCache::clear() {
  for (auto& slot : slots_) {
    if (!slot.s->in_use()) save_if_resident(*slot.s);
    leaves(slot);
  }
  slots_.clear();
  reserved_ = 0;
  held_.reset();
  cache_room(0);
}

bool PrefixCache::discard(const Session* s) {
  if (!s) return false;
  const auto it = slots_.begin() + (slot_of(s) - slots_.cbegin());
  if (it == slots_.end() || it->s->in_use()) return false;
  free_slot(it);
  return true;
}

size_t PrefixCache::discard_idle() {
  size_t dropped = 0;
  if (held_) {
    held_.reset();
    ++dropped;
  }
  for (auto it = slots_.begin(); it != slots_.end();) {
    if (it->s->in_use()) {
      ++it;
      continue;
    }
    it = free_slot(it);
    ++dropped;
  }
  return dropped;
}

bool PrefixCache::any_in_use() const {
  return std::any_of(slots_.begin(), slots_.end(), [](const Slot& slot) { return slot.s->in_use(); });
}

}  // namespace flyx
