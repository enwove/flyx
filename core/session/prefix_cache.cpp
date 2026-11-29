// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/session/prefix_cache.h"

#include <algorithm>

namespace flyx {
namespace {

size_t common_text(const std::string& a, const std::string& b) {
  size_t n = std::min(a.size(), b.size()), i = 0;
  while (i < n && a[i] == b[i]) ++i;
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

// Shared text shorter than this is the template's opening or a few words in
// common, not a prefix that ties a request to a session: about 64 tokens,
// one prefill alignment of the CUDA backend, below which no checkpoint can
// hold it and which takes some 7 ms to compute again.
constexpr size_t kSharedWorth = 256;

}  // namespace

std::vector<PrefixCache::SlotInfo> PrefixCache::slots() const {
  std::vector<const Slot*> order;
  for (const auto& s : slots_) order.push_back(&s);
  std::sort(order.begin(), order.end(), [](const Slot* a, const Slot* b) { return a->used > b->used; });
  std::vector<SlotInfo> out;
  for (const Slot* slot : order) {
    const Session& s = *slot->s;
    out.push_back({slot->id, static_cast<int>(s.resident_tokens()), s.capacity(), s.bytes().device, s.bytes().host});
  }
  return out;
}

Session* PrefixCache::history(const interfaces::RenderedChat& prompt, Choice* choice, uint64_t resume_assignment) const {
  *choice = {};
  auto continuation = [&](int i, std::string reason) -> Session* {
    const Slot& slot = slots_[size_t(i)];
    choice->busy = slot.s->in_use();
    choice->id = slot.id;
    choice->reason = std::move(reason);
    return slot.s.get();
  };
  // Best match by shared text with each session's published history.
  int best = -1, sibling_slot = -1;
  size_t best_len = 0;
  for (size_t i = 0; i < slots_.size(); ++i) {
    // A replaced prewarm may have completed passes without publishing any conversation history yet.
    if (slots_[i].used == resume_assignment)
      return continuation(static_cast<int>(i), "session " + std::to_string(slots_[i].id) + " (continues its prewarm)");
    const auto& history = slots_[i].s->history_text();
    const size_t c = common_rendered(prompt, history, slots_[i].s->history_images());
    if (best < 0 || c > best_len) {
      best = static_cast<int>(i);
      sibling_slot = best;
      best_len = c;
    } else if (c == best_len) {
      // A whole published history is a continuation even when a longer branch shares exactly that many bytes.
      if (c > 0 && c == history.size() && c < slots_[best].s->history_text().size()) best = static_cast<int>(i);
      const auto& sibling = slots_[sibling_slot];
      if (!slots_[i].s->in_use() && (sibling.s->in_use() || slots_[i].used < sibling.used))
        sibling_slot = static_cast<int>(i);
    }
  }
  // A request continues a session when it shares that session's history up to
  // the end of its first user message, or at least half of the history after the system instructions.
  // This also recognizes a follow-up when a new question made the template drop the
  // earlier turns' thinking (the text then differs from there on, and the
  // session's kept checkpoint is where it resumes).  Two conversations that
  // only share a system prompt (an agent and its sub-agent) get separate
  // sessions, so neither evicts the other's state while slots are free.
  if (best >= 0) {
    const auto& h = slots_[best].s->history_text();
    const bool same_start = prompt.first_user_end > 0 && best_len >= prompt.first_user_end;
    const size_t root = prompt.system_end;
    const bool shared_turns = best_len > root && best_len - root >= h.size() - best_len;
    if (!h.empty() && (same_start || best_len == h.size() || shared_turns))
      return continuation(best, "session " + std::to_string(slots_[best].id) + " (continues its history)");
  }
  if (best >= 0 && prompt.system_end && best_len >= prompt.system_end) choice->share = slots_[best].id;
  if (best_len >= kSharedWorth) choice->sibling = slots_[sibling_slot].id;
  return nullptr;
}

uint64_t PrefixCache::cache_budget(uint64_t available_host, uint64_t pending_host) const {
  const uint64_t left = available_host - std::min(available_host, pending_host);
  // On an automatic-budget reload, the old store pieces were already missing from the free-RAM reading.
  return std::min(cache_limit_, left + std::min(cache_credit_, UINT64_MAX - left));
}

bool PrefixCache::cache_room(uint64_t pending_host, const SnapshotStore::Entry* restore) {
  const uint64_t room = e_->host_room();
  return !store_ || store_->set_budget(cache_budget(room - std::min(room, e_->host_in_use()), pending_host), restore);
}

Session* PrefixCache::acquire(const plan::SessionPlan& requested, const std::vector<int32_t>& prompt,
                              const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err) {
  const auto& plan = max_ == 1 ? e_->full_session() : requested;
  auto restore = [&]() {
    return store_ && !prompt.empty() ? store_->find(prompt, prompt.size() - 1, 0, &media) : nullptr;
  };
  auto evict = [&](auto victim) {
    if (store_ && store_->keeps() && victim->s->resident_tokens()) {
      std::string why;
      victim->s->save_to(*store_, &why, restore());
    }
    slots_.erase(victim);
    cache_room(0, restore());
  };
  auto give = [&](Slot& slot) {
    choice->id = slot.id;
    choice->assignment = slot.used = ++clock_;
    return slot.s.get();
  };
  auto by_id = [&](int id) {
    return std::find_if(slots_.begin(), slots_.end(), [&](const Slot& slot) { return slot.id == id; });
  };
  auto wait = [&]() -> Session* {
    choice->pressure = true;
    return nullptr;
  };
  const int previous = choice->id;
  auto preferred = by_id(previous);
  if (preferred != slots_.end() && preferred->s->capacity() >= plan.layout.max_ctx) return give(*preferred);

  for (;;) {
    const uint64_t device = e_->ledger().budget() ? e_->ledger().available() : UINT64_MAX - e_->ledger().used();
    const uint64_t host = e_->host_room() - std::min(e_->host_room(), e_->host_in_use());
    const bool fits = device >= plan.size.device && host >= plan.size.host;
    bool backend_oom = false;
    if (size() < max_ && fits) {
      const auto* incoming = restore();
      if (cache_room(plan.size.host, incoming)) {
        auto session = std::make_unique<Session>(e_);
        Session::InitFailure failure;
        if (session->init(plan, err, &failure)) {
          preferred = by_id(previous);
          if (preferred != slots_.end()) evict(preferred);
          auto share = by_id(choice->share);
          if (share != slots_.end()) share->s->share_system_checkpoint(restore());
          session->set_store(store_);
          slots_.push_back({std::move(session), 0, next_id_++});
          choice->reason = "new session " + std::to_string(slots_.back().id);
          return give(slots_.back());
        }
        cache_room(0, incoming);
        if (failure == Session::InitFailure::kError) return nullptr;
        backend_oom = failure == Session::InitFailure::kBackendOom;
        if (!backend_oom) return wait();  // a concurrent reservation won the race
      }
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
    uint64_t possible_device = device, possible_host = host;
    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
      if (it->s->in_use()) continue;
      const auto& bytes = it->s->bytes();
      possible_device += std::min(bytes.device, UINT64_MAX - possible_device);
      possible_host += std::min(bytes.host, UINT64_MAX - possible_host);
      if (reusable(*it) && (sibling == slots_.end() || it == sibling) &&
          (reuse == slots_.end() || it->used < reuse->used)) reuse = it;
      // Release the growing conversation last. When its successor can coexist, init above commits first.
      if (victim == slots_.end() || std::make_pair(it->id == previous, it->used) <
                                    std::make_pair(victim->id == previous, victim->used)) victim = it;
    }
    if (!backend_oom && reuse != slots_.end()) {
      const int id = reuse->id;
      preferred = by_id(previous);
      if (preferred != slots_.end()) evict(preferred);
      auto& slot = *by_id(id);
      choice->reason = "session " + std::to_string(id) + " reused (" +
                       (choice->sibling ? "shares a prefix)" : "least recently used)");
      choice->park = store_ && store_->keeps() && slot.s->resident_tokens();
      return give(slot);
    }
    if (possible_device < plan.size.device || possible_host < plan.size.host) return wait();
    // The incoming snapshot is also a host resident. If it cannot coexist even after idle reclamation,
    // move it to disk while every live history is still intact, or wait for busy host leases to return.
    const auto* held = restore();
    const uint64_t eventual_cache = cache_budget(possible_host, plan.size.host);
    if (held && held->pieces.size() > eventual_cache / held->piece && !store_->set_budget(eventual_cache, held)) {
      if (held->pieces.size() <= cache_budget(e_->host_room(), plan.size.host) / held->piece) return wait();
      *err = "the session and its incoming checkpoint exceed host RAM; increase --kv-ram or enable --kv-disk";
      return nullptr;
    }
    if (victim == slots_.end()) return backend_oom ? nullptr : wait();
    evict(victim);  // checkpoint and release both leases before retrying the allocator
  }
}

void PrefixCache::clear() {
  for (auto& slot : slots_) {
    if (store_ && store_->keeps() && !slot.s->in_use() && slot.s->resident_tokens()) {
      std::string kept;
      slot.s->save_to(*store_, &kept);
    }
  }
  slots_.clear();
  cache_room(0);
}

}  // namespace flyx
