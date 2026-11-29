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

void PrefixCache::cache_room(uint64_t pending_host) {
  if (!store_) return;
  const uint64_t room = e_->host_room();
  const uint64_t available = room - std::min(room, e_->host_in_use());
  const uint64_t left = available - std::min(available, pending_host);
  // On an automatic-budget reload, the old store pieces were already missing from the free-RAM reading.
  store_->set_budget(std::min(cache_limit_, left + std::min(cache_credit_, UINT64_MAX - left)));
}

Session* PrefixCache::acquire(const plan::SessionPlan& plan, const std::vector<int32_t>& prompt,
                              const std::vector<interfaces::MediaSpan>& media, Choice* choice, std::string* err) {
  auto evict = [&](auto victim) {
    if (store_ && store_->keeps() && victim->s->resident_tokens()) {
      // Even this slot's local checkpoints disappear. Protect the incoming request's best stored prefix
      // while parking any of the displaced sessions in a small cache.
      const auto* restore = prompt.empty() ? nullptr : store_->find(prompt, prompt.size() - 1, 0, &media);
      std::string why;
      victim->s->save_to(*store_, &why, restore);
    }
    slots_.erase(victim);
    cache_room(0);
  };
  auto give = [&](Slot& slot) {
    choice->id = slot.id;
    choice->assignment = slot.used = ++clock_;
    return slot.s.get();
  };
  auto by_id = [&](int id) {
    return std::find_if(slots_.begin(), slots_.end(), [&](const Slot& slot) { return slot.id == id; });
  };
  auto preferred = by_id(choice->id);
  if (preferred != slots_.end()) {
    if (preferred->s->capacity() >= plan.layout.max_ctx) return give(*preferred);
    // The history has already been tokenized. A longer turn must open a fresh sequence;
    // snapshot_read validates copy presence and ring geometry before restoring its bytes.
    evict(preferred);
    choice->id = 0;
  }
  for (;;) {
    const bool device_room = !e_->ledger().budget() || plan.size.device <= e_->ledger().available();
    if (size() < max_ && device_room && plan.size.host <= e_->host_room() - e_->host_in_use()) {
      auto session = std::make_unique<Session>(e_);
      cache_room(plan.size.host);
      bool pressure = false;
      if (session->init(plan, err, &pressure)) {
        auto share = by_id(choice->share);
        if (share != slots_.end()) share->s->share_system_checkpoint();
        session->set_store(store_);
        slots_.push_back({std::move(session), 0, next_id_++});
        choice->reason = "new session " + std::to_string(slots_.back().id);
        return give(slots_.back());
      }
      cache_room(0);
      if (!pressure) return nullptr;
    }
    auto victim = by_id(choice->sibling);
    if (victim != slots_.end() && victim->s->in_use()) {
      choice->busy = true;
      return nullptr;
    }
    if (victim == slots_.end()) {
      // At the slot ceiling or under byte pressure, reuse a matching tier first, else reclaim the oldest idle slot.
      for (auto it = slots_.begin(); it != slots_.end(); ++it) {
        if (it->s->in_use()) continue;
        if (victim == slots_.end() ||
            std::make_pair(it->s->capacity() != plan.layout.max_ctx, it->used) <
            std::make_pair(victim->s->capacity() != plan.layout.max_ctx, victim->used)) victim = it;
      }
    }
    if (victim == slots_.end()) {
      choice->pressure = true;
      return nullptr;
    }
    if (victim->s->capacity() == plan.layout.max_ctx ||
        (max_ == 1 && victim->s->capacity() >= plan.layout.max_ctx)) {
      choice->reason = "session " + std::to_string(victim->id) + " reused (" +
                       (choice->sibling ? "shares a prefix)" : "least recently used)");
      choice->park = store_ && store_->keeps() && victim->s->resident_tokens();
      return give(*victim);
    }
    evict(victim);  // seq_free and both byte leases finish before the next admission attempt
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
