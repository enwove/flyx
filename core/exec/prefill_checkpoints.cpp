// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/prefill_checkpoints.h"

#include <algorithm>
#include <cstddef>

#include "core/vision/media_span.h"
#include "flyx/backend_abi.h"

namespace flyx {

namespace {

bool holds(const std::vector<int>& at, int pos) { return std::find(at.begin(), at.end(), pos) != at.end(); }

// Whether a client's cache mark lies in [from, to): the last state kept before a mark serves it.
bool marked(std::span<const int32_t> marks, int64_t from, int64_t to) {
  const auto mark = std::lower_bound(marks.begin(), marks.end(), from);
  return mark != marks.end() && *mark < to;
}

}  // namespace

std::vector<int> message_cuts(std::span<const int32_t> boundaries, int from, int n, int align,
                              const std::vector<interfaces::MediaSpan>& media) {
  std::vector<int> cuts;
  for (int32_t at : boundaries) {
    at = at / align * align;
    if (at > from && at < n && !vision::inside_media_span(media, at)) cuts.push_back(at);
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  if (cuts.size() > 2) cuts.erase(cuts.begin(), cuts.end() - 2);
  return cuts;
}

std::vector<int> divergence_cuts(std::span<const int> matches, std::span<const int> cuts, int from, int n, int align,
                                 int base, int floor, const std::vector<interfaces::MediaSpan>& media) {
  const auto taken = [&](int at) { return std::find(cuts.begin(), cuts.end(), at) != cuts.end(); };
  const bool long_passes = base > FLYX_MAX_ROWS;
  std::vector<int> found;
  found.reserve(matches.size());
  for (int at : matches) {
    if (long_passes && n - at <= FLYX_MAX_ROWS) at = n - FLYX_MAX_ROWS - 1;
    at = at / align * align;
    if (at <= from || at >= n || at < floor || vision::inside_media_span(media, at) || taken(at)) continue;
    if (align <= FLYX_MAX_ROWS && long_passes) {
      int before = from, after = n;
      for (int c : cuts) {
        if (c < at) before = std::max(before, c);
        if (c > at) after = std::min(after, c);
      }
      // Passes of `base` rows from the cut before would leave a round's rows or fewer: the cut moves back to where the
      // last whole one ends.
      if (at - before > base) {
        const int rest = (at - before) % base;
        const int whole = (at - rest) / align * align;
        if (rest > 0 && rest <= FLYX_MAX_ROWS && whole > before && whole >= floor &&
            !vision::inside_media_span(media, whole))
          at = whole;
      }
      if (at - before <= FLYX_MAX_ROWS || after - at <= FLYX_MAX_ROWS) continue;
      if (after < n && after - at > base) {
        const int rest = (after - at) % base;
        if (rest > 0 && rest <= FLYX_MAX_ROWS) continue;
      }
      if (taken(at)) continue;
    }
    found.push_back(at);
  }
  std::sort(found.begin(), found.end());
  found.erase(std::unique(found.begin(), found.end()), found.end());
  if (align <= FLYX_MAX_ROWS && long_passes && found.size() > 1) {  // the same between two of them, from the last back
    std::vector<int> spaced{found.back()};
    for (auto it = found.rbegin() + 1; it != found.rend(); ++it) {
      const int gap = spaced.back() - *it, rest = gap > base ? gap % base : 0;
      if (gap > FLYX_MAX_ROWS && (rest == 0 || rest > FLYX_MAX_ROWS)) spaced.push_back(*it);
    }
    std::reverse(spaced.begin(), spaced.end());
    found = std::move(spaced);
  }
  const size_t most = size_t(plan::PrefillPassInputs::kMaxCuts), room = most - std::min(most, cuts.size());
  if (found.size() > room) found.erase(found.begin(), found.end() - std::ptrdiff_t(room));
  return found;
}

bool PrefillCheckpoints::in_media(int at) const { return media && vision::inside_media_span(*media, at); }

std::vector<CheckpointTake> PrefillCheckpoints::crossed(const plan::PrefillPass& ran) const {
  std::vector<CheckpointTake> out;
  if (align > 1) return out;  // the backend keeps one state inside a pass, and its next checkpoint is that one
  const auto at = ran.crossed.all();
  for (size_t i = 0; i < at.size(); ++i) {
    const int pos = int(at[i]);
    const bool system = pos == system_end;
    out.push_back({.inside = at.size() > 1 ? pos : -1,  // (a single one was named before the pass)
                   .keep = pos == keep,
                   .anchor = system ? Session::Anchor::System
                             : marked(cache_prefixes, pos, i + 1 < at.size() ? at[i + 1] : ran.end())
                                 ? Session::Anchor::Prefix
                                 : Session::Anchor::None,
                   .share = pos == share_system_prefix,
                   .kind = holds(divergences, pos) ? CkptKind::kDivergence
                           : system                ? CkptKind::kSystem
                                                   : CkptKind::kMessage});
  }
  return out;
}

std::vector<CheckpointTake> PrefillCheckpoints::before(const plan::PrefillPass& ran, const plan::PrefillPass* next,
                                                       int tail) const {
  std::vector<CheckpointTake> out = crossed(ran);
  const int pos = int(ran.end());
  // Where the backend's checkpoint is: with an alignment above 1, at the cut the pass crossed.
  const bool crossed_one = align > 1 && ran.crossed.count > 0;
  const int at = crossed_one ? int(ran.crossed.at[0]) : pos;
  const bool cut = holds(cuts, at);
  const bool tail_starts = next && next->last && tail == pos;
  Session::Anchor anchor = Session::Anchor::None;
  bool last_start = false;
  if (next) {
    // The passes are not split for an anchor: a checkpoint short of the client's mark serves it even when the message
    // after it changes, and a shorter pass there could change the math.
    const int end = int(next->end());
    const bool interval = (pos - 1) / kAnchorTokens != (end - 1) / kAnchorTokens;
    if (at <= system_end && system_end < end) anchor = Session::Anchor::System;
    else if (marked(cache_prefixes, at, end) || ((disk_cache || !cache_prefixes.empty()) && interval) ||
             (tail_starts && disk_cache && n / kAnchorTokens > reused / kAnchorTokens))  // (what the end's would be)
      anchor = Session::Anchor::Prefix;
    last_start = next->last && ((keeps_last_start && n % align == 0) || tail_starts);
  }
  if (!cut && anchor == Session::Anchor::None && !last_start) return out;
  const bool in_image = in_media(pos);
  if (in_image && !crossed_one) return out;  // a state inside an image is no restore point; the cut's before it is
  out.push_back({.keep = (cut && at == keep) || (tail_starts && keep == n),
                 .anchor = anchor,
                 .share = next && !in_image && at <= share_system_prefix && share_system_prefix < next->end(),
                 .kind = anchor == Session::Anchor::System   ? CkptKind::kSystem
                         : cut                               ? holds(divergences, at) ? CkptKind::kDivergence
                                                                                      : CkptKind::kMessage
                         : anchor == Session::Anchor::Prefix ? CkptKind::kMessage
                                                             : CkptKind::kPromptEnd});
  return out;
}

std::vector<CheckpointTake> PrefillCheckpoints::at_end(const plan::PrefillPass* ran, int tail,
                                                       int system_checkpoint) const {
  std::vector<CheckpointTake> out;
  // Where the backend's checkpoint is: with an alignment above 1, at the cut the last pass crossed.
  const int at = ran && align > 1 && ran->crossed.count > 0 ? int(ran->crossed.at[0]) : n;
  // What the template opens every conversation with, for the next one (Session::share_system_checkpoint): the state a
  // round's rows short of its end, so that whatever follows it runs in a pass longer than a round's rows, as a fresh
  // prefill's does (numerics.md: K).  The passes ran on past it, so only where the backend still holds it, and none of
  // them took one at its start.
  const int preamble = system_end - FLYX_MAX_ROWS;
  if (align == 1 && keeps_inside && preamble > reused && system_checkpoint <= reused && !in_media(preamble))
    out.push_back({.inside = preamble, .anchor = Session::Anchor::System, .kind = CkptKind::kSystem, .optional = true});
  const bool keeps = keep == at || keep == n;
  if (tail >= 0) {
    // The last pass computed as a round: its start is the prompt's restore point.  The one here serves the same prompt
    // again (Session::round_tail), and only where the backend replays a head from it.
    if (replays_head) out.push_back({.keep = keeps, .kind = CkptKind::kPromptEnd});
    return out;
  }
  const bool interval = disk_cache && n / kAnchorTokens > reused / kAnchorTokens;
  out.push_back({.keep = keeps,
                 .anchor = marked(cache_prefixes, at, n) || interval ? Session::Anchor::Prefix : Session::Anchor::None,
                 .kind = holds(divergences, at) ? CkptKind::kDivergence
                         : keeps                ? CkptKind::kMessage
                                                : CkptKind::kPromptEnd});
  return out;
}

PassSnapshot PrefillCheckpoints::inside(const plan::PrefillPass& pass, const std::function<int()>& max_snap_lag) const {
  const int pos = int(pass.pos), end = int(pass.end()), natural = end / align * align;
  const auto in_pass = [&](int at) { return at >= pos && at < end; };
  if (pass.crossed.count == 1) {  // (several are named once the pass has run: crossed())
    const int cut = int(pass.crossed.at[0]);
    return {cut, cut};
  }
  if (align == 1) return {};
  if (!in_pass(natural)) return {-1, -1};
  if (!keeps_inside || !in_media(natural)) return {-1, natural};
  // The backend's own choice would be inside an image: the last multiple of the alignment before it that is not, where
  // the session's rings reach back to it, else none (the prompt end's checkpoint is then at the pass's end).
  int at = natural - align;
  while (at >= pos && in_media(at)) at -= align;
  if (at > 0 && at >= pos && end - at <= max_snap_lag()) return {at, at};
  return {FLYX_PREFILL_SNAP_NONE, -1};
}

}  // namespace flyx
