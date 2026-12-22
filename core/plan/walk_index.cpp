// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/walk_index.h"

#include <algorithm>

#include "core/plan/manifest_keys.h"
#include "core/plan/manifest_objects.h"

namespace flyx::plan {
namespace {

using interfaces::Access;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepUse;

// The ranges one use reads and writes, as the manifest gives them (its bounds not checked).
SubUseRange range_of(const StepUse& u) {
  SubUseRange r{u.offset, u.offset + u.bytes};
  if (uint8_t(u.access) & uint8_t(Access::write)) {
    r.has_write = true;
    r.w_begin = (u.write_bytes == 0 && u.write_offset == 0) ? u.offset : u.write_offset;
    r.w_end = r.w_begin + (u.write_bytes ? u.write_bytes : u.bytes);
  }
  return r;
}

const char* range_error(const ResourceObject& o, const StepUse& u) {
  if (u.slice < 0 || u.slice >= std::max(o.slices, 1)) return "a use names a slice the object lacks";
  if (u.offset > o.bytes || u.bytes > o.bytes - u.offset) return "a use range exceeds the object's bytes";
  const SubUseRange r = range_of(u);
  if (r.has_write && (r.w_begin > o.bytes || (u.write_bytes ? u.write_bytes : u.bytes) > o.bytes - r.w_begin))
    return "a use write range exceeds the object's bytes";
  return nullptr;
}

void widen(uint64_t& begin, uint64_t& end, uint64_t b, uint64_t e) {
  begin = std::min(begin, b);
  end = std::max(end, e);
}

// Folds another use of the piece in the same step into `p`.
void add_use(PieceUse& p, const SubUseRange& r, const StepUse& u) {
  if (r.r_end > r.r_begin) {
    if (p.read_end == p.read_begin) {
      p.read_begin = r.r_begin;
      p.read_end = r.r_end;
    } else {
      widen(p.read_begin, p.read_end, r.r_begin, r.r_end);
    }
  }
  if (r.has_write) {
    if (!p.has_write) {
      p.has_write = true;
      p.write_begin = r.w_begin;
      p.write_end = r.w_end;
    } else {
      widen(p.write_begin, p.write_end, r.w_begin, r.w_end);
    }
  }
  p.in_place += u.read_in_place_bytes;
  p.access |= uint8_t(u.access);
}

}  // namespace

WalkIndex::WalkIndex(const ResourceManifest& m) : manifest_(&m), timeline_(m), objects_(m.objects.size()) {
  const size_t n_obj = m.objects.size();
  ManifestKeys seen(n_obj);
  for (const ResourceObject& o : m.objects) {
    if (!seen.insert(unscoped_object_key_of(o))) {
      error_ = "two objects share the same identity key";
      break;
    }
  }
  if (!error_ && !timeline_.valid_references()) error_ = "a use names no object";

  // Every use, by object and then in step order: a whole weight's as its in-place bytes, any other as a Ref.
  struct Ref {
    int step;
    const StepUse* use;
  };
  const auto object_of = [&](const StepUse& u) { return u.object >= 0 && size_t(u.object) < n_obj ? u.object : -1; };
  std::vector<size_t> begin(n_obj + 1, 0);
  size_t n_whole = 0;
  for (size_t id = 0; id < n_obj; ++id) {
    const auto history = timeline_[id];
    objects_[id].whole_weight = is_weight_object_kind(m.objects[id].kind) && history.whole_reads;
    if (!objects_[id].whole_weight) continue;
    objects_[id].in_place = n_whole;
    n_whole += history.visits.size();  // one use a visit
  }
  for (const auto& st : m.steps) {
    for (const StepUse& u : st.uses) {
      const int id = object_of(u);
      if (id >= 0 && !objects_[size_t(id)].whole_weight) ++begin[size_t(id) + 1];
    }
  }
  for (size_t id = 0; id < n_obj; ++id) begin[id + 1] += begin[id];
  std::vector<Ref> refs(begin[n_obj]);
  whole_in_place_.resize(n_whole);
  std::vector<size_t> next(n_obj);
  for (size_t id = 0; id < n_obj; ++id) next[id] = objects_[id].whole_weight ? objects_[id].in_place : begin[id];
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const StepUse& u : m.steps[s].uses) {
      const int id = object_of(u);
      if (id < 0) continue;
      const size_t at = next[size_t(id)]++;
      if (objects_[size_t(id)].whole_weight) {
        whole_in_place_[at] = u.read_in_place_bytes;
        continue;
      }
      refs[at] = {int(s), &u};
      if (!error_) error_ = range_error(m.objects[size_t(id)], u);
    }
  }

  for (size_t id = 0; id < n_obj; ++id) {
    const ResourceObject& o = m.objects[id];
    if (!o.persistent || is_weight_object_kind(o.kind) || o.bytes == 0) continue;
    const size_t first = state_spans_.size();
    const auto push = [&](uint64_t b, uint64_t e) {
      if (b < e && b < o.bytes) state_spans_.push_back({b, std::min(e, o.bytes)});
    };
    for (size_t i = begin[id]; i < begin[id + 1]; ++i) {
      const SubUseRange r = range_of(*refs[i].use);
      push(r.r_begin, r.r_end);
      if (r.has_write) push(r.w_begin, r.w_end);
    }
    std::sort(state_spans_.begin() + ptrdiff_t(first), state_spans_.end());
    size_t last = first;
    for (size_t i = first + 1; i < state_spans_.size(); ++i) {
      if (state_spans_[i].first <= state_spans_[last].second)
        state_spans_[last].second = std::max(state_spans_[last].second, state_spans_[i].second);
      else
        state_spans_[++last] = state_spans_[i];
    }
    if (first < state_spans_.size()) state_spans_.resize(last + 1);
    objects_[id].spans = first;
    objects_[id].n_spans = state_spans_.size() - first;
  }
  if (error_) return;

  // The spans below point into these arrays, so none may grow past what is reserved here: a use adds at most one
  // PieceUse, one sub-range and one piece.
  uses_.reserve(refs.size());
  sub_ranges_.reserve(refs.size());
  pieces_.reserve(refs.size());
  for (size_t id = 0; id < n_obj; ++id) {
    objects_[id].pieces = pieces_.size();
    const std::span<Ref> mine = std::span(refs).subspan(begin[id], begin[id + 1] - begin[id]);
    const auto by_slice = [](const Ref& a, const Ref& b) { return a.use->slice < b.use->slice; };
    if (!std::is_sorted(mine.begin(), mine.end(), by_slice)) std::stable_sort(mine.begin(), mine.end(), by_slice);
    for (size_t i = 0; i < mine.size();) {
      const int slice = mine[i].use->slice;
      const size_t first_use = uses_.size();
      while (i < mine.size() && mine[i].use->slice == slice) {
        const int step = mine[i].step;
        const SubUseRange r = range_of(*mine[i].use);
        PieceUse p;
        p.step = step;
        p.read_begin = r.r_begin;
        p.read_end = r.r_end;
        p.has_write = r.has_write;
        p.write_begin = r.w_begin;
        p.write_end = r.w_end;
        p.in_place = mine[i].use->read_in_place_bytes;
        p.access = uint8_t(mine[i].use->access);
        const size_t first_sub = sub_ranges_.size();
        for (++i; i < mine.size() && mine[i].use->slice == slice && mine[i].step == step; ++i) {
          if (sub_ranges_.size() == first_sub) sub_ranges_.push_back(r);
          sub_ranges_.push_back(range_of(*mine[i].use));
          add_use(p, sub_ranges_.back(), *mine[i].use);
        }
        p.sub_ranges = std::span(sub_ranges_).subspan(first_sub);
        uses_.push_back(p);
      }
      pieces_.push_back({slice, std::span(uses_).subspan(first_use)});
    }
    objects_[id].n_pieces = pieces_.size() - objects_[id].pieces;
  }
}

uint64_t granule_union_bytes(std::span<const ByteSpan> spans, uint64_t granule_bytes, uint64_t cap) {
  const uint64_t gran = granule_bytes == 0 || cap < granule_bytes ? 1 : granule_bytes;
  uint64_t sum = 0;
  uint64_t counted_to = 0;  // the end of the granules counted so far
  for (const ByteSpan& s : spans) {
    const uint64_t begin = std::max(counted_to, s.first / gran * gran);
    const uint64_t end = (s.second + gran - 1) / gran * gran;
    if (end > begin) sum += end - begin;
    counted_to = std::max(counted_to, end);
  }
  return std::min(cap, sum);
}

}  // namespace flyx::plan
