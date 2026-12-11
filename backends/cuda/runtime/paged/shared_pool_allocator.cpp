// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/shared_pool_allocator.h"

#include <algorithm>
#include <utility>

namespace flyx::cuda::paged {
namespace {

constexpr size_t kAlign = 256u;

inline size_t align256(size_t n) noexcept { return (n + (kAlign - 1u)) & ~(kAlign - 1u); }

inline size_t round_up_gran(size_t n, size_t gran) noexcept {
  if (n == 0 || gran <= 1u) return n;
  return ((n + gran - 1u) / gran) * gran;
}

}  // namespace

bool SharedPoolAllocator::solve(const std::vector<SharedPoolItem>& items,
                                const std::unordered_map<int, SharedPoolSlot>* prev_layout,
                                const SharedPoolParams& params,
                                std::unordered_map<int, SharedPoolSlot>* out_layout, size_t* out_end_bytes) {
  if (!out_layout || !out_end_bytes) return false;
  out_layout->clear();
  const size_t min_base = align256(params.base_offset);
  *out_end_bytes = min_base;
  if (items.empty()) return false;

  std::vector<SharedPoolItem> ordered;
  ordered.reserve(items.size());
  std::unordered_map<int, uint8_t> zone_by_tid;
  zone_by_tid.reserve(items.size());
  for (const auto& it : items) {
    if (it.tid < 0 || it.bytes == 0) continue;
    ordered.push_back(it);
    zone_by_tid[it.tid] = it.zone;
  }
  if (ordered.empty()) return false;

  auto zone_of = [&](int tid) -> uint8_t {
    const auto it = zone_by_tid.find(tid);
    return it != zone_by_tid.end() ? it->second : uint8_t(4);
  };

  // Deterministic 5-zone baseline:
  //   Zone 0 (low, offset 0): decode-only drafter weights (overlapped by prefill's [0..needed_arena_bytes) arena).
  //   Zone 1: KV/ShortConv (overlap zone when pool-resident).
  //   Zone 2: large expert_group slab (e.g. coda 8.46 MiB) — absorbs short prefill arena overlap on non-drafter loads.
  //   Zone 3 (protected interior): shared head/dense/embed weights — never touched by short prefill OR tail compaction.
  //   Zone 4 (tail): small expert_group slab (e.g. core 4.48 MiB) — exact-fit swaps + cheap tail compaction.
  std::sort(ordered.begin(), ordered.end(), [](const SharedPoolItem& a, const SharedPoolItem& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    return a.tid < b.tid;
  });

  size_t tight_end = min_base;
  for (const auto& it : ordered) {
    tight_end = align256(tight_end) + it.bytes;
  }
  const size_t gran = std::max<size_t>(params.granule_bytes, kAlign);
  const size_t strict_ceiling = round_up_gran(tight_end, gran);
  const size_t hint_ceiling = params.ceiling_hint > 0 ? round_up_gran(params.ceiling_hint, gran) : size_t(0);

  auto try_inplace_with_ceiling = [&](size_t ceiling, int max_stage) -> bool {
    if (!prev_layout || prev_layout->empty()) return false;
    std::vector<SharedPoolSlot> kept;
    std::vector<SharedPoolItem> incoming;
    kept.reserve(ordered.size());
    incoming.reserve(ordered.size());
    for (const auto& it : ordered) {
      const auto pit = prev_layout->find(it.tid);
      if (pit != prev_layout->end() && pit->second.bytes == it.bytes && (pit->second.offset & (kAlign - 1u)) == 0 &&
          pit->second.offset >= min_base && pit->second.offset + pit->second.bytes <= ceiling) {
        kept.push_back(SharedPoolSlot{it.tid, pit->second.offset, pit->second.bytes});
      } else {
        incoming.push_back(it);
      }
    }
    if (kept.empty()) return false;

    std::sort(kept.begin(), kept.end(), [](const SharedPoolSlot& a, const SharedPoolSlot& b) {
      if (a.offset != b.offset) return a.offset < b.offset;
      return a.tid < b.tid;
    });
    {
      std::vector<SharedPoolSlot> clean_kept;
      clean_kept.reserve(kept.size());
      size_t prev_end = min_base;
      for (const auto& s : kept) {
        if (s.offset >= prev_end) {
          clean_kept.push_back(s);
          prev_end = s.offset + s.bytes;
        } else {
          incoming.push_back({s.tid, s.bytes, zone_of(s.tid)});
        }
      }
      kept.swap(clean_kept);
    }
    if (kept.empty()) return false;

    auto compute_gaps = [&](const std::vector<SharedPoolSlot>& sorted_keep) {
      std::vector<std::pair<size_t, size_t>> gaps;
      gaps.reserve(sorted_keep.size() + 1);
      size_t cur = min_base;
      for (const auto& s : sorted_keep) {
        const size_t lo = align256(cur);
        if (s.offset > lo) gaps.push_back({lo, s.offset});
        cur = s.offset + s.bytes;
      }
      const size_t tail_lo = align256(cur);
      if (ceiling > tail_lo) gaps.push_back({tail_lo, ceiling});
      return gaps;
    };

    auto try_place_in_gaps = [&](const std::vector<SharedPoolSlot>& keep_slots,
                                 const std::vector<SharedPoolItem>& to_place,
                                 std::vector<SharedPoolSlot>* placed_out, size_t* end_out,
                                 std::vector<std::pair<size_t, size_t>>* leftover_gaps_out = nullptr,
                                 size_t skip_kmult_gap_hi = 0) -> bool {
      std::vector<SharedPoolSlot> sorted_keep = keep_slots;
      std::sort(sorted_keep.begin(), sorted_keep.end(),
                [](const SharedPoolSlot& a, const SharedPoolSlot& b) { return a.offset < b.offset; });
      std::vector<std::pair<size_t, size_t>> gaps = compute_gaps(sorted_keep);

      std::vector<SharedPoolItem> sorted_in = to_place;
      std::sort(sorted_in.begin(), sorted_in.end(), [](const SharedPoolItem& a, const SharedPoolItem& b) {
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        return a.tid < b.tid;
      });

      std::vector<SharedPoolSlot> result = std::move(sorted_keep);
      result.reserve(result.size() + sorted_in.size());
      size_t max_end = result.empty() ? min_base : (result.back().offset + result.back().bytes);
      auto commit_into_gap = [&](size_t gi, const SharedPoolItem& item) {
        const size_t off = gaps[gi].first;
        const size_t end = off + item.bytes;
        result.push_back(SharedPoolSlot{item.tid, off, item.bytes});
        if (end > max_end) max_end = end;
        const size_t next_lo = align256(end);
        if (next_lo < gaps[gi].second) {
          gaps[gi].first = next_lo;
        } else {
          gaps.erase(gaps.begin() + ptrdiff_t(gi));
        }
      };

      // Pass 1: exact 1x and exact k-multiple interior fit before cross-size packing splits adjacent holes.
      auto is_exact_multiple = [](size_t gap_len, size_t item_bytes) -> bool {
        if (gap_len < item_bytes) return false;
        const size_t stride = align256(item_bytes);
        return stride > 0 && ((gap_len - item_bytes) % stride) < kAlign;
      };
      std::vector<SharedPoolItem> leftover;
      leftover.reserve(sorted_in.size());
      for (const auto& item : sorted_in) {
        size_t exact_idx = gaps.size();
        for (size_t gi = 0; gi < gaps.size(); ++gi) {
          const size_t len = gaps[gi].second - gaps[gi].first;
          if (len >= item.bytes && len - item.bytes < kAlign) {
            exact_idx = gi;
            break;
          }
        }
        if (exact_idx == gaps.size()) {
          for (size_t gi = 0; gi < gaps.size(); ++gi) {
            if (gaps[gi].second >= ceiling) continue;
            if (skip_kmult_gap_hi != 0 && gaps[gi].second == skip_kmult_gap_hi) continue;
            const size_t len = gaps[gi].second - gaps[gi].first;
            if (is_exact_multiple(len, item.bytes)) {
              exact_idx = gi;
              break;
            }
          }
        }
        if (exact_idx != gaps.size()) {
          commit_into_gap(exact_idx, item);
        } else {
          leftover.push_back(item);
        }
      }
      if (leftover_gaps_out) *leftover_gaps_out = gaps;

      // Pass 2: largest-gap first, falling back to best-fit for tight cross-size packing.
      auto run_pass2 = [&](bool best_fit) -> bool {
        auto g = gaps;
        auto res = result;
        size_t me = max_end;
        for (const auto& item : leftover) {
          size_t pick = g.size();
          size_t pick_len = best_fit ? std::numeric_limits<size_t>::max() : 0;
          for (size_t gi = 0; gi < g.size(); ++gi) {
            const size_t len = g[gi].second - g[gi].first;
            if (len < item.bytes) continue;
            if ((!best_fit && len > pick_len) || (best_fit && len < pick_len)) {
              pick_len = len;
              pick = gi;
            }
          }
          if (pick == g.size()) return false;
          const size_t off = g[pick].first;
          const size_t end = off + item.bytes;
          res.push_back(SharedPoolSlot{item.tid, off, item.bytes});
          if (end > me) me = end;
          const size_t next_lo = align256(end);
          if (next_lo < g[pick].second) g[pick].first = next_lo;
          else g.erase(g.begin() + ptrdiff_t(pick));
        }
        *placed_out = std::move(res);
        *end_out = me;
        return true;
      };
      if (run_pass2(/*best_fit=*/false)) return true;
      return run_pass2(/*best_fit=*/true);
    };

    std::vector<SharedPoolSlot> placed;
    size_t end_b = 0;
    std::vector<std::pair<size_t, size_t>> left_gaps;
    if (try_place_in_gaps(kept, incoming, &placed, &end_b, &left_gaps)) {
      for (const auto& s : placed) (*out_layout)[s.tid] = s;
      *out_end_bytes = end_b;
      return true;
    }
    if (max_stage <= 0) return false;

    // Stage 1: per-size-class interior hole-closing + Stage 1b lockstep boundary/tail transfer.
    std::vector<SharedPoolSlot> stage1_keep = kept;
    std::vector<SharedPoolItem> stage1_in = incoming;
    std::vector<std::pair<size_t, size_t>> stage1_gaps = left_gaps;
    if (max_stage == 1) {
      std::vector<SharedPoolSlot>& work_keep = stage1_keep;
      std::vector<SharedPoolItem>& work_in = stage1_in;
      std::vector<std::pair<size_t, size_t>>& cur_gaps = stage1_gaps;
      const size_t max_stage1_pops = std::min<size_t>(work_keep.size() / 2u, 256u);
      size_t stage1_popped = 0;
      {
        bool popped_any = false;
        for (const auto& [g_lo, g_hi] : cur_gaps) {
          if (stage1_popped >= max_stage1_pops) break;
          if (g_hi >= ceiling) continue;
          const size_t len = g_hi - g_lo;
          if (len < kAlign) continue;
          auto pop_matching_for_hole = [&](size_t h_len, size_t h_hi) -> bool {
            size_t pick = work_keep.size();
            for (size_t idx = work_keep.size(); idx-- > 0;) {
              const SharedPoolSlot& s = work_keep[idx];
              if (s.offset < h_hi) break;
              const size_t stride = align256(s.bytes);
              if (s.bytes <= h_len && stride > 0 && ((h_len - s.bytes) % stride) < kAlign) {
                pick = idx;
                break;
              }
            }
            if (pick == work_keep.size()) return false;
            const SharedPoolSlot s = work_keep[pick];
            work_keep.erase(work_keep.begin() + ptrdiff_t(pick));
            work_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            ++stage1_popped;
            popped_any = true;
            return true;
          };
          size_t rem_len = len;
          while (rem_len >= kAlign && stage1_popped < max_stage1_pops) {
            const size_t before = work_in.size();
            if (!pop_matching_for_hole(rem_len, g_hi)) break;
            const size_t popped_stride = align256(work_in[before].bytes);
            if (popped_stride == 0 || popped_stride >= rem_len) break;
            rem_len -= popped_stride;
          }
        }
        if (popped_any && try_place_in_gaps(work_keep, work_in, &placed, &end_b, &cur_gaps)) {
          for (const auto& s : placed) (*out_layout)[s.tid] = s;
          *out_end_bytes = end_b;
          return true;
        }
      }

      if (!cur_gaps.empty() && !work_keep.empty()) {
        size_t big_lo = 0, big_hi = 0, big_len = 0;
        for (const auto& [lo, hi] : cur_gaps) {
          if (hi >= ceiling) continue;
          if (hi > lo && hi - lo > big_len) {
            big_len = hi - lo;
            big_lo = lo;
            big_hi = hi;
          }
        }
        if (big_len == 0) {
          for (const auto& [lo, hi] : cur_gaps) {
            if (hi > lo && hi - lo > big_len) {
              big_len = hi - lo;
              big_lo = lo;
              big_hi = hi;
            }
          }
        }
        {
          std::vector<SharedPoolSlot> slide_keep = work_keep;
          std::vector<SharedPoolItem> slide_in = work_in;
          size_t cur_lo = big_lo;
          for (int k = 0; k < 20 && slide_keep.size() > 3; ++k) {
            size_t lpick = slide_keep.size();
            for (size_t idx = slide_keep.size(); idx-- > 0;) {
              if (slide_keep[idx].offset + slide_keep[idx].bytes <= cur_lo) {
                if (slide_keep[idx].bytes <= (size_t(32) << 20)) lpick = idx;
                break;
              }
            }
            if (lpick != slide_keep.size()) {
              const SharedPoolSlot s = slide_keep[lpick];
              cur_lo = s.offset;
              slide_keep.erase(slide_keep.begin() + ptrdiff_t(lpick));
              slide_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            }
            for (int t = 0; t < 2 && !slide_keep.empty(); ++t) {
              if (slide_keep.back().bytes > (size_t(32) << 20)) break;
              const SharedPoolSlot s = slide_keep.back();
              slide_keep.pop_back();
              slide_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            }
            if (try_place_in_gaps(slide_keep, slide_in, &placed, &end_b, nullptr, big_hi)) {
              for (const auto& ps : placed) (*out_layout)[ps.tid] = ps;
              *out_end_bytes = end_b;
              return true;
            }
          }
        }
        {
          std::vector<SharedPoolSlot> slide_keep = work_keep;
          std::vector<SharedPoolItem> slide_in = work_in;
          size_t cur_hi = big_hi;
          for (int k = 0; k < 24 && !slide_keep.empty(); ++k) {
            size_t pick = slide_keep.size();
            for (size_t idx = 0; idx < slide_keep.size(); ++idx) {
              if (slide_keep[idx].offset >= cur_hi) {
                if (slide_keep[idx].bytes <= (size_t(32) << 20)) pick = idx;
                break;
              }
            }
            if (pick == slide_keep.size()) break;
            const SharedPoolSlot s = slide_keep[pick];
            cur_hi = s.offset + s.bytes;
            slide_keep.erase(slide_keep.begin() + ptrdiff_t(pick));
            slide_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            if (try_place_in_gaps(slide_keep, slide_in, &placed, &end_b, nullptr, cur_hi)) {
              for (const auto& ps : placed) (*out_layout)[ps.tid] = ps;
              *out_end_bytes = end_b;
              return true;
            }
          }
        }
      }
    }

    // Stage 2: Minimal boundary compaction fallback (tail first, then front) — tried BEFORE whole-zone defrag.
    if (max_stage == 1) {
      const size_t max_pop = kept.size() / 2u;
      {
        std::vector<SharedPoolSlot> pop_order = kept;
        std::vector<SharedPoolItem> trial_in = incoming;
        size_t popped = 0;
        size_t step = 2;
        while (popped < max_pop) {
          const size_t take = std::min(step, max_pop - popped);
          for (size_t k = 0; k < take; ++k) {
            const SharedPoolSlot s = pop_order.back();
            pop_order.pop_back();
            trial_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
          }
          popped += take;
          if (try_place_in_gaps(pop_order, trial_in, &placed, &end_b)) {
            for (const auto& s : placed) (*out_layout)[s.tid] = s;
            *out_end_bytes = end_b;
            return true;
          }
          step = std::min<size_t>(step * 2u, 64u);
        }
      }
      if (kept.front().offset > min_base && max_pop > 0) {
        std::vector<SharedPoolItem> trial_in = incoming;
        size_t front_popped = 0;
        size_t step = 2;
        while (front_popped < max_pop) {
          const size_t take = std::min(step, max_pop - front_popped);
          for (size_t k = 0; k < take; ++k) {
            const SharedPoolSlot& s = kept[front_popped + k];
            trial_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
          }
          front_popped += take;
          std::vector<SharedPoolSlot> rem(kept.begin() + ptrdiff_t(front_popped), kept.end());
          if (try_place_in_gaps(rem, trial_in, &placed, &end_b)) {
            for (const auto& s : placed) (*out_layout)[s.tid] = s;
            *out_end_bytes = end_b;
            return true;
          }
          step = std::min<size_t>(step * 2u, 64u);
        }
      }
      return false;
    }

    // Stage 3 (max_stage >= 2): Fragmented-zone slab defragmentation (only after zero-pop + Stage 1/1b/2 fail).
    // Compacts movable expert zones (Zones 2 and 4) while keeping drafter/KV/dense Zones 0, 1, and 3 stationary.
    if (!left_gaps.empty() && !kept.empty()) {
      struct ZoneSpan {
        size_t lo = std::numeric_limits<size_t>::max();
        size_t hi = 0;
        size_t movable_count = 0;
      };
      ZoneSpan spans[5];
      size_t z3_lo = std::numeric_limits<size_t>::max();
      size_t z3_hi = 0;
      for (const auto& s : kept) {
        const uint8_t z = zone_of(s.tid);
        if (z == 3) {
          z3_lo = std::min(z3_lo, s.offset);
          z3_hi = std::max(z3_hi, s.offset + s.bytes);
          continue;
        }
        if ((z != 2 && z != 4) || s.bytes > (size_t(32) << 20)) continue;
        spans[z].lo = std::min(spans[z].lo, s.offset);
        spans[z].hi = std::max(spans[z].hi, s.offset + s.bytes);
        ++spans[z].movable_count;
      }
      const bool has_z3 = (z3_lo < z3_hi);
      size_t pre_z3_gaps = 0;
      size_t post_z3_gaps = 0;
      for (const auto& [glo, ghi] : left_gaps) {
        if (ghi >= ceiling || ghi <= glo) continue;
        const size_t glen = ghi - glo;
        if (has_z3) {
          if (ghi <= z3_lo) pre_z3_gaps += glen;
          else if (glo >= z3_hi) post_z3_gaps += glen;
        } else {
          pre_z3_gaps += glen;
        }
      }
      auto try_defrag_filter = [&](auto&& should_pop) -> bool {
        std::vector<SharedPoolSlot> defrag_keep;
        std::vector<SharedPoolItem> defrag_in = incoming;
        defrag_keep.reserve(kept.size());
        bool any_pop = false;
        for (const auto& s : kept) {
          const uint8_t z = zone_of(s.tid);
          if ((z == 2 || z == 4) && s.bytes <= (size_t(32) << 20) && should_pop(s, z)) {
            defrag_in.push_back({s.tid, s.bytes, z});
            any_pop = true;
          } else {
            defrag_keep.push_back(s);
          }
        }
        if (!any_pop) return false;
        if (try_place_in_gaps(defrag_keep, defrag_in, &placed, &end_b)) {
          for (const auto& ps : placed) (*out_layout)[ps.tid] = ps;
          *out_end_bytes = end_b;
          return true;
        }
        return false;
      };
      if (has_z3) {
        const bool try_pre_first = (pre_z3_gaps >= post_z3_gaps);
        auto try_side = [&](bool pre_side) -> bool {
          if (pre_side) {
            return try_defrag_filter([&](const SharedPoolSlot& s, uint8_t) { return s.offset + s.bytes <= z3_lo; });
          }
          return try_defrag_filter([&](const SharedPoolSlot& s, uint8_t) { return s.offset >= z3_hi; });
        };
        if (try_side(try_pre_first)) return true;
        if (try_side(!try_pre_first)) return true;
      }
      if ((spans[2].movable_count + spans[4].movable_count) > 0) {
        if (try_defrag_filter([](const SharedPoolSlot&, uint8_t) { return true; })) return true;
      }
    }
    return false;
  };

  if (prev_layout && !prev_layout->empty()) {
    const size_t soft_ceiling =
        (params.max_soft_ceiling > strict_ceiling)
            ? std::min(strict_ceiling + 4u * gran, (params.max_soft_ceiling / gran) * gran)
            : size_t(0);
    // Ordered strictly by relocation cost:
    //   Pass A (0 relocations): strict -> already-mapped hint -> bounded soft slack (<= 4 granules within VRAM cap).
    //   Pass B (minimal hole-closing / tail compaction): strict -> hint -> soft.
    //   Pass C (zone-local expert slab defrag, Zone 0/1/3 stationary): strict -> hint -> soft.
    for (int stage = 0; stage <= 2; ++stage) {
      if (try_inplace_with_ceiling(strict_ceiling, stage)) return true;
      if (hint_ceiling > strict_ceiling && try_inplace_with_ceiling(hint_ceiling, stage)) return true;
      if (soft_ceiling > std::max(strict_ceiling, hint_ceiling) && try_inplace_with_ceiling(soft_ceiling, stage)) {
        return true;
      }
    }
  }

  size_t cursor = min_base;
  for (const auto& it : ordered) {
    cursor = align256(cursor);
    (*out_layout)[it.tid] = SharedPoolSlot{it.tid, cursor, it.bytes};
    cursor += it.bytes;
  }
  *out_end_bytes = cursor;
  return false;
}

}  // namespace flyx::cuda::paged
