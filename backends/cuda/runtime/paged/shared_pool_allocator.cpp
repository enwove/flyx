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
  std::unordered_map<int, uint64_t> order_by_tid;
  zone_by_tid.reserve(items.size());
  order_by_tid.reserve(items.size());
  for (const auto& it : items) {
    if (it.tid < 0 || it.bytes == 0) continue;
    ordered.push_back(it);
    zone_by_tid[it.tid] = it.zone;
    order_by_tid[it.tid] = it.order_key;
  }
  if (ordered.empty()) return false;

  auto zone_of = [&](int tid) -> uint8_t {
    const auto it = zone_by_tid.find(tid);
    return it != zone_by_tid.end() ? it->second : uint8_t(4);
  };
  auto order_of = [&](int tid) -> uint64_t {
    const auto it = order_by_tid.find(tid);
    return it != order_by_tid.end() ? it->second : uint64_t(0);
  };

  // Monotonic cold baseline ordering: lowest-offset tiers hold cheap-to-drop dual-copy weights in reverse layer order
  // (drafter -> head -> tail layers), while protected single-copy weights sit at the highest offsets untouched.
  std::sort(ordered.begin(), ordered.end(), [](const SharedPoolItem& a, const SharedPoolItem& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.order_key != b.order_key) return a.order_key < b.order_key;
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
          incoming.push_back({s.tid, s.bytes, zone_of(s.tid), order_of(s.tid)});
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

    auto is_movable_expert = [&](const SharedPoolSlot& s) noexcept -> bool {
      const uint8_t z = zone_of(s.tid);
      return (z == 2 || z == 4 || z == 6 || z == 7) && s.bytes <= (size_t(32) << 20);
    };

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
        // Find the largest gap so interior holes can be plugged with matching-size slots adjacent to it
        // (merging the freed space directly into the giant gap at 1 relocated object per hole).
        size_t big_lo = 0, big_hi = 0, big_len = 0;
        for (const auto& [lo, hi] : cur_gaps) {
          if (hi > lo && hi - lo > big_len) {
            big_len = hi - lo;
            big_lo = lo;
            big_hi = hi;
          }
        }
        for (const auto& [g_lo, g_hi] : cur_gaps) {
          if (stage1_popped >= max_stage1_pops) break;
          if (g_hi >= ceiling) continue;
          if (g_lo == big_lo && g_hi == big_hi) continue;
          const size_t len = g_hi - g_lo;
          if (len < kAlign) continue;
          auto pop_matching_for_hole = [&](size_t h_len, size_t h_hi) -> bool {
            // Priority 1: matching-size movable slot adjacent to big_gap (prefer pinned zones z < 5).
            size_t pick = work_keep.size();
            int best_rank = 100;
            for (size_t idx = 0; idx < work_keep.size(); ++idx) {
              const SharedPoolSlot& s = work_keep[idx];
              if (!is_movable_expert(s)) continue;
              const size_t stride = align256(s.bytes);
              if (s.bytes > h_len || stride == 0 || ((h_len - s.bytes) % stride) >= kAlign) continue;
              const bool adj_left = (s.offset + s.bytes <= big_lo && big_lo - (s.offset + s.bytes) < kAlign);
              const bool adj_right = (s.offset >= big_hi && s.offset - big_hi < kAlign);
              if (!adj_left && !adj_right) continue;
              const int rank = (zone_of(s.tid) < 6) ? 0 : 1;
              if (rank < best_rank) {
                best_rank = rank;
                pick = idx;
                if (rank == 0) break;
              }
            }
            if (pick != work_keep.size()) {
              const SharedPoolSlot s = work_keep[pick];
              if (s.offset + s.bytes <= big_lo && big_lo - (s.offset + s.bytes) < kAlign) big_lo = s.offset;
              else if (s.offset >= big_hi && s.offset - big_hi < kAlign) big_hi = s.offset + s.bytes;
              work_keep.erase(work_keep.begin() + ptrdiff_t(pick));
              work_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
              ++stage1_popped;
              popped_any = true;
              return true;
            }
            // Priority 2: highest-offset matching slot in pinned zones (z < 5) or after h_hi, avoiding
            // unnecessary churn on pageable high zones (z >= 5) when a pinned match exists.
            for (int pass = 0; pass < 2 && pick == work_keep.size(); ++pass) {
              for (size_t idx = work_keep.size(); idx-- > 0;) {
                const SharedPoolSlot& s = work_keep[idx];
                const uint8_t z = zone_of(s.tid);
                if (pass == 0 && (z >= 6 || !is_movable_expert(s))) continue;
                if (pass == 1 && s.offset < h_hi) break;
                if (s.offset >= g_lo && s.offset + s.bytes <= g_hi) continue;
                const size_t stride = align256(s.bytes);
                if (s.bytes <= h_len && stride > 0 && ((h_len - s.bytes) % stride) < kAlign) {
                  pick = idx;
                  break;
                }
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

      // Stage 1b-local: iterative cross-size hole coalescing across ALL fragmented interior gaps.
      // Expanding each fragmented interior hole (e.g. 2.36 MiB splinter or 8.46 MiB coda hole vs 4.48 MiB core
      // experts, ratio 17/9) by a few adjacent movable expert slots merges nearby splinters and eliminates residue
      // with < 1% pool churn instead of 50% boundary pop or whole-zone defrag.
      if (!cur_gaps.empty() && !work_keep.empty()) {
        std::vector<SharedPoolSlot> exp_keep = work_keep;
        std::vector<SharedPoolItem> exp_in = work_in;
        std::vector<std::pair<size_t, size_t>> exp_gaps = cur_gaps;
        size_t total_exp_pops = 0;
        constexpr size_t kMaxExpPops = 64u;
        for (int round = 0; round < 8 && total_exp_pops < kMaxExpPops && !exp_keep.empty(); ++round) {
          size_t min_in_stride = std::numeric_limits<size_t>::max();
          for (const auto& it : exp_in) min_in_stride = std::min(min_in_stride, align256(it.bytes));
          if (min_in_stride == std::numeric_limits<size_t>::max() || min_in_stride == 0) break;
          // Pick the interior gap with the largest fragmentation residue (prefer splinters < min_in_stride first
          // so bridging a nearby gap recovers 100% of the splinter cleanly).
          size_t best_gap_idx = exp_gaps.size();
          size_t best_res = 0;
          bool best_splinter = false;
          for (size_t gi = 0; gi < exp_gaps.size(); ++gi) {
            const auto [lo, hi] = exp_gaps[gi];
            if (hi >= ceiling || hi <= lo) continue;
            const size_t len = hi - lo;
            const size_t res = len % min_in_stride;
            if (res < kAlign) continue;
            const bool splinter = (len < min_in_stride);
            if (best_gap_idx == exp_gaps.size() || (splinter && !best_splinter) ||
                (splinter == best_splinter && res > best_res)) {
              best_gap_idx = gi;
              best_res = res;
              best_splinter = splinter;
            }
          }
          if (best_gap_idx == exp_gaps.size()) break;
          size_t exp_lo = exp_gaps[best_gap_idx].first;
          size_t exp_hi = exp_gaps[best_gap_idx].second;
          bool round_progressed = false;
          for (int k = 0; k < 16 && total_exp_pops < kMaxExpPops && !exp_keep.empty(); ++k) {
            size_t lpick = exp_keep.size();
            size_t rpick = exp_keep.size();
            for (size_t idx = exp_keep.size(); idx-- > 0;) {
              if (exp_keep[idx].offset + exp_keep[idx].bytes <= exp_lo) {
                if (is_movable_expert(exp_keep[idx])) lpick = idx;
                break;
              }
            }
            for (size_t idx = 0; idx < exp_keep.size(); ++idx) {
              if (exp_keep[idx].offset >= exp_hi) {
                if (is_movable_expert(exp_keep[idx])) rpick = idx;
                break;
              }
            }
            size_t pick = exp_keep.size();
            if (lpick != exp_keep.size() && rpick != exp_keep.size()) {
              // If another fragmented gap sits close on one side (e.g. a 50 MiB bridge to another splinter), expand
              // toward that gap first so the two gaps coalesce cleanly.
              size_t ldist = std::numeric_limits<size_t>::max();
              size_t rdist = std::numeric_limits<size_t>::max();
              for (size_t gi = 0; gi < exp_gaps.size(); ++gi) {
                if (gi == best_gap_idx || exp_gaps[gi].second >= ceiling) continue;
                if (exp_gaps[gi].second <= exp_lo) ldist = std::min(ldist, exp_lo - exp_gaps[gi].second);
                else if (exp_gaps[gi].first >= exp_hi) rdist = std::min(rdist, exp_gaps[gi].first - exp_hi);
              }
              const size_t kBridgeThresh = size_t(128) << 20;
              if (ldist < kBridgeThresh || rdist < kBridgeThresh) {
                pick = (ldist <= rdist) ? lpick : rpick;
              } else {
                const bool l_pin = zone_of(exp_keep[lpick].tid) < 6;
                const bool r_pin = zone_of(exp_keep[rpick].tid) < 6;
                if (l_pin != r_pin) pick = l_pin ? lpick : rpick;
                else pick = (exp_keep[lpick].bytes >= exp_keep[rpick].bytes) ? lpick : rpick;
              }
            } else {
              pick = (lpick != exp_keep.size()) ? lpick : rpick;
            }
            if (pick == exp_keep.size()) break;
            const SharedPoolSlot s = exp_keep[pick];
            if (pick == lpick) exp_lo = s.offset;
            else exp_hi = s.offset + s.bytes;
            exp_keep.erase(exp_keep.begin() + ptrdiff_t(pick));
            exp_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            ++total_exp_pops;
            round_progressed = true;
            std::vector<std::pair<size_t, size_t>> next_gaps;
            if (try_place_in_gaps(exp_keep, exp_in, &placed, &end_b, &next_gaps)) {
              for (const auto& ps : placed) (*out_layout)[ps.tid] = ps;
              *out_end_bytes = end_b;
              return true;
            }
            // If Pass 1 immediately re-filled the popped slot back into the same gap (no change to interior
            // fragmentation), expanding this gap further is a no-op; move on cleanly.
            if (next_gaps == exp_gaps) {
              exp_keep.insert(exp_keep.begin() + ptrdiff_t(pick), s);
              exp_in.pop_back();
              --total_exp_pops;
              round_progressed = false;
              break;
            }
            // Stop expanding this gap once its residue drops below 1 MiB (e.g. 7x8.07M vs 4.27M -> 0.95M) so
            // multiple gaps don't sum past an already-mapped hint_ceiling's slack.
            const size_t cur_res = (exp_hi - exp_lo) % min_in_stride;
            if (cur_res < (size_t(1) << 20)) {
              exp_gaps = std::move(next_gaps);
              break;
            }
            if (k == 15) exp_gaps = std::move(next_gaps);
          }
          if (!round_progressed) break;
        }
      }

      return false;
    }

    // Stage 2 (max_stage == 2): Lockstep boundary slide + minimal boundary compaction fallback (prefer pinned front
    // before pageable tail) — tried only AFTER Stage 1 local hole coalescing fails across hint/strict/soft ceilings.
    if (max_stage == 2) {
      if (!left_gaps.empty() && !kept.empty()) {
        size_t big_lo = 0, big_hi = 0, big_len = 0;
        for (const auto& [lo, hi] : left_gaps) {
          if (hi >= ceiling) continue;
          if (hi > lo && hi - lo > big_len) {
            big_len = hi - lo;
            big_lo = lo;
            big_hi = hi;
          }
        }
        if (big_len == 0) {
          for (const auto& [lo, hi] : left_gaps) {
            if (hi > lo && hi - lo > big_len) {
              big_len = hi - lo;
              big_lo = lo;
              big_hi = hi;
            }
          }
        }
        {
          std::vector<SharedPoolSlot> slide_keep = kept;
          std::vector<SharedPoolItem> slide_in = incoming;
          size_t cur_lo = big_lo;
          for (int k = 0; k < 20 && slide_keep.size() > 3; ++k) {
            size_t lpick = slide_keep.size();
            for (size_t idx = slide_keep.size(); idx-- > 0;) {
              if (slide_keep[idx].offset + slide_keep[idx].bytes <= cur_lo) {
                if (is_movable_expert(slide_keep[idx])) lpick = idx;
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
              if (!is_movable_expert(slide_keep.back())) break;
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
          std::vector<SharedPoolSlot> slide_keep = kept;
          std::vector<SharedPoolItem> slide_in = incoming;
          size_t cur_hi = big_hi;
          for (int k = 0; k < 24 && !slide_keep.empty(); ++k) {
            size_t pick = slide_keep.size();
            for (size_t idx = 0; idx < slide_keep.size(); ++idx) {
              if (slide_keep[idx].offset >= cur_hi) {
                if (is_movable_expert(slide_keep[idx])) pick = idx;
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
      const size_t max_pop = kept.size() / 2u;
      auto try_tail_pop = [&]() -> bool {
        if (max_pop == 0) return false;
        std::vector<SharedPoolSlot> pop_order = kept;
        std::vector<SharedPoolItem> trial_in = incoming;
        size_t popped = 0;
        size_t step = 2;
        while (popped < max_pop && !pop_order.empty()) {
          const size_t take = std::min(step, max_pop - popped);
          size_t took = 0;
          while (took < take && !pop_order.empty()) {
            if (!is_movable_expert(pop_order.back())) break;
            const SharedPoolSlot s = pop_order.back();
            pop_order.pop_back();
            trial_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            ++took;
          }
          if (took == 0) break;
          popped += took;
          if (try_place_in_gaps(pop_order, trial_in, &placed, &end_b)) {
            for (const auto& s : placed) (*out_layout)[s.tid] = s;
            *out_end_bytes = end_b;
            return true;
          }
          step = std::min<size_t>(step * 2u, 64u);
        }
        return false;
      };
      auto try_front_pop = [&]() -> bool {
        if (max_pop == 0) return false;
        std::vector<SharedPoolSlot> rem = kept;
        std::vector<SharedPoolItem> trial_in = incoming;
        size_t front_popped = 0;
        size_t step = 2;
        size_t scan = 0;
        while (front_popped < max_pop && scan < rem.size()) {
          const size_t take = std::min(step, max_pop - front_popped);
          size_t took = 0;
          while (took < take && scan < rem.size()) {
            if (!is_movable_expert(rem[scan])) {
              ++scan;
              continue;
            }
            const SharedPoolSlot s = rem[scan];
            rem.erase(rem.begin() + ptrdiff_t(scan));
            trial_in.push_back({s.tid, s.bytes, zone_of(s.tid)});
            ++took;
          }
          if (took == 0) break;
          front_popped += took;
          if (try_place_in_gaps(rem, trial_in, &placed, &end_b)) {
            for (const auto& s : placed) (*out_layout)[s.tid] = s;
            *out_end_bytes = end_b;
            return true;
          }
          step = std::min<size_t>(step * 2u, 64u);
        }
        return false;
      };
      const bool prefer_front = (!kept.empty() && zone_of(kept.back().tid) >= 6 && zone_of(kept.front().tid) < 6);
      if (prefer_front) {
        if (try_front_pop()) return true;
        if (try_tail_pop()) return true;
      } else {
        if (try_tail_pop()) return true;
        if (try_front_pop()) return true;
      }
      return false;
    }

    // Stage 3 (max_stage == 3): Fragmented-zone slab defragmentation (only after zero-pop + Stage 1/2 fail).
    // Compacts pinned movable expert zones (Zones 2 and 4) before touching pageable expert zones (Zones 6 and 7),
    // keeping drafter/KV/dense Zones 0, 1, 3, and 5 stationary.
    if (max_stage == 3 && !left_gaps.empty() && !kept.empty()) {
      struct ZoneSpan {
        size_t lo = std::numeric_limits<size_t>::max();
        size_t hi = 0;
        size_t movable_count = 0;
      };
      ZoneSpan spans[8];
      size_t z3_lo = std::numeric_limits<size_t>::max();
      size_t z3_hi = 0;
      for (const auto& s : kept) {
        const uint8_t z = zone_of(s.tid);
        if (z == 3) {
          z3_lo = std::min(z3_lo, s.offset);
          z3_hi = std::max(z3_hi, s.offset + s.bytes);
          continue;
        }
        if ((z != 2 && z != 4 && z != 6 && z != 7) || s.bytes > (size_t(32) << 20)) continue;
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
      auto try_defrag_filter = [&](bool include_pageable, auto&& should_pop) -> bool {
        std::vector<SharedPoolSlot> defrag_keep;
        std::vector<SharedPoolItem> defrag_in = incoming;
        defrag_keep.reserve(kept.size());
        bool any_pop = false;
        for (const auto& s : kept) {
          const uint8_t z = zone_of(s.tid);
          const bool movable_z = (z == 2 || z == 4) || (include_pageable && (z == 6 || z == 7));
          if (movable_z && s.bytes <= (size_t(32) << 20) && should_pop(s, z)) {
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
            return try_defrag_filter(false, [&](const SharedPoolSlot& s, uint8_t) { return s.offset + s.bytes <= z3_lo; });
          }
          return try_defrag_filter(false, [&](const SharedPoolSlot& s, uint8_t) { return s.offset >= z3_hi; });
        };
        if (try_side(try_pre_first)) return true;
        if (try_side(!try_pre_first)) return true;
      }
      if ((spans[2].movable_count + spans[4].movable_count) > 0) {
        if (try_defrag_filter(false, [](const SharedPoolSlot&, uint8_t) { return true; })) return true;
      }
      if ((spans[6].movable_count + spans[7].movable_count) > 0) {
        if (try_defrag_filter(true, [](const SharedPoolSlot&, uint8_t z) { return z == 6 || z == 7; })) return true;
        if (try_defrag_filter(true, [](const SharedPoolSlot&, uint8_t) { return true; })) return true;
      }
      return false;
    }

    // Stage 4 (max_stage == 4): Monotonic front-prefix slide (any zone or size, including drafter/head/dense)
    // before falling back to a full-pool cold repack. When a small min_base shift overlaps zone 0/1 or tight
    // inter-layer slack cannot close with expert-only swaps, sliding a bounded lowest-offset prefix preserves
    // the bulk of the pool stationary in-place in O(log K) trials.
    if (max_stage == 4 && !kept.empty()) {
      const size_t max_pop = std::min<size_t>(kept.size() / 4u, 256u);
      if (max_pop == 0) return false;
      size_t pop_n = 1;
      while (pop_n <= max_pop) {
        std::vector<SharedPoolSlot> trial_keep;
        std::vector<SharedPoolItem> trial_in = incoming;
        trial_keep.reserve(kept.size() - pop_n);
        trial_in.reserve(incoming.size() + pop_n);
        for (size_t i = 0; i < pop_n; ++i) {
          trial_in.push_back({kept[i].tid, kept[i].bytes, zone_of(kept[i].tid), order_of(kept[i].tid)});
        }
        trial_keep.insert(trial_keep.end(), kept.begin() + ptrdiff_t(pop_n), kept.end());
        if (try_place_in_gaps(trial_keep, trial_in, &placed, &end_b)) {
          for (const auto& s : placed) (*out_layout)[s.tid] = s;
          *out_end_bytes = end_b;
          return true;
        }
        if (pop_n == max_pop) break;
        pop_n = std::min(pop_n * 2u, max_pop);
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
    //   Stage 0 (0 relocations): strict -> already-mapped hint -> bounded soft slack (<= 4 granules within VRAM cap).
    //   Stage 1 (O(holes) local coalescing): already-mapped hint first (0 VMM, avoids churn) -> strict -> soft.
    //   Stage 2 (boundary compaction): hint -> strict -> soft.
    //   Stage 3 (zone-local expert slab defrag, Zone 0/1/3 stationary): hint -> strict -> soft.
    //   Stage 4 (monotonic edge-prefix compaction across all zones before full cold repack): hint -> strict -> soft.
    for (int stage = 0; stage <= 4; ++stage) {
      if (stage == 0) {
        if (try_inplace_with_ceiling(strict_ceiling, stage)) return true;
        if (hint_ceiling > strict_ceiling && try_inplace_with_ceiling(hint_ceiling, stage)) return true;
      } else {
        if (hint_ceiling > strict_ceiling && try_inplace_with_ceiling(hint_ceiling, stage)) return true;
        if (try_inplace_with_ceiling(strict_ceiling, stage)) return true;
      }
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
