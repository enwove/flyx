// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure interface describing an arbitrary sparse KV indexer (e.g. Strata 2-bit/3-bit, Quest, NSA, etc.)
// and the three-tier exact-KV placement model consumed by the planner and backends without coupling core/plan/
// to any concrete indexing algorithm.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace flyx::interfaces {

// Exact-KV tier for an indexed attention layer during decode:
//   - vram:             exact KV resides in GPU VRAM (0 PCIe cost; highest VRAM footprint).
//   - pinned_zero_copy: exact KV resides in GPU-accessible pinned host RAM (direct PCIe gather; 0 VRAM).
//   - pageable_staged:  exact KV resides in pageable host RAM with a tiny VRAM tail ring + mapped bounce gather
//                       (0 Pinned RAM, ~1-2 MiB VRAM tail ring; bit-exact sparse refine).
enum class SparseKvTier : uint8_t {
  vram = 0,
  pinned_zero_copy = 1,
  pageable_staged = 2,
};

// Indexer-agnostic parameter descriptor supplied by a model/engine policy to UnifiedPlanner.
// core/plan/ prices scan cost, quality floor, and expected sparse refine bytes solely from these fields.
//
// One description for both families:
//   - an optional low-bit copy (Strata): bits_per_elem > 0, a ratio budget (select_denom / least / most), and the
//     planner may run it or read the exact K/V whole (WorkBatch::kv_indexer, ManifestRequest::kv_indexed);
//   - a native indexer (the model's own selection, e.g. Qwen4's QSA): `native`, no low-bit copy (bits_per_elem 0), a
//     fixed budget of `keep_blocks` whole blocks of `block_tokens` (grouped_indexer).  It is the model's math: always
//     on, never a placement the planner switches, its index keys the model's own state.  A manifest names it per visit
//     (ResourceManifest::kv_indexers, ResourceStep::kv_indexer), never for the whole model.
// The fields after fixed_scan_overhead_ms are appended, so an aggregate initialization of the ones before keeps its
// meaning (a ratio budget, not native).
struct KvIndexerSpec {
  std::string name;                // Descriptive label (e.g. "strata-2bit", "quest-16"); never branched on in planner
  int bits_per_elem = 2;           // Compressed index bits per K/V element (0: no low-bit copy)
  int block_tokens = 2;            // Selection granularity in tokens (2 for pair-wise indexers, 16/64 for block indexers)
  int min_quality_ctx = 4096;      // Gate 5 quality floor: below this active ctx, prefer exact unless VRAM overflows
  int select_denom = 16;           // Fraction denominator: selects ~total_blocks / select_denom blocks
  int select_least = 64;           // Minimum selected blocks per head
  int select_most = 512;           // Maximum selected blocks per head
  int recent_tokens = 256;         // Recent exact tail window kept exact / in VRAM tail ring
  double fixed_scan_overhead_ms = 0.0;  // Optional per-visit scan+select floor (<= 0: use HardwareSpeeds probe)
  // > 0: a fixed budget, at most this many whole blocks a row (the ratio fields above unused); 0: the ratio budget.
  int keep_blocks = 0;
  // The model's own selection (see above): never switched off, no low-bit copy; it states a fixed budget.
  bool native = false;

  // A fixed budget's tokens (keep_blocks whole blocks); 0 for a ratio budget and for a fixed one that is not whole
  // (no block size or no block kept).  Two ints: their product fits.
  int64_t budget_tokens() const noexcept {
    if (block_tokens <= 0 || keep_blocks <= 0) return 0;
    return int64_t(block_tokens) * int64_t(keep_blocks);
  }
  bool fixed_budget() const noexcept { return keep_blocks > 0 || native; }
  bool has_low_bit_copy() const noexcept { return !native && bits_per_elem > 0; }
  // Describes a selection a row can make: a native or fixed budget needs whole blocks kept and no low-bit copy on a
  // native one; a ratio budget needs a block size and a denominator.
  bool valid() const noexcept {
    if (block_tokens <= 0) return false;
    if (fixed_budget()) return budget_tokens() > 0 && !(native && bits_per_elem != 0);
    return select_denom > 0;
  }

  // Expected exact tokens refined per query row at `active_ctx`.  A fixed budget: min(active_ctx, budget_tokens())
  // (none negative); one that is not valid claims no saving (every position).
  int64_t expected_selected_tokens(int64_t active_ctx) const noexcept {
    const int64_t eff_ctx = std::max<int64_t>(active_ctx, 0);
    if (fixed_budget()) {
      const int64_t budget = valid() ? budget_tokens() : 0;
      return budget > 0 ? std::min(eff_ctx, budget) : eff_ctx;
    }
    const int64_t blk = std::max(block_tokens, 1);
    const int64_t total_blocks = (eff_ctx + blk - 1) / blk;
    const int64_t denom = std::max(select_denom, 1);
    int64_t sel_blocks = total_blocks / denom;
    if (select_least > 0) sel_blocks = std::max<int64_t>(sel_blocks, int64_t(select_least));
    if (select_most > 0) sel_blocks = std::min<int64_t>(sel_blocks, int64_t(select_most));
    sel_blocks = std::min(sel_blocks, total_blocks);
    return sel_blocks * blk;
  }

  // Expected exact bytes fetched per query row for a plane/layer with `bytes_per_token`.
  uint64_t expected_selected_bytes(int64_t active_ctx, uint64_t bytes_per_token) const noexcept {
    return uint64_t(expected_selected_tokens(active_ctx)) * bytes_per_token;
  }

  // ---- What a fixed budget's row reads beside its selected blocks (each 0 for a ratio budget or an invalid one) ----

  // The open (incomplete) last block a row past the budget reads whole beside its kept complete blocks: `visible`
  // modulo block_tokens (CUDA indexed attention: count = min(groups, keep) * group + visible % group).  0 while the
  // budget holds every position the row sees (expected_selected_tokens is then all of them).
  int64_t open_block_tokens(int64_t visible) const noexcept {
    const int64_t eff = std::max<int64_t>(visible, 0);
    const int64_t budget = fixed_budget() && valid() ? budget_tokens() : 0;
    return budget > 0 && eff > budget ? eff % int64_t(block_tokens) : 0;
  }
  // The exact tokens one row that sees `visible` positions reads: its selected blocks and its open block, never more
  // than it sees.  A ratio budget: expected_selected_tokens.
  int64_t exact_read_tokens(int64_t visible) const noexcept {
    const int64_t eff = std::max<int64_t>(visible, 0);
    return std::min(eff, expected_selected_tokens(eff) + open_block_tokens(eff));
  }
  // The first `visible` at which a row reads fewer positions than it sees: one block past the budget,
  // (keep_blocks + 1) * block_tokens (CUDA kv_storage::qsa_sink); rows that see fewer read them all.  0: no valid
  // fixed budget.
  int64_t sparse_from_tokens() const noexcept {
    const int64_t budget = fixed_budget() && valid() ? budget_tokens() : 0;
    return budget > 0 ? budget + int64_t(block_tokens) : 0;
  }
  // Positions `rows` consecutive rows read at least once, the last of them seeing `visible`: the last row's exact read
  // and, for each earlier row, at most one row's largest read (budget + block - 1, never past what it sees), never
  // more than `visible`.  An upper bound of their union (no overlap of their selections is assumed), exact for one row.
  int64_t rows_read_tokens(int64_t visible, int64_t rows) const noexcept {
    const int64_t eff = std::max<int64_t>(visible, 0);
    const int64_t last = exact_read_tokens(eff);
    if (rows <= 1 || last >= eff) return last;
    const int64_t budget = fixed_budget() && valid() ? budget_tokens() : 0;
    const int64_t per = budget > 0 ? std::min(eff, budget + int64_t(block_tokens) - 1) : last;
    if (per <= 0) return last;
    if (rows - 1 > (eff - last) / per) return eff;
    return std::min(eff, last + (rows - 1) * per);
  }
  // The mean of exact_read_tokens over `rows` rows seeing first_visible, first_visible + 1, ... (a prompt pass's rows,
  // each one position more), in closed form; an invalid fixed budget: the mean of what they see (no saving); a ratio
  // budget: the last row's expected_selected_tokens.
  double mean_read_tokens(int64_t first_visible, int64_t rows) const noexcept {
    if (rows <= 0) return 0.0;
    const int64_t a = std::max<int64_t>(first_visible, 0);
    const int64_t b = a + rows - 1;  // the last row's visible
    const int64_t budget = fixed_budget() && valid() ? budget_tokens() : 0;
    if (budget <= 0) {
      if (fixed_budget()) return (double(a) + double(b)) * 0.5;
      return double(expected_selected_tokens(b));
    }
    // Rows seeing v <= budget read v; past it, budget + v % block.
    auto sum_range = [](int64_t lo, int64_t hi) {  // lo + ... + hi, hi >= lo
      return (double(lo) + double(hi)) * double(hi - lo + 1) * 0.5;
    };
    const int64_t g = int64_t(block_tokens);
    auto sum_mod = [g](int64_t x) {  // sum of v % g over v in [0, x]; 0 for x < 0
      if (x < 0) return 0.0;
      const int64_t periods = (x + 1) / g, rest = (x + 1) % g;
      return double(periods) * double(g) * double(g - 1) * 0.5 + double(rest) * double(rest - 1) * 0.5;
    };
    double sum = 0.0;
    if (a <= budget) sum += sum_range(a, std::min(b, budget));
    if (b > budget) {
      const int64_t lo = std::max(a, budget + 1);
      sum += double(b - lo + 1) * double(budget) + (sum_mod(b) - sum_mod(lo - 1));
    }
    return sum / double(rows);
  }

  // Convenience builder for a 2-bit / 3-bit pair-wise KV indexer (called by engine/model config, not core/plan/).
  static KvIndexerSpec pair_indexer(std::string label, int bits = 2, int denom = 16, int least = 64, int most = 512,
                                    int recent = 256, int min_ctx = 4096, double scan_ovh_ms = 0.0) {
    KvIndexerSpec s;
    s.name = std::move(label);
    s.bits_per_elem = bits;
    s.block_tokens = 2;
    s.min_quality_ctx = min_ctx;
    s.select_denom = denom;
    s.select_least = least;
    s.select_most = most;
    s.recent_tokens = recent;
    s.fixed_scan_overhead_ms = scan_ovh_ms;
    return s;
  }

  // A native grouped indexer (the model's own: e.g. Qwen4 QSA, its group and token_budget / group): rows keep at most
  // `keep_groups` whole groups of `group_tokens` positions (expected_selected_tokens(ctx) = min(ctx, group_tokens *
  // keep_groups)) plus their open group (open_block_tokens), no low-bit copy, no quality floor (min_quality_ctx 0: the
  // model always runs it).  A group or a keep <= 0 makes an invalid spec (valid() false) that claims no saving.
  static KvIndexerSpec grouped_indexer(int group_tokens, int keep_groups) {
    KvIndexerSpec s;
    s.name = "native-grouped";  // short: no allocation
    s.bits_per_elem = 0;
    s.block_tokens = group_tokens > 0 ? group_tokens : 0;
    s.min_quality_ctx = 0;
    s.select_denom = 1;
    s.select_least = 0;
    s.select_most = 0;
    s.recent_tokens = 0;
    s.fixed_scan_overhead_ms = 0.0;
    s.keep_blocks = keep_groups > 0 ? keep_groups : 0;
    s.native = true;
    return s;
  }
  // The same from a description's group and token budget (flyx_attn_block::group_size, token_budget): a whole number
  // of groups, as the backend binds it (group > 0, budget >= group, budget % group == 0); anything else gives the
  // invalid spec (no saving claimed).  The one rule the model's manifest and the planner's work model share.
  static KvIndexerSpec grouped_indexer_of_budget(int group_tokens, int token_budget) {
    const bool whole = group_tokens > 0 && token_budget >= group_tokens && token_budget % group_tokens == 0;
    return grouped_indexer(whole ? group_tokens : 0, whole ? token_budget / group_tokens : 0);
  }

  // Same selection (the label aside).
  bool same_selection(const KvIndexerSpec& o) const noexcept {
    return bits_per_elem == o.bits_per_elem && block_tokens == o.block_tokens && min_quality_ctx == o.min_quality_ctx &&
           select_denom == o.select_denom && select_least == o.select_least && select_most == o.select_most &&
           recent_tokens == o.recent_tokens && fixed_scan_overhead_ms == o.fixed_scan_overhead_ms &&
           keep_blocks == o.keep_blocks && native == o.native;
  }
};

// Per-visit metadata describing active sparse KV fetching state.
struct SparseKvSelectionMeta {
  int visit = -1;
  int64_t active_ctx = 0;
  int selected_blocks = 0;
  int block_tokens = 2;
  SparseKvTier tier = SparseKvTier::vram;
};

}  // namespace flyx::interfaces
