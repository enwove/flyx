// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Indexed sparse attention (QSA): its indexer's scores and selection, and a layer's K/V read by selection from host
// memory (qsa_index.cu, qsa_score.cu, qsa_select.cu, indexed_attention.cu, qsa_cache.cu).
#pragma once

#include <algorithm>
#include <cstddef>

#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

// Rows a tile scores and selects at once (kIndexTile, at most kIndexTileMax where the
// scores' buffer takes them), the splits of the decode attention, and the chunks of the 2-stage select (past
// kQsaSelectSplitMin groups).  A QSA cache (QsaCache) prepares and attends kQsaCacheTile rows of a tile at a time: its
// misses and the session's spill cells hold that many rows' groups.
constexpr int kIndexTile = 64;
constexpr int kIndexTileMax = 512;
constexpr size_t kQsaScoreBudget = 32ull << 20;
constexpr int kQsaCacheTile = 8;
constexpr int kQsaDecodeSplits = 32;
constexpr int kQsaSelectChunks = 32;
constexpr int kQsaSelectSplitMin = 16384;

// Full-capacity score tile: the most rows (at least FLYX_MAX_ROWS, at most kIndexTileMax) whose full-cap score rows
// fit within kQsaScoreBudget bytes.
inline int qsa_static_score_tile(int cap_stride) {
  const size_t row_bytes = size_t(std::max(1, cap_stride)) * sizeof(float);
  const size_t fit = kQsaScoreBudget / row_bytes;
  return std::clamp(int(std::min<size_t>(fit, size_t(kIndexTileMax))), FLYX_MAX_ROWS, kIndexTileMax);
}

struct QsaPassTiling {
  int stride = 1;       // score matrix row stride in floats
  int score_tile = 1;   // rows per qsa_score_and_select launch
  int attend_tile = 1;  // rows per qsa_selected_attention launch
};

// Size score_stride, score_tile, and attend_tile for a pass within the session's already-allocated index_scores_bytes
// and the rows its selections hold (selected_cap: a prompt pass's rows, its workspace's; a round's wide_rows, the
// session's). When dynamic_pos is false (CUDA graph capture / tree rounds, where device P->position varies
// across replays), keeps full-capacity stride and static_tile. When dynamic_pos is true (direct prefill pass at known
// host pos_end = position + rows), shrinks stride to the pass's actual group count (even-aligned when below cap_stride
// for 8-byte stores) so large-context sessions keep wide score tiles (kIndexTileMax rows at most) at short/medium
// positions, while attend_tile stays selected_cap so qsa_selected_attention fills the SMs even when score_tile shrinks
// at very long contexts.
inline QsaPassTiling qsa_pass_tiling(int cap_stride, int static_tile, size_t scores_bytes, int selected_cap, int group,
                                     int pos_end, bool dynamic_pos) {
  const int cap_s = std::max(1, cap_stride);
  const int att = std::max(1, selected_cap > 0 ? selected_cap : std::max(1, static_tile));
  if (!dynamic_pos || group <= 0 || scores_bytes == 0) {
    return {cap_s, std::clamp(static_tile, 1, att), att};
  }
  const int need = std::max(1, std::max(0, pos_end) / group + 1);
  const int stride = std::min(cap_s, (need + 1) & ~1);
  const size_t row_bytes = size_t(stride) * sizeof(float);
  const int fit = int(std::min<size_t>(size_t(std::min(att, kIndexTileMax)), scores_bytes / row_bytes));
  return {stride, std::clamp(fit, 1, att), att};
}

enum IndexPrec : int { kIndexFp32 = 0, kIndexFp16 = 1, kIndexFp8 = 2 };

// Materialized QSA indexer state: completed groups [0..max_groups) hold pooled, normalized, rotated keys in `groups`
// (fp32, fp16, or e4m3 with per-group float32 `group_scales`); `raw` is a fixed-size ring (multiple of ix.group)
// holding raw unpooled keys + 3 rotary coords for the current incomplete group, active pass rows, tree drafts, and
// rollback window.
struct IndexCache {
  void* groups = nullptr;
  float* group_scales = nullptr;
  float* raw = nullptr;
  int raw_ring = 0;
  int max_groups = 0;
  int prec = kIndexFp32;
};

constexpr size_t qsa_select_scratch_bytes(int max_rows, int keep) {
  return size_t(max_rows) * kQsaSelectChunks * keep * (sizeof(float) + sizeof(int));
}

// Whether the sparse attention kernels take an indexer of `heads` heads of `dim` dims (at most 256; in a release build,
// FLYX_TUNE_CANDIDATES off, 65 to 128: every released model's are 128), its keys in precision `prec` (IndexPrec; a
// release build: FP8, or with a DSA indexer binary16), and attention heads of hd dims (attention_head_dim's; a
// release build: 256).
bool index_fits(int heads, int dim);
bool index_prec_fits(int prec, bool dsa);
bool qsa_attention_fits(int hd);
struct SparseIndex {
  int dim, heads, group, keep, rot;
  double theta;
  MRoPE rope;
  const float *qn, *kn;
  float eps, offset;
  // FLYX_INDEX_QSA, or FLYX_INDEX_DSA (group 1, no rotary, no query norm; the DSA section below).  The
  // members after it are DSA's alone, and their defaults are QSA's.
  int mode = FLYX_INDEX_QSA;
  const float* kb = nullptr;  // DSA: the key LayerNorm's bias (kn its weight)
  float k_eps = 0.f;          // DSA: its eps
  int key_bits = 16;          // DSA: keys rounded to binary16 (16) or kept float32 (32) before they are cached
  const float* w = nullptr;   // DSA: the rows' head weights (index_w's outputs) [rows][ldw], row r proj's row r's
  int ldw = 0;
  float w_scale = 0.f;        // DSA: 1 / sqrt(dim heads)
  const float* key = nullptr;  // DSA: the rows' projected keys [rows][ldk] (index_k's rows, stacked in the attention's
  int ldk = 0;                 // w_in), row r proj's row r's; null: proj's key part, as QSA's
};
// A QSA layer's K/V in host memory, read by selection (qsa_cache.cu): every position in page-locked host memory
// (host_k, host_v: [cap][nkv][hd] binary16 or e4m3; host_ks, host_vs: FP8 scales [cap][nkv], null for binary16), and
// on the device the KvRef the layer writes and its attention reads: positions [0, sink) whole, then `slots` slots of a
// group's positions each, then a ring of `tail` cells (KvRef::slot_of: ring = sink + slots * group + tail, ring_pad
// = slots * group).  map (group_to_slot, [cap / group + 1]): the cell of group g's first position where g is cached
// or below sink, -2 - its first cell in `spill` where the tile reads it there (no slot left: spill, the session's,
// holds a tile's groups past the slots, kQsaCacheTile * keep at most), else -1; owner and stamp a slot's group (-1:
// none) and the tile that last read it.  The ring holds a
// pass's rows, what qsa_flush has not yet copied to host memory, and before P->position as many positions as the rows
// of this pass and of a round before it (wide_rows) leave of its tail, less a group: a selected group from there on is
// read in the ring (`window`, when set, at most that many: an ablation).  trace (qsa_trace, null: none): per tile its
// first row's position and selected groups, trace_cap tiles round.
// QSA host store modes: auto (-1, resolves by qsa_store_resolve: q4_0 over a binary16 cache, exact over an FP8 or
// NVFP4 one), exact (0), and the packed ones: q4_0 (1: WHT + ggml Q4_0, 18 B per 32 vals), k8v4 (2: K native FP8 when
// kv_fp8 else INT8 64-val blocks, V WHT + Q4_0).  The transform and formats follow Basalt's kv_q4 / kv_q8
// (docs/prior-art.md).
constexpr int kQsaStoreAuto = -1, kQsaStoreExact = 0, kQsaStoreQ4_0 = 1, kQsaStoreK8V4 = 2;
// auto: q4_0 over a binary16 cache (power-of-two head dims 32..256; exact otherwise); exact over FP8 and NVFP4 caches
// (over FP8, q4_0 or k8v4 added rounding past the owner's bar at 256K; NVFP4 is already 4-bit packed in host memory).
inline int qsa_store_resolve(int opt_mode, int hd, kv_storage::KvFormat fmt) {
  const bool valid_hd = hd >= 32 && hd <= 256 && (hd & (hd - 1)) == 0;
  if (opt_mode == kQsaStoreAuto)
    return valid_hd && fmt == kv_storage::KvFormat::binary16 ? kQsaStoreQ4_0 : kQsaStoreExact;
  return opt_mode;
}
__host__ __device__ inline int qsa_host_k_row(int mode, int nkv, int hd, kv_storage::KvFormat fmt) {
  if (mode == kQsaStoreQ4_0) return nkv * (hd / 32) * 18;
  if (mode == kQsaStoreK8V4) {
    if (fmt == kv_storage::KvFormat::fp8) return nkv * hd;
    const int blk = hd >= 64 ? 64 : hd;
    return nkv * (hd / blk) * (2 + blk);
  }
  return int(kv_storage::row_bytes(nkv, hd, fmt));
}
__host__ __device__ inline int qsa_host_v_row(int mode, int nkv, int hd, kv_storage::KvFormat fmt) {
  if (mode != kQsaStoreExact) return nkv * (hd / 32) * 18;
  return int(kv_storage::row_bytes(nkv, hd, fmt));
}
// Reuse distances of a tile's groups that the cache keeps (not below sink, not in the ring's window): how many tiles
// since the group was last selected, in log2 buckets (bucket b: [2^b, 2^(b+1)) tiles), groups never selected before
// apart (cold); a round's tiles and a prompt pass's apart.  The working sets they give price the cache
// (qsa_round_bytes, qsa_prompt_bytes).
constexpr int kQsaReuseBuckets = 24;
struct QsaCtl {
  int hand, now, host_hi, n_miss, done;  // now: the tiles prepared
  int round;                             // the tile is a round's (a pass of at most wide_rows rows)
  int n_spill;                           // the tile's groups in spill
  // Groups found and missed (fetched into slots, or into spill: overflow); positions copied to host memory; of those,
  // the rounds' tiles and what they missed.
  unsigned long long hits, missed, overflow, flushed;
  unsigned long long round_tiles, round_missed, round_overflow;
  unsigned long long reuse[kQsaReuseBuckets], reuse_cold, reuse_n;
  unsigned long long prompt_reuse[kQsaReuseBuckets], prompt_cold, prompt_n, prompt_tiles, prompt_rows;
};
struct QsaCache {
  void *host_k = nullptr, *host_v = nullptr;
  float *host_ks = nullptr, *host_vs = nullptr;
  int *map = nullptr, *owner = nullptr, *stamp = nullptr;
  int* misses = nullptr;  // [kQsaCacheTile * keep]: a tile's missed groups, then their slots (placed)
  int* placed = nullptr;   // a miss's slot, or -2 - its group's place in spill
  KvRef spill;             // device cells, kQsaCacheTile * keep groups (null k: none)
  QsaCtl* ctl = nullptr;
  int sink = 0, slots = 0, group = 0, tail = 0, window = 0, keep = 0, wide_rows = 0;
  int protect = 0;  // tiles a slot read lately stays (0: the hand takes any slot this tile did not read)
  int nkv = 0, row = 0;            // bytes a position of device k (and of v)
  int host_k_row = 0, host_v_row = 0;  // bytes a position of host_k and host_v (packed when packed_host())
  int host_store = 0;    // qsa_host_store: query-relative exact window (p < sink || p >= q - exact_window exact; else rounded)
  int exact_window = 0;  // W = keep * group when host_store != 0 (0 when host_store == 0)
  int* trace = nullptr;
  int trace_cap = 0;
  int* last = nullptr;  // [cap / group + 1]: the tile that last selected group g (0: none), for the reuse distances
  __host__ __device__ bool packed_host() const { return host_store != kQsaStoreExact; }
  // The positions before P->position the ring holds for reading in a pass writing `reach` rows past it.
  __host__ __device__ int ring_window(int reach) const {
    const int w = tail - (reach > wide_rows ? reach : wide_rows) - group;
    return window > 0 && window < w ? window : w;
  }
};
// Query-relative exact window for qsa_host_store (host_store == 0: disabled, zero extra work).
// When host_store != 0: for query at absolute position q attending to position p,
//   p < sink || p >= q - window  -> exact (device ring / sink),
//   sink <= p < q - window       -> store-rounded (cache slot / far spill, or on-the-fly rounded fallback).
// round_fallback: set when a narrow/round pass may attend to an uncached position in [sink, q - window)
// (e.g., rows > window - group + 1 on tiny models or direct calls without group_to_slot).
struct QsaExactWindow {
  int sink = 0;
  int window = 0;
  int host_store = 0;
  bool round_fallback = false;
};
// Before a pass writes (its rows take ring cells that positions before it may hold) or after (a prompt pass, whose
// rows are final): the positions [host_hi, P->position + add) from the device cells to host memory; a position below
// host_hi (a rewind) drops the cached groups from it on first.  host_hi is then P->position + add + coming: the
// `coming` positions past them the caller copies to host memory itself (flyx_seq::qsa_copy), ordered before anything
// reads them there.
void qsa_flush(const QsaCache& c, const KvRef& kv, const DevParams* p, int add, int coming, cudaStream_t st);
// Between a tile's selection and its attention: the groups its rows selected that neither sink nor the ring holds,
// into slots (from host memory), map updated (rows first .. first + n, n at most kQsaCacheTile, of a pass of `reach`
// rows past P->position; `selected` those rows').  With host_store != 0, fetches every selected group with any position
// in [sink, q - exact_window) (up to host_hi) into the cache slot or spill cell (decoding host_k/host_v, or rounding a
// pass's own rows from the ring), leaving the exact device ring untouched.
void qsa_prepare(const QsaCache& c, const int* selected, int first, int n, int reach, const KvRef& kv,
                 const DevParams* p, const TreeRows* tree, cudaStream_t st);
// Outside a pass: positions [host_hi, committed) to host memory, then every cached group from `pos` on forgotten and
// host_hi = pos (a rewind, a restore, a snapshot loaded: position pos); `pos` 0 forgets every cached group.
void qsa_sync(const QsaCache& c, const KvRef& kv, int committed, int pos, cudaStream_t st);
// The map and the slots as allocated: no group cached, host_hi 0.
void qsa_init(const QsaCache& c, int groups, cudaStream_t st);
// Prefill staging map for groups covering [0, base): groups below `sink` map in place to device `kv` (g * group),
// groups from `sink` up to `base` map into the staged `far` buffer (-2 - (g * group - sink)).
void qsa_stage_map(int* map, int sink, int base, int group, cudaStream_t st);
// A pass's own rows [pos_lo, pos_hi) that its later rows read rounded (R > W): from the ring (`src_kv.slot_of(pos)`)
// through qsa_store_round into the staged `dst` (at row `pos - c.sink`).
void qsa_stage_round(const QsaCache& c, const KvRef& dst, const KvRef& src_kv, int pos_lo, int pos_hi,
                     cudaStream_t st);
// Encode exact GPU ring rows [pos_lo, pos_hi) into packed contiguous device staging buffers (enc_k / enc_v) for
// async D2H DMA on qsa_side.st.  For k8v4 + fp8, K is copied as native FP8 (only V is WHT+Q4_0 encoded).
void qsa_encode(const QsaCache& c, const KvRef& kv, void* enc_k, void* enc_v, int pos_lo, int pos_hi, cudaStream_t st);
// Decode `count` packed host rows staged on device (`src_k`, `src_v`) into `dst` starting at row `dst_row_off`
// (scales dst.ks/dst.vs already copied to dst when fp8).  When skip_k is true (k8v4 + fp8 where K was DMA'd directly
// into dst.k), only V is decoded.
void qsa_stage_decode(const QsaCache& c, const KvRef& dst, const void* src_k, const void* src_v, int dst_row_off,
                      int count, bool skip_k, cudaStream_t st);

// The rows [first, first + n) a call works on, of a pass or round of `rows` rows from P's position (0: they end it);
// tree null: a chain.
struct QsaRows {
  int first, n;
  const DevParams* p;
  const TreeRows* tree = nullptr;
  int rows = 0;
};
// Where the rows' scores go, [tile, stride], and the groups picked from them, [n, keep] in ascending order.
struct QsaPicks {
  float* scores;
  int stride;
  int* selected;
  void* scratch = nullptr;  // qsa_select_scratch_bytes: for a round's rows, past kQsaSelectSplitMin groups
  int tile = 0;             // rows scored and picked at a time (0: all)
  // Bytes a DSA prompt pass may use for its converted keys until its groups are picked.
  void* keys = nullptr;
  size_t key_bytes = 0;
};
// An attention layer's heads: every row's q and gate (null: none), the K/V's cells, and where the rows' output goes.
struct QsaHeads {
  const float* q;
  KvRef kv;
  int nh, nkv, hd;
  const float* gate;
  int ld_gate;
  float* out;
};
// How the rows attend.  tensor_cores: the wide prompt pass's kernels (no tree).  Otherwise the decode / narrow kernel,
// FLYX_MAX_ROWS rows at a time in up to max_splits parts of the keys where `part` holds the parts' partials; on the
// tensor cores too (KernelOptions::rows_mma) where qsa_decode_tc_parts takes the shape and no rounded host store is
// read (its on-the-fly rounding is the float32 kernel's alone, so such a layer keeps that kernel at every row count),
// q and p in tc_parts binary16 parts: 0 the float32 kernel, -1 the default (three parts, 33-bit precision), 1 to 3 that
// many (rows_attention_parts).
// stage_q8: the rows also in 8 bits where split_out(L, rows, nh hd, true) puts them, k_stage_q8's bits: a prompt pass
// of more than FLYX_MAX_ROWS rows (the BlockUnion kernel writes them in place of `out`, which is then scratch; the
// others write `out` and stage it), or rows attended in parts.
struct QsaAttend {
  float* part = nullptr;
  int max_splits = 0;
  bool tensor_cores = false;
  int tc_parts = 0;
  bool stage_q8 = false;
};
// The cells of a layer's K/V in host memory (QsaCache::map and ::spill, or a prompt pass's staged ones).  A selected
// group's position before P->position is at map[g] + pos % group in QsaHeads::kv where map[g] >= 0 and at
// -2 - map[g] + pos % group in `spill` where map[g] <= -2; every other position (a group mapped -1, the rows' own, the
// trailing partial group, every position without a map) at kv.slot_of(tree_slot(pos)).  With exact.host_store != 0:
// positions p < exact.sink or p >= q - exact.window read exact kv.slot_of; positions between them read store-rounded
// values from map/spill (or on-the-fly fallback).  Which cells hold a position changes no bit of the output.
struct QsaHostCells {
  const int* map = nullptr;
  KvRef spill = {};
  QsaExactWindow exact = {};
};

// Step 1: rotate the rows' queries in `proj`, write their raw keys into `cache.raw`, and (when not in a tree)
// materialize any newly completed groups into `cache.groups`.
void qsa_write_index(const SparseIndex& index, float* proj, const IndexCache& cache, int rows, const DevParams* p,
                     const TreeRows* tree, const Launch& L);
// Step 2: the rows' scores of the materialized `cache.groups` (and of tree-crossing groups from `cache.raw`), a row's
// groups 0 .. its count - 1 in scores[n, stride], and of them the index.keep best: at a stride past
// kQsaSelectSplitMin, a launch of up to FLYX_MAX_ROWS rows in chunks where `scratch` takes them; any other launch whose
// stride passes 16385 (rows that may hold more groups than a block's registers, 16384) on k_select_long, its rows
// however short; the rest a block a row.
void qsa_score_groups(const SparseIndex& index, const float* proj, const IndexCache& cache, const QsaRows& rows,
                      float* scores, int stride, const Launch& L, bool tensor_cores = false);
void qsa_select_groups(const SparseIndex& index, const float* scores, int stride, int* selected, const QsaRows& rows,
                       const Launch& L, void* scratch = nullptr);
void qsa_score_and_select(const SparseIndex& index, const float* proj, const IndexCache& cache, const QsaRows& rows,
                          const QsaPicks& to, const Launch& L, bool tensor_cores = false);
// Step 3: the rows over their selected groups (`selected`: those rows') and the trailing partial group.  A caller that
// attends a pass in tiles (a hosted layer's kQsaCacheTile rows, launches of attend_tile rows) gives the pass's rows in
// QsaRows::rows.  On the tensor cores the BlockUnion kernel takes the rows at positions 8 b .. 8 b + 7 together: tiles
// cut at multiples of 8 positions give the whole pass's bits.
void qsa_selected_attention(const SparseIndex& index, const int* selected, const QsaHeads& heads, const QsaRows& rows,
                            const QsaAttend& how, const Launch& L, const QsaHostCells& host = {});
// The parts of its keys a row's decode / narrow attention is split into (by keep, group and max_splits alone).
int qsa_decode_splits(int keep, int group, int max_splits);
// The binary16 parts the decode / narrow tensor-core kernel takes q and p in for `tc_parts` (QsaAttend's) at a shape:
// 1 to 3, or 0 where it runs the float32 kernel (more than 8 query heads a KV head, head dims other than 128 and 256).
int qsa_decode_tc_parts(int tc_parts, int nh, int nkv, int hd);
// The three steps over the rows of a pass or round: picked `picks.tile` at a time into picks.selected[attend_tile,
// keep], then attended attend_tile at once (0: picks.tile).  With `qsa` (a layer's K/V in host memory): heads.kv is the
// cache's cells, each batch's rows prepared (qsa_prepare) and attended kQsaCacheTile at a time; `position` is then
// P->position, row 0's.
void indexed_attention(const SparseIndex& index, float* proj, const IndexCache& cache, const QsaPicks& picks,
                       const QsaHeads& heads, int rows, const DevParams* p, const TreeRows* tree, const QsaAttend& how,
                       const Launch& L, int attend_tile = 0, const QsaCache* qsa = nullptr, int position = 0);
// Compacts accepted tree rows in `cache.raw` and materializes newly completed groups into `cache.groups`.
void compact_index(const SparseIndex& index, const IndexCache& cache, const DevParams* p, const TreeRows* tree,
                   cudaStream_t st);
// ---- DSA: DeepSeek's lightning indexer on QSA's selector (qsa_index.cu, qsa_score.cu, qsa_select.cu) ----
// SparseIndex::mode FLYX_INDEX_DSA takes the QSA launchers above with groups of one position (group 1: a row's
// count is its position + 1, its own key among them), in template instances of their own:
//   * qsa_write_index: a row's key is LayerNorm(proj's key; kn, kb, k_eps) in float32 (mean and variance
//     in two passes, each over one fixed tree), rounded to binary16 (kv16_of, saturating as ops::round_kv16) where
//     key_bits is 16; it goes to the raw ring (float32 holding the rounded value, the 3 coordinates 0) and, off a
//     tree, to cache.groups at once (the group of one is complete).  The queries stay as projected (no norm, no
//     rotary).  compact_index moves a tree's accepted keys in the ring and caches them.
//   * qsa_score_groups: score(r, s) = sum_h fmaf(w[r][h] w_scale, max(0, q_h . key_s), acc), h in order, each dot
//     product float32 in QSA's lane order and tree (ops/qsa/ref.h dsa_score): signed.  A chain at 128 dims,
//     1, 2, 4 or 8 heads, binary16 or float32 keys and proj on 16 bytes runs on k_score_groups_oct's DSA instance,
//     every other launch on k_score_groups_vec's: the same bits, so a row's scores do not depend on its pass.
//     Under KernelOptions::flash_fp8 (L's), a prompt pass's chain (tensor_cores, no tree) at 128 dims, 4 heads (8 too
//     in a build with the tuning candidates), binary16 keys and proj on 16 bytes runs on FP8 tensor cores instead
//     (indexer_fp8.cu): each query head and each key times a power of two of its own, rounded to e4m3, the dot
//     products and the weighted sum over the heads in binary16.  Other bits than a round's, the same in every such
//     launch, wherever a pass starts or ends.
//     qsa_score_and_select then keeps what qsa_select_groups keeps of those scores without storing them (where
//     the stride passes 16385, keep is at most 2048 and `scores` holds a row's work; elsewhere through both): of
//     each row's keys that reach a bound taken from a sample of its scores, the best.
//   * qsa_select_groups, qsa_score_and_select: the keep best positions by DsaKey (every float in order on 32 bits,
//     -0 equal to +0, NaN below every number), ties to the earlier position, in ascending order (ops::qsa_positions
//     with ratio 1); QSA's select paths (the 2-stage, k_select_long, a block a row) by the same strides.
//   * qsa_selected_attention, indexed_attention: QSA's kernels at group 1 (no trailing partial group).

}  // namespace flyx::cuda
