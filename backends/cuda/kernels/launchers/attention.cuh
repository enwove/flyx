// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention: rounds, prompt passes (flash and split), the strata read, and what they need of a layer's q, k and v
// (attention*.cu, probe_gate.cu).
#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

struct KernelOptions;  // options.cuh

constexpr int32_t kHotFree = 0x7f7f7f7f;  // a slot no pair claims (what a memset of 0x7f bytes leaves)
// How many pairs of positions a row's strata attention refines: one in `denom` of a row's pairs, at
// least `least`; every pair when that is all of them; none when denom is 0.  The row's own position decides it.
struct StrataSel {
  int denom = 128, least = kv_storage::kStrataLeast;
  int recent = 0;  // and the pairs of the last `recent` positions, whatever their scores
  int most = 0;    // at most this many pairs (0: no bound), so that the refinement stops growing with the context
  __host__ __device__ static int pairs(int positions) { return positions / 2 + (positions & 1); }
  // A full quota of recent pairs leaves no place for a scored pair (the MTP window).
  bool recent_only() const { return denom > 0 && most > 0 && most == pairs(recent) && least <= most; }
  __host__ __device__ int recent_pairs(int total) const {
    const int ng = pairs(total), r = pairs(recent);
    return r < ng ? r : ng;
  }
  __host__ __device__ int groups(int total) const {
    return kv_storage::strata_groups(total, denom, least, recent_pairs(total), most);
  }
};
// A sequence's scratch for strata attention: the scan's log-sum-exp per pair and query head ([rows][nh][lse_stride],
// binary16) and the pairs the selection picked ([rows][nkv][sel_stride], their number [rows][nkv]).
// The correction's slices: a row's selected positions split among this many blocks a KV head, their changes summed in
// order after ([rows][nkv][slices][G][2 hd + 1] floats in `delta`).  A round's caches take kStrataSlices.  The MTP
// layer's copy, read by one row a draft step over few KV heads, takes kMtpStrataSlices, and kMtpStrataSplits key
// splits for its scan (regions/drafters.cpp mtp_draft_attention), so that the step keeps the GPU busy.  A cache's
// slices and splits never change with the rows, so a row's result does not (rule 4).
constexpr int kStrataSlices = 16;
constexpr int kMtpStrataSlices = 128;
constexpr int kMtpStrataSplits = 128;
// The attention blocks that read low-bit copies, the most of each: what their scratch is sized for.
struct StrataShape {
  int nh = 0;    // query heads; 0: no such block
  int nkv = 0;   // K/V heads
  int hd = 0;    // head dim
  int g_hd = 0;  // query heads a K/V head, times the head dim (0: nh / nkv * hd)
  void take(int block_nh, int block_nkv, int block_hd);
};
struct StrataScratch {
  __half* lse = nullptr;  // null for recent_only(): the selected pairs need no scores or candidate lists
  int* sel = nullptr;
  int* sel_n = nullptr;
  // When chunks > 1, each chunk's best pairs and their keys ([rows][nkv][chunks][sel_stride],
  // their number [rows][nkv][chunks]); unused (null) when chunks == 1 (direct-to-sel fast path).
  int* cand = nullptr;
  uint32_t* cand_key = nullptr;
  int* cand_n = nullptr;
  int chunks = 1;
  float* delta = nullptr;
  float* qr = nullptr;  // the rows' query vectors in the copy's basis ([rows][nh][hd])
  int lse_stride = 0, sel_stride = 0;
  StrataSel how;
  int slices = kStrataSlices;  // the correction's (kStrataSlices above)
};

// The keys [ks, ke) that split `split` of `splits` gives a row attending to `total` keys: as many splits as its
// keys fill, kAttnMinSplitKeys or more each, starting on 32-key boundaries.  It depends on the row's own position
// only, so a row gets the same splits whatever rows a round has.
constexpr int kAttnMinSplitKeys = 128;
constexpr int kAttnCoresSplits = 32;  // the most of a grid's splits the float32 kernels use (the rest: empty partials)
__host__ __device__ inline int attn_split_used(int total, int splits) {  // the splits [0, used) a row's keys fill
  const int fill = (total + kAttnMinSplitKeys - 1) / kAttnMinSplitKeys;
  return splits < (fill > 1 ? fill : 1) ? splits : (fill > 1 ? fill : 1);
}
__host__ __device__ inline void attn_split_range(int total, int split, int splits, int* ks, int* ke) {
  const int used = attn_split_used(total, splits);
  const int chunk = ((total + used - 1) / used + 31) & ~31;
  *ks = total < split * chunk ? total : split * chunk;
  *ke = total < *ks + chunk ? total : *ks + chunk;
}
// Key splits of a round's attention (the partials' slots): the tensor-core kernel uses up to 64, the float32 ones up
// to kAttnCoresSplits (fewer at short contexts); a relative attention's round kernel its 48 and the 16 of its far
// key tiles after them (kRelRoundPartSplits).
constexpr int kRoundSplits = 64;
// A round's key splits for an attention layer of nh query heads over nkv K/V heads of head dim hd: the count the
// GPU's own table names for the shape (round_splits_rule: the rows kernel's blocks in whole waves there), else
// kRoundSplits, but at head dim 512 (Gemma 4's global layers: one to four K/V heads, up to a few GB of them a token at
// 200K keys) one wave of the rows kernel's blocks (one an SM there): the device's SMs over the K/V heads, at most
// kRoundSplitsWide.  64 left blocks of a nearly empty second wave (cuda_bench attn, RTX PRO 6000, 200K keys: four K/V
// heads 1263 -> 1502 GB/s with 47, one 826 -> 1322 with 128; RTX 5060 Ti, one at 4K keys: 47 -> 29 us a layer with
// 36).  Fixed per layer and device: a row's splits are its own keys' (attn_split_range), whatever rows its round has.
constexpr int kRoundSplitsWide = 128;
int round_splits(const KernelOptions& o, int nh, int nkv, int hd);
// The head dims every attention kernel takes (split, grouped, flash; binary16 or FP8 caches): 32, 64, 128 and 256.
// The backend refuses blocks with others at load (regions/supported.cpp), an attention block's 512 excepted.
bool attention_head_dim(int hd);
// The head dims an attention block (FLYX_BLOCK_ATTN) may have: attention_head_dim's, and 512 (Gemma 4's global
// layers) on binary16 caches, which no float32 grouped kernel takes: a prefill pass on the tensor-core kernel
// (attention_flash; a sliding window too, on a cache that keeps no first positions for good), a round's rows on
// attention_rows_mma from attention_rows_mma_from's keys and on the per-head kernel below them.
bool attention_block_head_dim(int hd);
// The keys from which attention_split runs a row on the tensor-core rows kernel (attention_rows_mma, where the options
// turn it on), by the row's own active key count: rows_mma_from on the shapes the float32 grouped kernel is compiled
// for with G <= 8 (in a release build the released models'), or 512 at most in a sliding-window layer (`sliding`) of
// head dim <= 256, whose fewer keys the per-head kernel takes; at head dim 512, which no grouped kernel takes,
// min(rows_mma_from, 16384 / nh), the per-head kernel below (where the two cross: attention.cu); 0 (every row) on the
// others (including G = 16 at head dim 128, keeping k_attention_gqa<128, 16, 1> for rows_attention=cores and
// eliminating wasted k_attention launches on G > 8 sliding-window layers).
int attention_rows_mma_from(const KernelOptions& opt, int nh, int nkv, int hd, bool sliding = false);
// Whether decode, verification and prefill can read an FP8 cache of this shape.
bool kv_fp8_supported(const KernelOptions& opt, int nh, int nkv, int hd);
// Whether decode, verification and prefill can read an NVFP4 cache of this shape.
bool kv_nvfp4_supported(const KernelOptions& opt, int nh, int nkv, int hd);

// Attention input prep for one projection output row block:
//   qkv rows: [q heads (nh*hd) | other (skip) | k (nkv*hd) | v (nkv*hd)] at the given column offsets.
//   q -> rmsnorm(q_norm) -> rope -> q_out [rows, nh, hd]
//   k -> rmsnorm(k_norm) -> rope -> Kc[pos], v -> Vc[pos]    (a block drafter's binary16 caches [cap, nkv, hd],
//   saturating: KvRef::saturate)
// A null q_norm or k_norm: no norm, the heads go to the rotary as projected (Llama).
// pos = base + pos_add + r, base from P (PosSel); rows at a negative position
// write no K/V.  Skipped entirely if skip_if_noop and P->noop.
// L (optional): launched as a programmatic dependent under KernelOptions::pdl (preloading static norm/bias weights
// and rotary inverse frequencies before pdl_wait(); calling pdl_trigger() only after pdl_wait() so prior GEMM writes
// such as gate remain visible to downstream attention combine).
void attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, kv16* Kc, kv16* Vc,
               cudaStream_t st, int pos_add = 0, const Launch* L = nullptr);
// strata_base: 16-aligned base slot subtracted from Strata output offsets (requires kv.ring == 0 and slot >= strata_base)
// so prefill can stage host-pinned Strata writes contiguously from offset 0 before flushing via cudaMemcpyAsync.
// tree: rotary positions by depth, K/V by row.
// rope_cs: no q, but the rows' rotary factors ([rows][hd]: each pair's cosine, then their sines) for the attention to
// make q itself (FlashForms::cs), where a pass's kernel takes the heads (more than 16 rows of nh + nkv <= 96 heads of
// 64 dims with no norm of q, k or v, rotated whole by a registered table (rope, or rope_register's) into a binary16
// cache with no low-bit copy; no tree or MRoPE): true then, else q in q_out as without it.
bool attn_prep(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm, const float* k_norm,
               float norm_offset, float eps, double theta, int rot_dim, int nh, int nkv, int hd, int rows,
               const DevParams* P, int pos_sel, bool skip_if_noop, float* q_out, KvRef kv, cudaStream_t st,
               int pos_add = 0, const TreeRows* tree = nullptr, int strata_base = 0, MRoPE mrope = {},
               const float* bias = nullptr,  // bias: added to the qkv row as read (at q_off, k_off, v_off: its layout)
               float* rope_cs = nullptr,
               float v_eps = 0.f,  // > 0: each head's v RMS-normed without a weight at this eps (Gemma 4)
               // rope: the pairs' factors [rot_dim / 2] in device memory where they are not rope_table's for theta,
               // rot_dim and mrope.yarn (proportional rotary's, Gemma 4: no YaRN beside it); null: rope_table's
               const double* rope = nullptr,
               const Launch* L = nullptr);
// The MTP layer's positions a draft step reads: its first src.sink positions and its last `window`,
// [max(0, q - window + 1), q] (q = P->position + pos_add), of src (where src.slot_of says), K, V and their scales,
// copied in order to dst's first rows; *P_out = *P but for the position at which an attention at pos_add reads
// exactly those rows.
void kv_window(const KvRef& src, const KvRef& dst, int nkv, int hd, int window, const DevParams* P, DevParams* P_out,
               int pos_add, cudaStream_t st);
// *P_out = *P with the position pos_add past P's (P->position, or a round's start with kPosStart): a kernel that reads
// P->position + row then reads a draft step's row, or an MTP context's.  skip_if_noop: after a round that did nothing
// (P->noop) a position at which every row's is negative, where qsa_write_index writes no DSA key.
void params_at(const DevParams* P, DevParams* P_out, int pos_add, cudaStream_t st, int pos_sel = kPosPosition,
               bool skip_if_noop = false);

// Attention of rows queries (q [rows, nh, hd]) against cached keys.
//   causal:  row r sees keys [0, base + r]           (base = P->position + pos_add)
//   else:    every row sees keys [0, base + extra)
//   window > 0: of those, row r only the keys j with |base + r - j| < window (a drafter's sliding window).
// out[r, h*hd + d] = softmax(q k^T * scale) v, times sigmoid(gate[r, h*hd + d]) if gate.
// also (only when out is null, staged output): also writes the float32 rows [rows][nh * hd] beside the staged form
// (e.g. a block's output-side LoRA input beside split_q8 / split3 output).
void attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
               int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
               float* partial, int splits, const Launch& L, int pos_add = 0, int window = 0, bool q8 = false,
               float* also = nullptr);
// tree (rows <= FLYX_MAX_WIDE_ROWS, causal): row r at position base + its depth, its round's keys its ancestors'
// (TreeRows); never the prefill kernels.
// sinks [nh] (null: none): a logit per head in the denominator of each of its rows' softmax (gpt-oss).
// forms: what the prefill kernel for heads of 64 on binary16 caches reads and writes besides float32 (FlashForms),
// which a caller asks for where attention_takes_forms says a pass's causal rows run on it.
struct FlashForms {
  // cs set: q is the projection's rows (q's columns first, ld_q apart), from which the kernel makes q as attn_prep does
  // (q_bias added, each pair rotated by the row's factors that attn_prep left in cs: its rope_cs)
  const float* cs = nullptr;
  const float* q_bias = nullptr;
  int ld_q = 0;
  bool q8 = false;  // out null: the rows in 8 bits where split_out puts them, as blocks_stage rounds the float32 ones
};
void attention(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
               const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial, int splits,
               const Launch& L, int pos_add = 0, int window = 0, const TreeRows* tree = nullptr,
               const float* sinks = nullptr, FlashForms forms = {}, bool q8 = false, float* also = nullptr);
// Whether attention() gives a pass's causal rows to the tensor-core prefill kernels: more rows than a round
// has (no Launch::round_rows), unless the options ask for the float32 kernel, of a shape attention_flash takes
// (attention_head_dim's head dims on binary16 or FP8 caches, 512 on binary16 ones; a sliding window, at every head
// dim, on binary16 caches that keep no first positions for good).  Those kernels write the out projection's input where
// split_out puts it (out null); a pass of more than 16 rows at head dim 512 that they do not take attention() runs 16
// rows at a time, into float32 rows alone (out given).
bool attention_flash_takes(const KvRef& kv, int hd, int rows, int window, const Launch& L);
bool attention_takes_forms(const KvRef& kv, int hd, int rows, int window, const Launch& L);
size_t attention_partial_floats(int rows, int nh, int hd, int splits);
// The inverse rotary frequencies of a (theta, rot_dim, yarn) tuple live in device memory, made once at load
// with the kernels' own rope_inv. attn_prep, draft_ctx_kv and the QSA indexer's kernels (qsa_write_index,
// compact_index, a tree's keys in qsa_score_groups) read the same bits without recomputing them at launch.
// rope_table returns nullptr for an unregistered configuration.
void rope_register(double theta, int rot_dim, RopeYaRN yarn = {});
const double* rope_table(double theta, int rot_dim, RopeYaRN yarn = {});
// The two implementations attention() chooses from: float32 split-K over the
// keys (any shape; decode, verification, drafting), and tensor cores for
// causal prefill of more than 16 rows (head dims 32/64/128/256, and 512 on binary16 caches without a sliding window;
// q and the probabilities rounded to binary16 like the caches, fp32 accumulation).
// attention_flash returns false for a shape it does not take.
// Windowed split-K attention across staging windows [k_lo, k_hi) (k_lo a multiple of kFlashWindowAlign): carries the
// in-flight split's warp state across window boundaries (at most one split per (row, head) straddles any boundary) so
// pageable short prefills (rows <= FLYX_MAX_ROWS) reproduce single-pass attention_split bit-for-bit.  A launch has two
// boundaries: the split that began before k_lo reads what the launch before left, and the split that goes on past
// k_hi leaves its own.  Where a split ends inside the window these are two blocks of one launch, running in no
// order, so what is read (`carry`) and what is written (`state`) are two buffers, which the caller swaps from one
// launch to the next.
__host__ __device__ constexpr int kSplitStateFloats(int hd) { return 4 * (hd + 40); }
struct SplitWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;        // [rows][nh][kSplitStateFloats(hd)]: written by the split that goes on past k_hi
  const float* carry = nullptr;  // the same of the launch before, read by the split that began before k_lo (k_lo > 0)
  bool first = true, last = true;
};
void attention_split(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, bool causal,
                     int extra, float scale, const DevParams* P, const float* gate, int ld_gate, float* out,
                     int ld_out, float* partial, int splits, const Launch& L, int pos_add = 0, int window = 0,
                     bool q8 = false, float* also = nullptr);
void attention_split(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, float* partial,
                     int splits, const Launch& L, int pos_add = 0, int window = 0, const TreeRows* tree = nullptr,
                     const SplitWindow& sw = SplitWindow{}, const float* sinks = nullptr, bool q8 = false,
                     float* also = nullptr);
bool attention_flash(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, const Launch& L,
                     int pos_add = 0);
// attention_split's partials on tensor cores (binary16 and FP8 caches; KernelOptions::rows_mma) for the rows of `from`
// active keys or more (the others' partials untouched): q and p as binary16 parts, the same splits; window > 0 attends
// to keys j with |p - j| < window, reading physical slots key % kv.ring when kv.ring > 0 (requires sink == 0); false
// (nothing launched): a shape it does not take.
bool attention_rows_mma(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra,
                        float scale, const DevParams* P, float* partial, int splits, const Launch& L, int pos_add,
                        int from, const TreeRows* tree = nullptr, const SplitWindow& sw = SplitWindow{},
                        int window = 0);
// The head dims it takes on a cache of any format: attention_head_dim's, 32 with -DFLYX_TUNE_CANDIDATES=ON alone.
bool attention_rows_head_dim(int hd);
// Measurement override for attention_rows_mma's launch configuration (KernelOptions::rows_mma_cfg, option
// rows_attention_cfg): -1 "auto" (the GPU table's [[attention_rows]] or default), 0 "default" ({8, 0, 2, 8}),
// 1..N the named configurations of variants/attention_rows.h (kAttentionRowsConfigs[cfg - 1]).
const char* attention_rows_cfg_name(int cfg);
int attention_rows_cfg_index(const char* name);
bool attention_rows_cfg_compiled(int cfg, kv_storage::KvFormat fmt, int hd);
bool attention_rows_cfg_compiled(int cfg);
// A prefill's attention a window of keys at a time: the keys [k_lo, k_hi) of each row's (k_lo a multiple
// of kFlashWindowAlign; kv need hold only those), carrying each (row, head)'s softmax state (its maximum, its four
// lanes' sums, k_flash_gqa_scaled's value-scale exponent bit-cast in slot 5 on FP8 and NVFP4 caches alike, and its
// output, kFlashStateFloats(hd) floats) in `state` from one window to the next: first, the state starts empty; last,
// the output is written, else the state.  The tiles are the ones a single pass takes, so the windows give its bits.
// The default: every key, one pass.
constexpr int kFlashWindowAlign = 64;
__host__ __device__ constexpr int kFlashStateFloats(int hd) { return hd + 8; }
struct FlashWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;  // [rows][nh][kFlashStateFloats(hd)]
  bool first = true, last = true;
  // [nh]: attention()'s sinks, joining the last window's denominators.  FP8 and NVFP4 caches take them at head dims 32
  // and 64 alone (k_flash_prefill's EXT instance): the grouped kernels of 128 and 256 take none, and supported() keeps
  // a block with sinks at those head dims off such caches.
  const float* sinks = nullptr;
  // A sliding window (attention()'s window, binary16 caches): a query at p attends to keys (p - sliding, p], held in
  // a ring of `ring` slots (key p at p % ring; 0: at p; heads of 64: 64 slots or more).  Grouped binary16 prefill
  // (k_flash_gqa EXT) takes sliding windows and rings without sinks at head dims 128 and 256 when nh % (4 * nkv) == 0;
  // heads of 64 take k_flash_prefill_pipe; sinks and all other shapes take k_flash_prefill's EXT instance (two query
  // heads of a KV head a block where it packs them: the same bits).
  int sliding = 0, ring = 0;
};
// forms: FlashForms, on binary16 caches and heads of 64 alone (attention_takes_forms).
bool attention_flash(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                     const float* gate, int ld_gate, float* out, int ld_out, const Launch& L, int pos_add = 0,
                     const FlashWindow& win = FlashWindow{}, FlashForms forms = {});
// The per-head prefill kernel (k_flash_prefill) whatever grouped kernel attention_flash would take the shape to, with
// `heads` query heads of a KV head a block: 1, or 2 (GQA packing: the tiles read once for both) where G >= 2 and the
// device has the packed block's shared memory (bit tests and cuda_bench flash_pack).  False (nothing launched): a shape
// or a packing it does not take (binary16 caches at head dims 32, 128 and 256, scaled ones at 32 and 64 without a
// sliding window or ring).
bool attention_flash_prefill_cfg(int heads, const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                                 const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
                                 const Launch& L, int pos_add = 0, const FlashWindow& win = FlashWindow{});
// Strata attention for a round's causal rows at P->position + r: the low-bit copy's attention for
// every position, each row's StrataScratch::how pairs most attended to replaced by the cache's own values (kv.k / kv.v,
// FP8 or binary16, in device or host memory).  The shapes strata_supported names; `partial` as attention_split's.
// Only the rows at position `from` or past it are written (the others are exact attention's).
// Optional relative-position bias table and per-query virtual sink for Strata attention (Inkling-2 Global layers).
struct RelStrata {
  const float* btab = nullptr;  // [rows, nh, extent] precomputed rel_bias @ r_q
  int extent = 0;               // bias table extent (dist >= extent adds 0)
  const float* sink = nullptr;  // [rows, ld_sink] per-query virtual sink logit
  int ld_sink = 0;
};
// A low-bit copy read a chunk of the scan's key splits at a time from device buffers (a copy in host memory: the
// session's copy ring, runtime/tiers.cpp): chunk c is splits [split[c], split[c + 1]) of the scan's `slots`, its
// codes and grids `view[c]` addressed by absolute position: positions from lo[c] (a multiple of 32; INT_MAX: none) to
// its splits' last key are there.  before(c) runs on the attention's stream before the chunk's scan is
// launched (the chunk's copy there), after(c) after it (its buffer free for another), and for the last chunk after the
// pairs refined: they read the codes and grids of positions from lo[n - 1] on in its view (a copy whole in one chunk:
// every pair's), the others' from `kv` (the home).  The scan's splits, their keys and their order are the copy whole's,
// and a pair's codes are the same wherever they are read, so are its bits (rule 4).
constexpr int kStrataMaxChunks = 64;
struct StrataChunks {
  struct View {
    uint32_t *kq = nullptr, *vq = nullptr;
    __half2 *kqs = nullptr, *vqs = nullptr;
  };
  int n = 0;
  int split[kStrataMaxChunks + 1] = {};
  int lo[kStrataMaxChunks] = {};
  View view[kStrataMaxChunks] = {};
  std::function<void(int)> before, after;
};
void attention_strata(const float* q, KvRef kv, const StrataScratch& scratch, int nh, int nkv, int hd, int rows,
                      float scale, const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out,
                      float* partial, int slots, const Launch& L, int from = 0, cudaEvent_t second_ready = nullptr,
                      const DevParams* P_hot = nullptr, RelStrata rel = {}, const StrataChunks* chunks = nullptr);
bool strata_supported(int nh, int nkv, int hd, int bits);
int strata_words(int hd, int bits);  // 32-bit words of codes a position and head (StrataLayout)

// A timed probe's gate (runtime/startup_probe.cpp): `st` waits until the host writes nonzero to *open (mapped host
// memory), 2 s at most, so the work queued behind it runs back to back once the host has queued all of it.
void probe_gate(const int* open, cudaStream_t st);

}  // namespace flyx::cuda
