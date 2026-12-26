// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The binder: the description's tables (backend_abi.h) -> blocks and the
// state table (blocks.h), one block for each of the description's, with the
// weights uploaded as the kernels want them: projections that share an input
// stacked (q|k|v, gate|up, the GDN in-projection, every DFlash2 layer's
// context k|v), norms as float.  Knows block
// kinds, not models.
#include "backends/common/abi_checks.h"
#include "backends/common/target_stacks.h"
#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/drafter_kv.h"
#include "ops/dtype/ref.h"
#include "ops/rope/ref.h"
#include "ops/sampling/sampling.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <tuple>

namespace flyx::cuda {
namespace {

Norm norm(WeightLoader& L, const flyx_norm& n) { return {L.vec(n.w), float(n.offset), float(n.eps)}; }
// An attention block's q or k norm: none (weight -1, Norm::w null) where the block names none.
Norm head_norm(WeightLoader& L, const flyx_norm& n) { return n.w < 0 ? Norm{} : norm(L, n); }
// The same for a head whose first rot_dim dims are interleaved (FLYX_ROPE_INTERLEAVED): its weights in the halves
// order the head's rows are uploaded in (ops/rope/ref.h rope_halves_source).
Norm head_norm_halves(WeightLoader& L, const flyx_norm& n, int head_dim, int rot_dim) {
  if (n.w < 0 || rot_dim <= 0) return head_norm(L, n);
  if (L.model()->slab_sink && L.model()->slab_sink->measure_only)
    return {L.model()->alloc<float>(size_t(head_dim)), float(n.offset), float(n.eps)};
  const std::vector<float> stored = L.host_f32(n.w);
  if (int(stored.size()) != head_dim) throw std::runtime_error("an attention block's q or k norm is not [head_dim]");
  std::vector<float> halves(stored.size());
  for (int d = 0; d < head_dim; ++d) halves[size_t(d)] = stored[size_t(flyx::ops::rope_halves_source(d, rot_dim))];
  return {L.put(halves), float(n.offset), float(n.eps)};
}

void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

// The page reads a PLE store off the device keeps in flight (PackedRows::Options::io_depth): ple_io_depth=N at most N,
// for measurement; else, through read_batch, 0 (the default pool: a long prompt's batch read by every reader at once, a
// decode round of at most kBatchPages pages waking one); else every page one decode round's rows can miss read at once.
size_t ple_io_depth(const flyx_ple_block& ple, size_t stride, bool has_read_batch, const BackendOptions& opt) {
  if (opt.ple_io_depth > 0) return size_t(opt.ple_io_depth);
  if (has_read_batch) return 0;
  const size_t pages_per_row = (stride + backends::PackedRows::kPageSize - 1) / backends::PackedRows::kPageSize + 1;
  return size_t(FLYX_MAX_ROWS) * size_t((ple.ngram - 1) * ple.heads_per_order) * pages_per_row;
}

// The reader options of a PLE store read from its file.  Its readers each hold their pages of host memory
// (PackedRows::storage_bytes), which the load and its estimate both count (PackedRows::pool_pages_for).
backends::PackedRows::Options ple_io_options(const flyx_ple_block& ple, size_t stride, bool has_read_batch,
                                             const BackendOptions& opt) {
  backends::PackedRows::Options io;
  io.io_depth = ple_io_depth(ple, stride, has_read_batch, opt);
  if (has_read_batch && opt.ple_io_depth <= 0) {
    // Parallel PrefetchVirtualMemory + mapped page copies scale to ~8 readers on NVMe; small decode rounds still
    // wake only one reader per kBatchPages pages.
    io.io_threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 4, 8);
  }
  if (io.io_depth > 0) io.io_threads = std::min(io.io_threads, io.io_depth);
  return io;
}

}  // namespace

StateMap bind_states(flyx_bmodel* m, const flyx_model_desc& d) {
  StateMap sm;
  // Stacked drafter caches (DFlash2's and DSpine's) follow m->kv_format (FP8 or NVFP4) whenever their shape and
  // options support scaled attention, and fall back to binary16 otherwise (or when draft_kv=16).  EAGLE-4's and
  // DSpark's caches stay binary16, as does a draft attention block's cache whose shape scaled causal kernels do not
  // take (e.g., an MTP layer with 12 query heads per KV head beside QSA target layers: only drafting reads it, never
  // altering output tokens).
  const size_t n_states = size_t(std::max(d.n_states, 0));
  std::vector<bool> keep_kv16(n_states, false);
  std::vector<bool> allow_stacked_scaled(n_states, false);
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_DFLASH2 || blk.kind == FLYX_BLOCK_DSPINE) {
      const int kv = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.kv : blk.dspine.kv;
      const int nh = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.n_heads : blk.dspine.n_heads;
      const int nkv = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.n_kv : blk.dspine.n_kv;
      const int hd = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.head_dim : blk.dspine.head_dim;
      const int win = blk.kind == FLYX_BLOCK_DFLASH2 ? blk.dflash2.window : blk.dspine.window;
      if (kv >= 0 && kv < d.n_states) {
        if (dflash_kv_scaled_supported(m->opt.kernels, nh, nkv, hd, win, m->kv_format))
          allow_stacked_scaled[size_t(kv)] = true;
        else
          keep_kv16[size_t(kv)] = true;
      }
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {
      // EAGLE-4's draft steps attend over a window on the per-head binary16 kernel.
      const int kv = blk.eagle4.kv;
      if (kv >= 0 && kv < d.n_states) keep_kv16[size_t(kv)] = true;
    } else if (blk.kind == FLYX_BLOCK_DSPARK_LAYER) {
      // DSpark's custom block attention kernel reads binary16.
      const int kv = blk.dspark_layer.kv;
      if (kv >= 0 && kv < d.n_states) keep_kv16[size_t(kv)] = true;
    } else if (blk.kind == FLYX_BLOCK_ATTN && blk.attn.kv >= 0 && blk.attn.kv < d.n_states &&
               d.states[blk.attn.kv].draft && !blk.attn.has_indexer) {
      const bool ok = m->kv_format == kv_storage::KvFormat::nvfp4
                          ? kv_nvfp4_supported(m->opt.kernels, blk.attn.n_heads, blk.attn.n_kv, blk.attn.head_dim)
                          : kv_fp8_supported(m->opt.kernels, blk.attn.n_heads, blk.attn.n_kv, blk.attn.head_dim);
      if (!ok) keep_kv16[size_t(blk.attn.kv)] = true;
    }
  }
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& s = d.states[i];
    sm.kv.push_back(-1);
    sm.index.push_back(-1);
    sm.gdn.push_back(-1);
    sm.sconv.push_back(-1);
    sm.ring.push_back(false);
    switch (s.kind) {
      case FLYX_STATE_KV: {
        sm.kv.back() = int(m->states.kv.size());
        // The requested scaled format (FP8 or NVFP4) for the target's caches, the MTP layer's beside them, and
        // supported DFlash2 / DSpine stacked caches (only drafting reads them, so their rounding moves how many drafts
        // are accepted, never the output); EAGLE-4, DSpark, draft_kv=16, unsupported stacked caches, and draft layers
        // whose shape scaled kernels reject stay binary16.
        const bool layers_ok = s.layers == 1 || allow_stacked_scaled[size_t(i)];
        const kv_storage::KvFormat fmt =
            (m->kv_format != kv_storage::KvFormat::binary16 && layers_ok && !(s.draft && m->opt.draft_kv16) &&
             !keep_kv16[size_t(i)])
                ? m->kv_format
                : kv_storage::KvFormat::binary16;
        KvSpec& kv = m->states.kv.emplace_back(KvSpec{s.layers, s.n_kv, s.head_dim, fmt, s.draft != 0, s.window});
        if (interfaces::drafter_kv_declared(d, i)) kv.drafter = interfaces::drafter_kv_ordinal(d, i);
        break;
      }
      case FLYX_STATE_INDEXER:
        expect(s.head_dim > 0 && s.head_dim <= 256, "indexer key width");
        sm.index.back() = int(m->states.index.size());
        m->states.index.push_back({s.head_dim, 0});
        break;
      case FLYX_STATE_GDN: {
        sm.gdn.back() = int(m->states.gdn.size());
        GdnDims gd{s.nk, s.nv, s.dk, s.dv, s.conv, s.head_order == FLYX_GDN_HEADS_TILED, 0,
                   s.gdn_rule == FLYX_GDN_RULE_SSM};
        gd.updates = std::max(s.updates, 1);  // its window's and replay rows' width (flyx_gdn_state_channels)
        m->states.gdn.push_back(gd);
        break;
      }
      case FLYX_STATE_PLE:
        expect(s.conv >= 2 && s.conv <= 64 && s.width < s.conv && s.channels < INT_MAX, "PLE history dimensions");
        sm.sconv.back() = int(m->states.sconv.size());
        m->states.sconv.push_back({s.conv, s.channels + 1});
        break;
      case FLYX_STATE_SHORTCONV:
        sm.sconv.back() = int(m->states.sconv.size());
        expect(s.conv >= 2 && s.channels > 0, "ShortConv state: invalid conv or channels");
        m->states.sconv.push_back({s.conv, s.channels});
        break;
      case FLYX_STATE_RING:
        expect(m->states.ring_width == 0, "more than one hidden ring");
        m->states.ring_width = s.width;
        sm.ring.back() = true;
        break;
      default: throw std::runtime_error("state kind " + std::to_string(s.kind) + ": not implemented by this backend");
    }
  }
  // A GDN state's decay floor is its blocks' (one a state: abi_checks.h gated_delta_product_refusal), which gdn_prep
  // reads from the state's dims where it runs on the state's replay rows.  A block naming no GDN state is refused when
  // it binds (state_of).
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind != FLYX_BLOCK_GDN || blk.gdn.state < 0 || blk.gdn.state >= int(sm.gdn.size())) continue;
    if (const int g = sm.gdn[size_t(blk.gdn.state)]; g >= 0) m->states.gdn[size_t(g)].g_min = float(blk.gdn.decay_min);
  }
  return sm;
}

namespace {

int state_of(const std::vector<int>& map, int i, const char* kind) {
  expect(i >= 0 && i < int(map.size()) && map[size_t(i)] >= 0, std::string("block names no ") + kind + " state");
  return map[size_t(i)];
}

// One part of an adapter piece: weight w uploaded as bf16, or (w < 0) n zeros, for a linear of an adapted block that
// has no adapter of its own: the block's stacked GEMMs then run it as an adapter whose products are 0.  rows: the
// stored row each uploaded row is (an adapter whose rows are in another layout than its linear's weight); cols: the
// same of its columns (out's a beside a GDN whose value heads the adapter orders otherwise).
struct AdapterPart {
  int w = -1;
  size_t n = 0;  // elements
  WeightLoader::RowOrder rows{}, cols{};
  size_t width = 0;  // a b's columns as uploaded, past its stored rank's (zeros): 0, as stored
  size_t depth = 0;  // an expert stack's a [E, rank, K]: each expert's rows as uploaded, past its stored rank's zeros
};
using AdapterPiece = std::vector<AdapterPart>;

// Whether any of a block's `n` linears carries an adapter (refusing negative ranks or rank8 without primary rank).
bool any_lora(const flyx_lora* l, int n) {
  bool any = false;
  for (int i = 0; i < n; ++i) {
    expect(l[i].rank >= 0 && l[i].rank8 >= 0, "an adapter of a negative rank");
    expect(l[i].rank > 0 || l[i].rank8 == 0,
           "an adapter with rank8 > 0 must bind its primary weights in (a, b, rank)");
    any = any || l[i].rank > 0;
  }
  return any;
}

// An adapter's rank as uploaded: its stored rank's up to a multiple of 8 (the second GEMM's K: gemm() takes those),
// the a's rows past it and the b's columns zeros, so that B(Ax) is the same (r 1, 3 and 4 are on the Hub).
int padded_rank(int rank) { return interfaces::adapter_sizing::padded_rank(rank); }

template <class ViewFn>
Adapters shape_adapters_impl(ViewFn view_of, const flyx_lora* l, int n) {
  Adapters a;
  if (!any_lora(l, n)) return a;
  bool has_packed = false, has_dense = false;
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
    const flyx_tensor_view* ta = view_of(l[i].a);
    expect(ta != nullptr, "an adapter weight is missing");
    if (flyx_dtype_is_lora_packed(ta->dtype)) has_packed = true;
    else has_dense = true;
  }
  expect(!(has_packed && has_dense), "a block cannot mix dense and packed LoRA adapters");
  if (!has_packed) {
    for (int i = 0; i < n; ++i) expect(l[i].rank8 == 0, "a dense LoRA adapter cannot specify rank8");
    return shape_adapters(l, n);
  }
  a.packed = true;
  a.n_in = n - 1;
  int off4 = 0, off8 = 0;
  for (int i = 0; i < n; ++i) {
    if (i < a.n_in) {
      a.u_off4[i] = off4;
      a.u_off8[i] = off8;
    }
    if (l[i].rank <= 0) continue;
    const flyx_tensor_view* ta = view_of(l[i].a);
    int r4 = 0, r8 = 0;
    if (ta->dtype == FLYX_DT_LORA_Q8_64) {
      expect(l[i].rank8 == 0, "an 8-bit-only packed LoRA adapter cannot also set rank8");
      r8 = l[i].rank;
    } else {
      expect(ta->dtype == FLYX_DT_LORA_Q4_64, "unsupported packed LoRA dtype");
      r4 = l[i].rank;
      r8 = l[i].rank8;
    }
    const int rk = r4 + r8;
    a.rank4[i] = r4;
    a.rank8[i] = r8;
    a.rank[i] = rk;
    a.scale[i] = l[i].scale;
    a.max_rank = std::max(a.max_rank, rk);
    if (i < a.n_in) {
      off4 += r4;
      off8 += r8;
    } else {
      a.out_rank4 = r4;
      a.out_rank8 = r8;
      a.out_rank = rk;
    }
  }
  a.in_rank4 = off4;
  a.in_rank8 = off8;
  a.in_rank = off4 + off8;
  return a;
}

}  // namespace

// A block's adapters' metadata (per-linear padded rank, scale, u_off, in_rank, out_rank, max_rank) without uploading
// weights: used both by the size model (shape_blocks -> row_needs) and by block_lora / moe_lora.
Adapters shape_adapters(const flyx_lora* l, int n) {
  Adapters a;
  if (!any_lora(l, n)) return a;
  a.n_in = n - 1;
  int off = 0;
  for (int i = 0; i < n; ++i) {
    if (i < a.n_in) a.u_off[i] = off;
    if (l[i].rank <= 0) continue;
    expect(l[i].rank8 == 0, "dense shape_adapters cannot take rank8 > 0");
    const int rk = padded_rank(l[i].rank);
    a.rank[i] = rk;
    a.scale[i] = l[i].scale;
    a.max_rank = std::max(a.max_rank, rk);
    if (i < a.n_in) off += rk;
    else a.out_rank = rk;
  }
  a.in_rank = off;
  return a;
}

Adapters shape_adapters(const flyx_model_desc& d, const flyx_lora* l, int n) {
  return shape_adapters_impl([&](int w) -> const flyx_tensor_view* {
    return w >= 0 && w < d.n_weights ? d.weights[w].t : nullptr;
  }, l, n);
}

namespace {

// The inputs, outputs and adapter list of an attention block: q, k, v, [gate if FLYX_GATE_SEPARATE], o.
int attn_adapters_spec(const flyx_attn_block& b, flyx_lora l[5], int in[5], int out[5]) {
  return interfaces::adapter_sizing::attn_loras(b, l, in, out);
}
// A gated delta net's qkv, z, b, a and out (its adapters': none beside updates > 1, abi_checks.h).
void gdn_dims(const flyx_gdn_block& b, int in[5], int out[5]) {
  const int v = b.nv * b.dv, C = flyx_gdn_channels(&b);
  const int i[5] = {b.hidden, b.hidden, b.hidden, b.hidden, v}, o[5] = {C, v, b.nv, b.nv, b.hidden};
  std::copy(i, i + 5, in);
  std::copy(o, o + 5, out);
}
void mlp_dims(const flyx_mlp_block& b, int in[3], int out[3]) {
  const int i[3] = {b.hidden, b.hidden, b.inter}, o[3] = {b.inter, b.inter, b.hidden};
  std::copy(i, i + 3, in);
  std::copy(o, o + 3, out);
}

// Where an adapter's rows are not its linear's weight's (backend_abi.h lora_gate, lora_head_order): per linear, the
// stored row of each of its b's uploaded rows (empty: the same), and of each of the last linear's a's columns.
struct AdapterOrder {
  std::vector<WeightLoader::RowOrder> b_rows;
  WeightLoader::RowOrder out_cols;
};

// A target block's own adapters as uploaded (ABI 43; n linears, the last one's input its own): the active a's of the
// n - 1 linears that read the block's input stacked, the last one's a, then each active b, each active linear padded
// individually to a multiple of 8; rank-0 linears are omitted (empty AdapterPiece, 0 bytes).  None on any linear:
// nothing.
std::vector<AdapterPiece> block_adapters(const WeightLoader& L, const flyx_lora* l, int n, const int* in,
                                         const int* out, const AdapterOrder& order = {}) {
  if (!any_lora(l, n)) return {};
  auto part = [&](int i, bool a) {
    AdapterPiece p;
    if (l[i].rank <= 0) return p;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
    const int w = a ? l[i].a : l[i].b;
    if (a) {
      p.push_back(AdapterPart{w, WeightLoader::numel(L.t(w))});
      if (i == n - 1) p[0].cols = order.out_cols;
      if (more) p.push_back(AdapterPart{-1, more * size_t(in[i])});
      return p;
    }
    p.push_back(AdapterPart{w, rank * size_t(out[i])});
    if (size_t(i) < order.b_rows.size()) p[0].rows = order.b_rows[size_t(i)];
    if (more) p[0].width = rank;
    return p;
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i = 0; i + 1 < n; ++i)
    for (const AdapterPart& q : part(i, true)) pieces[0].push_back(q);
  pieces[1] = part(n - 1, true);
  for (int i = 0; i < n; ++i) pieces.push_back(part(i, false));
  return pieces;
}

// One part of a packed split-plane piece (codes + scales uploaded separately, 256B aligned).
struct PackedCarvePart {
  int w = -1;
  int32_t dtype = FLYX_DT_LORA_Q4_64;
  int cols = 0;
  WeightLoader::RowOrder col_perm{};
};
using PackedCarvePiece = std::vector<PackedCarvePart>;

struct PackedBlockPieces {
  PackedCarvePiece a_in4, a_in8;
  PackedCarvePiece a_out4, a_out8;
  PackedCarvePiece b4[6], b8[6];
};

PackedBlockPieces block_adapters_packed(const WeightLoader& L, const flyx_lora* l, int n, const int* in, const int* out,
                                        const AdapterOrder& order = {}) {
  PackedBlockPieces p;
  if (!any_lora(l, n)) return p;
  auto b_perm = [&](int i) -> WeightLoader::RowOrder {
    return size_t(i) < order.b_rows.size() ? order.b_rows[size_t(i)] : WeightLoader::RowOrder{};
  };
  const int n_in = n - 1;
  for (int i = 0; i < n_in; ++i) {
    if (l[i].rank <= 0) continue;
    const int32_t dt = L.t(l[i].a)->dtype;
    if (dt == FLYX_DT_LORA_Q8_64) {
      p.a_in8.push_back({l[i].a, FLYX_DT_LORA_Q8_64, in[i], {}});
      p.b8[i].push_back({l[i].b, FLYX_DT_LORA_Q8_64, out[i], b_perm(i)});
    } else {
      p.a_in4.push_back({l[i].a, FLYX_DT_LORA_Q4_64, in[i], {}});
      p.b4[i].push_back({l[i].b, FLYX_DT_LORA_Q4_64, out[i], b_perm(i)});
      if (l[i].rank8 > 0) {
        p.a_in8.push_back({l[i].a8, FLYX_DT_LORA_Q8_64, in[i], {}});
        p.b8[i].push_back({l[i].b8, FLYX_DT_LORA_Q8_64, out[i], b_perm(i)});
      }
    }
  }
  {
    const int i = n - 1;
    if (l[i].rank > 0) {
      const int32_t dt = L.t(l[i].a)->dtype;
      if (dt == FLYX_DT_LORA_Q8_64) {
        p.a_out8.push_back({l[i].a, FLYX_DT_LORA_Q8_64, in[i], order.out_cols});
        p.b8[i].push_back({l[i].b, FLYX_DT_LORA_Q8_64, out[i], b_perm(i)});
      } else {
        p.a_out4.push_back({l[i].a, FLYX_DT_LORA_Q4_64, in[i], order.out_cols});
        p.b4[i].push_back({l[i].b, FLYX_DT_LORA_Q4_64, out[i], b_perm(i)});
        if (l[i].rank8 > 0) {
          p.a_out8.push_back({l[i].a8, FLYX_DT_LORA_Q8_64, in[i], order.out_cols});
          p.b8[i].push_back({l[i].b8, FLYX_DT_LORA_Q8_64, out[i], b_perm(i)});
        }
      }
    }
  }
  return p;
}

// Every adapter in one allocation, carved in order (each piece / split plane on 256 bytes, as cudaMalloc places them):
// past 1 MiB, Windows' driver gives an allocation whole 2 MiB (adapters of rank 256 of 1.1 to 2.3 MiB each, one
// allocation each, took 190 MiB more than their 0.37 GB on MiniCPM5-1B, which memory() never counted); a V-LoRA's of
// rank 64 are 264 pieces of 32 KiB to 0.6 MiB.
// A piece of the same weights (the blocks of a looped layer's visits share their physical layer's adapters) is
// uploaded once: the first take's.
struct AdapterCarve {
  uint8_t* next = nullptr;
  size_t left = 0;  // bytes
  static size_t piece_bytes(const AdapterPiece& parts) {
    size_t elems = 0;
    for (const AdapterPart& p : parts) elems += p.n;
    return size_t(interfaces::adapter_sizing::align256(uint64_t(elems) * sizeof(bf16)));
  }
  // What names a piece's upload: its weights as uploaded; none (empty) for zeros alone or a piece reordered.
  using Key = std::vector<std::array<size_t, 4>>;
  static Key key(const AdapterPiece& parts) {
    Key k;
    bool weights = false;
    for (const AdapterPart& p : parts) {
      if (p.rows || p.cols) return {};
      weights |= p.w >= 0;
      k.push_back({size_t(p.w + 1), p.n, p.width, p.depth});
    }
    return weights ? k : Key{};
  }
  using PackedKey = std::vector<std::array<size_t, 3>>;
  static PackedKey packed_key(const PackedCarvePiece& parts) {
    PackedKey k;
    for (const PackedCarvePart& p : parts) {
      if (p.col_perm) return {};
      k.push_back({size_t(p.w + 1), size_t(p.dtype), size_t(p.cols)});
    }
    return k;
  }
  static std::pair<size_t, size_t> packed_plane_bytes(const WeightLoader& L, const PackedCarvePiece& parts) {
    size_t rows = 0;
    const int32_t dt = parts[0].dtype;
    const int cols = parts[0].cols;
    for (const PackedCarvePart& p : parts) {
      const flyx_tensor_view* t = L.t(p.w);
      expect(t->dtype == dt && p.dtype == dt && p.cols == cols && t->ndim == 2 && t->shape[0] > 0 &&
                 t->shape[1] == cols,
             std::string(t->name) + ": packed LoRA tensor shape or dtype mismatch");
      rows += size_t(t->shape[0]);
    }
    const size_t cb = rows * size_t(flyx_lora_packed_code_bytes(dt, cols));
    const size_t sb = rows * 2 * size_t(flyx_lora_packed_scale_blocks(cols));
    return {cb, sb};
  }
  std::set<Key> sized;
  std::map<Key, bf16*> taken;
  std::set<PackedKey> sized_packed;
  std::map<PackedKey, std::pair<uint8_t*, uint16_t*>> taken_packed;
  void size(const AdapterPiece& parts) {
    if (parts.empty()) return;
    if (const Key k = key(parts); k.empty() || sized.insert(k).second) left += piece_bytes(parts);
  }
  void size_packed(const WeightLoader& L, const PackedCarvePiece& parts) {
    if (parts.empty()) return;
    if (const PackedKey k = packed_key(parts); k.empty() || sized_packed.insert(k).second) {
      const auto [cb, sb] = packed_plane_bytes(L, parts);
      left += size_t(interfaces::adapter_sizing::align256(cb)) + size_t(interfaces::adapter_sizing::align256(sb));
    }
  }
  bf16* take(WeightLoader& L, const AdapterPiece& parts) {
    if (parts.empty()) return nullptr;
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) return nullptr;
    struct SuspendSlab {
      flyx_bmodel* m;
      SlabSink* saved;
      explicit SuspendSlab(flyx_bmodel* model) : m(model), saved(model->slab_sink) { m->slab_sink = nullptr; }
      ~SuspendSlab() { m->slab_sink = saved; }
    } suspend_slab(L.model());
    const Key k = key(parts);
    if (const auto it = taken.find(k); !k.empty() && it != taken.end()) return it->second;
    const size_t bytes = piece_bytes(parts);
    expect(bytes <= left, "adapters: more than their allocation holds");
    bf16* p = reinterpret_cast<bf16*>(next);
    if (!k.empty()) taken.emplace(k, p);
    size_t off = 0;
    for (const AdapterPart& part : parts) {
      if (part.width) {  // a b [out, rank] (an expert stack's [E, out, rank]) widened with zero columns on the host (its
                         // rows gathered, if ordered)
        const std::vector<float> f = L.host_f32(part.w);
        const flyx_tensor_view* t = L.t(part.w);
        const size_t R = size_t(t->shape[t->ndim - 1]), O = f.size() / R;
        std::vector<uint16_t> h(O * part.width, 0);
        for (size_t o = 0; o < O; ++o) {
          const size_t from = part.rows ? part.rows(o) : o;
          for (size_t c = 0; c < R; ++c) h[o * part.width + c] = float_to_bf16(f[from * R + c]);
        }
        L.upload_staged(p + off, h.data(), h.size() * sizeof(uint16_t));
      } else if (part.depth) {  // an expert stack's a [E, stored, K], each expert's rows widened with zero rows
        const std::vector<float> f = L.host_f32(part.w);
        const flyx_tensor_view* t = L.t(part.w);
        const size_t G = size_t(t->shape[0]), S = size_t(t->shape[1]), K = size_t(t->shape[2]);
        std::vector<uint16_t> h(G * part.depth * K, 0);
        for (size_t g = 0; g < G; ++g)
          for (size_t r = 0; r < S; ++r)
            for (size_t c = 0; c < K; ++c) h[(g * part.depth + r) * K + c] = float_to_bf16(f[(g * S + r) * K + c]);
        L.upload_staged(p + off, h.data(), h.size() * sizeof(uint16_t));
      } else if (part.cols) {  // a small [rank, K] matrix: its columns gathered on the host
        const std::vector<float> f = L.host_f32(part.w);
        const size_t K = size_t(L.t(part.w)->shape[1]), R = f.size() / K;
        std::vector<uint16_t> h(f.size());
        for (size_t r = 0; r < R; ++r)
          for (size_t c = 0; c < K; ++c) h[r * K + c] = float_to_bf16(f[r * K + part.cols(c)]);
        L.upload_staged(p + off, h.data(), h.size() * sizeof(uint16_t));
      } else if (part.w >= 0) {
        L.put_bf16(p + off, part.w, part.rows);
      } else {
        const std::vector<bf16> zeros(part.n);  // bf16's 0 is all zero bits
        L.upload_staged(p + off, zeros.data(), part.n * sizeof(bf16));
      }
      off += part.n;
    }
    next += bytes;
    left -= bytes;
    return p;
  }
  std::pair<uint8_t*, uint16_t*> take_packed(WeightLoader& L, const PackedCarvePiece& parts) {
    if (parts.empty()) return {nullptr, nullptr};
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) return {nullptr, nullptr};
    struct SuspendSlab {
      flyx_bmodel* m;
      SlabSink* saved;
      explicit SuspendSlab(flyx_bmodel* model) : m(model), saved(model->slab_sink) { m->slab_sink = nullptr; }
      ~SuspendSlab() { m->slab_sink = saved; }
    } suspend_slab(L.model());
    const PackedKey k = packed_key(parts);
    if (const auto it = taken_packed.find(k); !k.empty() && it != taken_packed.end()) return it->second;
    const auto [cb, sb] = packed_plane_bytes(L, parts);
    const size_t cb_aligned = size_t(interfaces::adapter_sizing::align256(cb));
    const size_t sb_aligned = size_t(interfaces::adapter_sizing::align256(sb));
    expect(cb_aligned + sb_aligned <= left, "packed adapters: more than their allocation holds");
    uint8_t* codes_dev = next;
    next += cb_aligned;
    left -= cb_aligned;
    uint16_t* scales_dev = reinterpret_cast<uint16_t*>(next);
    next += sb_aligned;
    left -= sb_aligned;
    if (!k.empty()) taken_packed.emplace(k, std::pair<uint8_t*, uint16_t*>{codes_dev, scales_dev});

    const int32_t dt = parts[0].dtype;
    const int cols = parts[0].cols;
    const size_t nb = size_t(flyx_lora_packed_scale_blocks(cols));
    const size_t codes_row = size_t(flyx_lora_packed_code_bytes(dt, cols));
    const size_t src_row_bytes = size_t(flyx_lora_packed_row_bytes(dt, cols));
    std::vector<uint8_t> h_codes(cb, 0);
    std::vector<uint16_t> h_scales(sb / sizeof(uint16_t), 0);
    size_t dst_row = 0;
    for (const PackedCarvePart& part : parts) {
      const flyx_tensor_view* t = L.t(part.w);
      const size_t rows = size_t(t->shape[0]);
      expect(t->nbytes == uint64_t(rows) * uint64_t(src_row_bytes),
             std::string(t->name) + ": packed LoRA byte size mismatch");
      std::vector<uint8_t> read_buf;
      const uint8_t* src = static_cast<const uint8_t*>(t->data);
      if (!src) {
        expect(t->read_at != nullptr && t->file != nullptr,
               std::string(t->name) + ": packed LoRA tensor has no data or reader");
        read_buf.resize(size_t(t->nbytes));
        expect(t->read_at(t->file, t->file_offset, read_buf.data(), read_buf.size()) == 0,
               std::string(t->name) + ": failed to read packed LoRA tensor");
        src = read_buf.data();
      }
      if (!part.col_perm) {
        for (size_t r = 0; r < rows; ++r, ++dst_row) {
          const uint8_t* row_src = src + r * src_row_bytes;
          std::memcpy(h_scales.data() + dst_row * nb, row_src, nb * sizeof(uint16_t));
          std::memcpy(h_codes.data() + dst_row * codes_row, row_src + nb * sizeof(uint16_t), codes_row);
        }
      } else {
        std::vector<size_t> col_map(size_t(cols), 0);
        for (int c = 0; c < cols; ++c) {
          const size_t sc = part.col_perm(size_t(c));
          expect(sc < size_t(cols), std::string(t->name) + ": packed LoRA permutation index out of range");
          col_map[size_t(c)] = sc;
        }
        std::vector<size_t> src_blk(nb, 0);
        for (size_t b = 0; b < nb; ++b) {
          const size_t lo = b * 64;
          const size_t hi = std::min(size_t(cols), lo + 64);
          const size_t sb_idx = col_map[lo] / 64;
          for (size_t c = lo + 1; c < hi; ++c)
            expect(col_map[c] / 64 == sb_idx,
                   std::string(t->name) + ": packed LoRA layout permutation crosses 64-element quantization blocks");
          src_blk[b] = sb_idx;
        }
        for (size_t r = 0; r < rows; ++r, ++dst_row) {
          const uint8_t* row_src = src + r * src_row_bytes;
          const uint8_t* row_scales_src = row_src;
          const uint8_t* row_codes_src = row_src + nb * sizeof(uint16_t);
          uint16_t* dst_s = h_scales.data() + dst_row * nb;
          for (size_t b = 0; b < nb; ++b) {
            uint16_t sv = 0;
            std::memcpy(&sv, row_scales_src + src_blk[b] * sizeof(uint16_t), sizeof(uint16_t));
            dst_s[b] = sv;
          }
          uint8_t* dst_c = h_codes.data() + dst_row * codes_row;
          if (dt == FLYX_DT_LORA_Q4_64) {
            for (int c = 0; c < cols; ++c) {
              const size_t sc = col_map[size_t(c)];
              const uint8_t nib = (row_codes_src[sc >> 1] >> ((sc & 1) * 4)) & 0x0Fu;
              dst_c[c >> 1] |= uint8_t(nib << ((c & 1) * 4));
            }
          } else {
            for (int c = 0; c < cols; ++c) dst_c[c] = row_codes_src[col_map[size_t(c)]];
          }
        }
      }
    }
    L.upload_staged(codes_dev, h_codes.data(), cb);
    L.upload_staged(scales_dev, h_scales.data(), sb);
    return {codes_dev, scales_dev};
  }
};

// A target block's own adapters (ABI 43 dense BF16, or ABI 146 packed 4-bit + optional 8-bit anchor): each adapted
// linear with its own rank and finite float32 scale, rank-0 linears omitted; carved from `carve`.
Adapters block_lora(WeightLoader& L, const flyx_lora* l, int n, const int* in, const int* out, AdapterCarve& carve,
                    const AdapterOrder& order = {}) {
  Adapters a = shape_adapters_impl([&](int w) { return L.t(w); }, l, n);
  if (!a) return a;
  if (a.packed) {
    for (int i = 0; i < n; ++i) {
      if (l[i].rank <= 0) continue;
      expect(std::isfinite(l[i].scale), "an adapter's scale is not finite");
      expect((in[i] % 8) == 0, "packed LoRA input dimension must be a multiple of 8");
      const flyx_tensor_view *ta = L.t(l[i].a), *tb = L.t(l[i].b);
      const int32_t dt = ta->dtype;
      expect(flyx_dtype_is_lora_packed(dt) && tb->dtype == dt && ta->ndim == 2 && tb->ndim == 2 &&
                 ta->shape[0] == l[i].rank && ta->shape[1] == in[i] && tb->shape[0] == l[i].rank &&
                 tb->shape[1] == out[i] &&
                 ta->nbytes == uint64_t(l[i].rank) * uint64_t(flyx_lora_packed_row_bytes(dt, in[i])) &&
                 tb->nbytes == uint64_t(l[i].rank) * uint64_t(flyx_lora_packed_row_bytes(dt, out[i])),
             std::string(ta->name) + ": packed LoRA primary weights mismatch [rank, in] / [rank, out] or byte width");
      if (l[i].rank8 > 0) {
        expect(dt == FLYX_DT_LORA_Q4_64, "packed LoRA rank8 > 0 requires 4-bit primary weights");
        const flyx_tensor_view *ta8 = L.t(l[i].a8), *tb8 = L.t(l[i].b8);
        expect(ta8->dtype == FLYX_DT_LORA_Q8_64 && tb8->dtype == FLYX_DT_LORA_Q8_64 && ta8->ndim == 2 &&
                   tb8->ndim == 2 && ta8->shape[0] == l[i].rank8 && ta8->shape[1] == in[i] &&
                   tb8->shape[0] == l[i].rank8 && tb8->shape[1] == out[i] &&
                   ta8->nbytes == uint64_t(l[i].rank8) * uint64_t(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, in[i])) &&
                   tb8->nbytes == uint64_t(l[i].rank8) * uint64_t(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, out[i])),
               std::string(ta8->name) + ": packed LoRA 8-bit anchor weights mismatch [rank8, in] / [rank8, out] or byte width");
      }
    }
    const PackedBlockPieces pieces = block_adapters_packed(L, l, n, in, out, order);
    const auto [ai4_q, ai4_s] = carve.take_packed(L, pieces.a_in4);
    const auto [ai8_q, ai8_s] = carve.take_packed(L, pieces.a_in8);
    a.a_in_p = {ai4_q, ai4_s, reinterpret_cast<const int8_t*>(ai8_q), ai8_s};
    const auto [ao4_q, ao4_s] = carve.take_packed(L, pieces.a_out4);
    const auto [ao8_q, ao8_s] = carve.take_packed(L, pieces.a_out8);
    a.a_out_p = {ao4_q, ao4_s, reinterpret_cast<const int8_t*>(ao8_q), ao8_s};
    for (int i = 0; i < n; ++i) {
      const auto [b4_q, b4_s] = carve.take_packed(L, pieces.b4[i]);
      const auto [b8_q, b8_s] = carve.take_packed(L, pieces.b8[i]);
      a.b_p[i] = {b4_q, b4_s, reinterpret_cast<const int8_t*>(b8_q), b8_s};
    }
    return a;
  }
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
    expect(std::isfinite(l[i].scale), "an adapter's scale is not finite");
    const int stored = l[i].rank;
    const flyx_tensor_view *ta = L.t(l[i].a), *tb = L.t(l[i].b);
    auto floats = [](const flyx_tensor_view* t) {
      return t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32;
    };
    expect(floats(ta) && floats(tb) && ta->ndim == 2 && tb->ndim == 2 && ta->shape[0] == stored &&
               ta->shape[1] == in[i] && tb->shape[0] == out[i] && tb->shape[1] == stored,
           std::string(ta->name) + ": an adapter that is not bf16, f16 or f32 [rank, in] and [out, rank] of its linear");
  }
  const auto pieces = block_adapters(L, l, n, in, out, order);
  a.a_in = carve.take(L, pieces[0]);
  a.a_out = carve.take(L, pieces[1]);
  for (int i = 0; i < n; ++i) a.b[i] = carve.take(L, pieces[size_t(2 + i)]);
  return a;
}

// A relative attention's adapters (ABI 92) in the order they are uploaded (RelLora: q, gate and rel, which read the q
// input, then k, v and o), and their linears' inputs and outputs.
std::array<flyx_lora, kRelLoras> rel_lora_order(const flyx_rel_attn_block& b) {
  const flyx_lora* l = b.lora;
  return {l[FLYX_REL_LIN_Q], l[FLYX_REL_LIN_GATE], l[FLYX_REL_LIN_REL], l[FLYX_REL_LIN_K], l[FLYX_REL_LIN_V],
          l[FLYX_REL_LIN_O]};
}
void rel_dims(const flyx_rel_attn_block& b, int in[kRelLoras], int out[kRelLoras]) {
  const int q = b.n_heads * b.head_dim, kv = b.n_kv * b.head_dim, H = b.hidden;
  const int i[kRelLoras] = {H, H, H, H, H, q}, o[kRelLoras] = {q, q, b.n_heads * b.d_rel, kv, kv, H};
  std::copy(i, i + kRelLoras, in);
  std::copy(o, o + kRelLoras, out);
}

// A sparse MoE's routed experts' adapters (ABI 92) as uploaded, each active linear padded individually to a multiple
// of 8: active gate's and up's a's stacked (the experts share them), down's a (an expert's own, each expert's rows
// widened), then active gate's, up's (an expert's own) and down's b, widened with zero columns; rank-0 linears are
// omitted (empty AdapterPiece).
std::vector<AdapterPiece> moe_adapters(const flyx_moe_block& b) {
  const flyx_lora* l = b.lora;
  if (!any_lora(l, 3)) return {};
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  auto b_piece = [&](int i, size_t rows) {
    if (l[i].rank <= 0) return AdapterPiece{};
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
    AdapterPart p{l[i].b, rank * rows};
    if (more) p.width = rank;
    return AdapterPiece{p};
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i : {0, 1}) {
    if (l[i].rank <= 0) continue;
    const size_t stored = size_t(l[i].rank);
    const size_t rank = size_t(padded_rank(l[i].rank)), more = rank - stored;
    pieces[0].push_back(AdapterPart{l[i].a, stored * H});
    if (more) pieces[0].push_back(AdapterPart{-1, more * H});
  }
  if (l[2].rank > 0) {
    const size_t stored = size_t(l[2].rank);
    const size_t rank = size_t(padded_rank(l[2].rank)), more = rank - stored;
    AdapterPart down_a{l[2].a, E * rank * I};
    if (more) down_a.depth = rank;
    pieces[1] = {down_a};
  }
  pieces.push_back(b_piece(0, E * I));
  pieces.push_back(b_piece(1, E * I));
  pieces.push_back(b_piece(2, H));
  return pieces;
}

Adapters moe_lora(WeightLoader& L, const flyx_moe_block& b, AdapterCarve& carve) {
  Adapters a = shape_adapters_impl([&](int w) { return L.t(w); }, b.lora, 3);
  if (!a) return a;
  expect(!a.packed, "packed LoRA adapters are not supported on sparse MoE expert blocks");
  const int64_t E = b.n_experts, I = b.inter, H = b.hidden;
  auto is = [&](const flyx_tensor_view* t, std::initializer_list<int64_t> dims) {
    const bool floats = t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32;
    return floats && t->ndim == int(dims.size()) && std::equal(dims.begin(), dims.end(), t->shape);
  };
  for (int i = 0; i < 3; ++i) {
    if (b.lora[i].rank <= 0) continue;
    expect(std::isfinite(b.lora[i].scale), "an adapter's scale is not finite");
    const int64_t r = b.lora[i].rank;
    const flyx_tensor_view *ta = L.t(b.lora[i].a), *tb = L.t(b.lora[i].b);
    expect(i < 2 ? is(ta, {r, H}) && is(tb, {E, I, r}) : is(ta, {E, r, I}) && is(tb, {H, r}),
           std::string(ta->name) + ": a routed expert stack's adapter that is not bf16, f16 or f32 " +
               (i < 2 ? "[rank, hidden] and [experts, inter, rank]" : "[experts, rank, inter] and [hidden, rank]"));
  }
  const auto pieces = moe_adapters(b);
  a.a_in = carve.take(L, pieces[0]);
  a.a_out = carve.take(L, pieces[1]);
  for (int i = 0; i < 3; ++i) a.b[i] = carve.take(L, pieces[size_t(2 + i)]);
  return a;
}

// A DSA indexer's LayerNorm (index_q_in, index_k_out: kind LAYER with weight and bias, abi_checks.h index_mode_rule).
LayerNormW layer_norm(WeightLoader& L, const flyx_vnorm& n) { return {L.vec(n.w), L.vec(n.b), float(n.eps)}; }

// A DSA indexer's head weights (index_w [heads][hidden]): a float matrix's exact values (linear_f32's RoundWeight),
// read on float32 inputs in passes of every length as the reference reads them (f32_inputs); another format as a
// GEMM's weight.
Lin dsa_head_weights(WeightLoader& L, int w) {
  const int dt = L.t(w)->dtype;
  if (dt != FLYX_DT_F32 && dt != FLYX_DT_BF16 && dt != FLYX_DT_F16) return L.lin(w);
  Lin l;
  l.round = L.round_weight(w, nullptr);
  l.f32_inputs = true;
  return l;
}

AttnBlock attention(WeightLoader& L, const flyx_attn_block& b, const StateMap& sm, AdapterCarve& carve,
                    DraftQuant dq = DraftQuant::kNone) {
  AttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.nkv = b.n_kv;
  a.hd = b.head_dim;
  a.rot = b.rot_dim;
  a.theta = b.theta;
  a.mrope_section[0] = b.mrope_section[0];
  a.mrope_section[1] = b.mrope_section[1];
  a.mrope_section[2] = b.mrope_section[2];
  a.mrope_interleaved = b.mrope_interleaved;
  a.yarn = RopeYaRN::from(b.yarn);
  if (a.yarn.active())
    expect(std::isfinite(a.yarn.factor) && a.yarn.orig_ctx > 0 && std::isfinite(a.yarn.beta_fast) &&
               a.yarn.beta_fast > 0.0 && std::isfinite(a.yarn.beta_slow) && a.yarn.beta_slow > 0.0 &&
               std::isfinite(a.yarn.attn_factor) && a.yarn.attn_factor > 0.0 &&
               std::isfinite(a.yarn.ext_factor) && a.yarn.ext_factor >= 0.0,
           "invalid YaRN rotary scaling parameters");
  // q.k's scale: the block's own (Gemma 4's, ABI 91), else 1 / sqrt(head_dim)
  a.scale = b.scale > 0.f ? b.scale : 1.f / std::sqrt(float(b.head_dim));
  if (b.rope_kind == FLYX_ROPE_PROPORTIONAL) {  // the whole head's pairs, those past rot_dim / 2 at 0 (still)
    expect(b.rot_dim > 0 && b.rot_dim <= b.head_dim && b.rot_dim % 2 == 0 && b.mrope_section[0] == 0 &&
               b.mrope_section[1] == 0 && b.mrope_section[2] == 0 && !a.yarn.active(),
           "proportional rotary over more dims than the head's, with 3D sections or with YaRN");
    double* tab = L.model()->alloc<double>(size_t(b.head_dim / 2));
    if (!(L.model()->slab_sink && L.model()->slab_sink->measure_only)) {
      std::vector<double> inv(size_t(b.head_dim / 2));
      flyx::ops::proportional_inv_freq(b.theta, b.head_dim, b.rot_dim, inv.data());
      L.copy_to_dst(tab, inv.data(), inv.size() * sizeof(double));
    }
    a.rope = tab;
    a.rot = b.head_dim;  // attn_prep turns the whole head's pairs, by the table
  } else {
    // interleaved: PLAIN's rotation of q's and k's rows uploaded in the halves order (q_rows and k_rows below)
    expect(b.rope_kind == FLYX_ROPE_PLAIN || b.rope_kind == FLYX_ROPE_INTERLEAVED, "unknown rotary kind");
    expect(b.rope_kind == FLYX_ROPE_PLAIN ||
               (b.rot_dim >= 0 && b.rot_dim <= b.head_dim && b.head_dim > 0 &&
                (b.rot_dim > 0 ? b.rot_dim : b.head_dim) % 2 == 0 && b.mrope_section[0] == 0 &&
                b.mrope_section[1] == 0 && b.mrope_section[2] == 0 && !a.yarn.active() && !b.v_from_k &&
                !b.has_indexer),
           "interleaved rotary over more dims than the head's, with 3D sections, YaRN, v from k or an indexer");
    rope_register(a.theta, a.rot, a.yarn);  // attn_prep's rotary factors, once
  }
  a.v_from_k = b.v_from_k != 0;
  if (b.v_norm) a.v_eps = float(b.k_norm.eps);
  expect(!b.v_norm || (b.k_norm.w >= 0 && b.k_norm.eps > 0), "a weightless v norm without k's norm (its eps)");
  if (b.has_post_norm) a.post_norm = norm(L, b.post_norm);
  a.gate = b.gate != FLYX_GATE_NONE;
  a.body_only = b.body_only != 0;
  a.norm = a.body_only ? Norm{} : norm(L, b.norm);
  // The kernels read every head's q, then every head's gate: a file that keeps
  // a head's gate rows after its q rows is uploaded in that order (and so is an adapter's q, in its own layout).
  auto gate_rows = [&](int layout) {
    WeightLoader::RowOrder rows;
    if (layout == FLYX_GATE_PER_HEAD)
      rows = [q = size_t(b.n_heads) * b.head_dim, hd = size_t(b.head_dim)](size_t r) {
        return (r % q / hd * 2 + r / q) * hd + r % hd;
      };
    return rows;
  };
  // Interleaved rotary: each head's dims of q and k in the halves order the kernels rotate (rope_halves_source), the
  // gate's rows as stored.  On NoPE layers (rot_dim == 0, e.g. Muse Glimmer global layers), llama.cpp still stores q
  // and k interleaved across head_dim, so un-permute across head_dim to align with HF split-half LoRA rows.
  const bool interleaved = b.rope_kind == FLYX_ROPE_INTERLEAVED;
  const int perm_dim = b.rot_dim > 0 ? b.rot_dim : b.head_dim;
  const auto halves = [hd = size_t(b.head_dim), rot = perm_dim](size_t r) {
    return r / hd * hd + size_t(flyx::ops::rope_halves_source(int(r % hd), rot));
  };
  WeightLoader::RowOrder q_rows = gate_rows(b.gate), k_rows;
  if (interleaved) {
    q_rows = [halves, gate = q_rows, q = size_t(b.n_heads) * b.head_dim](size_t r) {
      const size_t at = r < q ? halves(r) : r;
      return gate ? gate(at) : at;
    };
    k_rows = halves;
  }
  const bool separate = b.gate == FLYX_GATE_SEPARATE;
  a.separate_gate = separate;
  expect(b.gate_lora.rank >= 0 && b.gate_lora.rank8 >= 0, "an adapter of a negative rank");
  expect(separate || (b.gate_lora.rank == 0 && b.gate_lora.rank8 == 0),
         "an attention block's gate_lora requires FLYX_GATE_SEPARATE");
  expect(!separate || b.gate_w >= 0, "an attention block's gate weight of its own missing");
  flyx_lora attn_l[5];
  int attn_in[5], attn_out[5];
  const int attn_n = attn_adapters_spec(b, attn_l, attn_in, attn_out);
  int rows = 0;
  expect(!a.v_from_k || (b.v < 0 && b.v_b < 0 && b.lora[FLYX_LIN_V].rank <= 0 && b.lora[FLYX_LIN_V].rank8 == 0 &&
                         b.lora[FLYX_LIN_K].rank <= 0 && b.lora[FLYX_LIN_K].rank8 == 0),
         "v from k's projection beside a v weight, bias or adapter (or an adapter on k)");
  a.kv_shared = b.kv_shared != 0;
  expect(!a.kv_shared || (b.k < 0 && b.v < 0 && b.k_norm.w < 0 && !b.v_norm && !a.v_from_k && b.q_b < 0 &&
                          !a.gate && b.sinks < 0 && !any_lora(attn_l, attn_n)),
         "an attention block reading another's K/V with a k or v (or biases, a gate, sinks, adapters) of its own");
  // q|k|v (q alone where the block reads another's K/V, q|k where v is k's projection), a gate weight of its own after
  // k|v (FLYX_GATE_SEPARATE: keeping q|k|v contiguous so shared-quant q/k/v merge into one BlockMat run)
  std::vector<int> in_ws{b.q};
  std::vector<WeightLoader::RowOrder> in_rows{q_rows};
  if (!a.kv_shared) in_ws.push_back(b.k), in_rows.push_back(k_rows);
  if (!a.kv_shared && !a.v_from_k) in_ws.push_back(b.v), in_rows.emplace_back();
  if (separate) in_ws.push_back(b.gate_w), in_rows.emplace_back();
  // A DSA indexer's key projection reads the block's input as q, k and v do: its rows after theirs, one GEMM
  // (backends/common/target_stacks.h)
  const bool dsa = b.has_indexer && b.index_mode == FLYX_INDEX_DSA;
  if (dsa) in_ws.push_back(b.index_k), in_rows.emplace_back(), a.dsa_key = b.index_dim;
  a.w_in = L.lin_stack_quant(in_ws, dq, &rows, in_rows);
  expect(rows == a.n_in(), "attention q|k|v rows do not match its dimensions");
  a.w_out = L.lin_quant(b.o, dq);
  a.q_norm = interleaved ? head_norm_halves(L, b.q_norm, b.head_dim, perm_dim) : head_norm(L, b.q_norm);
  a.k_norm = interleaved ? head_norm_halves(L, b.k_norm, b.head_dim, perm_dim) : head_norm(L, b.k_norm);
  a.kv = state_of(sm.kv, b.kv, "K/V");
  if (b.has_indexer) {
    expect(b.index_kv_heads == 1 && b.index_heads > 0 && b.group_size > 0 && b.token_budget >= b.group_size &&
               b.token_budget % b.group_size == 0 && b.index_dim >= a.rot,
           "sparse attention dimensions");
    expect(index_fits(b.index_heads, b.index_dim),
           "sparse attention indexer wider than its kernels take (dims at most 256; heads x dims at most 4096)");
    a.index_state = state_of(sm.index, b.index_state, "indexer");
    IndexSpec& is = L.model()->states.index.at(size_t(a.index_state));
    expect(is.dim == b.index_dim && (is.group == 0 || is.group == b.group_size),
           "sparse attention block and its indexer state differ in shape");
    is.group = b.group_size;
    a.index_dim = b.index_dim;
    a.index_heads = b.index_heads;
    a.group = b.group_size;
    a.budget = b.token_budget;
    // QSA's per-head query and key norms; DSA has none (index_mode_rule: weights -1); its keys' LayerNorm: index_k_out
    if (!dsa) a.index_q_norm = norm(L, b.index_q_norm), a.index_k_norm = norm(L, b.index_k_norm);
    if (dsa) {  // its rules: abi_checks.h index_mode_rule, which open checks (keeps_mode_rules)
      a.index_mode = FLYX_INDEX_DSA;
      a.key_bits = b.index_key_bits;
      a.index_in = L.lin_stack_quant({b.index_q}, dq, &rows);
      expect(rows == b.index_heads * b.index_dim && L.t(b.index_w)->ndim == 2 &&
                 L.t(b.index_w)->shape[0] == b.index_heads && L.t(b.index_w)->shape[1] == b.hidden,
             "a DSA indexer's query or head weight rows do not match its heads");
      // its rows' head weights in index_proj's key columns (dsa_inputs): no more heads than a key's dims
      expect(b.index_heads <= b.index_dim, "a DSA indexer of more heads than a key has dims");
      a.index_w = dsa_head_weights(L, b.index_w);
      a.iq_norm = layer_norm(L, b.index_q_in);
      a.ik_norm = layer_norm(L, b.index_k_out);
      // the keys as the indexer rounds them, whatever option index_prec (QSA's) says
      const int prec = b.index_key_bits == 16 ? kIndexFp16 : kIndexFp32;
      expect(is.prec < 0 || is.prec == prec, "attention blocks of one indexer state with keys of other bits");
      is.prec = prec;
    } else {
      a.index_in = L.lin_stack_quant({b.index_q, b.index_k}, dq, &rows);
    }
  }
  expect((b.q_b >= 0) == (b.k_b >= 0) && (b.k_b >= 0) == (b.v_b >= 0) && (b.q_b < 0 || !a.gate),
         "an attention block's q, k and v biases: all three or none, never with an output gate");
  if (b.q_b >= 0) {  // stacked as w_in's rows
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) {
      a.qkv_b = L.model()->alloc<float>(size_t(a.n_in()));
    } else {
      std::vector<float> qkv;
      const int bs[3] = {b.q_b, b.k_b, b.v_b};
      for (size_t bi = 0; bi < 3; ++bi) {
        std::vector<float> v = L.host_f32(bs[bi]);
        if (interleaved && bi < 2) {  // q's and k's in their rows' halves order
          const std::vector<float> stored = v;
          for (size_t r = 0; r < v.size(); ++r) v[r] = stored[halves(r)];
        }
        qkv.insert(qkv.end(), v.begin(), v.end());
      }
      qkv.resize(qkv.size() + size_t(a.dsa_key), 0.f);  // a DSA indexer's key rows: none
      expect(int(qkv.size()) == a.n_in(), "an attention block's q|k|v biases do not match its rows");
      a.qkv_b = L.model()->alloc<float>(qkv.size());
      L.copy_to_dst(a.qkv_b, qkv.data(), qkv.size() * sizeof(float));
    }
  }
  if (b.o_b >= 0) a.o_b = L.vec(b.o_b);
  if (b.sinks >= 0) {
    expect(L.t(b.sinks)->ndim == 1 && L.t(b.sinks)->shape[0] == b.n_heads, "an attention block's sinks are not [nh]");
    a.sinks = L.vec(b.sinks);
  }
  expect(b.window >= 0 && b.window == L.model()->states.kv[size_t(a.kv)].window,
         "an attention block's window is not its cache's");
  a.window = b.window;
  // a window's attention takes the per-head kernel, which reads binary16 caches
  if (b.window > 0) L.model()->states.kv[size_t(a.kv)].fmt = kv_storage::KvFormat::binary16;
  const bool fused_gate = a.gate && !separate;
  expect(!fused_gate || (b.lora[FLYX_LIN_Q].rank <= 0 && b.lora[FLYX_LIN_Q].rank8 == 0) ||
             b.lora_gate == FLYX_GATE_AFTER_Q || b.lora_gate == FLYX_GATE_PER_HEAD,
         "an adapter on a gated attention's q whose gate rows' layout the block does not say");
  AdapterOrder order;
  if (fused_gate) order.b_rows = {gate_rows(b.lora_gate)};
  a.lora = block_lora(L, attn_l, attn_n, attn_in, attn_out, carve, order);
  // An adapter's GEMM reads its input as the linear's bf16 or NVFP4 GEMM does (three bf16 parts, or prefill's bf16
  // rows); beside GGML block weights, whose kernels stage theirs in 8 bits or binary16 pairs, the generic producers'
  // float32 rows (regions/layers.cpp attn_layer).  Its q adapter covers the gate's rows too, uploaded as the weight's.
  return a;
}

AdapterOrder attn_adapter_order(const flyx_attn_block& b) {
  AdapterOrder o;
  if (b.gate != FLYX_GATE_NONE && b.gate != FLYX_GATE_SEPARATE && b.lora_gate == FLYX_GATE_PER_HEAD) {
    o.b_rows = {[q = size_t(b.n_heads) * b.head_dim, hd = size_t(b.head_dim)](size_t r) {
      return (r % q / hd * 2 + r / q) * hd + r % hd;
    }};
  }
  return o;
}

// A GDN adapter's rows (and out's a's columns) where its value heads are in another order than the weights'
// (lora_head_order, head_order): per value head of the weights' order, the adapter's.
AdapterOrder gdn_adapter_order(const flyx_gdn_block& b) {
  AdapterOrder o;
  if (b.lora_head_order == b.head_order) return o;
  const size_t nk = size_t(b.nk), rep = size_t(b.nv / b.nk), dv = size_t(b.dv), keys = 2 * nk * size_t(b.dk);
  const bool tiled = b.head_order == FLYX_GDN_HEADS_TILED;
  auto head = [=](size_t v) {  // the weights' value head v -> the adapter's: key head k's i-th value head
    const size_t k = tiled ? v % nk : v / rep, i = tiled ? v / nk : v % rep;
    return tiled ? k * rep + i : i * nk + k;
  };
  auto rows = [=](size_t r) { return head(r / dv) * dv + r % dv; };  // a value head's dv rows
  o.b_rows = {[=](size_t r) { return r < keys ? r : keys + rows(r - keys); }, rows, head, head};
  o.out_cols = rows;
  return o;
}

// A GDN block's dims: its heads, conv and gate, and the gated delta product's members.
GdnDims gdn_block_dims(const flyx_gdn_block& b) {
  GdnDims gd{b.nk, b.nv, b.dk, b.dv, b.conv, b.head_order == FLYX_GDN_HEADS_TILED};
  gd.sigmoid_output = b.out_gate_act != 0;
  gd.ssm = b.rule == FLYX_GDN_RULE_SSM;
  gd.updates = std::max(b.updates, 1);
  gd.g_min = float(b.decay_min);
  gd.gate_first = b.gate_first;
  gd.norm_per_head = b.out_norm_heads;
  return gd;
}

// The weights a GDN block's in-projection stacks, in its rows' order: qkv | z | b | a, or q | k | v | z | b | a where
// q, k and v are apart (qkv -1); Mamba-2's qkv | z | b (b its dt, no a).
std::vector<int> gdn_in_weights(const flyx_gdn_block& b) {
  if (b.rule == FLYX_GDN_RULE_SSM) return {b.qkv, b.z, b.b};
  if (b.qkv >= 0) return {b.qkv, b.z, b.b, b.a};
  return {b.q, b.k, b.v, b.z, b.b, b.a};
}

GdnBlock gdn(WeightLoader& L, const flyx_gdn_block& b, const StateMap& sm, AdapterCarve& carve) {
  GdnBlock g;
  g.hidden = b.hidden;
  expect(b.rule == FLYX_GDN_RULE_DELTA || b.rule == FLYX_GDN_RULE_SSM, "a GDN block's rule out of range");
  g.gd = gdn_block_dims(b);
  g.body_only = b.body_only != 0;
  g.norm = g.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  if (g.gd.ssm)
    expect(b.a < 0 && b.D >= 0 && !g.body_only && b.out_norm.offset == 0.0 && !any_lora(b.lora, FLYX_GDN_LINS) &&
               ssm_takes(g.gd),
           "a Mamba-2 block of parts or dimensions the kernels do not take");
  g.w_in = L.lin_stack(gdn_in_weights(b), &rows);
  if (g.gd.ssm) {
    if (b.conv_b >= 0) g.conv_b = L.vec(b.conv_b);
    g.D = L.vec(b.D);
  }
  expect(rows == g.n_in(), b.qkv >= 0 ? "GDN qkv|z|b|a rows do not match its dimensions"
                                      : "GDN q|k|v|z|b|a rows do not match its dimensions");
  g.w_out = L.lin(b.out);
  g.conv_w = L.vec(b.conv_w);
  if (b.decay == FLYX_GDN_DECAY_NEG_EXP) {  // the kernels take A_log: the file has -exp(A_log)
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) {
      g.A_log = L.model()->alloc<float>(WeightLoader::numel(L.t(b.A_log)));
    } else {
      std::vector<float> a = L.host_f32(b.A_log);
      for (float& v : a) {
        expect(v < 0.f && std::isfinite(v), "GDN decay -exp(A_log) must be negative");
        v = float(std::log(-double(v)));
      }
      g.A_log = L.put(a);
    }
  } else {
    g.A_log = L.vec(b.A_log);
  }
  g.dt_bias = L.vec(b.dt_bias);
  g.gated = norm(L, b.out_norm);
  if (g.gd.norm_per_head)
    expect(WeightLoader::numel(L.t(b.out_norm.w)) == size_t(b.nv) * b.dv,
           "GDN out_norm_heads: the gated norm's weight is not [nv dv]");
  g.state = state_of(sm.gdn, b.state, "GDN");
  const GdnDims& sd = L.model()->states.gdn[size_t(g.state)];
  // (its updates and decay floor: the state's, by open's gated_delta_product_refusal)
  expect(sd.C() == g.gd.C() && sd.dk == g.gd.dk && sd.dv == g.gd.dv && sd.nk == g.gd.nk && sd.nv == g.gd.nv &&
             sd.tiled == g.gd.tiled && sd.ssm == g.gd.ssm,
         "GDN block and its state differ in shape");
  expect(b.lora_head_order == FLYX_GDN_HEADS_GROUPED || b.lora_head_order == FLYX_GDN_HEADS_TILED,
         "GDN adapters in an unknown head order");
  int in[5], out[5];
  gdn_dims(b, in, out);
  g.lora = block_lora(L, b.lora, 5, in, out, carve, gdn_adapter_order(b));
  return g;
}

MlpBlock mlp(WeightLoader& L, const flyx_mlp_block& b, AdapterCarve& carve, DraftQuant dq = DraftQuant::kNone,
             const flyx_model_desc* d = nullptr) {
  MlpBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.body_only = b.body_only != 0;
  expect(!f.body_only || !any_lora(b.lora, 3), "an MLP body (body_only) with adapters");
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  // RELU2 is ungated: its up alone in w_gu, inter rows; open's rules hold its limit and its weights
  // (abi_checks.h relu2_mlp_rule)
  const bool relu2 = b.act == FLYX_MOE_RELU2;
  f.w_gu = relu2 ? L.lin_stack_quant({b.up}, dq, &rows) : L.lin_stack_quant({b.gate, b.up}, dq, &rows);
  expect(rows == (relu2 ? 1 : 2) * f.inter, "MLP gate|up rows do not match its dimensions");
  f.w_down = L.lin_quant(b.down, dq);
  // an MLP's activation: a flyx_moe_act without parameters but RELU2's limit (an MoE block holds SITU's and
  // SWIGLU_OAI's)
  expect(b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH || relu2,
         "an MLP block's activation is not SwiGLU, GELU (tanh) or RELU2");
  f.act = b.act;
  if (relu2) f.act_limit = b.act_limit;
  if (b.has_post_norm) f.post_norm = norm(L, b.post_norm);
  if (b.has_out_scale) {  // mlp_body applies it with the norm after down (norm_add), which it comes with
    expect(b.has_post_norm && L.t(b.out_scale)->ndim >= 1 && L.t(b.out_scale)->shape[0] == 1,
           "an MLP block's out scale is not [1], or comes without its norm after down");
    f.out_scale = L.vec(b.out_scale);
  }
  if (b.has_per_layer) {  // Gemma 4's E2B / E4B: its layer's input of its own
    expect(d && b.per_layer_input >= 0 && b.per_layer_input < d->n_blocks &&
               d->blocks[b.per_layer_input].kind == FLYX_BLOCK_PER_LAYER_INPUT && b.has_post_norm &&
               dq == DraftQuant::kNone,
           "an MLP block's per-layer stage without a per-layer input block (or a norm after down)");
    const auto& q = d->blocks[b.per_layer_input].per_layer_input;
    expect(b.per_layer_index >= 0 && b.per_layer_index < q.layers && q.hidden == b.hidden,
           "an MLP block's per-layer slice outside its per-layer inputs");
    f.per_layer = b.per_layer_index;
    f.per_layer_dim = q.dim;
    f.w_pl_gate = L.lin(b.per_layer_gate);
    f.w_pl_proj = L.lin(b.per_layer_proj);
    f.pl_norm = norm(L, b.per_layer_norm);
  }
  // mlp_body's body path runs SwiGLU or RELU2 and writes down's rows: nothing after it (backend_abi.h; cpu_ref refuses
  // it too; RELU2's stages: relu2_mlp_rule)
  expect(!f.body_only || f.plain() || relu2,
         "an MLP body (body_only) of another activation, a post-norm or an out scale");
  expect(f.takes_lora() || !any_lora(b.lora, 3),
         "adapters on an MLP block of another activation, an out scale, a per-layer stage or a body");
  int in[3], out[3];
  mlp_dims(b, in, out);
  f.lora = block_lora(L, b.lora, 3, in, out, carve);
  return f;
}

DFlashLayer dflash_layer(WeightLoader& L, const flyx_dflash2_layer_block& b, DraftQuant dq) {
  DFlashLayer l;
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  l.q_norm = norm(L, b.q_norm);
  l.k_norm = norm(L, b.k_norm);
  l.w_qkv = L.lin_stack_quant({b.q, b.k, b.v}, dq);
  l.w_o = L.lin_quant(b.o, dq);
  l.w_gu = L.lin_stack_quant({b.gate, b.up}, dq);
  l.w_down = L.lin_quant(b.down, dq);
  if (b.attn_conv_proj >= 0 || b.mlp_conv_proj >= 0 || b.attn_conv_base >= 0 || b.mlp_conv_base >= 0) {
    expect(b.attn_conv_proj >= 0 && b.mlp_conv_proj >= 0 && b.attn_conv_base >= 0 && b.mlp_conv_base >= 0,
           "a DFlash2 layer with some of its convolutions");
    l.attn_proj = L.lin_quant(b.attn_conv_proj, dq);
    l.mlp_proj = L.lin_quant(b.mlp_conv_proj, dq);
    l.attn_base = L.vec(b.attn_conv_base);
    l.mlp_base = L.vec(b.mlp_conv_base);
  }
  return l;
}

// EAGLE-4's layer as Eagle4Block runs it: its q|k|v stacked over the 2 hidden of a step's input (no norm of the
// attention's own, no q/k norms, rotary on every dim), gate|up, its norms, fc, its own head (bf16: the candidates are
// scored on its rows) and the candidate head's two factors (bf16: the rough scores' order is all they are for).
Eagle4Block eagle4(WeightLoader& L, const flyx_model_desc& d, const flyx_eagle4_block& b, const StateMap& sm,
                   DraftQuant dq) {
  Eagle4Block e;
  expect(b.n_taps >= 1 && b.n_taps <= FLYX_EAGLE4_MAX_TAPS && b.target_hidden == d.hidden && b.hidden == d.hidden &&
             b.window >= 0 && b.vocab > 0 && b.vocab <= d.vocab && b.cand_rank > 0 && b.n_cands > 0 &&
             b.n_cands <= b.vocab,
         "EAGLE-4 dimensions");
  e.hidden = b.hidden;
  e.n_taps = b.n_taps;
  e.target_hidden = b.target_hidden;
  e.window = b.window;
  e.vocab = b.vocab;
  e.cand_rank = b.cand_rank;
  e.n_cands = b.n_cands;
  e.embed = b.embed;
  AttnBlock& a = e.attn;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.nkv = b.n_kv;
  a.hd = b.head_dim;
  a.rot = b.head_dim;
  a.theta = b.theta;
  rope_register(a.theta, a.rot);
  int rows = 0;
  a.w_in = L.lin_stack_quant({b.q, b.k, b.v}, dq, &rows);
  expect(rows == a.n_in(), "EAGLE-4 q|k|v rows do not match its dimensions");
  a.w_out = L.lin_quant(b.o, dq);
  a.kv = state_of(sm.kv, b.kv, "K/V");
  MlpBlock& f = e.mlp;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.norm = norm(L, b.post_norm);
  f.w_gu = L.lin_stack_quant({b.gate, b.up}, dq, &rows);
  expect(rows == 2 * f.inter, "EAGLE-4 gate|up rows do not match its dimensions");
  f.w_down = L.lin_quant(b.down, dq);
  for (int i = 0; i < b.n_taps; ++i) e.fc_norm[i] = norm(L, b.fc_norm[i]);
  e.in_norm = norm(L, b.in_norm);
  e.hidden_norm = norm(L, b.hidden_norm);
  e.norm = norm(L, b.norm);
  e.fc = L.lin_quant(b.fc, dq);
  e.cand_down = L.lin_quant(b.cand_down, DraftQuant::kNone);
  e.cand_up = L.lin_quant(b.cand_up, DraftQuant::kNone);
  e.head = L.lin_quant(b.head, DraftQuant::kNone).w;
  expect(e.head && e.cand_down.w && e.cand_up.w, "EAGLE-4's head and candidate head in bf16");
  return e;
}

// What DFlash2's block and DSpine's bind alike (`title` names the drafter in refusals; layer(j): its layer block j,
// checked against the block): its dimensions, rotary, window, taps, embedding, head and layers, fc and norms, and its
// context: every layer's k|v in one GEMM, their k norms side by side, its binary16 cache.
template <class Block, class LayerOf>
DFlashBlock block_common(WeightLoader& L, const flyx_model_desc& d, const Block& b, const StateMap& sm, DraftQuant dq,
                         int layer_kind, const char* title, LayerOf layer) {
  const std::string t = title;
  DFlashBlock f;
  f.hidden = b.hidden;
  f.nh = b.n_heads;
  f.nkv = b.n_kv;
  f.hd = b.head_dim;
  f.inter = b.inter;
  f.theta = b.theta;
  rope_register(f.theta, f.hd);  // its layers' and its context keys' rotary factors, once
  f.block = b.block;
  f.mask_token = b.mask_token;
  expect(b.window >= 0, "a " + t + " window below zero");
  f.window = b.window;
  f.n_taps = b.n_taps;
  f.target_hidden = d.hidden;
  f.embed = b.embed;
  f.head = b.head;
  f.first_layer = b.first_layer;
  f.n_layers = b.layers;
  f.fc = L.lin_quant(b.fc, dq);
  f.hidden_norm = norm(L, b.hidden_norm);
  f.norm = norm(L, b.norm);
  std::vector<int> ctx, kn;
  double eps = 0;
  for (int j = 0; j < b.layers; ++j) {
    expect(b.first_layer >= 0 && b.first_layer + j < d.n_blocks && d.blocks[b.first_layer + j].kind == layer_kind,
           t + " layers are not its layer blocks");
    const auto& l = layer(j);
    ctx.push_back(l.k);
    ctx.push_back(l.v);
    kn.push_back(l.k_norm.w);
    expect(l.k_norm.offset == 0.0 && (j == 0 || l.k_norm.eps == eps), t + " context k norms: plain weights, one eps");
    eps = l.k_norm.eps;
  }
  int rows = 0;
  f.ctx = L.lin_stack_quant(ctx, dq, &rows);
  expect(rows == f.ctx_width(), t + " context k|v rows do not match its dimensions");
  f.k_norms = {L.vecs(kn), 0.f, float(eps)};
  f.kv = state_of(sm.kv, b.kv, "K/V");
  const KvSpec& k = L.model()->states.kv[size_t(f.kv)];
  expect(k.layers == f.layers() && k.nkv == f.nkv && k.hd == f.hd, t + " context cache differs from its layers");
  expect(!k.scaled() || dflash_kv_scaled_supported(L.model()->opt.kernels, f.nh, f.nkv, f.hd, f.window, k.fmt),
         t + " context cache scaled format is not supported for its shape or options");
  return f;
}

DFlashBlock dflash(WeightLoader& L, const flyx_model_desc& d, const flyx_dflash2_block& b, const StateMap& sm,
                   DraftQuant dq, bool skip_selector_codebooks = false) {
  DFlashBlock f = block_common(L, d, b, sm, dq, FLYX_BLOCK_DFLASH2_LAYER, "DFlash2", [&](int j) -> const auto& {
    const auto& l = d.blocks[b.first_layer + j].dflash2_layer;
    expect((l.attn_conv_proj >= 0) == (b.conv_taps > 0), "DFlash2 layer convolutions differ from its conv_taps");
    return l;
  });
  expect(std::isfinite(b.softcap) && b.softcap >= 0.f, "a DFlash2 softcap out of range");
  expect(b.softcap_mode == FLYX_DFLASH2_SOFTCAP_BEFORE || b.softcap_mode == FLYX_DFLASH2_SOFTCAP_AFTER,
         "unsupported DFlash2 softcap mode");
  f.softcap = b.softcap;
  f.softcap_mode = b.softcap_mode;
  f.causal = b.causal != 0;  // ABI 80
  f.embed_raw = b.embed_raw != 0;  // ABI 133
  f.conv_taps = b.conv_taps;
  f.conv_group = b.conv_group;
  f.sel_rank = b.sel_rank;
  f.sel_topk = b.sel_topk;
  // ABI 52: without a selector (sel_rank 0) its weights are -1: the walk takes the head's candidates by their logits.
  expect(b.sel_rank > 0 || (b.sel_pred < 0 && b.sel_succ < 0 && b.sel_hid < 0), "selector weights of no selector");
  if (b.sel_rank > 0 && !skip_selector_codebooks) {
    f.sel_pred = L.mat(b.sel_pred);
    f.sel_succ = L.mat(b.sel_succ);
  }
  expect(b.draft_from == 0 || b.draft_from == 1, "a block drafter's first drafting row is the anchor's or the next");
  f.draft_from = b.draft_from;
  if (b.sel_hid >= 0) f.sel_hid = L.lin_quant(b.sel_hid, dq);
  else if (b.sel_rank > 0)  // a unit gate
    f.unit_hid = L.put(std::vector<float>(size_t(FLYX_MAX_ROWS) * b.sel_rank, 1.f));
  return f;
}

// A DSpine layer: DFlash2's without the convs, the bridge's read and write (bf16).
DFlashLayer dspine_layer(WeightLoader& L, const flyx_dspine_layer_block& b, DraftQuant dq) {
  DFlashLayer l;
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  l.q_norm = norm(L, b.q_norm);
  l.k_norm = norm(L, b.k_norm);
  l.w_qkv = L.lin_stack_quant({b.q, b.k, b.v}, dq);
  l.w_o = L.lin_quant(b.o, dq);
  l.w_gu = L.lin_stack_quant({b.gate, b.up}, dq);
  l.w_down = L.lin_quant(b.down, dq);
  l.read = Lin{L.mat(b.read)};
  l.write = Lin{L.mat(b.write)};
  return l;
}

// A [rows, cols] matrix transposed, [cols, rows] bf16 on the device (from bf16 values: no rounding).
bf16* transposed(WeightLoader& L, int w, int rows, int cols) {
  if (L.model()->slab_sink && L.model()->slab_sink->measure_only) {
    return L.model()->alloc<bf16>(size_t(rows) * size_t(cols));
  }
  const std::vector<float> f = L.host_f32(w);
  expect(f.size() == size_t(rows) * size_t(cols), "a matrix to transpose of another size");
  std::vector<uint16_t> t(f.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) t[size_t(c) * rows + r] = float_to_bf16(f[size_t(r) * cols + c]);  // exact
  bf16* out = L.model()->alloc<bf16>(t.size());
  L.copy_to_dst(out, t.data(), t.size() * sizeof(uint16_t));
  return out;
}

// DSpine: DFlash2's block (its context the same), sel_topk its walk's candidates, and its bridge.
DFlashBlock dspine(WeightLoader& L, const flyx_model_desc& d, const flyx_dspine_block& b, const StateMap& sm,
                   DraftQuant dq) {
  DFlashBlock f = block_common(L, d, b, sm, dq, FLYX_BLOCK_DSPINE_LAYER, "DSpine",
                               [&](int j) -> const auto& { return d.blocks[b.first_layer + j].dspine_layer; });
  f.sel_topk = b.topk;
  f.causal = true;
  // the walk scales the candidates' head rows by the final norm's weight alone (k_dspine_heads)
  expect(f.norm.offset == 0.f, "a DSpine final norm with an offset");
  int rows = 0;
  DSpineBridge& g = f.dspine;
  g.code = b.code;
  g.rank = b.rank;
  g.eps = float(b.bridge_eps);
  g.codebook = L.mat(b.codebook);
  g.packed = Lin{L.stack({b.gate, b.pred, b.prev}, &rows)};
  expect(rows == 3 * b.rank, "DSpine gate | pred | prev rows do not match its rank");
  g.pv = Lin{g.packed.w + size_t(b.rank) * size_t(b.code)};
  g.gate_bias = L.vec(b.gate_bias);
  g.write_t = Lin{transposed(L, d.blocks[b.first_layer + b.layers - 1].dspine_layer.write, b.hidden, b.rank)};
  expect(b.float_weights == FLYX_DRAFT_WEIGHTS_AUTO || b.float_weights == FLYX_DRAFT_WEIGHTS_Q8 ||
             b.float_weights == FLYX_DRAFT_WEIGHTS_NVFP4,
         "a DSpine drafter's weights beside a float target: the backend's own, Q8_0 or NVFP4");
  return f;
}


LoopWeights loop_weights(WeightLoader& L, int down, int gain, int forget, int hidden, int rank) {
  auto shaped = [&](int w, int N, int K) {
    const flyx_tensor_view* v = L.t(w);
    return v->ndim == 2 && v->shape[0] == N && v->shape[1] == K;
  };
  expect(shaped(down, rank, 2 * hidden) && shaped(gain, hidden, rank) && shaped(forget, hidden, rank),
         "a loop gate controller of other shapes than [rank, 2 hidden], [hidden, rank], [hidden, rank]");
  LoopWeights weights;
  weights.down = L.lin(down);
  weights.stacked = L.can_stack({gain, forget});
  if (weights.stacked) {
    weights.gain_forget = L.lin_stack({gain, forget});
  } else {
    weights.gain = L.lin(gain);
    weights.forget = L.lin(forget);
  }
  // The dense stack keeps both [hidden, rank] matrices in row order, gain first.
  const bf16* gf = weights.gain_forget.w;
  weights.down.round = L.round_weight(down, weights.down.w);
  weights.gain.round = L.round_weight(gain, gf ? gf : weights.gain.w);
  weights.forget.round = L.round_weight(forget, gf ? gf + size_t(hidden) * rank : weights.forget.w);
  return weights;
}

RelAttnBlock rel_attn(WeightLoader& L, const flyx_rel_attn_block& b, const StateMap& sm, AdapterCarve& carve) {
  RelAttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.nkv = b.n_kv;
  a.hd = b.head_dim;
  a.d_rel = b.d_rel;
  a.rel_extent = b.rel_extent;
  a.window = b.window;
  a.conv = b.conv;
  a.log_scale_floor = b.log_scale_floor;
  a.qk_clip = b.qk_clip;
  a.rel_clip = b.rel_clip;
  a.log_scale_alpha = b.log_scale_alpha;
  a.eps = b.eps;
  a.q_norm_in = norm(L, b.q_norm_in);
  a.k_norm_in = norm(L, b.k_norm_in);
  a.v_norm_in = norm(L, b.v_norm_in);
  if (L.can_stack({b.q, b.gate, b.rel})) {
    a.w_qgr = L.lin_stack({b.q, b.gate, b.rel});
    a.stacked_qgr = true;
  } else {
    a.w_q = L.lin(b.q);
    a.w_gate = L.lin(b.gate);
    a.w_rel = L.lin(b.rel);
  }
  a.w_k = L.lin(b.k);
  a.w_v = L.lin(b.v);
  a.w_o = L.lin(b.o);
  a.w_sink = L.lin_f32(b.sink_proj);
  if (b.k_conv_proj >= 0) a.w_k_conv_proj = L.lin_f32(b.k_conv_proj);
  if (b.v_conv_proj >= 0) a.w_v_conv_proj = L.lin_f32(b.v_conv_proj);
  {
    std::vector<const Lin*> in = {&a.w_qgr, &a.w_sink, &a.w_k, &a.w_v};
    if (b.k_conv_proj >= 0) in.push_back(&a.w_k_conv_proj);
    if (b.v_conv_proj >= 0) in.push_back(&a.w_v_conv_proj);
    a.in_group = a.stacked_qgr && (b.k_conv_proj >= 0) == (b.v_conv_proj >= 0) &&
                 std::all_of(in.begin(), in.end(), [&](const Lin* w) {
                   return w->blk.size() == 1 && w->blk[0].q8 && w->blk[0].dtype == a.w_qgr.blk[0].dtype;
                 }) &&
                 gemm_blocks_round_group_compiled(a.w_qgr.blk[0].dtype);
  }
  a.rel_bias = L.vec(b.rel_bias);
  a.q_clip_w = L.vec(b.q_clip_w);
  a.rel_clip_w = L.vec(b.rel_clip_w);
  a.k_conv = L.vec(b.k_conv);
  a.v_conv = L.vec(b.v_conv);
  a.post_conv = L.vec(b.post_conv);
  if (b.res_query >= 0) a.res_query = L.vec(b.res_query);
  if (b.loop_msg_query >= 0) a.loop_msg_query = L.vec(b.loop_msg_query);
  a.res_push = b.res_push;
  a.loop_rank = b.loop_rank;
  if (b.loop_rank > 0) {
    for (int j = 0; j < 3; ++j)
      a.loop_ctrl[j] = loop_weights(L, b.loop_ctrl_down[j], b.loop_ctrl_gain[j], b.loop_ctrl_forget[j], b.hidden,
                                   b.loop_rank);
  }
  a.kv = state_of(sm.kv, b.kv, "K/V");
  a.sconv = state_of(sm.sconv, b.sconv, "ShortConv");
  int in[kRelLoras], out[kRelLoras];
  rel_dims(b, in, out);
  a.lora = block_lora(L, rel_lora_order(b).data(), kRelLoras, in, out, carve);
  return a;
}

// A fixed projection (a drafter's) packs all experts. A paged projection describes its planes until materialization.
MoeBlock moe(WeightLoader& L, const flyx_moe_block& b, const StateMap& sm, AdapterCarve& carve,
             const flyx_model_desc& d, std::shared_ptr<const PagedExpertLayer> deferred = nullptr) {
  MoeBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.n_experts = b.n_experts;
  f.top_k = b.top_k;
  f.conv = b.conv;
  f.gating_sigmoid = b.gating != 0;
  f.norm_weights = b.norm_weights != 0;
  f.route_scale = b.route_scale;
  f.norm_eps = b.norm_eps;
  expect(b.act == FLYX_MOE_SWIGLU || (b.act == FLYX_MOE_SITU && b.situ_beta > 0.f) ||
             (b.act == FLYX_MOE_SWIGLU_OAI && b.act_limit > 0.f) || b.act == FLYX_MOE_GELU_TANH ||
             b.act == FLYX_MOE_RELU2,
         "an MoE block's activation out of range");
  const bool gateless = b.act == FLYX_MOE_RELU2;
  const bool oai = b.act == FLYX_MOE_SWIGLU_OAI;
  f.act = MoeAct{b.act, oai ? b.act_alpha : b.situ_beta, oai ? b.act_limit : b.situ_linear_beta, nullptr};
  if (gateless) f.act = MoeAct{b.act, 0.f, b.act_limit, nullptr};  // b: relu2's limit (0: the plain square)
  f.latent = b.latent;
  f.body_only = b.body_only != 0;
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  f.router = L.lin_f32(b.router);
  if (b.router_bias >= 0) f.router_bias = L.vec(b.router_bias);
  if (b.router_logit_b >= 0) f.router_logit_b = L.vec(b.router_logit_b);
  f.router_bias_on_logits = b.router_bias_on_logits != 0;  // open's rules: with router_bias and sigmoid gating alone
  // Latent experts (open's rules: RELU2's, with all three of latent_down, latent_up and latent_norm): their
  // input latent_down [latent, hidden] of the rows the router reads, their sum normed and projected back by
  // latent_up [hidden, latent]; gate_up their up [E, inter, latent] and down [E, latent, inter]
  // (MoeBlock::expert_in)
  f.from_side = b.routed_from_side != 0;
  if (b.latent > 0) {
    auto shaped = [&](int w, std::initializer_list<int64_t> dims) {
      const flyx_tensor_view* t = L.t(w);
      if (!t || t->ndim != int(dims.size())) return false;
      int k = 0;
      for (const int64_t n : dims)
        if (t->shape[k++] != n) return false;
      return true;
    };
    const int64_t Lt = b.latent, Ht = b.hidden, It = b.inter, Et = b.n_experts;
    expect(shaped(b.latent_down, {Lt, Ht}) && shaped(b.latent_up, {Ht, Lt}),
           "an MoE block's latent_down is not [latent, hidden] or its latent_up not [hidden, latent]");
    expect(shaped(b.gate_up, {Et, It, Lt}) && shaped(b.down, {Et, Lt, It}),
           "an MoE block's latent experts: gate_up not [E, inter, latent] or down not [E, latent, inter]");
    f.latent_down = L.lin(b.latent_down);
    f.latent_up = L.lin(b.latent_up);
    f.latent_norm = norm(L, b.latent_norm);
  }
  expect((b.gate_up >= 0) != (b.gate >= 0) && (b.gate >= 0) == (b.up >= 0),
         "an MoE block names its gate and up fused or apart, one way");
  expect(!gateless || (b.gate_up >= 0 && b.gate_b < 0 && b.up_b < 0 && b.down_b < 0 &&
                       (!b.has_shared || b.shared_gate < 0) &&
                       std::none_of(std::begin(b.lora), std::end(b.lora),
                                    [](const flyx_lora& l) { return l.rank > 0; })),
         "an MoE block of gateless experts with a gate, biases or adapters");
  const bool slab = L.model()->slab_sink != nullptr;
  const bool measure_only = slab && L.model()->slab_sink->measure_only;
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  // Gate and up apart with per-expert scales of their own (GGML's NVFP4 experts), stacked into one GEMM: under
  // gate's, each expert's routed weight times up's over gate's, as SiLU(gate) up and GELU(gate) up are linear in up.
  // Not with biases, which the ratio would scale too: up's before the activation, down's inside w (down + b).
  std::vector<float> up_over_gate;
  if (b.gate_up < 0 && b.separate_gate_up == 0) {
    const std::vector<float> sg = L.expert_scales(b.gate), su = L.expert_scales(b.up);
    if (sg != su) {
      expect((b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH) && b.gate_b < 0 && b.up_b < 0 && b.down_b < 0,
             "an MoE block's gate and up with scales apart, under an activation not linear in up or with biases");
      up_over_gate.resize(E);
      for (size_t e = 0; e < E; ++e) {
        expect(sg[e] > 0.f && std::isfinite(su[e] / sg[e]), "an MoE block's gate scale is not positive");
        up_over_gate[e] = su[e] / sg[e];
      }
    }
  }
  std::vector<float> gu_b;  // an expert's gate then up biases, as its fused rows
  if (b.gate_b >= 0 || b.up_b >= 0) {
    expect(b.gate_up < 0, "biases on an MoE block's fused gate|up");
    if (!measure_only) {
      gu_b.assign(E * 2 * I, 0.f);
      for (auto [w, off] : {std::pair{b.gate_b, size_t(0)}, {b.up_b, I}}) {
        if (w < 0) continue;
        const std::vector<float> v = L.host_f32(w);
        expect(v.size() == E * I, "an MoE block's gate or up biases are not [E, I]");
        for (size_t e = 0; e < E; ++e) std::copy_n(v.data() + e * I, I, gu_b.data() + e * 2 * I + off);
      }
    }
  }
  if (b.down_b >= 0) {
    expect(b.post_conv < 0, "down biases on an MoE block with a post-FFN ShortConv");
    expect(L.t(b.down_b)->ndim == 2 && size_t(L.t(b.down_b)->shape[0]) == E && size_t(L.t(b.down_b)->shape[1]) == H,
           "an MoE block's down biases are not [E, H]");
  }
  auto biases = [&]() {
    if (b.gate_b >= 0 || b.up_b >= 0) {
      if (measure_only) f.act.bias = L.model()->alloc<float>(E * 2 * I);
      else if (!gu_b.empty()) f.act.bias = L.put(gu_b);
    }
    if (b.down_b >= 0) f.down_b = L.vec(b.down_b);
  };
  f.separate_gate_up = b.separate_gate_up != 0;
  if (deferred) {
    if (!slab) expect(false, "a deferred MoE layer requires paged slab binding");
    if (f.separate_gate_up)
      expect(b.gate >= 0 && (b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_SITU),
             "an MoE block's separately run gate and up: SwiGLU or SiTU without biases");
    auto describe = [&](const PagedExpertProjection& p) {
      for (const int w : p.weights) L.t(w);
      return expert_mat_at(p.layout, p.dtype, p.activations, p.experts, p.rows);
    };
    f.gate_up = describe(deferred->gate_up);
    if (f.separate_gate_up) f.up = describe(deferred->up);
    f.down = describe(deferred->down);
    if (slab) f.described_experts = deferred;
    biases();
  } else if (f.separate_gate_up) {
    expect(b.gate >= 0 && (b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_SITU) && b.gate_b < 0 && b.up_b < 0,
           "an MoE block's separately run gate and up: SwiGLU or SiTU without biases");
    f.gate_up = L.expert_mat(b.gate);
    f.up = L.expert_mat(b.up);
    f.down = L.expert_mat(b.down);
    biases();
  } else if (b.gate_up >= 0) {
    f.gate_up = L.expert_mat(b.gate_up);
    f.down = L.expert_mat(b.down);
    biases();
  } else {
    // Gate and up stored apart, stacked here as one gate|up matrix (all experts resident).
    f.gate_up = L.expert_mat(std::vector<int>{b.gate, b.up}, true);
    f.down = L.expert_mat(b.down);
    biases();
  }
  // NVFP4 rounds on Q8 inputs use the block kernels even when every weight in the file is
  // stored in native planes. Their first call may be inside adaptive graph capture, where
  // the table upload is forbidden. Deferred projections have no data pointers until publish.
  const bool q8_rounds = nvfp4_rounds_of(L.model()->opt.kernels) == kNvfp4RoundsQ8;
  if (q8_rounds && (deferred ? deferred->gate_up.layout.format == ExpertLayout::nvfp4 ||
                                 deferred->down.layout.format == ExpertLayout::nvfp4
                           : f.gate_up.q || f.down.q))
    blocks_init();
  // The clamped SwiGLU and expert biases (gpt-oss's) have the expert kernels' instances of their own on MXFP4 blocks,
  // NVFP4 planes and bf16 rows alone; the other GGML blocks' kernels take neither (moe_blocks_impl.cuh moe_blocks_own),
  // nor do NVFP4 planes' q8 rounds (moe_nvfp4_rounds=q8: the GGML blocks' dp4a tile, moe_blocks_nvfp4.cu).  GELU with
  // no biases (Gemma 4's) takes those instances where they are and, on the other GGML blocks, the instances without a
  // MoeAct (moe_blocks_impl.cuh moe_blocks_gelu); NVFP4 planes' q8 rounds take it no more than the clamped SwiGLU.
  // Gateless experts run their two GEMMs unfused on any format (moe_layer), the activation a launch between them.
  if ((!moe_act_base(f.act) || f.down_b) && !gateless) {
    const bool gelu = f.act.kind == FLYX_MOE_GELU_TANH && !f.act.bias && !f.down_b;
    auto own = [&](const ExpertMat& m) {
      return m.packed() ? m.blk.dtype == FLYX_DT_GGML_MXFP4 || gelu : !(m.q && q8_rounds);
    };
    // A deferred layer's templates hold no planes (packed() and q read them): the same choice from its formats.
    auto own_deferred = [&](const PagedExpertProjection& p) {
      return p.layout.format == ExpertLayout::ggml_blocks ? p.dtype == FLYX_DT_GGML_MXFP4 || gelu : !q8_rounds;
    };
    expect(deferred ? own_deferred(deferred->gate_up) && own_deferred(deferred->down) : own(f.gate_up) && own(f.down),
           "an MoE block's clamped SwiGLU or expert biases on GGML blocks other than MXFP4, or those or GELU on NVFP4 "
           "planes in q8 rounds (moe_nvfp4_rounds=q8)");
  }
  if (b.has_shared) {
    f.shared_inter = b.shared_inter;
    f.shared_gu = gateless ? L.lin(b.shared_up) : L.lin_stack({b.shared_gate, b.shared_up});
    f.shared_down = L.lin(b.shared_down);
    if (b.shared_router >= 0) f.shared_router = L.vec(b.shared_router);
  }
  if (b.post_conv >= 0) f.post_conv = L.vec(b.post_conv);
  if (b.res_query >= 0) f.res_query = L.vec(b.res_query);
  f.loop_rank = b.loop_rank;
  if (b.loop_rank > 0)
    f.loop_ctrl = loop_weights(L, b.loop_ctrl_down, b.loop_ctrl_gain, b.loop_ctrl_forget, b.hidden, b.loop_rank);
  if (b.sconv >= 0) {
    f.sconv = state_of(sm.sconv, b.sconv, "ShortConv");
    f.sconv_offset = b.sconv_offset;
  }
  // ABI 91: an MLP beside the experts, the norm after them and the norm after their sum, which moe_layer takes
  // together (its mlp_y path, where the experts' output lands in h, the input shared experts would read, and nothing
  // else follows the experts).  Beside latent experts the MLP alone, without those norms (open's rules: their
  // MLP RELU2 or SwiGLU), its output added after their routed value: an MLP block of their width, with or without its
  // norm after down, without a layer scalar, a per-layer stage or adapters; run as a body where both are bodies
  // (MoeRun's mlp_into_x), else into post_raw (plan.cpp's supported() checks its width and adapters again on the bound
  // blocks).
  const bool beside_mlp = b.has_mlp || b.has_post_norm || b.has_out_norm;
  if (b.latent > 0) {
    if (b.has_mlp) {
      const bool is_mlp = b.mlp >= 0 && b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP;
      const flyx_mlp_block* g = is_mlp ? &d.blocks[b.mlp].mlp : nullptr;
      expect(g && g->hidden == b.hidden && !g->has_out_scale && !g->has_per_layer && !any_lora(g->lora, 3),
             "an MoE block's MLP beside its latent experts: not an MLP block of its width, or one with a layer "
             "scalar, a per-layer stage or adapters");
      f.mlp = b.mlp;
    }
  } else if (beside_mlp) {
    expect(b.has_mlp && b.has_post_norm && b.has_out_norm && b.post_conv < 0 && b.res_query < 0 && b.loop_rank == 0 &&
               b.down_b < 0 && !b.has_shared,
           "an MoE block with some but not all of an MLP beside its experts, the norm after them and the norm after "
           "their sum (CUDA takes the three together), or with them beside a ShortConv, a depth-residual mix, a loop "
           "controller, down biases or shared experts");
    // what mlp_body runs beside experts (its branch): an MLP block of this width with its norm after down, without a
    // layer scalar, a per-layer stage or adapters
    const bool is_mlp = b.mlp >= 0 && b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP;
    const flyx_mlp_block* g = is_mlp ? &d.blocks[b.mlp].mlp : nullptr;
    expect(g && g->hidden == b.hidden && g->has_post_norm && !g->has_out_scale && !g->has_per_layer &&
               !any_lora(g->lora, 3),
           "an MoE block's MLP beside its experts: not an MLP block of its width with its norm after down, or one "
           "with a layer scalar, a per-layer stage or adapters");
    f.mlp = b.mlp;
    f.post_norm = norm(L, b.post_norm);
    f.out_norm = norm(L, b.out_norm);
    if (b.out_scale >= 0) f.out_scale = L.vec(b.out_scale);
  }
  if (b.has_router_norm) {  // its norm's weight, its scale and router_mul in one weight of the router's norm
    expect(b.router_norm.w >= 0 || b.router_norm.offset == 0.0, "a weightless router norm with an offset");
    f.router_in = L.model()->alloc<float>(H);
    if (!measure_only) {
      std::vector<float> w(H, 1.f);
      if (b.router_norm.w >= 0) {
        const std::vector<float> v = L.host_f32(b.router_norm.w);
        expect(v.size() == H, "an MoE block's router norm is not [H]");
        for (size_t c = 0; c < H; ++c) w[c] = float(b.router_norm.offset) + v[c];
      }
      if (b.router_in >= 0) {
        const std::vector<float> v = L.host_f32(b.router_in);
        expect(v.size() == H, "an MoE block's router scale is not [H]");
        for (size_t c = 0; c < H; ++c) w[c] *= v[c];
      }
      if (b.router_mul != 0.f)
        for (float& x : w) x *= b.router_mul;
      L.copy_to_dst(f.router_in, w.data(), H * sizeof(float));
    }
    f.router_eps = float(b.router_norm.eps);
  }
  if (b.has_expert_scale || !up_over_gate.empty()) {
    if (measure_only) {
      f.expert_scale = L.model()->alloc<float>(E);
    } else {
      std::vector<float> s(E, 1.f);
      if (b.has_expert_scale) {
        s = L.host_f32(b.expert_scale);
        expect(s.size() == E, "an MoE block's expert scales are not [E]");
      }
      for (size_t e = 0; e < up_over_gate.size(); ++e) s[e] *= up_over_gate[e];
      f.expert_scale = L.put(s);
    }
  }
  f.lora = moe_lora(L, b, carve);
  // Its adapters read the gate|up rows the GPU's expert GEMMs write: the CPU computes none of its experts
  // LoRA on MoE blocks runs on the GPU path.
  // nor stacks gate and up under gate's scale (up_over_gate): up's delta would come out times up's over gate's
  expect(!f.lora || up_over_gate.empty(), "an MoE layer with adapters whose gate and up have scales apart");
  return f;
}

// A DSpark layer; its linears stream-quantized to `dq` as DFlash2's are (a file in GGML blocks keeps them unless
// nvfp4 is asked for and smaller).  Its block's Markov head and joint projection stay as stored: the head's 1-bit
// copy is made of them (weight_pack.cpp, build_sign_head_into).
DSparkLayer dspark_layer(WeightLoader& L, const flyx_dspark_layer_block& b, const StateMap& sm, DraftQuant dq) {
  DSparkLayer l;
  l.window = b.window;
  l.kv = state_of(sm.kv, b.kv, "K/V");
  KvSpec& k = L.model()->states.kv[size_t(l.kv)];
  expect(k.layers == 1, "DSpark layer cache must have 1 layer");
  k.fmt = kv_storage::KvFormat::binary16;  // DSpark draft kernels (draft_ctx_kv / dspark_block_attention) read binary16 KV
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  l.q_norm = norm(L, b.q_norm);
  l.k_norm = norm(L, b.k_norm);
  l.k_ctx_norm = norm(L, b.k_ctx_norm);
  l.ctx_norm = norm(L, b.ctx_norm);
  if (L.can_stack({b.q, b.k, b.v})) {
    l.w_qkv = L.lin_stack_quant({b.q, b.k, b.v}, dq);
    l.stacked_qkv = true;
  } else {
    l.w_q = L.lin_quant(b.q, dq);
    l.w_k = L.lin_quant(b.k, dq);
    l.w_v = L.lin_quant(b.v, dq);
  }
  l.w_o = L.lin_quant(b.o, dq);
  if (L.can_stack({b.k_ctx, b.v_ctx})) {
    l.w_ctx_kv = L.lin_stack_quant({b.k_ctx, b.v_ctx}, dq);
    l.stacked_ctx_kv = true;
  } else {
    l.w_k_ctx = L.lin_quant(b.k_ctx, dq);
    l.w_v_ctx = L.lin_quant(b.v_ctx, dq);
  }
  if (L.can_stack({b.gate, b.up})) {
    l.w_gu = L.lin_stack_quant({b.gate, b.up}, dq);
    l.stacked_gu = true;
  } else {
    l.w_gate = L.lin_quant(b.gate, dq);
    l.w_up = L.lin_quant(b.up, dq);
  }
  l.w_down = L.lin_quant(b.down, dq);
  l.ctx_mix = L.vec(b.ctx_mix);
  return l;
}

DSparkBlock dspark(WeightLoader& L, const flyx_model_desc& d, const flyx_dspark_block& b, const StateMap& sm) {
  DSparkBlock f;
  f.hidden = b.hidden;
  f.nh = b.n_heads;
  f.nkv = b.n_kv;
  f.hd = b.head_dim;
  f.inter = b.inter;
  f.block = b.block;
  f.n_taps = b.n_taps;
  f.markov_rank = b.markov_rank;
  f.vocab_out = b.vocab_out;
  f.theta = b.theta;
  f.softcap = b.softcap;
  rope_register(f.theta, f.hd);
  f.embed = b.embed;
  f.head = b.head;
  f.first_layer = b.first_layer;
  f.n_layers = b.layers;
  for (int j = 0; j < b.layers; ++j)
    expect(b.first_layer >= 0 && b.first_layer + j < d.n_blocks &&
               d.blocks[b.first_layer + j].kind == FLYX_BLOCK_DSPARK_LAYER,
           "DSpark layers are not its layer blocks");
  f.tok_norm = norm(L, b.tok_norm);
  f.norm = norm(L, b.norm);
  f.markov_ctx_norm = norm(L, b.markov_ctx_norm);
  f.mask_embd = L.vec(b.mask_embd);
  f.markov_ctx_mix = L.vec(b.markov_ctx_mix);
  if (L.packable(b.markov_w1)) f.markov_w1_blk = L.pack(b.markov_w1);
  else f.markov_w1 = L.mat(b.markov_w1);
  f.markov_w2 = L.lin(b.markov_w2);
  if (b.markov_w2_b >= 0) f.markov_w2_b = L.vec(b.markov_w2_b);
  f.joint_proj = L.lin(b.joint_proj);
  f.joint_proj_b = L.vec(b.joint_proj_b);
  for (int j = 0; j < b.layers; ++j) {
    const int lkv = state_of(sm.kv, d.blocks[b.first_layer + j].dspark_layer.kv, "K/V");
    const KvSpec& k = L.model()->states.kv[size_t(lkv)];
    expect(k.layers == 1 && k.nkv == f.nkv && k.hd == f.hd, "DSpark layer context cache differs from its dims");
  }
  expect(b.ring >= 0 && b.ring < d.n_states && sm.ring[size_t(b.ring)], "DSpark names no hidden ring state");
  return f;
}

VNorm bind_vnorm(WeightLoader& L, const flyx_vnorm& n) {
  expect(!(n.kind == FLYX_NORM_RMS && n.w < 0 && n.b >= 0), "vnorm: RMSNorm with bias requires weight");
  return VNorm{n.kind, n.w >= 0 ? L.vision_vec(n.w) : VisionVec{}, n.b >= 0 ? L.vision_vec(n.b) : VisionVec{},
               float(n.offset), float(n.eps)};
}

VisionStemBlock vision_stem(WeightLoader& L, const flyx_vision_stem_block& b) {
  VisionStemBlock s;
  s.in_dim = b.in_dim;
  s.hidden = b.hidden;
  expect(s.in_dim > 0 && s.hidden > 0, "vision_stem: non-positive dimensions");
  if (b.patch_w2 >= 0) {
    expect(s.in_dim % 2 == 0, "vision_stem: split patch_w2 requires even in_dim");
    const size_t H = size_t(s.hidden), half = size_t(s.in_dim / 2);
    const std::vector<float> w0 = L.host_f32(b.patch_w);
    const std::vector<float> w1 = L.host_f32(b.patch_w2);
    expect(w0.size() == H * half && w1.size() == H * half, "vision_stem: patch_w / patch_w2 size mismatch");
    std::vector<float> cat(H * size_t(s.in_dim));
    for (size_t r = 0; r < H; ++r) {
      std::memcpy(cat.data() + r * size_t(s.in_dim), w0.data() + r * half, half * sizeof(float));
      std::memcpy(cat.data() + r * size_t(s.in_dim) + half, w1.data() + r * half, half * sizeof(float));
    }
    s.patch_w = L.vision_put(cat);
  } else {
    const std::vector<float> w = L.host_f32(b.patch_w);
    expect(w.size() == size_t(s.hidden) * size_t(s.in_dim), "vision_stem: patch_w size mismatch");
    s.patch_w = L.vision_put(w);
  }
  if (b.patch_b >= 0) s.patch_b = L.vision_vec(b.patch_b);
  s.pos_mode = b.pos_mode;
  s.pos_grid_h = b.pos_grid_h;
  s.pos_grid_w = b.pos_grid_w;
  s.merge_size = std::max(1, int(b.merge_size));
  if (b.pos_w >= 0) {
    const size_t n = WeightLoader::numel(L.t(b.pos_w));
    expect(n % size_t(s.hidden) == 0, "vision_stem: pos_w size not divisible by hidden");
    s.pos_rows = int(n / size_t(s.hidden));
    if (s.pos_mode == FLYX_VPOS_BILINEAR_2D || s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
        s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) {
      expect(s.pos_grid_h > 0 && s.pos_grid_w > 0 &&
                 size_t(s.pos_grid_h) * size_t(s.pos_grid_w) <= size_t(s.pos_rows),
             "vision_stem: pos_grid_h * pos_grid_w exceeds pos_w rows");
    }
    s.pos_w = L.vision_vec(b.pos_w);
  }
  if (b.cls_token >= 0) {
    s.cls_token = L.vision_vec(b.cls_token);
    expect(s.cls_token.bytes() == size_t(s.hidden) * sizeof(float), "vision_stem: invalid class vector");
    if (b.cls_position >= 0) {
      s.cls_position = L.vision_vec(b.cls_position);
      expect(s.cls_position.bytes() == s.cls_token.bytes(), "vision_stem: invalid class position");
    }
  }
  s.pre_norm = bind_vnorm(L, b.pre_norm);
  return s;
}

VitAttnBlock vit_attn(WeightLoader& L, const flyx_vit_attn_block& b) {
  VitAttnBlock a;
  a.hidden = b.hidden;
  a.nh = b.n_heads;
  a.hd = b.head_dim;
  a.rope_mode = b.rope_mode;
  a.theta = b.theta;
  a.merge_size = std::max(1, int(b.merge_size));
  a.window = b.window;
  expect(a.window >= 0, "vit_attn: a window of no patches");
  a.norm = bind_vnorm(L, b.norm);
  a.q_norm = bind_vnorm(L, b.q_norm);
  a.k_norm = bind_vnorm(L, b.k_norm);
  const int pw = a.nh * a.hd;
  int rows = 0;
  if (b.qkv >= 0) {
    a.w_qkv = L.vision_lin(b.qkv);
    rows = a.w_qkv.N;
    if (b.qkv_b >= 0) a.qkv_b = L.vision_vec(b.qkv_b);
  } else {
    a.w_qkv = L.vision_lin_stack({b.q, b.k, b.v}, &rows);
    if (b.q_b >= 0 || b.k_b >= 0 || b.v_b >= 0) {
      std::vector<float> qb(size_t(3 * pw), 0.f);
      auto copy_b = [&](int w, int off) {
        if (w < 0) return;
        const std::vector<float> v = L.host_f32(w);
        expect(int(v.size()) == pw, "vit_attn: q/k/v bias size mismatch");
        std::memcpy(qb.data() + off, v.data(), size_t(pw) * sizeof(float));
      };
      copy_b(b.q_b, 0);
      copy_b(b.k_b, pw);
      copy_b(b.v_b, 2 * pw);
      a.qkv_b = L.vision_put(qb);
    }
  }
  expect(rows == 3 * pw, "vit_attn: qkv projection rows do not match 3 * nh * hd");
  a.w_o = L.vision_lin(b.o);
  if (b.o_b >= 0) a.o_b = L.vision_vec(b.o_b);
  if (b.layer_scale >= 0) a.layer_scale = L.vision_vec(b.layer_scale);
  return a;
}

VitMlpBlock vit_mlp(WeightLoader& L, const flyx_vit_mlp_block& b) {
  VitMlpBlock f;
  f.hidden = b.hidden;
  f.inter = b.inter;
  f.act = b.act;
  f.gated = b.gated != 0;
  f.norm = bind_vnorm(L, b.norm);
  f.w_fc1 = L.vision_lin(b.fc1);
  if (b.fc1_b >= 0) f.fc1_b = L.vision_vec(b.fc1_b);
  if (f.gated) {
    f.w_gate = L.vision_lin(b.gate);
    if (b.gate_b >= 0) f.gate_b = L.vision_vec(b.gate_b);
  }
  f.w_fc2 = L.vision_lin(b.fc2);
  if (b.fc2_b >= 0) f.fc2_b = L.vision_vec(b.fc2_b);
  if (b.layer_scale >= 0) f.layer_scale = L.vision_vec(b.layer_scale);
  return f;
}

VisionMergeBlock vision_merge(WeightLoader& L, const flyx_vision_merge_block& b) {
  VisionMergeBlock mg;
  mg.in_hidden = b.in_hidden;
  mg.merge_hidden = b.fc1_out;
  mg.out_hidden = b.out_hidden;
  mg.merge_mode = b.merge_mode;
  mg.merge_size = std::max(1, int(b.merge_size));
  mg.act = b.act;
  mg.post_norm = b.post_norm != 0;
  mg.norm = bind_vnorm(L, b.norm);
  const bool exact = b.exact_weights != 0;
  if (b.fc1 >= 0) mg.w_fc1 = L.vision_lin(b.fc1, exact);
  if (b.fc1_b >= 0) mg.fc1_b = L.vision_vec(b.fc1_b);
  if (b.fc2 >= 0) mg.w_fc2 = L.vision_lin(b.fc2, exact);
  if (b.fc2_b >= 0) mg.fc2_b = L.vision_vec(b.fc2_b);
  expect(b.fc2_out >= 0, "vision_merge: a negative fc2_out");
  if (b.fc2_out > 0) {
    expect(b.fc1 >= 0 && b.fc2 >= 0 && b.fc3 >= 0, "vision_merge: a third linear without its first two");
    mg.fc2_out = b.fc2_out;
    mg.act2 = b.act2;
    mg.w_fc3 = L.vision_lin(b.fc3, exact);
    expect(mg.w_fc2.N == mg.fc2_out && mg.w_fc3.K == mg.fc2_out && mg.w_fc3.N == mg.out_hidden,
           "vision_merge: fc2 / fc3 shapes differ from fc2_out and out_hidden");
    if (b.fc3_b >= 0) mg.fc3_b = L.vision_vec(b.fc3_b);
    mg.out_norm = bind_vnorm(L, b.out_norm);
  }
  return mg;
}

template <class B>
void put_block(flyx_bmodel* m, int i, B b) {
  m->blocks[size_t(i)].emplace<B>(std::move(b));
}

// A tap-reading drafter bound again in place of block i keeps the feature offset assign_feature_taps gave the block
// bound there before (none: the one it was bound with).
template <class B>
B keep_feats_offset(const flyx_bmodel* m, int i, B b) {
  if (size_t(i) < m->blocks.size())
    if (const auto* prev = std::get_if<B>(&m->blocks[size_t(i)])) b.feats_offset = prev->feats_offset;
  return b;
}

// Whether a head reads this table too (a tied head reads all of it every token).
bool head_reads(const flyx_model_desc& d, int table) {
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_HEAD && d.blocks[i].head.w == table) return true;
  return false;
}

// Whether head block `block` keeps its weights as the NVFP4 planes the file holds (HeadBlock::wn), not a bf16 copy
// 3.5 times their size: an untied head of ModelOpt or GGML NVFP4 rows of whole 64-value partitions (K % 64 == 0: the
// 1..16-row GEMM gives every row count the same bits) that no clustered KV-shared MTP head is (its pick gathers bf16
// rows: cluster_head_pick).
bool native_fp4_head(const flyx_model_desc& d, int block) {
  if (block < 0 || block >= d.n_blocks || d.blocks[block].kind != FLYX_BLOCK_HEAD) return false;
  const int w = d.blocks[block].head.w;
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
  const flyx_tensor_view& t = *d.weights[w].t;
  if ((t.dtype != FLYX_DT_NVFP4 && t.dtype != FLYX_DT_GGML_NVFP4) || t.ndim != 2 || t.shape[1] <= 0 ||
      t.shape[1] % 64 != 0)
    return false;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_EMBED && b.embed.table == w) return false;  // tied: the embedding's table
    if (b.kind == FLYX_BLOCK_KV_SHARED_MTP && b.kv_shared_mtp.head == block &&
        (b.kv_shared_mtp.centroids >= 0 || b.kv_shared_mtp.n_centroids > 0))
      return false;
  }
  return true;
}

// Where a table whose rows a pass gathers by token lives (an embedding's, Gemma 4's per-layer inputs'), with embed
// the option as resolved (open_model: auto is host unless the GPU has room).  Every kernel that reads it gathers the
// rows of a pass's tokens, a few kilobytes: in host memory it frees its size on the GPU, unless a head reads it whole.
// bind() puts it there.
bool token_table_on_host(const flyx_model_desc& d, int table, int embed) {
  return embed == 1 && !head_reads(d, table);
}

// Such a table where token_table_on_host says, into e: packed GGML blocks kept packed (e.blk), else bf16 (e.table).
// what names it in a refusal of the host memory.
void place_token_table(WeightLoader& L, const flyx_model_desc& d, int table, EmbedBlock& e, const char* what,
                       bool movable = false) {
  const bool host = !movable && token_table_on_host(d, table, L.model()->opt.embed);
  try {
    if (L.packable(table)) e.blk = host ? L.pack_host(table) : L.pack(table);
    else e.table = host ? L.mat_host(table) : L.mat(table);
  } catch (const OutOfDeviceMemory&) {
    throw;  // Packed host embeddings can still require tables on the device.
  } catch (const CudaError& err) {
    if (!host) throw;
    throw std::runtime_error(std::string(what) + " in host memory: " + err.what() +
                             " (backend option embed=gpu keeps it on the GPU)");
  }
}

// The drafters' blocks (draft: what bind() binds in its Pass 2, after the target's blocks), and of those the ones
// whose linears take MTP's precision (mtp, DraftQuants::mtp: MTP's block and layer, the kv-shared MTP block and its
// layers).
struct DrafterBlocks {
  std::vector<char> draft, mtp;  // by block index
};

// The blocks of every MTP layer's drafter_weights parts (models/drafters/drafter_tree.h, drafter_weight_parts: its
// MTP block, optional HC blocks, attention, MLP or MoE (and the MLP beside its experts), and any dedicated embed/head
// not shared with the target).
std::vector<char> mtp_part_blocks_of(const flyx_model_desc& d) {
  std::vector<char> out(size_t(std::max(d.n_blocks, 0)), 0);
  int target_embed = -1, target_head = -1;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (target_embed < 0 && d.blocks[i].kind == FLYX_BLOCK_EMBED) target_embed = i;
    if (target_head < 0 && d.blocks[i].kind == FLYX_BLOCK_HEAD) target_head = i;
  }
  auto is = [&](int j, int kind) { return j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind; };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MTP) continue;
    const flyx_mtp_block& t = b.mtp;
    if (!is(t.embed, FLYX_BLOCK_EMBED) || !is(t.head, FLYX_BLOCK_HEAD) || !is(t.attn, FLYX_BLOCK_ATTN) ||
        !(is(t.mlp, FLYX_BLOCK_MLP) || is(t.mlp, FLYX_BLOCK_MOE)))
      continue;
    if (t.has_hc && (!is(t.hc_attn, FLYX_BLOCK_HC) || !is(t.hc_ffn, FLYX_BLOCK_HC) || !is(t.hc_head, FLYX_BLOCK_HC)))
      continue;
    for (int j : {i, t.attn, t.mlp}) out[size_t(j)] = 1;
    if (const int beside = flyx::backends::abi_checks::mtp_beside_mlp(d, t); beside >= 0) out[size_t(beside)] = 1;
    if (t.has_hc) {
      for (int j : {t.hc_attn, t.hc_ffn, t.hc_head}) out[size_t(j)] = 1;
    }
    if (t.embed != target_embed) out[size_t(t.embed)] = 1;
    if (t.head != target_head) out[size_t(t.head)] = 1;
  }
  return out;
}

// The MoE block of an MTP layer of mtp_part_blocks_of whose routed experts are an expert layer of their own in the
// manifest (the model's choice: flyx_mtp_block::expert_layer), -1: none.
int mtp_routed_moe_block(const flyx_model_desc& d) {
  const std::vector<char> parts = mtp_part_blocks_of(d);
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MTP || !parts[size_t(i)] || !d.blocks[i].mtp.expert_layer) continue;
    const int mb = d.blocks[i].mtp.mlp;
    const flyx_moe_block& f = d.blocks[mb].moe;
    if (d.blocks[mb].kind == FLYX_BLOCK_MOE && f.n_experts > 0 && f.top_k > 0) return mb;
  }
  return -1;
}

DrafterBlocks drafter_blocks(const flyx_model_desc& d) {
  const size_t n = size_t(std::max(d.n_blocks, 0));
  DrafterBlocks out{std::vector<char>(n, 0), std::vector<char>(n, 0)};
  auto ref = [&](int owner, int j, int kind, const char* what) {
    expect(j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind,
           "block " + std::to_string(owner) + " names no " + what + " block");
    return size_t(j);
  };
  auto mtp = [&](size_t i) { out.draft[i] = out.mtp[i] = 1; };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      mtp(size_t(i));
      mtp(ref(i, b.mtp.attn, FLYX_BLOCK_ATTN, "attention"));
      expect(b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
                 (d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MLP || d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE),
             "block " + std::to_string(i) + " names no MLP or MoE block");
      mtp(size_t(b.mtp.mlp));
      if (const int beside = flyx::backends::abi_checks::mtp_beside_mlp(d, b.mtp); beside >= 0) mtp(size_t(beside));
      if (b.mtp.has_hc) {
        mtp(ref(i, b.mtp.hc_attn, FLYX_BLOCK_HC, "HC attn"));
        mtp(ref(i, b.mtp.hc_ffn, FLYX_BLOCK_HC, "HC ffn"));
        mtp(ref(i, b.mtp.hc_head, FLYX_BLOCK_HC, "HC head"));
      }
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {  // its layers beside MTP's; its head with the target's (Pass 1)
      const auto& g = b.kv_shared_mtp;
      expect(g.layers >= 1 && g.first_layer >= 0 && int64_t(g.first_layer) + 2 * int64_t(g.layers) <= d.n_blocks,
             "the kv-shared MTP drafter names layers past the blocks");
      mtp(size_t(i));
      for (int j = 0; j < g.layers; ++j) {
        mtp(ref(i, g.first_layer + 2 * j, FLYX_BLOCK_ATTN, "attention"));
        mtp(ref(i, g.first_layer + 2 * j + 1, FLYX_BLOCK_MLP, "MLP"));
      }
    } else if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER || b.kind == FLYX_BLOCK_DSPINE ||
               b.kind == FLYX_BLOCK_DSPINE_LAYER || b.kind == FLYX_BLOCK_DSPARK || b.kind == FLYX_BLOCK_DSPARK_LAYER ||
               b.kind == FLYX_BLOCK_EAGLE4) {  // EAGLE-4's bound beside the block drafters
      out.draft[size_t(i)] = 1;
    }
  }
  return out;
}

enum class TargetQuant { kFloat, kNvfp4, kPacked };

TargetQuant linear_format(const flyx_model_desc& d, int w, bool packed_blocks) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return TargetQuant::kFloat;
  const auto& t = *d.weights[w].t;
  if (t.dtype == FLYX_DT_NVFP4 || t.dtype == FLYX_DT_GGML_NVFP4) return TargetQuant::kNvfp4;
  if (packed_blocks && (t.ndim == 2 || t.ndim == 3)) {
    const int64_t k = t.shape[t.ndim - 1];
    if (k > 0 && k <= INT_MAX && blocks_supported(t.dtype, int(k))) return TargetQuant::kPacked;
  }
  return TargetQuant::kFloat;
}

// The format WeightLoader::lin_stack holds a fixed stack (q|k|v, gate|up or the GDN input) in: that of most of its
// weights (packed blocks, then NVFP4, on a tie), the others quantized into it.
TargetQuant stack_format(const flyx_model_desc& d, const std::vector<int>& ws, bool packed_blocks) {
  uint64_t weights_of[3] = {};
  for (int w : ws) {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) continue;
    uint64_t n = 1;
    for (int i = 0; i < d.weights[w].t->ndim; ++i) n *= uint64_t(d.weights[w].t->shape[i]);
    weights_of[int(linear_format(d, w, packed_blocks))] += n;
  }
  const uint64_t packed = weights_of[int(TargetQuant::kPacked)], fp4 = weights_of[int(TargetQuant::kNvfp4)],
                 dense = weights_of[int(TargetQuant::kFloat)];
  if (packed + fp4 + dense == 0) return TargetQuant::kFloat;  // no weights: nothing held
  const StackForm held = stack_majority(packed, fp4, dense);
  return held == StackForm::blocks ? TargetQuant::kPacked
         : held == StackForm::fp4  ? TargetQuant::kNvfp4
                                   : TargetQuant::kFloat;
}

// Both preflight and the binder choose AUTO from the same resident target linears, a fixed stack in its format.
TargetQuant target_quant(const flyx_model_desc& d, const std::vector<char>& is_draft, bool packed_blocks) {
  TargetQuant result = TargetQuant::kFloat;
  auto format = [&](int w) { return linear_format(d, w, packed_blocks); };
  auto saw = [&](TargetQuant q) {
    if (q == TargetQuant::kNvfp4 || result == TargetQuant::kFloat) result = q;
  };
  auto linears = [&](std::initializer_list<int> ws) {
    for (int w : ws) saw(format(w));
  };
  auto stack = [&](std::initializer_list<int> ws) { saw(stack_format(d, ws, packed_blocks)); };
  for (int i = 0; i < d.n_blocks; ++i) {
    if (is_draft[size_t(i)]) continue;
    const auto& b = d.blocks[i];
    flyx::backends::for_each_target_stack(b, stack);
    if (b.kind == FLYX_BLOCK_MLP) {
      linears({b.mlp.down});
    } else if (b.kind == FLYX_BLOCK_ATTN) {
      linears({b.attn.o});
      if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) linears({b.attn.index_q});  // in no stack
    } else if (b.kind == FLYX_BLOCK_GDN) {
      linears({b.gdn.out});
    } else if (b.kind == FLYX_BLOCK_MOE) {
      const auto& e = b.moe;
      if (e.gate_up < 0)
        linears({e.gate, e.up, e.down, e.router});
      else
        linears({e.gate_up, e.down, e.router});
      if (e.has_shared) linears({e.shared_down});
      if (e.latent > 0) linears({e.latent_down, e.latent_up});
      if (e.loop_rank > 0) linears({e.loop_ctrl_down, e.loop_ctrl_gain, e.loop_ctrl_forget});
    } else if (b.kind == FLYX_BLOCK_REL_ATTN) {
      // The binder splits q|gate|rel and loop gain|forget when their formats differ.
      const auto& r = b.rel_attn;
      linears({r.q, r.gate, r.rel, r.k, r.v, r.o, r.sink_proj, r.k_conv_proj, r.v_conv_proj});
      if (r.loop_rank > 0)
        for (int j = 0; j < 3; ++j) linears({r.loop_ctrl_down[j], r.loop_ctrl_gain[j], r.loop_ctrl_forget[j]});
    }
  }
  return result;
}

// DraftQuants is declared in loader.h.

// Under draft_weights=auto a sequential drafter with a width of its own (a kv-shared MTP block's hidden, beside its
// target's) keeps its float linears as stored, beside any target, where it is this wide or narrower; a wider one
// takes MTP's NVFP4.  Gemma 4's assistants (flyx bench MODEL.gguf --prompts SET -n 256 --drafter mtp --drafter-file
// ASSISTANT --no-lookup, as stored against --backend-opt draft_weights=nvfp4, A B B A; GSM8K, MATH-500, HumanEval,
// MBPP, MT-Bench and chat; an RTX PRO 6000 and an H100, driver 620.70.06): the 256-wide ones (E2B's beside E2B BF16
// and Q4_K_M, E4B's beside E4B BF16) 2-10% faster as stored on every set on both GPUs, NVFP4 costing them 8% of their
// tokens a round; the 1024-wide ones (12B's beside 12B BF16, 31B's beside 31B Q8_0) as fast or up to 6% faster in
// NVFP4 on GSM8K and chat, as many tokens a round within 1.5% (docs/benchmarks.md).  Not MTP's: an MTP layer has no
// width of its own (its fc and its ring are its target's), so only a test model's is narrow, and none was measured.
constexpr int kNarrowSequentialDrafterWidth = 512;

DraftQuants resolve_draft_quant(const flyx_model_desc& d, interfaces::DraftWeightsMode mode, TargetQuant tq) {
  using Mode = interfaces::DraftWeightsMode;
  if (mode != Mode::kAuto) {
    const DraftQuant q = mode == Mode::kNvfp4 ? DraftQuant::kNvfp4
                         : mode == Mode::kQ8    ? DraftQuant::kQ8
                                                : DraftQuant::kNone;
    return {q, q, q, q, q};
  }
  const DraftQuant block = tq == TargetQuant::kNvfp4 ? DraftQuant::kNvfp4
                           : tq == TargetQuant::kPacked ? DraftQuant::kQ8
                                                        : DraftQuant::kNone;
  DraftQuants q{DraftQuant::kNvfp4, block, block, block, block};
  // The kv-shared MTP drafter's float linears (its layers take q.mtp) beside any target: what its block asks for (as
  // stored, Q8_0 or NVFP4), else as stored where narrow (kNarrowSequentialDrafterWidth), MTP's NVFP4 where wider.
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_KV_SHARED_MTP) continue;
    const flyx_kv_shared_mtp_block& g = d.blocks[i].kv_shared_mtp;
    if (g.float_weights == FLYX_DRAFT_WEIGHTS_EXACT ||
        (g.float_weights == FLYX_DRAFT_WEIGHTS_AUTO && g.hidden <= kNarrowSequentialDrafterWidth))
      q.mtp = DraftQuant::kNone;
    else if (g.float_weights == FLYX_DRAFT_WEIGHTS_Q8)
      q.mtp = DraftQuant::kQ8;
  }
  if (block == DraftQuant::kNone) {
    q.dspine = q.eagle4 = DraftQuant::kNvfp4;
    for (int i = 0; i < d.n_blocks; ++i) {
      const flyx_block& b = d.blocks[i];
      // ABI 55 descriptors can also request Q8 explicitly beside a float target.
      if (b.kind == FLYX_BLOCK_DSPINE && b.dspine.float_weights == FLYX_DRAFT_WEIGHTS_Q8) q.dspine = DraftQuant::kQ8;
      if (b.kind == FLYX_BLOCK_EAGLE4 && b.eagle4.float_weights == FLYX_DRAFT_WEIGHTS_Q8) q.eagle4 = DraftQuant::kQ8;
      if (b.kind != FLYX_BLOCK_DFLASH2) continue;
      // Ungated block projections (DFlash, DeepSpec's DSpark) use Q8 beside float target weights.
      if (b.dflash2.q8_weights || b.dflash2.sel_rank == 0 || b.dflash2.draft_from == 0)
        q.dflash = DraftQuant::kQ8;
    }
  }
  return q;
}

// Quantize floating-point Hyper-Connection projections (down, inject, up) to Q8_0 at load when enabled:
// hc_quant=0 (default) keeps file precision; hc_quant=1 forces Q8_0; hc_quant=auto (-1) enables Q8_0 on quantized
// models (packed GGML / NVFP4) while keeping pure float checkpoints exact. Ignored with blocks=bf16; K % 32 != 0
// tensors stay floating-point.
DraftQuant resolve_hc_quant(const BackendOptions& o, TargetQuant tq) {
  if (!o.packed_blocks || o.hc_quant == 0) return DraftQuant::kNone;
  if (o.hc_quant == 1 || tq != TargetQuant::kFloat) return DraftQuant::kQ8;
  return DraftQuant::kNone;
}

// A WRITE's retention [streams, streams] (F32 or BF16, open's rules) as the only entries a WRITE reads, its diagonal,
// widened exactly to float32 [streams].
float* retention_diagonal(WeightLoader& L, int retain, int streams) {
  flyx_bmodel* m = L.model();
  if (m->slab_sink && m->slab_sink->measure_only) return m->alloc<float>(size_t(streams));
  const std::vector<float> whole = L.host_f32(retain);
  std::vector<float> diagonal(static_cast<size_t>(streams));
  for (size_t s = 0; s < size_t(streams); ++s) diagonal[s] = whole[s * size_t(streams) + s];
  return L.put(diagonal);
}

// A mixer's WRITE whose next block is its layer's FFN READ (a READ of the same streams, then an MLP or MoE): that
// READ's index (HcBlock::write_read), -1 for any other block.  Within a layer only: the next layer's READ is the next
// step's, which binds that layer's weights.
int hc_write_read_index(const flyx_model_desc& d, int i) {
  auto kind = [&](int j) { return j >= 0 && j < d.n_blocks ? d.blocks[j].kind : -1; };
  if (kind(i) != FLYX_BLOCK_HC || d.blocks[i].hc.phase != FLYX_HC_WRITE) return -1;
  const int body = kind(i - 1), ffn = kind(i + 2);
  if (body != FLYX_BLOCK_ATTN && body != FLYX_BLOCK_GDN && body != FLYX_BLOCK_REL_ATTN) return -1;
  if (kind(i + 1) != FLYX_BLOCK_HC || (ffn != FLYX_BLOCK_MLP && ffn != FLYX_BLOCK_MOE)) return -1;
  const flyx_hc_block &w = d.blocks[i].hc, &r = d.blocks[i + 1].hc;
  return r.phase == FLYX_HC_READ && r.streams == w.streams && r.hidden == w.hidden ? i + 1 : -1;
}

HcBlock bind_hc(WeightLoader& L, const flyx_hc_block& b, DraftQuant dq) {
  HcBlock hc{};
  hc.phase = b.phase;
  hc.hidden = b.hidden;
  hc.streams = b.streams;
  hc.rank = b.rank;
  if (hc.phase == FLYX_HC_MIX || hc.phase == FLYX_HC_COLLAPSE) {
    hc.norm = norm(L, b.norm);
    if (hc.phase == FLYX_HC_MIX && L.can_stack({b.down, b.inject})) {
      hc.down_inject = L.lin_stack_quant({b.down, b.inject}, dq);
    } else {
      hc.down = L.lin_quant(b.down, dq);
      if (hc.phase == FLYX_HC_MIX) hc.inject = L.lin_quant(b.inject, dq);
    }
    hc.up = L.lin_quant(b.up, dq);
  } else if (hc.phase == FLYX_HC_READ) {  // what open's rules let it read (rank, down, up, inject never)
    hc.w_read = L.vec(b.weights);
    if (b.norm.w >= 0) hc.norm = norm(L, b.norm);
    hc.has_side = b.has_side == 1;
    if (hc.has_side) {
      hc.w_side = L.vec(b.side_weights);
      hc.side_norm = norm(L, b.side_norm);
    }
  } else if (hc.phase == FLYX_HC_WRITE) {  // its norm never read
    hc.w_write = L.vec(b.weights);
    hc.r_diag = retention_diagonal(L, b.retain, b.streams);
  }
  return hc;
}

// The linears a drafter's draft steps read, as bound (an alternative left unbound, a split or stacked form, is skipped
// by held_precision).
std::vector<const Lin*> drafter_lins(const flyx_bmodel* m, int block) {
  std::vector<const Lin*> out;
  if (block < 0) return out;
  if (const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(block)])) {
    const auto& a = std::get<AttnBlock>(m->blocks[size_t(t->attn)]);
    out = {&t->fc, &a.w_in, &a.w_out};
    if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)])) {
      out.push_back(&f->w_gu);
      out.push_back(&f->w_down);
    } else if (const auto* f = std::get_if<MoeBlock>(&m->blocks[size_t(t->mlp)])) {
      out.push_back(&f->router);
      if (f->shared_inter > 0) {
        out.push_back(&f->shared_gu);
        out.push_back(&f->shared_down);
      }
      if (f->latent > 0) {
        out.push_back(&f->latent_down);
        out.push_back(&f->latent_up);
      }
      if (const auto* beside = f->mlp >= 0 ? std::get_if<MlpBlock>(&m->blocks[size_t(f->mlp)]) : nullptr) {
        out.push_back(&beside->w_gu);
        out.push_back(&beside->w_down);
      }
    }
    if (t->has_hc) {
      for (int hb : {t->hc_attn, t->hc_ffn, t->hc_head}) {
        const auto& hc = std::get<HcBlock>(m->blocks[size_t(hb)]);
        out.push_back(&hc.down);
        out.push_back(&hc.up);
        if (hc.phase == FLYX_HC_MIX) {
          out.push_back(&hc.inject);
          out.push_back(&hc.down_inject);
        }
      }
    }
  } else if (const auto* d = std::get_if<DFlashBlock>(&m->blocks[size_t(block)])) {
    out = {&d->fc, &d->ctx, &d->sel_hid};
    for (int j = 0; j < d->layers(); ++j) {
      const auto& l = std::get<DFlashLayer>(m->blocks[size_t(d->first_layer + j)]);
      for (const Lin* x : {&l.w_qkv, &l.w_o, &l.w_gu, &l.w_down, &l.attn_proj, &l.mlp_proj}) out.push_back(x);
    }
  } else if (const auto* e = std::get_if<Eagle4Block>(&m->blocks[size_t(block)])) {
    out = {&e->fc, &e->attn.w_in, &e->attn.w_out, &e->mlp.w_gu, &e->mlp.w_down};
  } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&m->blocks[size_t(block)])) {
    out = {&g->pre_proj, &g->post_proj};
    for (int j = 0; j < g->layers; ++j) {
      const auto& a = std::get<AttnBlock>(m->blocks[size_t(g->first_layer + 2 * j)]);
      const auto& f = std::get<MlpBlock>(m->blocks[size_t(g->first_layer + 2 * j + 1)]);
      for (const Lin* x : {&a.w_in, &a.w_out, &f.w_gu, &f.w_down}) out.push_back(x);
    }
  } else if (const auto* d = std::get_if<DSparkBlock>(&m->blocks[size_t(block)])) {
    for (int j = 0; j < d->layers(); ++j) {
      const auto& l = std::get<DSparkLayer>(m->blocks[size_t(d->first_layer + j)]);
      for (const Lin* x : {&l.w_qkv, &l.w_q, &l.w_k, &l.w_v, &l.w_o, &l.w_ctx_kv, &l.w_k_ctx, &l.w_v_ctx, &l.w_gu,
                           &l.w_gate, &l.w_up, &l.w_down})
        out.push_back(x);
    }
  }
  return out;
}

// ---- A model of the description's shapes (shape_blocks) ----------------------------------------------------------
// Every block with the dimensions and weight kinds its binder reads from the description, no weight allocated: the
// skeleton load's blocks before its weights are placed (the sessions' and passes' sizing reads them).

// An address nothing reads: a weight the shape model has, of the kind the sizing asks about (packed GGML blocks and
// their 8-bit inputs, NVFP4 planes), no bytes behind it.
const uint8_t kShaped[1] = {0};

// The kind of weight bind makes of the description's weights `ws` stacked (WeightLoader::lin_stack's reading of them).
Lin shape_lin(const flyx_model_desc& d, const BackendOptions& o, const std::vector<int>& ws) {
  Lin l;
  std::vector<int> have;
  for (const int w : ws)
    if (w >= 0 && w < d.n_weights && d.weights[w].t) have.push_back(w);
  if (have.empty()) return l;
  const int64_t k0 = d.weights[have[0]].t->shape[1];
  auto nvfp4 = [&](size_t i) {
    const int dt = d.weights[have[i]].t->dtype;
    return dt == FLYX_DT_NVFP4 || dt == FLYX_DT_GGML_NVFP4;
  };
  auto kept = [&](size_t i) {
    const flyx_tensor_view& t = *d.weights[have[i]].t;
    return !nvfp4(i) && o.packed_blocks && t.ndim == 2 && t.shape[1] == k0 && blocks_supported(t.dtype, int(t.shape[1]));
  };
  // The matrices lin_stack packs: consecutive members of one type are one matrix (gate and up of a layer: N = 2 x inter).
  for (size_t i = 0; i < have.size();) {
    const size_t end = stack_run_end(i, have.size(), kept, [&](size_t j) { return d.weights[have[j]].t->dtype; });
    if (kept(i)) {
      BlockMat b;
      b.data = kShaped;
      b.dtype = d.weights[have[i]].t->dtype;
      b.q8 = d.weights[have[i]].activations == FLYX_ACT_Q8;
      for (size_t j = i; j < end; ++j) b.rows += int(d.weights[have[j]].t->shape[0]);
      l.blk.push_back(b);
    } else {
      for (size_t j = i; j < end; ++j)
        if (nvfp4(j)) l.q = const_cast<uint8_t*>(kShaped);
    }
    i = end;
  }
  return l;
}

// Mirror of WeightLoader::lin_stack_quant: stream-quantized drafter linears produce Q8_0 (with 8-bit inputs) or NVFP4.
Lin shape_lin_quant(const flyx_model_desc& d, const BackendOptions& o, const std::vector<int>& ws, DraftQuant dq) {
  if (ws.empty() || dq == DraftQuant::kNone) return shape_lin(d, o, ws);
  for (const int w : ws)
    if (w < 0 || w >= d.n_weights || !d.weights[w].t || d.weights[w].t->ndim != 2) return shape_lin(d, o, ws);
  const size_t K = size_t(d.weights[ws[0]].t->shape[1]);
  bool all_packable = true, any_fp4 = false;
  size_t rows = 0;
  for (const int w : ws) {
    const flyx_tensor_view& t = *d.weights[w].t;
    if (size_t(t.shape[1]) != K) return shape_lin(d, o, ws);
    rows += size_t(t.shape[0]);
    if (t.dtype == FLYX_DT_NVFP4 || t.dtype == FLYX_DT_GGML_NVFP4) any_fp4 = true;
    all_packable = all_packable && o.packed_blocks && blocks_supported(t.dtype, int(K));
  }
  if (all_packable) {
    if (dq == DraftQuant::kNvfp4 && o.draft_weights == interfaces::DraftWeightsMode::kNvfp4 && K % 64 == 0) {
      size_t packed_bytes = 0;
      for (const int w : ws) {
        const flyx_tensor_view& t = *d.weights[w].t;
        const BlockLayout lo = blocks_layout(t.dtype);
        const size_t per_row = K / size_t(lo.values);
        packed_bytes += size_t(t.shape[0]) * per_row * (size_t(lo.stride) + size_t(lo.scales) * sizeof(uint16_t));
      }
      const size_t new_bytes = rows * K / 2 + rows * K / 16 + rows * sizeof(float);
      if (packed_bytes * 10 >= new_bytes * 11) {
        Lin l;
        l.q = const_cast<uint8_t*>(kShaped);
        return l;
      }
    }
    return shape_lin(d, o, ws);
  }
  if (any_fp4) return shape_lin(d, o, ws);
  if (dq == DraftQuant::kNvfp4 && K % 64 == 0) {
    Lin l;
    l.q = const_cast<uint8_t*>(kShaped);
    return l;
  }
  if (dq == DraftQuant::kQ8 && K % 32 == 0) {
    Lin l;
    l.blk.push_back(BlockMat{kShaped, nullptr, FLYX_DT_GGML_Q8_0, int(rows), true});
    return l;
  }
  return shape_lin(d, o, ws);
}

// An expert tensor's kind as WeightLoader::expert_mat keeps it: NVFP4 planes, packed GGML blocks, else bf16.
ExpertMat shape_experts(const flyx_model_desc& d, const BackendOptions& o, int w, int n_experts) {
  ExpertMat e;
  e.n_experts = n_experts;
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return e;
  const flyx_tensor_view& t = *d.weights[w].t;
  if (t.ndim == 3) e.N = int(t.shape[1]);
  if (t.dtype == FLYX_DT_NVFP4 || t.dtype == FLYX_DT_GGML_NVFP4) {
    e.q = kShaped;
  } else if (o.packed_blocks && t.ndim == 3 && blocks_supported(t.dtype, int(t.shape[2]))) {
    e.blk = block_mat(kShaped, nullptr, t.dtype, 0, d.weights[w].activations);
  }
  return e;
}

// Every block of `d` by its shape alone (into m->blocks, sized to the description); false at a kind not sized so.
// What DFlash2's block and DSpine's shape alike (block_common's header): dimensions, taps, embedding, head, layers, the
// context cache and fc.
template <class B>
void shape_block_header(const flyx_model_desc& d, const BackendOptions& o, const StateMap& sm, const B& x, DraftQuant q,
                        DFlashBlock& f) {
  f.hidden = x.hidden;
  f.nh = x.n_heads;
  f.nkv = x.n_kv;
  f.hd = x.head_dim;
  f.inter = x.inter;
  f.block = x.block;
  f.window = x.window;
  f.n_taps = x.n_taps;
  f.target_hidden = d.hidden;
  f.embed = x.embed;
  f.head = x.head;
  f.first_layer = x.first_layer;
  f.n_layers = x.layers;
  f.kv = state_of(sm.kv, x.kv, "K/V");
  f.fc = shape_lin_quant(d, o, {x.fc}, q);
}

// And its context: every layer's k|v in one stack (layer(j): its layer block j, of kind layer_kind); false where its
// layers are not its layer blocks.
template <class LayerOf>
bool shape_block_context(const flyx_model_desc& d, const BackendOptions& o, DraftQuant q, int layer_kind,
                         DFlashBlock& f, LayerOf layer) {
  std::vector<int> ctx;
  for (int j = 0; j < f.n_layers; ++j) {
    if (f.first_layer < 0 || f.first_layer + j >= d.n_blocks || d.blocks[f.first_layer + j].kind != layer_kind)
      return false;
    const auto& l = layer(j);
    ctx.push_back(l.k);
    ctx.push_back(l.v);
  }
  f.ctx = shape_lin_quant(d, o, ctx, q);
  return true;
}

bool shape_blocks(flyx_bmodel* m, const flyx_model_desc& d, const StateMap& sm, const DraftQuants& dq,
                  DraftQuant hc_dq, const std::vector<char>& is_mtp_blk) {
  const BackendOptions& o = m->opt;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: {
        EmbedBlock e;
        e.hidden = d.hidden;
        e.vocab = d.vocab;
        put_block(m, i, std::move(e));
        break;
      }
      case FLYX_BLOCK_HEAD: {
        HeadBlock h;
        h.lora = shape_adapters(d, &b.head.lora, 1);
        h.hidden = b.head.hidden;
        h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
        h.lora_vocab = b.head.vocab;
        h.softcap = b.head.softcap;
        h.logit_scale = b.head.logit_scale > 0.f ? b.head.logit_scale : 1.f;
        if (native_fp4_head(d, i)) h.wn = h.draft = shape_lin(d, o, {b.head.w});
        else if (const Lin w = shape_lin(d, o, {b.head.w}); !w.blk.empty()) h.wb = w.blk[0], h.wb.rows = h.vocab;
        put_block(m, i, std::move(h));
        break;
      }
      case FLYX_BLOCK_ATTN: {
        const flyx_attn_block& x = b.attn;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        AttnBlock a;
        expect(x.gate_lora.rank >= 0 && x.gate_lora.rank8 >= 0, "an adapter of a negative rank");
        expect(x.gate == FLYX_GATE_SEPARATE || (x.gate_lora.rank == 0 && x.gate_lora.rank8 == 0),
               "an attention block's gate_lora requires FLYX_GATE_SEPARATE");
        flyx_lora attn_l[5];
        int attn_in[5], attn_out[5];
        const int attn_n = attn_adapters_spec(x, attn_l, attn_in, attn_out);
        a.lora = shape_adapters(d, attn_l, attn_n);
        a.hidden = x.hidden;
        a.nh = x.n_heads;
        a.nkv = x.n_kv;
        a.hd = x.head_dim;
        a.rot = x.rot_dim;
        a.gate = x.gate != FLYX_GATE_NONE;
        a.separate_gate = x.gate == FLYX_GATE_SEPARATE;
        a.body_only = x.body_only != 0;
        // as attention(): q alone where the block reads another's K/V, q|k where v is k's projection (n_in's rows)
        a.kv_shared = x.kv_shared != 0;
        a.v_from_k = x.v_from_k != 0;
        std::vector<int> in_ws{x.q};  // as attention(): a gate weight of its own after k|v
        if (!a.kv_shared) in_ws.push_back(x.k);
        if (!a.kv_shared && !a.v_from_k) in_ws.push_back(x.v);
        if (x.gate == FLYX_GATE_SEPARATE) in_ws.push_back(x.gate_w);
        const bool dsa = x.has_indexer && x.index_mode == FLYX_INDEX_DSA;  // as attention(): index_k's rows in w_in
        if (dsa) in_ws.push_back(x.index_k), a.dsa_key = x.index_dim;
        a.w_in = shape_lin_quant(d, o, in_ws, q);
        a.w_out = shape_lin_quant(d, o, {x.o}, q);
        a.kv = state_of(sm.kv, x.kv, "K/V");
        if (x.has_indexer) {
          a.index_state = state_of(sm.index, x.index_state, "indexer");
          a.index_dim = x.index_dim;
          a.index_heads = x.index_heads;
          a.group = x.group_size;
          a.budget = x.token_budget;
          a.index_in = dsa ? shape_lin(d, o, {x.index_q}) : shape_lin(d, o, {x.index_q, x.index_k});
          m->states.index.at(size_t(a.index_state)).group = a.group;
          if (dsa) {
            a.index_mode = FLYX_INDEX_DSA;
            a.key_bits = x.index_key_bits;
            m->states.index.at(size_t(a.index_state)).prec = x.index_key_bits == 16 ? kIndexFp16 : kIndexFp32;
            // as dsa_head_weights: a float matrix linear_f32's (no GEMM's inputs), another format a GEMM's
            const flyx_tensor_view* hw = x.index_w >= 0 && x.index_w < d.n_weights ? d.weights[x.index_w].t : nullptr;
            if (hw && hw->dtype != FLYX_DT_F32 && hw->dtype != FLYX_DT_BF16 && hw->dtype != FLYX_DT_F16)
              a.index_w = shape_lin(d, o, {x.index_w});
          }
        }
        m->states.kv.at(size_t(a.kv)).sparse = a.index_state >= 0;
        a.window = x.window;
        // as attention(): a window's cache binary16 (its per-head kernel's); sinks marked where it has them
        // (strata_takes: the low-bit copy's kernels take none), never read
        if (x.window > 0) m->states.kv.at(size_t(a.kv)).fmt = kv_storage::KvFormat::binary16;
        if (x.sinks >= 0) a.sinks = reinterpret_cast<float*>(const_cast<uint8_t*>(kShaped));
        // proportional rotary's own factors marked too (strata_takes takes no low-bit copy behind them), never read
        if (x.rope_kind == FLYX_ROPE_PROPORTIONAL) a.rope = reinterpret_cast<const double*>(kShaped);
        put_block(m, i, std::move(a));
        break;
      }
      case FLYX_BLOCK_GDN: {
        const flyx_gdn_block& x = b.gdn;
        GdnBlock g;
        g.lora = shape_adapters(d, x.lora, FLYX_GDN_LINS);
        g.hidden = x.hidden;
        g.gd = gdn_block_dims(x);
        g.body_only = x.body_only != 0;
        g.w_in = shape_lin(d, o, gdn_in_weights(x));
        g.w_out = shape_lin(d, o, {x.out});
        g.state = state_of(sm.gdn, x.state, "GDN");
        put_block(m, i, std::move(g));
        break;
      }
      case FLYX_BLOCK_MLP: {
        const flyx_mlp_block& x = b.mlp;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        MlpBlock f;
        f.lora = shape_adapters(d, x.lora, 3);
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.body_only = x.body_only != 0;
        f.w_gu = x.act == FLYX_MOE_RELU2 ? shape_lin_quant(d, o, {x.up}, q)  // ungated: up alone (mlp())
                                         : shape_lin_quant(d, o, {x.gate, x.up}, q);
        f.w_down = shape_lin_quant(d, o, {x.down}, q);
        if (x.has_per_layer) {  // its per-layer stage's GEMMs, as mlp() reads them (RowNeeds: their K, 8-bit inputs)
          if (x.per_layer_input < 0 || x.per_layer_input >= d.n_blocks ||
              d.blocks[x.per_layer_input].kind != FLYX_BLOCK_PER_LAYER_INPUT)
            return false;
          f.per_layer = x.per_layer_index;
          f.per_layer_dim = d.blocks[x.per_layer_input].per_layer_input.dim;
          f.w_pl_gate = shape_lin(d, o, {x.per_layer_gate});
          f.w_pl_proj = shape_lin(d, o, {x.per_layer_proj});
        }
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_PER_LAYER_INPUT: {  // the width of a pass's per-layer inputs (RowNeeds::per_layer)
        const flyx_per_layer_input_block& x = b.per_layer_input;
        PerLayerInputBlock p;
        p.layers = x.layers;
        p.dim = x.dim;
        p.table.hidden = x.layers * x.dim;
        p.table.vocab = x.vocab;
        p.w_proj = shape_lin(d, o, {x.proj});
        put_block(m, i, std::move(p));
        break;
      }
      case FLYX_BLOCK_REL_ATTN: {
        const flyx_rel_attn_block& x = b.rel_attn;
        RelAttnBlock a;
        a.lora = shape_adapters(d, rel_lora_order(x).data(), kRelLoras);
        a.hidden = x.hidden;
        a.nh = x.n_heads;
        a.nkv = x.n_kv;
        a.hd = x.head_dim;
        a.d_rel = x.d_rel;
        a.rel_extent = x.rel_extent;
        a.window = x.window;
        a.conv = x.conv;
        a.res_push = x.res_push;
        a.loop_rank = x.loop_rank;
        a.kv = state_of(sm.kv, x.kv, "K/V");
        a.sconv = state_of(sm.sconv, x.sconv, "ShortConv");
        put_block(m, i, std::move(a));
        break;
      }
      case FLYX_BLOCK_MOE: {
        const flyx_moe_block& x = b.moe;
        MoeBlock f;
        f.lora = shape_adapters(d, x.lora, 3);
        expect(!f.lora.packed, "packed LoRA adapters are not supported on sparse MoE expert blocks");
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.n_experts = x.n_experts;
        f.top_k = x.top_k;
        f.conv = x.conv;
        f.body_only = x.body_only != 0;
        f.act.kind = x.act;  // its experts' kernels, as bind gives them (RowNeeds::moe_mxfp4)
        f.latent = x.latent;
        f.from_side = x.routed_from_side != 0;
        if (x.latent > 0) {  // its latent projections' kinds (RowNeeds::latent and their 8-bit inputs), as moe()'s
          f.latent_down = shape_lin(d, o, {x.latent_down});
          f.latent_up = shape_lin(d, o, {x.latent_up});
        }
        f.separate_gate_up = x.separate_gate_up != 0;
        if (f.separate_gate_up) {
          f.gate_up = shape_experts(d, o, x.gate, x.n_experts);
          f.up = shape_experts(d, o, x.up, x.n_experts);
        } else if (x.gate_up >= 0) {
          f.gate_up = shape_experts(d, o, x.gate_up, x.n_experts);
        } else {  // gate and up stacked at load
          f.gate_up = shape_experts(d, o, x.gate, x.n_experts);
          f.gate_up.N *= 2;
        }
        f.down = shape_experts(d, o, x.down, x.n_experts);
        if (x.has_shared) {
          f.shared_inter = x.shared_inter;
          f.shared_gu = x.shared_gate >= 0 ? shape_lin(d, o, {x.shared_gate, x.shared_up})
                                           : shape_lin(d, o, {x.shared_up});
          f.shared_down = shape_lin(d, o, {x.shared_down});
        }
        f.loop_rank = x.loop_rank;
        if (x.sconv >= 0) {
          f.sconv = state_of(sm.sconv, x.sconv, "ShortConv");
          f.sconv_offset = x.sconv_offset;
        }
        // the router's own input rows marked where it has them (RowNeeds::act holds them), never read; the MLP beside
        // the experts as moe() names it
        if (x.has_router_norm) f.router_in = reinterpret_cast<float*>(const_cast<uint8_t*>(kShaped));
        if (x.has_mlp) f.mlp = x.mlp;
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_HC: {
        HcBlock hc{};
        hc.phase = b.hc.phase;
        hc.hidden = b.hc.hidden;
        hc.streams = b.hc.streams;
        hc.rank = b.hc.rank;
        if (hc.phase == FLYX_HC_MIX || hc.phase == FLYX_HC_COLLAPSE) {
          hc.down = shape_lin_quant(d, o, {b.hc.down}, hc_dq);
          hc.up = shape_lin_quant(d, o, {b.hc.up}, hc_dq);
          if (hc.phase == FLYX_HC_MIX) {
            hc.inject = shape_lin_quant(d, o, {b.hc.inject}, hc_dq);
            hc.down_inject = shape_lin_quant(d, o, {b.hc.down, b.hc.inject}, hc_dq);
          }
        } else if (hc.phase == FLYX_HC_READ || hc.phase == FLYX_HC_WRITE) {  // vectors alone
          m->hc_static = true;
          hc.has_side = hc.phase == FLYX_HC_READ && b.hc.has_side == 1;
          hc.write_read = hc_write_read_index(d, int(i));
        }
        put_block(m, i, std::move(hc));
        break;
      }
      case FLYX_BLOCK_PLE: {
        const flyx_ple_block& x = b.ple;
        if (x.table < 0 || x.table >= d.n_weights || !d.weights[x.table].t) return false;
        const flyx_tensor_view& t = *d.weights[x.table].t;
        PleBlock p;
        p.dims = x;
        p.state = state_of(sm.sconv, x.state, "PLE");
        p.dtype = t.dtype;
        p.stride = size_t(t.nbytes / uint64_t(std::max<int64_t>(1, t.shape[0])));
        // Off the device a session stages the rows it reads (alloc_state: PlePrefetcher); the store itself is host
        // memory.
        if (m->ple_placement != FLYX_PLE_GPU)
          p.store = std::shared_ptr<backends::PackedRows>(
              std::shared_ptr<void>(), reinterpret_cast<backends::PackedRows*>(const_cast<uint8_t*>(kShaped)));
        p.key = shape_lin(d, o, {x.key});
        p.value = shape_lin(d, o, {x.value});
        put_block(m, i, std::move(p));
        break;
      }
      case FLYX_BLOCK_MTP: {
        const flyx_mtp_block& x = b.mtp;
        MtpBlock t;
        t.embed = x.embed;
        t.head = x.head;
        t.attn = x.attn;
        t.mlp = x.mlp;
        t.has_hc = x.has_hc != 0;
        t.hc_attn = x.hc_attn;
        t.hc_ffn = x.hc_ffn;
        t.hc_head = x.hc_head;
        t.has_side = x.has_side != 0;
        t.fc = shape_lin_quant(d, o, {x.fc}, dq.mtp);
        m->drafters.set(DrafterKind::kMtp, i);
        if (m->head_block < 0) m->head_block = t.head;
        put_block(m, i, std::move(t));
        break;
      }
      case FLYX_BLOCK_KV_SHARED_MTP: {  // its layers are the description's blocks (sized above, at MTP's precision)
        const flyx_kv_shared_mtp_block& x = b.kv_shared_mtp;
        for (int j = 0; j < 2 * x.layers; ++j)
          if (x.first_layer < 0 || x.first_layer + j >= d.n_blocks ||
              d.blocks[x.first_layer + j].kind != (j % 2 ? FLYX_BLOCK_MLP : FLYX_BLOCK_ATTN))
            return false;
        KvSharedMtpBlock t;
        t.hidden = x.hidden;
        t.target_hidden = x.target_hidden;
        t.vocab = x.vocab;
        t.embed = x.embed;
        t.head = x.head;
        t.target_head = x.target_head;
        t.first_layer = x.first_layer;
        t.layers = x.layers;
        t.pre_proj = shape_lin_quant(d, o, {x.pre_proj}, dq.mtp);
        t.post_proj = shape_lin_quant(d, o, {x.post_proj}, dq.mtp);
        if (x.centroids >= 0) {
          t.centroids = shape_lin(d, o, {x.centroids});
          t.n_centroids = x.n_centroids;
          t.top_k = x.top_k;
        }
        m->drafters.set(DrafterKind::kKvSharedMtp, i);
        put_block(m, i, std::move(t));
        break;
      }
      case FLYX_BLOCK_DSPARK_LAYER: {
        const flyx_dspark_layer_block& x = b.dspark_layer;
        DSparkLayer l;
        l.window = x.window;
        l.kv = state_of(sm.kv, x.kv, "K/V");
        m->states.kv.at(size_t(l.kv)).fmt = kv_storage::KvFormat::binary16;  // matches dspark_layer(): binary16 KV
        l.w_qkv = shape_lin_quant(d, o, {x.q, x.k, x.v}, dq.dspark);
        l.w_o = shape_lin_quant(d, o, {x.o}, dq.dspark);
        l.w_ctx_kv = shape_lin_quant(d, o, {x.k_ctx, x.v_ctx}, dq.dspark);
        l.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, dq.dspark);
        l.w_down = shape_lin_quant(d, o, {x.down}, dq.dspark);
        put_block(m, i, std::move(l));
        break;
      }
      case FLYX_BLOCK_DSPARK: {
        const flyx_dspark_block& x = b.dspark;
        for (int j = 0; j < x.layers; ++j)
          if (x.first_layer < 0 || x.first_layer + j >= d.n_blocks ||
              d.blocks[x.first_layer + j].kind != FLYX_BLOCK_DSPARK_LAYER)
            return false;
        DSparkBlock f;
        f.hidden = x.hidden;
        f.nh = x.n_heads;
        f.nkv = x.n_kv;
        f.hd = x.head_dim;
        f.inter = x.inter;
        f.block = x.block;
        f.n_taps = x.n_taps;
        f.markov_rank = x.markov_rank;
        f.vocab_out = x.vocab_out;
        f.embed = x.embed;
        f.head = x.head;
        f.first_layer = x.first_layer;
        f.n_layers = x.layers;
        f.markov_w2 = shape_lin(d, o, {x.markov_w2});
        f.joint_proj = shape_lin(d, o, {x.joint_proj});
        m->drafters.set(DrafterKind::kDSpark, i);
        if (m->head_block < 0) m->head_block = f.head;
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_DFLASH2_LAYER: {
        const flyx_dflash2_layer_block& x = b.dflash2_layer;
        DFlashLayer l;
        l.w_qkv = shape_lin_quant(d, o, {x.q, x.k, x.v}, dq.dflash);
        l.w_o = shape_lin_quant(d, o, {x.o}, dq.dflash);
        l.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, dq.dflash);
        l.w_down = shape_lin_quant(d, o, {x.down}, dq.dflash);
        if (x.attn_conv_proj >= 0) l.attn_proj = shape_lin_quant(d, o, {x.attn_conv_proj}, dq.dflash);
        if (x.mlp_conv_proj >= 0) l.mlp_proj = shape_lin_quant(d, o, {x.mlp_conv_proj}, dq.dflash);
        put_block(m, i, std::move(l));
        break;
      }
      case FLYX_BLOCK_DSPINE_LAYER: {
        const flyx_dspine_layer_block& x = b.dspine_layer;
        DFlashLayer l;
        l.w_qkv = shape_lin_quant(d, o, {x.q, x.k, x.v}, dq.dspine);
        l.w_o = shape_lin_quant(d, o, {x.o}, dq.dspine);
        l.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, dq.dspine);
        l.w_down = shape_lin_quant(d, o, {x.down}, dq.dspine);
        put_block(m, i, std::move(l));
        break;
      }
      case FLYX_BLOCK_DFLASH2:
      case FLYX_BLOCK_DSPINE: {
        const bool spine = b.kind == FLYX_BLOCK_DSPINE;
        const DraftQuant q = spine ? dq.dspine : dq.dflash;
        DFlashBlock f;
        bool layers_ok = false;
        if (spine) {
          const flyx_dspine_block& x = b.dspine;
          shape_block_header(d, o, sm, x, q, f);
          f.sel_topk = x.topk;
          f.causal = true;
          f.dspine.code = x.code;
          f.dspine.rank = x.rank;
          layers_ok = shape_block_context(d, o, q, FLYX_BLOCK_DSPINE_LAYER, f, [&](int j) -> const auto& {
            return d.blocks[x.first_layer + j].dspine_layer;
          });
        } else {
          const flyx_dflash2_block& x = b.dflash2;
          f.causal = x.causal != 0;
          shape_block_header(d, o, sm, x, q, f);
          f.conv_taps = x.conv_taps;
          f.conv_group = x.conv_group;
          f.sel_rank = x.sel_rank;
          f.sel_topk = x.sel_topk;
          f.draft_from = x.draft_from;
          if (x.sel_hid >= 0) f.sel_hid = shape_lin_quant(d, o, {x.sel_hid}, q);
          layers_ok = shape_block_context(d, o, q, FLYX_BLOCK_DFLASH2_LAYER, f, [&](int j) -> const auto& {
            return d.blocks[x.first_layer + j].dflash2_layer;
          });
        }
        if (!layers_ok) return false;
        m->drafters.set(spine ? DrafterKind::kDSpine : DrafterKind::kDFlash, i);
        if (m->head_block < 0) m->head_block = f.head;
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_EAGLE4: {
        const flyx_eagle4_block& x = b.eagle4;
        Eagle4Block e;
        e.hidden = x.hidden;
        e.n_taps = x.n_taps;
        e.target_hidden = x.target_hidden;
        e.window = x.window;
        e.vocab = x.vocab;
        e.cand_rank = x.cand_rank;
        e.n_cands = x.n_cands;
        e.embed = x.embed;
        e.attn.hidden = x.hidden;
        e.attn.nh = x.n_heads;
        e.attn.nkv = x.n_kv;
        e.attn.hd = x.head_dim;
        e.attn.rot = x.head_dim;
        e.attn.w_in = shape_lin_quant(d, o, {x.q, x.k, x.v}, dq.eagle4);
        e.attn.w_out = shape_lin_quant(d, o, {x.o}, dq.eagle4);
        e.attn.kv = state_of(sm.kv, x.kv, "K/V");
        e.mlp.hidden = x.hidden;
        e.mlp.inter = x.inter;
        e.mlp.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, dq.eagle4);
        e.mlp.w_down = shape_lin_quant(d, o, {x.down}, dq.eagle4);
        e.fc = shape_lin_quant(d, o, {x.fc}, dq.eagle4);
        m->drafters.set(DrafterKind::kEagle4, i);
        put_block(m, i, std::move(e));
        break;
      }
      // The vision encoder's blocks keep no state in a text session and no pass buffer past the multimodal staging
      // (prefill_rows_bytes); their weights are the estimate's vision bytes.  Unsized, every model loaded with its
      // projector lost the session and pass sizing: Qwen4-35B-A3B with MTP priced at the runtime floor, its session
      // 0.81 GB, opened short and loaded again.
      case FLYX_BLOCK_VISION_STEM: put_block(m, i, VisionStemBlock{}); break;
      case FLYX_BLOCK_VIT_ATTN: put_block(m, i, VitAttnBlock{}); break;
      case FLYX_BLOCK_VIT_MLP: put_block(m, i, VitMlpBlock{}); break;
      case FLYX_BLOCK_VISION_MERGE: put_block(m, i, VisionMergeBlock{}); break;
      default:
        return false;
    }
  }
  return true;
}

// This backend runs latent squared-ReLU experts (NemoChonk's) in GGML blocks other than NVFP4 on 8-bit inputs
// (FLYX_ACT_Q8, llama.cpp's) alone; squared-ReLU experts on the hidden rows (Nemotron-H's) take every input.  The
// reason where latent experts `e` take others (bf16, MXFP8, exact's binary16), else null (past moe_experts_rule:
// gate_up and down named).
const char* relu2_block_inputs_rule(const flyx_model_desc& d, const flyx_moe_block& e) {
  if (e.act != FLYX_MOE_RELU2 || e.latent <= 0) return nullptr;
  for (const int w : {e.gate_up, e.down}) {
    const flyx_tensor_view* t = w < d.n_weights ? d.weights[w].t : nullptr;
    if (t && flyx_block_values(t->dtype) && t->dtype != FLYX_DT_GGML_NVFP4 && d.weights[w].activations != FLYX_ACT_Q8)
      return "latent RELU2 experts in GGML blocks with inputs other than 8-bit ones (--activations q8), which this "
             "backend runs them on alone";
  }
  return nullptr;
}

// The rules of the modes this backend runs past HC READ and WRITE's and the gated delta product's, in cpu_ref's order
// (the weights', then each block's in block order, then the MTP layers'), a block's own rules before this backend's
// (relu2_block_inputs_rule): the first refusal, "" where the description keeps them.  FLYX_ACT_F32 goes on F32 or
// BF16 weights alone (lin_f32 holds them exact), of the blocks that read it (routers and the linears bound through
// lin_f32 or dsa_head_weights; lin and the presplit and fused GEMMs give bf16 inputs past FLYX_MAX_ROWS rows).
// Checked on the description before anything is bound, drafters' and paged layers' blocks too, so open refuses before
// any device work.
std::string block_rules_refusal(const flyx_model_desc& d) {
  namespace ac = flyx::backends::abi_checks;
  for (int i = 0; d.weights && i < d.n_weights; ++i)
    if (const char* why = ac::act_f32_rule(d, i)) return ac::weight_refusal(i, why);
  for (int i = 0; d.blocks && i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    const char* why = b.kind == FLYX_BLOCK_ATTN  ? ac::index_mode_rule(b.attn)
                      : b.kind == FLYX_BLOCK_MLP ? ac::relu2_mlp_rule(b.mlp)
                      : b.kind == FLYX_BLOCK_MOE ? ac::moe_experts_rule(d, i)
                                                 : nullptr;
    if (!why && b.kind == FLYX_BLOCK_MOE) why = relu2_block_inputs_rule(d, b.moe);
    if (why) return ac::block_refusal(b.kind, i, why);
  }
  for (int i = 0; d.blocks && i < d.n_blocks; ++i)
    if (const char* why = d.blocks[i].kind == FLYX_BLOCK_MTP ? ac::mtp_rule(d, d.blocks[i].mtp) : nullptr)
      return ac::block_refusal(FLYX_BLOCK_MTP, i, why);
  return {};
}

}  // namespace

bool keeps_mode_rules(const flyx_model_desc& d, std::string* why) {
  *why = flyx::backends::abi_checks::hc_read_write_refusal(d);
  if (why->empty()) *why = flyx::backends::abi_checks::gated_delta_product_refusal(d);
  if (why->empty()) *why = block_rules_refusal(d);
  return why->empty();
}

const char* held_precision(const std::vector<const Lin*>& lins) {
  int nvfp4 = 0, q8 = 0, exact = 0;
  for (const Lin* l : lins) {
    if (l->q) {
      ++nvfp4;
    } else if (l->packed()) {
      const bool all_q8 = std::all_of(l->blk.begin(), l->blk.end(),
                                      [](const BlockMat& b) { return b.dtype == FLYX_DT_GGML_Q8_0; });
      ++(all_q8 ? q8 : exact);
    } else if (l->w) {
      ++exact;
    }
  }
  if (nvfp4 + q8 + exact == 0) return "";
  return nvfp4 >= q8 && nvfp4 >= exact ? "nvfp4" : q8 >= exact ? "q8" : "exact";
}


DraftQuant resolve_hc_quant(const flyx_model_desc& d, const std::vector<char>& draft, const BackendOptions& options) {
  return resolve_hc_quant(options, options.packed_blocks && options.hc_quant < 0
                                       ? target_quant(d, draft, options.packed_blocks)
                                       : TargetQuant::kFloat);
}

void SkeletonDataDeleter::operator()(SkeletonData* p) const noexcept { delete p; }

// Whether weight w is no other block's head and no token table: a head held as planes is read as nothing else.
static bool head_weight_alone(const flyx_model_desc& d, int head, int w) {
  for (int j = 0; j < d.n_blocks; ++j) {
    const flyx_block& b = d.blocks[j];
    if ((j != head && b.kind == FLYX_BLOCK_HEAD && b.head.w == w) || (b.kind == FLYX_BLOCK_EMBED && b.embed.table == w))
      return false;
  }
  return true;
}

Block bind_single_block(WeightLoader& L, const flyx_model_desc& d, int block_index, const StateMap& sm,
                        const DraftQuants& dq, DraftQuant hc_dq, bool is_draft,
                        const std::shared_ptr<const PagedExpertLayer>& deferred,
                        const EmbedBlock* tied_embed_src, int tied_embed_weight,
                        const PleBlock* existing_ple, bool skip_selector_codebooks) {
  flyx_bmodel* m = L.model();
  const flyx_block& b = d.blocks[block_index];
  AdapterCarve dummy_carve;
  AdapterCarve& carve = (m->skeleton && m->skeleton->adapter_carve)
                            ? *static_cast<AdapterCarve*>(m->skeleton->adapter_carve.get())
                            : dummy_carve;
  auto ref = [&](int owner, int j, int kind, const char* what) {
    expect(j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind,
           "block " + std::to_string(owner) + " names no " + what + " block");
    return j;
  };
  switch (b.kind) {
    case FLYX_BLOCK_EMBED: {
      EmbedBlock e;
      e.hidden = b.embed.hidden;
      e.vocab = b.embed.vocab;
      e.has_norm = b.embed.has_norm != 0;
      if (e.has_norm) e.norm = norm(L, b.embed.norm);
      if (b.embed.scale > 0.f) e.scale = b.embed.scale;
      expect(e.scale == 1.f || !e.has_norm, "an embedding scaled and normed");
      e.host = false;
      place_token_table(L, d, b.embed.table, e, "the embedding", /*movable=*/true);
      return Block{std::move(e)};
    }
    case FLYX_BLOCK_HEAD: {
      HeadBlock h;
      h.hidden = b.head.hidden;
      bool drafters_own = false;
      for (int j = 0; j < d.n_blocks && !drafters_own; ++j)
        drafters_own = d.blocks[j].kind == FLYX_BLOCK_KV_SHARED_MTP && d.blocks[j].kv_shared_mtp.head == block_index &&
                       d.blocks[j].kv_shared_mtp.target_head != block_index;
      expect(h.hidden == m->hidden || drafters_own, "head hidden width does not match model hidden width");
      h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
      h.lora_vocab = b.head.vocab;
      h.softcap = b.head.softcap;
      expect(std::isfinite(b.head.logit_scale) && b.head.logit_scale >= 0.f, "a head logit scale out of range");
      h.logit_scale = b.head.logit_scale > 0.f ? b.head.logit_scale : 1.f;
      h.norm = head_norm(L, b.head.norm);
      if (tied_embed_src && tied_embed_weight >= 0 && b.head.w == tied_embed_weight) {
        h.w = tied_embed_src->table;
        h.wb = tied_embed_src->blk;
        if (h.wb.data) h.wb.rows = h.vocab;
      } else if (native_fp4_head(d, block_index)) {
        // The planes as stored (rs the tensor's gain), every row of the file's (vocab_out reads the first); draft
        // logits read them too (draft_logits: h.draft)
        h.wn = L.lin(b.head.w);
        h.draft = h.wn;
      } else if (L.packable(b.head.w)) {
        // A target's Q8_0 head on 8-bit inputs whose logits are its sums (no scale, softcap or adapter), read as
        // nothing else, is held as planes: a greedy round's choice screens its high plane (head_screen_pick), where
        // every scale is finite.
        const flyx_weight& hw = d.weights[b.head.w];
        const bool planes = m->opt.head_screen && !is_draft && hw.activations == FLYX_ACT_Q8 &&
                            head_planes_fit(hw.t->dtype, int(hw.t->shape[1])) && h.softcap <= 0.f &&
                            h.logit_scale == 1.f && b.head.lora.rank == 0 &&
                            head_weight_alone(d, block_index, b.head.w);
        bool finite = false;
        h.wb = planes ? L.pack_planes(b.head.w, &finite) : L.pack(b.head.w);
        h.wb.rows = h.vocab;
        h.screen = planes && finite;
      } else {
        h.w = L.mat(b.head.w);
      }
      const int in = b.head.hidden, out = b.head.vocab;
      h.lora = block_lora(L, &b.head.lora, 1, &in, &out, carve);
      return Block{std::move(h)};
    }
    case FLYX_BLOCK_PLE: {
      PleBlock p = existing_ple ? *existing_ple : PleBlock{};
      if (!existing_ple) {
        p.dims = b.ple;
        p.state = state_of(sm.sconv, b.ple.state, "PLE");
      }
      p.key = L.lin(b.ple.key);
      p.value = L.lin(b.ple.value);
      p.nk = norm(L, b.ple.norm_key);
      p.nq = norm(L, b.ple.norm_query);
      p.nc = norm(L, b.ple.norm_conv);
      p.conv = L.vec(b.ple.conv_w);
      return Block{std::move(p)};
    }
    case FLYX_BLOCK_HC: {
      HcBlock hc = bind_hc(L, b.hc, hc_dq);
      hc.write_read = hc_write_read_index(d, block_index);
      return Block{std::move(hc)};
    }
    case FLYX_BLOCK_ATTN: {
      auto a = attention(L, b.attn, sm, carve, is_draft ? dq.mtp : DraftQuant::kNone);
      if (!is_draft) m->states.kv.at(size_t(a.kv)).sparse = a.index_state >= 0;
      return Block{std::move(a)};
    }
    case FLYX_BLOCK_GDN:
      return Block{gdn(L, b.gdn, sm, carve)};
    case FLYX_BLOCK_MLP:
      return Block{mlp(L, b.mlp, carve, is_draft ? dq.mtp : DraftQuant::kNone, &d)};
    case FLYX_BLOCK_REL_ATTN:
      return Block{rel_attn(L, b.rel_attn, sm, carve)};
    case FLYX_BLOCK_MOE: {
      return Block{moe(L, b.moe, sm, carve, d, deferred)};
    }
    case FLYX_BLOCK_MTP: {
      MtpBlock t;
      t.embed = ref(block_index, b.mtp.embed, FLYX_BLOCK_EMBED, "embedding");
      t.head = ref(block_index, b.mtp.head, FLYX_BLOCK_HEAD, "head");
      t.attn = ref(block_index, b.mtp.attn, FLYX_BLOCK_ATTN, "attention");
      expect(b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
                 (d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MLP || d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE),
             "block " + std::to_string(block_index) + " names no MLP or MoE block");
      t.mlp = b.mtp.mlp;
      if (b.mtp.has_hc) {
        t.has_hc = true;
        t.hc_attn = ref(block_index, b.mtp.hc_attn, FLYX_BLOCK_HC, "HC attn");
        t.hc_ffn = ref(block_index, b.mtp.hc_ffn, FLYX_BLOCK_HC, "HC ffn");
        t.hc_head = ref(block_index, b.mtp.hc_head, FLYX_BLOCK_HC, "HC head");
      }
      t.norm_emb = norm(L, b.mtp.norm_emb);
      t.norm_hidden = norm(L, b.mtp.norm_hidden);
      t.norm = b.mtp.norm.w >= 0 ? norm(L, b.mtp.norm) : Norm{nullptr, 0.f, float(b.mtp.norm.eps)};
      if (b.mtp.has_side) t.has_side = true, t.side_norm = norm(L, b.mtp.side_norm);
      t.fc = L.lin_quant(b.mtp.fc, dq.mtp);
      return Block{std::move(t)};
    }
    case FLYX_BLOCK_DFLASH2:
      return Block{keep_feats_offset(m, block_index, dflash(L, d, b.dflash2, sm, dq.dflash, skip_selector_codebooks))};
    case FLYX_BLOCK_DFLASH2_LAYER:
      return Block{dflash_layer(L, b.dflash2_layer, dq.dflash)};
    case FLYX_BLOCK_DSPARK:
      return Block{keep_feats_offset(m, block_index, dspark(L, d, b.dspark, sm))};
    case FLYX_BLOCK_DSPARK_LAYER:
      return Block{dspark_layer(L, b.dspark_layer, sm, dq.dspark)};
    case FLYX_BLOCK_DSPINE:
      return Block{keep_feats_offset(m, block_index, dspine(L, d, b.dspine, sm, dq.dspine))};
    case FLYX_BLOCK_DSPINE_LAYER:
      return Block{dspine_layer(L, b.dspine_layer, dq.dspine)};
    case FLYX_BLOCK_EAGLE4:
      return Block{keep_feats_offset(m, block_index, eagle4(L, d, b.eagle4, sm, dq.eagle4))};
    case FLYX_BLOCK_KV_SHARED_MTP: {
      const auto& g = b.kv_shared_mtp;
      KvSharedMtpBlock t;
      t.hidden = g.hidden;
      t.target_hidden = g.target_hidden;
      t.vocab = g.vocab;
      t.embed = ref(block_index, g.embed, FLYX_BLOCK_EMBED, "embedding");
      t.head = ref(block_index, g.head, FLYX_BLOCK_HEAD, "head");
      t.target_head = ref(block_index, g.target_head, FLYX_BLOCK_HEAD, "head");
      t.first_layer = g.first_layer;
      t.layers = g.layers;
      if (g.centroids >= 0) {
        const int V = g.vocab;
        expect(g.n_centroids > 0 && V % g.n_centroids == 0 && g.top_k > 0 &&
                   g.top_k <= std::min(g.n_centroids, kWalkMax) &&
                   cluster_pick_room(g.n_centroids, g.top_k, V / g.n_centroids, ops::kMtpCands).end <=
                       std::max(V, kDraftPickFloats),
               "the kv-shared MTP drafter: clusters that do not split its vocabulary, or more than its pick's room");
        t.centroids = L.lin(g.centroids);
        t.n_centroids = g.n_centroids;
        t.top_k = g.top_k;
        t.token_order = m->alloc<int>(size_t(V));
        if (!(m->slab_sink && m->slab_sink->measure_only)) {
          const flyx_tensor_view* o = L.t(g.token_order);
          expect(o && (o->dtype == FLYX_DT_I32 || o->dtype == FLYX_DT_I64) && WeightLoader::numel(o) == size_t(V),
                 "the kv-shared MTP drafter: its token order is not one int32 or int64 a token");
          std::vector<int> order(static_cast<size_t>(V));
          for (size_t j = 0; j < order.size(); ++j) {
            int64_t v = 0;
            if (o->dtype == FLYX_DT_I32) v = static_cast<const int32_t*>(o->data)[j];
            else std::memcpy(&v, static_cast<const uint8_t*>(o->data) + 8 * j, 8);
            expect(v >= 0 && v < V,
                   "the kv-shared MTP drafter: its token order names a token outside its vocabulary");
            order[j] = int(v);
          }
          L.copy_to_dst(t.token_order, order.data(), order.size() * sizeof(int));
        }
      }
      t.pre_proj = L.lin_quant(g.pre_proj, dq.mtp);
      t.post_proj = L.lin_quant(g.post_proj, dq.mtp);
      return Block{std::move(t)};
    }
    default:
      throw std::runtime_error("bind_single_block: unsupported block kind " + std::to_string(b.kind));
  }
}

void bind_dflash2_codebooks(WeightLoader& L, const flyx_model_desc& d, int block_index, DFlashBlock* target) {
  expect(block_index >= 0 && block_index < d.n_blocks && d.blocks[block_index].kind == FLYX_BLOCK_DFLASH2,
         "bind_dflash2_codebooks: not a DFlash2 block");
  const flyx_dflash2_block& b = d.blocks[block_index].dflash2;
  if (b.sel_rank <= 0) return;
  bf16* pred = b.sel_pred >= 0 ? L.mat(b.sel_pred) : nullptr;
  bf16* succ = b.sel_succ >= 0 ? L.mat(b.sel_succ) : nullptr;
  if (target) {
    target->sel_pred = pred;
    target->sel_succ = succ;
  }
}

void queue_dflash2_codebooks_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host) {
  if (!L.reads_file() || block_index < 0 || block_index >= d.n_blocks) return;
  const flyx_block& b = d.blocks[block_index];
  if (b.kind != FLYX_BLOCK_DFLASH2 || b.dflash2.sel_rank <= 0) return;
  if (b.dflash2.sel_pred >= 0) L.tensor_ahead(b.dflash2.sel_pred, to_host);
  if (b.dflash2.sel_succ >= 0) L.tensor_ahead(b.dflash2.sel_succ, to_host);
}

void queue_block_dense_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host,
                             bool skip_selector_codebooks) {
  if (!L.reads_file() || block_index < 0 || block_index >= d.n_blocks) return;
  const flyx_block& b = d.blocks[block_index];
  auto q = [&](int w) {
    if (w >= 0) L.tensor_ahead(w, to_host);
  };
  switch (b.kind) {
    case FLYX_BLOCK_EMBED: q(b.embed.table); break;
    case FLYX_BLOCK_HEAD: q(b.head.w); break;
    case FLYX_BLOCK_PLE: q(b.ple.key); q(b.ple.value); break;
    case FLYX_BLOCK_HC:
      if (b.hc.phase == FLYX_HC_MIX || b.hc.phase == FLYX_HC_COLLAPSE) {
        q(b.hc.down);
        if (b.hc.phase == FLYX_HC_MIX) q(b.hc.inject);
        q(b.hc.up);
      }
      break;
    case FLYX_BLOCK_ATTN: {
      // in the order attention() stacks them; interleaved q and k rows are read from the mapping in their upload's
      // order (pack_rows), none of the core's reads (including rot_dim == 0 global NoPE layers)
      const bool interleaved = b.attn.rope_kind == FLYX_ROPE_INTERLEAVED;
      if (!interleaved) q(b.attn.q);
      if (!interleaved) q(b.attn.k);
      q(b.attn.v);
      if (b.attn.gate == FLYX_GATE_SEPARATE) q(b.attn.gate_w);
      if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) {  // index_k in w_in; index_w apart
        q(b.attn.index_k); q(b.attn.o); q(b.attn.index_q); q(b.attn.index_w);
      } else {
        q(b.attn.o);
        if (b.attn.has_indexer) { q(b.attn.index_q); q(b.attn.index_k); }
      }
      break;
    }
    case FLYX_BLOCK_GDN:
      for (const int w : gdn_in_weights(b.gdn)) q(w);
      q(b.gdn.out);
      break;
    case FLYX_BLOCK_MLP:
      q(b.mlp.gate); q(b.mlp.up); q(b.mlp.down);
      if (b.mlp.has_per_layer) { q(b.mlp.per_layer_gate); q(b.mlp.per_layer_proj); }
      break;
    case FLYX_BLOCK_REL_ATTN:
      q(b.rel_attn.q); q(b.rel_attn.gate); q(b.rel_attn.rel);
      q(b.rel_attn.k); q(b.rel_attn.v); q(b.rel_attn.o);
      break;
    case FLYX_BLOCK_MOE:
      q(b.moe.router);
      if (b.moe.latent > 0) { q(b.moe.latent_down); q(b.moe.latent_up); }
      if (b.moe.has_shared) { q(b.moe.shared_gate); q(b.moe.shared_up); q(b.moe.shared_down); }
      if (b.moe.loop_rank > 0) { q(b.moe.loop_ctrl_down); q(b.moe.loop_ctrl_gain); q(b.moe.loop_ctrl_forget); }
      break;
    case FLYX_BLOCK_MTP: q(b.mtp.fc); break;
    case FLYX_BLOCK_KV_SHARED_MTP:
      q(b.kv_shared_mtp.pre_proj); q(b.kv_shared_mtp.post_proj);
      q(b.kv_shared_mtp.centroids); q(b.kv_shared_mtp.token_order);
      break;
    case FLYX_BLOCK_EAGLE4:
      q(b.eagle4.fc); q(b.eagle4.q); q(b.eagle4.k); q(b.eagle4.v); q(b.eagle4.o);
      q(b.eagle4.gate); q(b.eagle4.up); q(b.eagle4.down);
      q(b.eagle4.cand_down); q(b.eagle4.cand_up); q(b.eagle4.head);
      break;
    case FLYX_BLOCK_DFLASH2:
      q(b.dflash2.fc);
      q(b.dflash2.sel_hid);
      if (!skip_selector_codebooks) {
        q(b.dflash2.sel_pred);
        q(b.dflash2.sel_succ);
      }
      break;
    case FLYX_BLOCK_DFLASH2_LAYER:
      q(b.dflash2_layer.q); q(b.dflash2_layer.k); q(b.dflash2_layer.v); q(b.dflash2_layer.o);
      q(b.dflash2_layer.gate); q(b.dflash2_layer.up); q(b.dflash2_layer.down);
      q(b.dflash2_layer.attn_conv_proj); q(b.dflash2_layer.mlp_conv_proj);
      break;
    case FLYX_BLOCK_DSPINE:
      q(b.dspine.fc); q(b.dspine.codebook); q(b.dspine.gate); q(b.dspine.pred); q(b.dspine.prev);
      break;
    case FLYX_BLOCK_DSPINE_LAYER:
      q(b.dspine_layer.q); q(b.dspine_layer.k); q(b.dspine_layer.v); q(b.dspine_layer.o);
      q(b.dspine_layer.gate); q(b.dspine_layer.up); q(b.dspine_layer.down);
      q(b.dspine_layer.read); q(b.dspine_layer.write);
      break;
    case FLYX_BLOCK_DSPARK: q(b.dspark.markov_w1); q(b.dspark.markov_w2); q(b.dspark.joint_proj); break;
    case FLYX_BLOCK_DSPARK_LAYER:
      q(b.dspark_layer.q); q(b.dspark_layer.k); q(b.dspark_layer.v); q(b.dspark_layer.o);
      q(b.dspark_layer.k_ctx); q(b.dspark_layer.v_ctx);
      q(b.dspark_layer.gate); q(b.dspark_layer.up); q(b.dspark_layer.down);
      break;
    default: break;
  }
}

void collect_block_slab_fixups(Block& blk, const uint8_t* slab_base, size_t slab_bytes,
                               std::vector<PagedFixup>* out_fixups) {
  if (!slab_base || slab_bytes == 0 || !out_fixups) return;
  auto track = [&](auto& ptr) {
    if (!ptr) return;
    const auto* p = reinterpret_cast<const uint8_t*>(ptr);
    if (p < slab_base || p >= slab_base + slab_bytes) return;
    const size_t off = size_t(p - slab_base);
    out_fixups->push_back({off, [field = &ptr](uint8_t* addr) {
      using Pointer = std::remove_reference_t<decltype(*field)>;
      *field = reinterpret_cast<Pointer>(addr);
    }});
  };
  auto track_norm = [&](Norm& n) { track(n.w); };
  auto track_bmat = [&](BlockMat& bm) { track(bm.data); track(bm.scales); track(bm.e8); };
  auto track_round = [&](RoundWeight& r) { track(r.b16); track(r.f32); };
  auto track_lin = [&](Lin& l) {
    track(l.w);
    track(l.q);
    track(l.s);
    track(l.rs);
    for (BlockMat& bm : l.blk) track_bmat(bm);
    track_round(l.round);
  };
  auto track_loop = [&](LoopWeights& w) {
    for (Lin* l : {&w.down, &w.gain, &w.forget, &w.gain_forget}) track_lin(*l);
  };
  if (auto* a = std::get_if<AttnBlock>(&blk)) {
    track_lin(a->w_in);
    track_lin(a->w_out);
    track_lin(a->index_in);
    track_lin(a->index_w);
    for (Norm* n : {&a->norm, &a->q_norm, &a->k_norm, &a->index_q_norm, &a->index_k_norm, &a->post_norm})
      track_norm(*n);
    for (LayerNormW* n : {&a->iq_norm, &a->ik_norm}) track(n->w), track(n->b);
    track(a->qkv_b);
    track(a->o_b);
    track(a->sinks);
    track(a->rope);
  } else if (auto* g = std::get_if<GdnBlock>(&blk)) {
    track_lin(g->w_in);
    track_lin(g->w_out);
    track_norm(g->norm);
    track_norm(g->gated);
    track(g->conv_w);
    track(g->A_log);
    track(g->dt_bias);
    track(g->conv_b);
    track(g->D);
  } else if (auto* hc = std::get_if<HcBlock>(&blk)) {
    track_lin(hc->down_inject);
    track_lin(hc->down);
    track_lin(hc->inject);
    track_lin(hc->up);
    track_norm(hc->norm);
    for (float** p : {&hc->w_read, &hc->r_diag, &hc->w_side, &hc->w_write}) track(*p);
    track_norm(hc->side_norm);
  } else if (auto* f = std::get_if<MlpBlock>(&blk)) {
    track_lin(f->w_gu);
    track_lin(f->w_down);
    track_lin(f->w_pl_gate);
    track_lin(f->w_pl_proj);
    track_norm(f->norm);
    track_norm(f->post_norm);
    track_norm(f->pl_norm);
    track(f->out_scale);
  } else if (auto* r = std::get_if<RelAttnBlock>(&blk)) {
    for (Lin* l : {&r->w_qgr, &r->w_q, &r->w_gate, &r->w_rel, &r->w_k, &r->w_v, &r->w_o, &r->w_sink,
                   &r->w_k_conv_proj, &r->w_v_conv_proj})
      track_lin(*l);
    for (Norm* n : {&r->q_norm_in, &r->k_norm_in, &r->v_norm_in}) track_norm(*n);
    for (auto& w : r->loop_ctrl) track_loop(w);
    for (float** p : {&r->rel_bias, &r->q_clip_w, &r->rel_clip_w, &r->k_conv, &r->v_conv, &r->post_conv,
                      &r->res_query, &r->loop_msg_query})
      track(*p);
  } else if (auto* f = std::get_if<MoeBlock>(&blk)) {
    auto track_expert = [&](ExpertMat& em) {
      track(em.w);
      track(em.q);
      track(em.s);
      track(em.rs);
      track_bmat(em.blk);
    };
    for (Lin* l : {&f->shared_gu, &f->shared_down, &f->router, &f->latent_down, &f->latent_up}) track_lin(*l);
    for (Norm* n : {&f->norm, &f->post_norm, &f->out_norm, &f->latent_norm}) track_norm(*n);
    track_loop(f->loop_ctrl);
    for (float** p : {&f->shared_router, &f->router_logit_b, &f->router_bias, &f->post_conv, &f->res_query,
                      &f->router_in, &f->expert_scale, &f->down_b})
      track(*p);
    track(f->act.bias);
    track(f->out_scale);
    track_expert(f->gate_up);
    track_expert(f->up);
    track_expert(f->down);
  } else if (auto* e = std::get_if<EmbedBlock>(&blk)) {
    track(e->table);
    track_bmat(e->blk);
    track_norm(e->norm);
  } else if (auto* h = std::get_if<HeadBlock>(&blk)) {
    track(h->w);
    track_bmat(h->wb);
    track_lin(h->wn);
    track_lin(h->draft);
    track_norm(h->norm);
  } else if (auto* p = std::get_if<PleBlock>(&blk)) {
    track_lin(p->key);
    track_lin(p->value);
    for (Norm* n : {&p->nk, &p->nq, &p->nc}) track_norm(*n);
    track(p->conv);
  } else if (auto* t = std::get_if<MtpBlock>(&blk)) {
    track_norm(t->norm_emb);
    track_norm(t->norm_hidden);
    track_norm(t->norm);
    track_norm(t->side_norm);
    track_lin(t->fc);
  } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
    track_norm(ds->tok_norm);
    track_norm(ds->norm);
    track_norm(ds->markov_ctx_norm);
    track(ds->mask_embd);
    track(ds->markov_ctx_mix);
    track(ds->markov_w1);
    track_bmat(ds->markov_w1_blk);
    track_lin(ds->markov_w2);
    track(ds->markov_w2_b);
    track_lin(ds->joint_proj);
    track(ds->joint_proj_b);
  } else if (auto* l = std::get_if<DSparkLayer>(&blk)) {
    for (Norm* n : {&l->norm, &l->post_norm, &l->q_norm, &l->k_norm, &l->k_ctx_norm, &l->ctx_norm}) track_norm(*n);
    for (Lin* x : {&l->w_qkv, &l->w_q, &l->w_k, &l->w_v, &l->w_o, &l->w_ctx_kv, &l->w_k_ctx, &l->w_v_ctx,
                   &l->w_gu, &l->w_gate, &l->w_up, &l->w_down})
      track_lin(*x);
    track(l->ctx_mix);
  } else if (auto* df = std::get_if<DFlashBlock>(&blk)) {
    track_lin(df->fc);
    track_lin(df->ctx);
    track_lin(df->sel_hid);
    track(df->sel_pred);
    track(df->sel_succ);
    track_norm(df->hidden_norm);
    track_norm(df->norm);
    track_norm(df->k_norms);
    track(df->unit_hid);
    track(df->dspine.codebook);
    track_lin(df->dspine.packed);
    track_lin(df->dspine.pv);
    track(df->dspine.gate_bias);
    track_lin(df->dspine.write_t);
  } else if (auto* fl = std::get_if<DFlashLayer>(&blk)) {
    for (Norm* n : {&fl->norm, &fl->post_norm, &fl->q_norm, &fl->k_norm}) track_norm(*n);
    for (Lin* x : {&fl->w_qkv, &fl->w_o, &fl->w_gu, &fl->w_down, &fl->attn_proj, &fl->mlp_proj, &fl->read, &fl->write})
      track_lin(*x);
    track(fl->attn_base);
    track(fl->mlp_base);
  } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
    for (int t = 0; t < e->n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) track_norm(e->fc_norm[t]);
    track_norm(e->in_norm);
    track_norm(e->hidden_norm);
    track_norm(e->norm);
    track_lin(e->fc);
    track_lin(e->cand_down);
    track_lin(e->cand_up);
    track(e->head);
    track_lin(e->attn.w_in);
    track_lin(e->attn.w_out);
    track_norm(e->mlp.norm);
    track_lin(e->mlp.w_gu);
    track_lin(e->mlp.w_down);
  } else if (auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
    track_lin(g->pre_proj);
    track_lin(g->post_proj);
    track_lin(g->centroids);
    track(g->token_order);
  }
}

namespace {
// `pairs` copies of a projection's experts as a gather buffer holds them: each plane's bytes of them, from a 256-byte
// boundary, and a float a copy (the gains).
size_t projection_copies_bytes(const PagedExpertProjection& p, int pairs) {
  if (p.experts <= 0) return 0;
  const size_t e = size_t(p.experts);
  return checkpoint_align(size_mul(size_t(pairs), p.layout.payload_bytes() / e)) +
         checkpoint_align(size_mul(size_t(pairs), p.layout.scale_bytes() / e)) +
         checkpoint_align(size_mul(size_t(pairs), p.layout.e8_bytes() / e)) + size_t(pairs) * sizeof(float);
}
}  // namespace

size_t paged_gather_bytes(const flyx_bmodel* m, int pairs) {
  if (!m || pairs <= 0) return 0;
  size_t most = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || !moe->described_experts || moe->described_experts->biased) continue;
    const PagedExpertLayer& dl = *moe->described_experts;
    if (dl.separate) {
      const size_t gu_fused = checkpoint_align(projection_copies_bytes(dl.gate_up, pairs)) +
                              projection_copies_bytes(dl.up, pairs);
      most = std::max({most, gu_fused, projection_copies_bytes(dl.down, pairs)});
    } else {
      most = std::max({most, projection_copies_bytes(dl.gate_up, pairs), projection_copies_bytes(dl.down, pairs)});
    }
  }
  return most;
}

bool paged_pass_reads_tables(const flyx_bmodel* m, const MoeBlock& f) {
  const PagedExpertLayer* dl = f.described_experts.get();
  if (!m || !dl) return false;
  // Adapters are a load's (bind's moe_lora): their layer's GEMMs run without the tables (MoeRun).
  if (dl->biased || dl->separate || f.separate_gate_up || f.act.bias || f.down_b || f.lora) return false;
  // The prompt MMQ kernel for every bank, read through the tables.
  const KernelOptions& o = m->opt.kernels;
  const bool mxfp4_passes = m->need.moe_mxfp4;
  return o.moe_tables && moe_pass_mmq_weights(f.gate_up, mxfp4_passes, o) &&
         moe_pass_mmq_weights(f.down, mxfp4_passes, o);
}

bool paged_pass_gather_layer(const flyx_bmodel* m, const MoeBlock& f) {
  if (!m || !m->opt.pass_gather || !paged::has_paged_weights(m) || !paged_pass_reads_tables(m, f)) return false;
  if (f.n_experts <= 0 || f.n_experts > kPassGatherExperts) return false;
  // Its down pairs in float32 (moe_pairs16_view).
  const KernelOptions& o = m->opt.kernels;
  return !(o.moe_pairs_f16 && f.latent == 0 && moe_blocks_pairs16(f.down.blk.dtype, f.down.blk.q8, f.inter, o));
}

bool paged_pass_gathers(const flyx_bmodel* m, const MoeBlock& f, int rows, bool sizing) {
  if (rows <= FLYX_MAX_ROWS || !paged_pass_gather_layer(m, f)) return false;
  // A sequence's ring serves every such layer, whatever layout is bound as it is built: a prompt's layout may leave
  // experts off the device that the decode layout keeps, and the planner prices that prompt's passes as copies
  // (FLYX_COLD_CAP_PASS_GATHER, paged_pass_gather_layer too).
  if (sizing) return true;
  // Experts off the device that the GPU reads through the group tables: in place, or (pageable groups) from the stage a
  // pass on the decode layout copies its routed ones into first.
  if (f.paged_groups.empty() || f.paged_group_experts <= 0 || !f.paged_cold_pass_readable || f.paged_cold_experts <= 0)
    return false;
  // A pass of no more pairs than one plan of the decode expert cache takes runs on its copies where the cache is bound
  // (MoeRun's cache_runs).
  return !f.paged_cache || size_mul(size_t(rows), size_t(f.top_k)) > size_t(kExpertCachePairs);
}

size_t paged_pass_gather_bytes(const flyx_bmodel* m, int rows) {
  if (!m) return 0;
  int experts = 0, top_k = 0;
  size_t half = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || !paged_pass_gathers(m, *moe, rows, /*sizing=*/true)) continue;
    // The ring as a pass lays it out (pass_gather_slots): its groups' planes an expert, which any group's geometry
    // gives (the strides paged_gather_layer reads once the groups are packed).
    const PagedGroupGeometry g = moe->described_experts->group(1);
    const PagedProjectionPlanes gu{0, 0, 0, g.gu.data, g.gu.scales}, dn{0, 0, 0, g.dn.data, g.dn.scales};
    const bool rs = g.offsets.has_rs;
    const size_t per = std::max(g.gu.data + g.gu.scales, g.dn.data + g.dn.scales) + (rs ? sizeof(float) : 0);
    const int slots = int(std::min<size_t>(size_t(moe->n_experts), std::max<size_t>(1, kPassGatherHalfBytes / per)));
    half = std::max({half, pass_gather_half_bytes(gu, rs, slots), pass_gather_half_bytes(dn, rs, slots)});
    experts = std::max(experts, moe->n_experts);
    top_k = std::max(top_k, moe->top_k);
  }
  if (!half) return 0;
  return pass_gather_header_bytes(experts, std::min(rows, kMaxPrefillRows) * top_k) + 2 * half;
}

// This machine's decode expert profile for a skeleton load's paged expert layers (flyx_bmodel::expert_profile):
// described as a mapped load describes its layers (bind_mapped_moe: the same views, keys and order, so the same file
// where it maps them all), read for the planner's seed (expert_prior_scores) and merged at the paged runtime's request
// boundaries (paged::profile_request_boundary).  Without it the planner places a skeleton load's experts by the model's
// prior alone, and no request adds to the file.
static void describe_skeleton_profile(flyx_bmodel* m, const flyx_model_desc& d, const SkeletonData& sk) {
  if (sk.expert_layers.empty()) return;
  m->skeleton_profile = std::make_unique<DecodeExpertProfile>();
  DecodeExpertProfile& profile = *m->skeleton_profile;
  auto t = [&](int w) { return w >= 0 && w < d.n_weights ? d.weights[w].t : nullptr; };
  // The target's layers alone: the drafter's own routed layer (an MTP's experts, SkeletonData::drafter_expert_layer)
  // is not the model's, so a load with or without its drafter, and a mapped load, name the same file; that layer's
  // seed is the model's prior.
  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    if (!sk.expert_layers.count(int(p))) continue;
    const flyx_moe_block* moe = nullptr;
    for (int wl : sk.phys_wls[p]) {
      for (int bi : m->weight_layers[size_t(wl)].blocks)
        if (!moe && sk.blocks[size_t(bi)].kind == FLYX_BLOCK_MOE) moe = &sk.blocks[size_t(bi)].moe;
    }
    if (!moe) continue;
    const flyx_moe_block& b = *moe;
    const int gate = b.gate_up < 0 ? b.gate : b.gate_up;
    const std::array views{t(b.router), b.router_bias >= 0 ? t(b.router_bias) : nullptr, t(gate), t(b.down)};
    profile.describe_layer(m->opt.expert_profile, m->verbose != 0, m->opt.profile, gate, b.down,
                           size_t(b.n_experts), views, b.gate_up < 0 ? t(b.up) : nullptr, b.expert_prior);
  }
  profile.load_profile();
}

std::vector<char> block_owned_weights(const flyx_model_desc& sd) {
  std::vector<char> owned(size_t(std::max(0, sd.n_weights)), 0);
  auto mark_w = [&](int w) {
    if (w >= 0 && w < sd.n_weights) owned[size_t(w)] = 1;
  };
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: mark_w(b.embed.table); mark_w(b.embed.norm.w); break;
      case FLYX_BLOCK_HEAD: mark_w(b.head.w); mark_w(b.head.norm.w); break;
      case FLYX_BLOCK_PLE:
        mark_w(b.ple.table); mark_w(b.ple.key); mark_w(b.ple.value);
        mark_w(b.ple.norm_key.w); mark_w(b.ple.norm_query.w); mark_w(b.ple.norm_conv.w); mark_w(b.ple.conv_w);
        break;
      case FLYX_BLOCK_HC:
        mark_w(b.hc.norm.w); mark_w(b.hc.down); mark_w(b.hc.inject); mark_w(b.hc.up);
        if (b.hc.phase == FLYX_HC_READ || b.hc.phase == FLYX_HC_WRITE) {  // bound with their layer's body
          mark_w(b.hc.weights); mark_w(b.hc.retain);
          if (b.hc.has_side) { mark_w(b.hc.side_weights); mark_w(b.hc.side_norm.w); }
        }
        break;
      case FLYX_BLOCK_ATTN:
        mark_w(b.attn.norm.w); mark_w(b.attn.q_norm.w); mark_w(b.attn.k_norm.w); mark_w(b.attn.post_norm.w);
        mark_w(b.attn.q_b); mark_w(b.attn.k_b); mark_w(b.attn.v_b); mark_w(b.attn.o_b); mark_w(b.attn.sinks);
        if (b.attn.has_indexer) { mark_w(b.attn.index_q_norm.w); mark_w(b.attn.index_k_norm.w); }
        if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) {
          mark_w(b.attn.index_q_in.w); mark_w(b.attn.index_q_in.b);
          mark_w(b.attn.index_k_out.w); mark_w(b.attn.index_k_out.b);
        }
        break;
      case FLYX_BLOCK_GDN:
        mark_w(b.gdn.norm.w); mark_w(b.gdn.out_norm.w); mark_w(b.gdn.conv_w); mark_w(b.gdn.A_log); mark_w(b.gdn.dt_bias);
        if (b.gdn.rule == FLYX_GDN_RULE_SSM) { mark_w(b.gdn.conv_b); mark_w(b.gdn.D); }
        break;
      case FLYX_BLOCK_MLP:
        mark_w(b.mlp.norm.w); mark_w(b.mlp.post_norm.w); mark_w(b.mlp.out_scale);
        if (b.mlp.has_per_layer) mark_w(b.mlp.per_layer_norm.w);
        break;
      case FLYX_BLOCK_REL_ATTN:
        mark_w(b.rel_attn.q_norm_in.w); mark_w(b.rel_attn.k_norm_in.w); mark_w(b.rel_attn.v_norm_in.w);
        mark_w(b.rel_attn.rel_bias); mark_w(b.rel_attn.q_clip_w); mark_w(b.rel_attn.rel_clip_w);
        mark_w(b.rel_attn.k_conv); mark_w(b.rel_attn.v_conv); mark_w(b.rel_attn.post_conv);
        mark_w(b.rel_attn.res_query); mark_w(b.rel_attn.loop_msg_query);
        break;
      case FLYX_BLOCK_MOE:
        mark_w(b.moe.norm.w); mark_w(b.moe.post_norm.w); mark_w(b.moe.out_norm.w);
        mark_w(b.moe.router_bias); mark_w(b.moe.router_logit_b); mark_w(b.moe.shared_router);
        mark_w(b.moe.post_conv); mark_w(b.moe.res_query); mark_w(b.moe.out_scale);
        mark_w(b.moe.router_norm.w); mark_w(b.moe.router_in); mark_w(b.moe.expert_scale);
        if (b.moe.latent > 0) mark_w(b.moe.latent_norm.w);
        break;
      case FLYX_BLOCK_MTP:
        mark_w(b.mtp.norm_emb.w); mark_w(b.mtp.norm_hidden.w); mark_w(b.mtp.norm.w);
        if (b.mtp.has_side) mark_w(b.mtp.side_norm.w);
        break;
      case FLYX_BLOCK_DFLASH2:
        mark_w(b.dflash2.hidden_norm.w); mark_w(b.dflash2.norm.w);
        break;
      case FLYX_BLOCK_DFLASH2_LAYER:
        mark_w(b.dflash2_layer.norm.w); mark_w(b.dflash2_layer.post_norm.w);
        mark_w(b.dflash2_layer.q_norm.w); mark_w(b.dflash2_layer.k_norm.w);
        mark_w(b.dflash2_layer.attn_conv_base); mark_w(b.dflash2_layer.mlp_conv_base);
        break;
      case FLYX_BLOCK_DSPARK:
        mark_w(b.dspark.tok_norm.w); mark_w(b.dspark.norm.w); mark_w(b.dspark.markov_ctx_norm.w);
        mark_w(b.dspark.mask_embd); mark_w(b.dspark.markov_ctx_mix);
        mark_w(b.dspark.markov_w2_b); mark_w(b.dspark.joint_proj_b);
        break;
      case FLYX_BLOCK_DSPARK_LAYER:
        mark_w(b.dspark_layer.norm.w); mark_w(b.dspark_layer.post_norm.w);
        mark_w(b.dspark_layer.q_norm.w); mark_w(b.dspark_layer.k_norm.w);
        mark_w(b.dspark_layer.k_ctx_norm.w); mark_w(b.dspark_layer.ctx_norm.w);
        mark_w(b.dspark_layer.ctx_mix);
        break;
      case FLYX_BLOCK_DSPINE:
        mark_w(b.dspine.hidden_norm.w); mark_w(b.dspine.norm.w); mark_w(b.dspine.gate_bias);
        break;
      case FLYX_BLOCK_DSPINE_LAYER:
        mark_w(b.dspine_layer.norm.w); mark_w(b.dspine_layer.post_norm.w);
        mark_w(b.dspine_layer.q_norm.w); mark_w(b.dspine_layer.k_norm.w);
        break;
      case FLYX_BLOCK_EAGLE4:
        for (int t = 0; t < b.eagle4.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) mark_w(b.eagle4.fc_norm[t].w);
        mark_w(b.eagle4.in_norm.w); mark_w(b.eagle4.hidden_norm.w);
        mark_w(b.eagle4.post_norm.w); mark_w(b.eagle4.norm.w);
        break;
      case FLYX_BLOCK_KV_SHARED_MTP:
        mark_w(b.kv_shared_mtp.token_order);
        break;
      default: break;
    }
  }
  return owned;
}

void bind_skeleton(flyx_bmodel* m, const flyx_model_desc& d) {
  m->hidden = d.hidden;
  m->vocab = d.vocab;
  m->blocks.resize(size_t(d.n_blocks));

  auto sk_ptr = std::unique_ptr<SkeletonData, SkeletonDataDeleter>(new SkeletonData());
  SkeletonData& sk = *sk_ptr;
  auto copy_view = [&](const flyx_tensor_view* v) -> const flyx_tensor_view* {
    if (!v) return nullptr;
    auto& [view, name] = sk.views.emplace_back(*v, v->name ? std::string(v->name) : std::string());
    if (v->name) view.name = name.c_str();
    return &view;
  };
  sk.weights.resize(size_t(std::max(0, d.n_weights)));
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_weight& from = d.weights[w];
    flyx_weight& to = sk.weights[size_t(w)];
    to = from;
    to.t = copy_view(from.t);
    to.scale = copy_view(from.scale);
    to.scale2 = copy_view(from.scale2);
  }
  sk.blocks.assign(d.blocks, d.blocks + d.n_blocks);
  sk.states.assign(d.states, d.states + d.n_states);
  sk.desc = d;
  sk.desc.weights = sk.weights.data();
  sk.desc.blocks = sk.blocks.data();
  sk.desc.states = sk.states.data();

  const flyx_model_desc& sd = sk.desc;
  sk.sm = bind_states(m, sd);
  const DrafterBlocks db = drafter_blocks(sd);
  sk.is_draft = db.draft;
  sk.is_mtp = db.mtp;
  const TargetQuant tq = target_quant(sd, sk.is_draft, m->opt.packed_blocks);
  sk.dq = resolve_draft_quant(sd, m->opt.draft_weights, tq);
  sk.hc_dq = resolve_hc_quant(m->opt, tq);

  m->weight_layers = weight_layers(sd, sk.is_draft);
  std::vector<int> dense_wl;
  for (size_t i = 0; i < m->weight_layers.size(); ++i) {
    if (m->weight_layers[i].kind == WeightLayerKind::embed) sk.embed_wl = int(i);
    else if (m->weight_layers[i].kind == WeightLayerKind::head) sk.head_wl = int(i);
    else if (m->weight_layers[i].kind == WeightLayerKind::dense_layer) dense_wl.push_back(int(i));
  }
  std::unordered_map<uint64_t, int> phys_key_map;
  for (int wl : dense_wl) {
    uint64_t key = 0;
    for (int bi : m->weight_layers[size_t(wl)].blocks) {
      const flyx_block& b = sd.blocks[bi];
      if (b.kind == FLYX_BLOCK_MOE) {
        const int gate = b.moe.gate_up >= 0 ? b.moe.gate_up : b.moe.gate;
        key = (uint64_t(1u) << 61) | (uint64_t(uint32_t(gate)) << 32) | uint64_t(uint32_t(b.moe.down));
        break;
      }
    }
    if (!key) {
      for (int bi : m->weight_layers[size_t(wl)].blocks) {
        const flyx_block& b = sd.blocks[bi];
        if (b.kind == FLYX_BLOCK_ATTN && b.attn.q >= 0) {
          key = (uint64_t(2u) << 61) | uint64_t(uint32_t(b.attn.q));
          break;
        }
        if (b.kind == FLYX_BLOCK_GDN && (b.gdn.qkv >= 0 || b.gdn.q >= 0)) {  // its in-projection's first weight
          key = (uint64_t(3u) << 61) | uint64_t(uint32_t(b.gdn.qkv >= 0 ? b.gdn.qkv : b.gdn.q));
          break;
        }
        if (b.kind == FLYX_BLOCK_REL_ATTN && b.rel_attn.q >= 0) {
          key = (uint64_t(4u) << 61) | uint64_t(uint32_t(b.rel_attn.q));
          break;
        }
        if (b.kind == FLYX_BLOCK_MLP && b.mlp.gate >= 0) {
          key = (uint64_t(5u) << 61) | uint64_t(uint32_t(b.mlp.gate));
          break;
        }
        if (b.kind == FLYX_BLOCK_MLP && b.mlp.act == FLYX_MOE_RELU2 && b.mlp.up >= 0) {  // ungated: its up
          key = (uint64_t(5u) << 61) | uint64_t(uint32_t(b.mlp.up));
          break;
        }
      }
    }
    if (key) {
      auto it = phys_key_map.find(key);
      if (it != phys_key_map.end()) {
        sk.phys_wls[size_t(it->second)].push_back(wl);
        continue;
      }
      const int p = int(sk.phys_wls.size());
      phys_key_map.emplace(key, p);
      sk.phys_wls.push_back({wl});
    } else {
      sk.phys_wls.push_back({wl});
    }
  }

  // Classify which blocks belong to paged weight objects vs fixed (bound in skeleton).
  sk.block_is_paged.assign(size_t(sd.n_blocks), 0);
  if (sk.embed_wl >= 0)
    for (int bi : m->weight_layers[size_t(sk.embed_wl)].blocks) sk.block_is_paged[size_t(bi)] = 1;
  if (sk.head_wl >= 0)
    for (int bi : m->weight_layers[size_t(sk.head_wl)].blocks) sk.block_is_paged[size_t(bi)] = 1;
  bool any_moe_block = false;
  for (int i = 0; i < sd.n_blocks; ++i)
    if (sd.blocks[i].kind == FLYX_BLOCK_MOE) any_moe_block = true;

  // A MoE block's routed experts as expert layer `p` where they pack (sk.expert_layers[p] and its keys); false where
  // they cannot be paged.  expert_into packs NVFP4 and GGML blocks without E8M0 exponent planes.  Gate and up stored
  // apart (gpt-oss's) are stacked expert by expert as they are read (expert_into's parts), and a layer's expert biases
  // stay with its MoE block in model memory, in expert order, read by the routed expert (moe_layer's paged groups).
  const auto page_experts = [&](int p, const flyx_moe_block& moe) {
    try {
      auto layer = std::make_shared<PagedExpertLayer>(
          paged_expert_layer(sd.weights, sd.n_weights, moe, m->opt.packed_blocks));
      layer->group(1);  // the geometry's refusals: what a group cannot hold
      layer->group(moe.n_experts);
      for (const PagedExpertProjection* pr :
           {&layer->gate_up, &layer->down, layer->separate ? &layer->up : &layer->down}) {
        if (pr->layout.format != ExpertLayout::nvfp4 && pr->layout.format != ExpertLayout::ggml_blocks) return false;
        if (pr->shape.e8) return false;
      }
      sk.expert_layers[p] = std::move(layer);
      sk.expert_weight_keys[p] = {moe.gate_up >= 0 ? moe.gate_up : moe.gate, moe.down};
      if (moe.expert_prior && moe.n_experts > 0)
        sk.expert_priors[p].assign(moe.expert_prior, moe.expert_prior + moe.n_experts);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };
  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    bool packable_moe_checked = false;
    bool packable_moe_ok = true;
    for (int wl : sk.phys_wls[p]) {
      for (int bi : m->weight_layers[size_t(wl)].blocks) {
        const flyx_block& b = sd.blocks[bi];
        if (b.kind == FLYX_BLOCK_MOE && !packable_moe_checked) {
          packable_moe_checked = true;
          packable_moe_ok = page_experts(int(p), b.moe);
        }
        if (b.kind == FLYX_BLOCK_MOE && !packable_moe_ok) {
          sk.block_is_paged[size_t(bi)] = 0;  // e.g. bf16_rows MoE in tiny golden_test: bind fixed on GPU
        } else {
          sk.block_is_paged[size_t(bi)] = 1;
        }
      }
    }
  }
  // An MTP's routed experts that the manifest groups (the model's choice, flyx_mtp_block::expert_layer): the expert
  // layer past the target's, packed as a target layer's.  The MTP's layer part leaves their bytes out, so they have no
  // other home.  (No draft-only requantization reaches them: the model sets expert_layer only on MXFP4 experts, as few
  // bits as its types.)
  if (const int mb = mtp_routed_moe_block(sd); mb >= 0) {
    if (!page_experts(int(sk.phys_wls.size()), sd.blocks[mb].moe))
      throw std::logic_error("bind_skeleton: the MTP's routed experts (block " + std::to_string(mb) +
                             ") are an expert layer of the manifest but do not pack in expert groups");
    sk.drafter_expert_layer = int(sk.phys_wls.size());
    sk.drafter_expert_block = mb;
  }
  // Force EVERY in-model drafter block (MTP, KV-shared MTP, DFlash2, DSpine, DSpark, EAGLE-4 and all of their
  // layer/child/dedicated-IO blocks) into paged drafter_weights: zero silent fallback to fixed VRAM.
  const std::vector<char> mtp_parts = mtp_part_blocks_of(sd);
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    const int k = b.kind;
    if (mtp_parts[size_t(i)] || k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_DSPARK_LAYER ||
        k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DFLASH2_LAYER || k == FLYX_BLOCK_DSPINE ||
        k == FLYX_BLOCK_DSPINE_LAYER || k == FLYX_BLOCK_EAGLE4) {
      sk.block_is_paged[size_t(i)] = 1;
    } else if (k == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = b.kv_shared_mtp;
      sk.block_is_paged[size_t(i)] = 1;
      for (int j = 0; j < g.layers; ++j) {
        sk.block_is_paged[size_t(g.first_layer + 2 * j)] = 1;
        sk.block_is_paged[size_t(g.first_layer + 2 * j + 1)] = 1;
      }
      if (g.head >= 0 && g.head < sd.n_blocks && g.head != g.target_head) sk.block_is_paged[size_t(g.head)] = 1;
    }
  }
  auto is_drafter_kind = [](int k) {
    return k == FLYX_BLOCK_MTP || k == FLYX_BLOCK_KV_SHARED_MTP || k == FLYX_BLOCK_EAGLE4 ||
           k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DFLASH2_LAYER || k == FLYX_BLOCK_DSPINE ||
           k == FLYX_BLOCK_DSPINE_LAYER || k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_DSPARK_LAYER;
  };
  for (int i = 0; i < sd.n_blocks; ++i) {
    if ((sk.is_draft[size_t(i)] || is_drafter_kind(sd.blocks[i].kind)) && !sk.block_is_paged[size_t(i)]) {
      throw std::logic_error("bind_skeleton: drafter block " + std::to_string(i) + " (kind " +
                             std::to_string(sd.blocks[i].kind) +
                             ") is not covered by paged drafter_weights (all drafters must be objectified)");
    }
  }

  // Build metadata-only shaped blocks for every block so supported(), settle_rows(), lower(), and seq_size() work.
  shape_blocks(m, sd, sk.sm, sk.dq, sk.hc_dq, sk.is_mtp);
  auto* const sent_f = reinterpret_cast<float*>(const_cast<uint8_t*>(kShaped));
  auto* const sent_b = reinterpret_cast<bf16*>(const_cast<uint8_t*>(kShaped));
  auto fill_lin_w = [&](Lin& l, int w) {
    if (w >= 0 && !l.q && l.blk.empty()) l.w = sent_b;
  };
  auto fill_norm = [&](const flyx_norm& n) -> Norm {
    return n.w >= 0 ? Norm{sent_f, float(n.offset), float(n.eps)} : Norm{nullptr, float(n.offset), float(n.eps)};
  };
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    Block& blk = m->blocks[size_t(i)];
    if (auto* e = std::get_if<EmbedBlock>(&blk)) {
      e->has_norm = b.embed.has_norm != 0;
      if (e->has_norm) e->norm = fill_norm(b.embed.norm);
      if (b.embed.scale > 0.f) e->scale = b.embed.scale;
      const auto* tv = sd.weights[b.embed.table].t;
      if (m->opt.packed_blocks && tv && tv->ndim == 2 && blocks_supported(tv->dtype, int(tv->shape[1]))) {
        e->blk = block_mat(kShaped, reinterpret_cast<const uint16_t*>(kShaped), tv->dtype, e->vocab,
                           sd.weights[b.embed.table].activations);
      } else {
        e->table = sent_b;
      }
    } else if (auto* h = std::get_if<HeadBlock>(&blk)) {
      if (b.head.norm.w >= 0) h->norm = fill_norm(b.head.norm);
      if (!h->wb.data && !h->wn.q) h->w = sent_b;
    } else if (auto* a = std::get_if<AttnBlock>(&blk)) {
      const flyx_attn_block& x = b.attn;
      a->theta = x.theta;
      a->mrope_section[0] = x.mrope_section[0];
      a->mrope_section[1] = x.mrope_section[1];
      a->mrope_section[2] = x.mrope_section[2];
      a->mrope_interleaved = x.mrope_interleaved;
      a->yarn = RopeYaRN::from(x.yarn);
      a->scale = x.scale > 0.f ? x.scale : 1.f / std::sqrt(float(x.head_dim));
      if (x.rope_kind == FLYX_ROPE_PROPORTIONAL) a->rot = x.head_dim;
      else rope_register(a->theta, a->rot, a->yarn);
      if (x.v_norm) a->v_eps = float(x.k_norm.eps);
      if (!a->body_only) a->norm = fill_norm(x.norm);
      a->q_norm = fill_norm(x.q_norm);
      a->k_norm = fill_norm(x.k_norm);
      if (x.has_post_norm) a->post_norm = fill_norm(x.post_norm);
      if (x.q_b >= 0) a->qkv_b = sent_f;
      if (x.o_b >= 0) a->o_b = sent_f;
      fill_lin_w(a->w_in, x.q);
      fill_lin_w(a->w_out, x.o);
    } else if (auto* g = std::get_if<GdnBlock>(&blk)) {
      if (!g->body_only) g->norm = fill_norm(b.gdn.norm);
      g->gated = fill_norm(b.gdn.out_norm);
      fill_lin_w(g->w_in, b.gdn.qkv >= 0 ? b.gdn.qkv : b.gdn.q);
      fill_lin_w(g->w_out, b.gdn.out);
    } else if (auto* f = std::get_if<MlpBlock>(&blk)) {
      f->act = b.mlp.act;
      if (b.mlp.act == FLYX_MOE_RELU2) f->act_limit = b.mlp.act_limit;
      if (!f->body_only) f->norm = fill_norm(b.mlp.norm);
      if (b.mlp.has_post_norm) f->post_norm = fill_norm(b.mlp.post_norm);
      if (b.mlp.has_out_scale) f->out_scale = sent_f;
      fill_lin_w(f->w_gu, b.mlp.act == FLYX_MOE_RELU2 ? b.mlp.up : b.mlp.gate);
      fill_lin_w(f->w_down, b.mlp.down);
    } else if (auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const flyx_rel_attn_block& x = b.rel_attn;
      r->log_scale_floor = x.log_scale_floor;
      r->qk_clip = x.qk_clip;
      r->rel_clip = x.rel_clip;
      r->log_scale_alpha = x.log_scale_alpha;
      r->eps = x.eps;
      r->post_conv = x.post_conv >= 0 ? sent_f : nullptr;
      r->res_query = x.res_query >= 0 ? sent_f : nullptr;
      r->loop_msg_query = x.loop_msg_query >= 0 ? sent_f : nullptr;
      r->w_k = shape_lin(sd, m->opt, {x.k}); fill_lin_w(r->w_k, x.k);
      r->w_v = shape_lin(sd, m->opt, {x.v}); fill_lin_w(r->w_v, x.v);
      r->w_o = shape_lin(sd, m->opt, {x.o}); fill_lin_w(r->w_o, x.o);
      r->w_q = shape_lin(sd, m->opt, {x.q}); fill_lin_w(r->w_q, x.q);
    } else if (auto* f = std::get_if<MoeBlock>(&blk)) {
      const flyx_moe_block& x = b.moe;
      f->gating_sigmoid = x.gating != 0;
      f->norm_weights = x.norm_weights != 0;
      f->route_scale = x.route_scale;
      f->norm_eps = x.norm_eps;
      const bool oai = x.act == FLYX_MOE_SWIGLU_OAI;
      f->act = MoeAct{x.act, oai ? x.act_alpha : x.situ_beta, oai ? x.act_limit : x.situ_linear_beta, nullptr};
      if (x.act == FLYX_MOE_RELU2) f->act = MoeAct{x.act, 0.f, x.act_limit, nullptr};  // relu2's limit, as moe()
      if (x.post_conv >= 0) f->post_conv = sent_f;
      if (x.res_query >= 0) f->res_query = sent_f;
      if (x.has_post_norm) f->post_norm = fill_norm(x.post_norm);
      if (x.has_out_norm) f->out_norm = fill_norm(x.out_norm);
      f->router = shape_lin(sd, m->opt, {x.router}); fill_lin_w(f->router, x.router);
      f->router_bias_on_logits = x.router_bias_on_logits != 0;
      if (x.latent > 0) {
        fill_lin_w(f->latent_down, x.latent_down);
        fill_lin_w(f->latent_up, x.latent_up);
        f->latent_norm = fill_norm(x.latent_norm);
      }
      if (x.has_shared) {
        fill_lin_w(f->shared_gu, x.shared_gate >= 0 ? x.shared_gate : x.shared_up);
        fill_lin_w(f->shared_down, x.shared_down);
      }
      // Attach described_experts for packable target layers and the MTP's paged experts.
      if (i == sk.drafter_expert_block) f->described_experts = sk.expert_layers.at(sk.drafter_expert_layer);
      for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
        auto it = sk.expert_layers.find(int(p));
        if (it == sk.expert_layers.end()) continue;
        for (int wl : sk.phys_wls[p]) {
          for (int wbi : m->weight_layers[size_t(wl)].blocks) {
            if (wbi == i) {
              f->described_experts = it->second;
              break;
            }
          }
        }
      }
    } else if (auto* t = std::get_if<MtpBlock>(&blk)) {
      t->norm_emb = fill_norm(b.mtp.norm_emb);
      t->norm_hidden = fill_norm(b.mtp.norm_hidden);
      t->norm = fill_norm(b.mtp.norm);
      if (t->has_side) t->side_norm = fill_norm(b.mtp.side_norm);
      fill_lin_w(t->fc, b.mtp.fc);
    } else if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      if (b.kind == FLYX_BLOCK_DFLASH2) {
        df->theta = b.dflash2.theta;
        df->softcap = b.dflash2.softcap;
        df->softcap_mode = b.dflash2.softcap_mode;
        rope_register(df->theta, df->hd);
        if (b.dflash2.sel_rank > 0 && b.dflash2.sel_hid < 0) df->unit_hid = sent_f;
        if (b.dflash2.sel_rank > 0) {
          if (b.dflash2.sel_pred >= 0) df->sel_pred = sent_b;
          if (b.dflash2.sel_succ >= 0) df->sel_succ = sent_b;
        }
        fill_lin_w(df->fc, b.dflash2.fc);
        fill_lin_w(df->sel_hid, b.dflash2.sel_hid);
      } else {
        df->theta = b.dspine.theta;
        rope_register(df->theta, df->hd);
        fill_lin_w(df->fc, b.dspine.fc);
        df->dspine.codebook = sent_b;
        df->dspine.packed = Lin{sent_b};
        df->dspine.pv = Lin{sent_b};
        df->dspine.gate_bias = sent_f;
        df->dspine.write_t = Lin{sent_b};
      }
      fill_lin_w(df->ctx, b.kind == FLYX_BLOCK_DFLASH2 ? b.dflash2.fc : b.dspine.fc);
    } else if (auto* dl = std::get_if<DFlashLayer>(&blk)) {
      if (b.kind == FLYX_BLOCK_DFLASH2_LAYER) {
        fill_lin_w(dl->w_qkv, b.dflash2_layer.q);
        fill_lin_w(dl->w_o, b.dflash2_layer.o);
        fill_lin_w(dl->w_gu, b.dflash2_layer.gate);
        fill_lin_w(dl->w_down, b.dflash2_layer.down);
      } else if (b.kind == FLYX_BLOCK_DSPINE_LAYER) {
        fill_lin_w(dl->w_qkv, b.dspine_layer.q);
        fill_lin_w(dl->w_o, b.dspine_layer.o);
        fill_lin_w(dl->w_gu, b.dspine_layer.gate);
        fill_lin_w(dl->w_down, b.dspine_layer.down);
        dl->read = Lin{sent_b};
        dl->write = Lin{sent_b};
      }
    } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
      ds->theta = b.dspark.theta;
      ds->softcap = b.dspark.softcap;
      rope_register(ds->theta, ds->hd);
      fill_lin_w(ds->markov_w2, b.dspark.markov_w2);
    } else if (auto* dsl = std::get_if<DSparkLayer>(&blk)) {
      fill_lin_w(dsl->w_qkv, b.dspark_layer.q);
      fill_lin_w(dsl->w_o, b.dspark_layer.o);
      fill_lin_w(dsl->w_ctx_kv, b.dspark_layer.k_ctx);
      fill_lin_w(dsl->w_gu, b.dspark_layer.gate);
      fill_lin_w(dsl->w_down, b.dspark_layer.down);
    } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
      const auto& eb = b.eagle4;
      e->attn.theta = eb.theta;
      e->attn.rot = eb.head_dim;
      rope_register(e->attn.theta, e->attn.rot);
      for (int t = 0; t < eb.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) e->fc_norm[t] = fill_norm(eb.fc_norm[t]);
      e->in_norm = fill_norm(eb.in_norm);
      e->hidden_norm = fill_norm(eb.hidden_norm);
      e->norm = fill_norm(eb.norm);
      e->mlp.norm = fill_norm(eb.post_norm);
      fill_lin_w(e->fc, eb.fc);
      fill_lin_w(e->attn.w_in, eb.q);
      fill_lin_w(e->attn.w_out, eb.o);
      fill_lin_w(e->mlp.w_gu, eb.gate);
      fill_lin_w(e->mlp.w_down, eb.down);
      fill_lin_w(e->cand_down, eb.cand_down);
      fill_lin_w(e->cand_up, eb.cand_up);
      e->head = sent_b;
    } else if (auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      const auto& gb = b.kv_shared_mtp;
      fill_lin_w(g->pre_proj, gb.pre_proj);
      fill_lin_w(g->post_proj, gb.post_proj);
      if (gb.centroids >= 0) {
        g->centroids = shape_lin(sd, m->opt, {gb.centroids});
        fill_lin_w(g->centroids, gb.centroids);
        g->token_order = reinterpret_cast<int*>(const_cast<uint8_t*>(kShaped));
      }
    }
  }

  // Initialize GGML block lookup tables before any graph capture if needed.
  if (m->opt.packed_blocks || nvfp4_rounds_of(m->opt.kernels) == kNvfp4RoundsQ8) blocks_init();

  // Assign disjoint per-row tap offsets (weight_pack.cpp assigns them again after it binds the paged drafters).
  assign_feature_taps(m->blocks, m->hidden);

  // Record active_draft_weights from shaped drafter linears: the first drafter the model holds of KV-shared MTP,
  // EAGLE-4, DFlash2 or DSpine, DSpark, MTP (a model drafts with one of them beside an MTP layer).
  const ModelDrafters& dr = m->drafters;
  const int active_draft = dr.has(DrafterKind::kKvSharedMtp) ? dr.block_of(DrafterKind::kKvSharedMtp)
                           : dr.has(DrafterKind::kEagle4)    ? dr.block_of(DrafterKind::kEagle4)
                           : dr.dflash_block() >= 0          ? dr.dflash_block()
                           : dr.has(DrafterKind::kDSpark)    ? dr.block_of(DrafterKind::kDSpark)
                                                             : dr.block_of(DrafterKind::kMtp);
  if (active_draft >= 0) m->active_draft_weights = held_precision(drafter_lins(m, active_draft));

  // Bind fixed (non-paged) weights and stores immediately so free VRAM is exact before solving plan_0.
  WeightLoader L(m, sd);
  struct PackingGuard {
    flyx_bmodel* m;
    ~PackingGuard() { m->packing = false; }
  } packing_guard{m};
  m->packing = true;

  // Allocate AdapterCarve if any block has LoRA adapters.
  auto carve_sp = std::make_shared<AdapterCarve>();
  auto size_block_lora = [&](const flyx_lora* l, int n, const int* in, const int* out, const AdapterOrder& order = {}) {
    if (!any_lora(l, n)) return;
    if (interfaces::adapter_sizing::block_is_packed(sd, l, n)) {
      const PackedBlockPieces pp = block_adapters_packed(L, l, n, in, out, order);
      carve_sp->size_packed(L, pp.a_in4);
      carve_sp->size_packed(L, pp.a_in8);
      carve_sp->size_packed(L, pp.a_out4);
      carve_sp->size_packed(L, pp.a_out8);
      for (int j = 0; j < n; ++j) {
        carve_sp->size_packed(L, pp.b4[j]);
        carve_sp->size_packed(L, pp.b8[j]);
      }
    } else {
      for (const auto& p : block_adapters(L, l, n, in, out, order)) carve_sp->size(p);
    }
  };
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    int in[kRelLoras], out[kRelLoras];
    if (b.kind == FLYX_BLOCK_ATTN) {
      flyx_lora attn_l[5];
      const int attn_n = attn_adapters_spec(b.attn, attn_l, in, out);
      size_block_lora(attn_l, attn_n, in, out, attn_adapter_order(b.attn));
    }
    if (b.kind == FLYX_BLOCK_MLP) mlp_dims(b.mlp, in, out), size_block_lora(b.mlp.lora, 3, in, out);
    if (b.kind == FLYX_BLOCK_GDN)
      gdn_dims(b.gdn, in, out), size_block_lora(b.gdn.lora, 5, in, out, gdn_adapter_order(b.gdn));
    if (b.kind == FLYX_BLOCK_REL_ATTN)
      rel_dims(b.rel_attn, in, out), size_block_lora(rel_lora_order(b.rel_attn).data(), kRelLoras, in, out);
    if (b.kind == FLYX_BLOCK_MOE) {
      expect(!interfaces::adapter_sizing::block_is_packed(sd, b.moe.lora, 3),
             "packed LoRA adapters are not supported on sparse MoE expert blocks");
      for (const auto& p : moe_adapters(b.moe)) carve_sp->size(p);
    }
    if (b.kind == FLYX_BLOCK_HEAD) {
      in[0] = b.head.hidden, out[0] = b.head.vocab;
      size_block_lora(&b.head.lora, 1, in, out);
    }
  }
  if (carve_sp->left) {
    carve_sp->next = m->alloc<uint8_t>(carve_sp->left);
    sk.adapter_carve = carve_sp;
  }

  // 1. PLE fixed stores (table on GPU/pinned/disk + small hash constants on GPU).
  for (int i = 0; i < sd.n_blocks; ++i) {
    if (sd.blocks[i].kind != FLYX_BLOCK_PLE) continue;
    const flyx_ple_block& pb = sd.blocks[i].ple;
    auto& p = std::get<PleBlock>(m->blocks[size_t(i)]);
    p.dims = pb;
    p.state = state_of(sk.sm.sconv, pb.state, "PLE");
    const auto& t = *L.t(pb.table);
    p.dtype = t.dtype;
    p.scale = t.dtype == FLYX_DT_F8E4M3 ? float(L.scale_of(pb.table)) : 1.f;
    p.stride = size_t(t.nbytes / std::max<int64_t>(1, t.shape[0]));
    auto upload = [&](const uint64_t* src, int count) {
      auto* dst = m->alloc<uint64_t>(size_t(count));
      L.upload_staged(dst, src, size_t(count) * sizeof(uint64_t));
      return dst;
    };
    p.host_multipliers.assign(pb.multipliers, pb.multipliers + pb.ngram);
    p.host_offsets.assign(pb.offsets, pb.offsets + p.heads());
    p.host_moduli.assign(pb.moduli, pb.moduli + p.heads());
    p.dims.multipliers = upload(pb.multipliers, pb.ngram);
    p.dims.moduli = upload(pb.moduli, p.heads());
    p.dims.offsets = upload(pb.offsets, p.heads());
    p.table = nullptr;
    p.store.reset();
    if (m->ple_placement == FLYX_PLE_GPU) {
      auto* data = m->alloc<uint8_t>(t.nbytes);
      L.upload_staged(data, t.data, t.nbytes);
      p.table = data;
    } else {
      int placement = m->ple_placement;
      if (placement == FLYX_PLE_HOST) {
        const uint64_t pinned_room = ple_pinned_room(query_pinned_budget(m->opt), 0, 0);
        if (t.nbytes <= pinned_room && ensure_commit_headroom(size_t(t.nbytes))) {
          void* host = nullptr;
          if (cuda_alloc_pinned(&host, t.nbytes, cudaHostAllocMapped) == cudaSuccess) {
            m->host_allocs.push_back(host);
            void* mapped = nullptr;
            CK(cudaHostGetDevicePointer(&mapped, host, 0));
            std::memcpy(host, t.data, t.nbytes);
            p.table = static_cast<uint8_t*>(mapped);
            m->host_bytes += t.nbytes;
            m->pinned_bytes += t.nbytes;
          } else {
            cudaGetLastError();
          }
        }
      }
      if (!p.table) {
        if ((placement == FLYX_PLE_HOST || placement == FLYX_PLE_AUTO) && m->ple_auto)
          placement = interfaces::host_ple_placement(t.nbytes, t.read_at != nullptr, UINT64_MAX, m->ple_hot_bytes, 0);
        const backends::PackedRows::Options io = ple_io_options(pb, p.stride, t.read_batch != nullptr, m->opt);
        p.store = std::make_shared<backends::PackedRows>(t, placement, m->ple_hot_bytes, 0, io);
        m->ple_stores.push_back(p.store);
        m->host_bytes += p.store->storage_bytes();
      }
      if (m->verbose) {
        const char* where = p.table                          ? "pinned host memory, its rows read in place"
                            : !p.store->is_disk_backed()     ? "a pageable copy in host memory"
                            : p.store->cache_capacity_rows() ? "its file, rows read on demand through a row cache"
                                                             : "its file, rows read on demand";
        std::fprintf(stderr, "flyx-cuda: n-gram table %.2f GB in %s (%.2f GB of host memory)\n",
                     double(t.nbytes) / 1e9, where, double(p.table ? t.nbytes : p.store->storage_bytes()) / 1e9);
      }
    }
  }

  // 2. Non-paged fixed blocks (MTP MoE, Vision*, DSpine, EAGLE4, KV_SHARED_MTP, PerLayerInput, non-packable MoE).
  for (int i = 0; i < sd.n_blocks; ++i) {
    if (sk.block_is_paged[size_t(i)]) continue;
    const flyx_block& b = sd.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_MOE: {
        put_block(m, i, moe(L, b.moe, sk.sm, *carve_sp, sd));
        break;
      }
      case FLYX_BLOCK_VISION_STEM: put_block(m, i, vision_stem(L, b.vision_stem)); break;
      case FLYX_BLOCK_VIT_ATTN: put_block(m, i, vit_attn(L, b.vit_attn)); break;
      case FLYX_BLOCK_VIT_MLP: put_block(m, i, vit_mlp(L, b.vit_mlp)); break;
      case FLYX_BLOCK_VISION_MERGE: put_block(m, i, vision_merge(L, b.vision_merge)); break;
      case FLYX_BLOCK_PER_LAYER_INPUT: {
        const auto& q = b.per_layer_input;
        PerLayerInputBlock p;
        p.layers = q.layers;
        p.dim = q.dim;
        p.table.hidden = q.layers * q.dim;
        p.table.vocab = q.vocab;
        place_token_table(L, sd, q.table, p.table, "the per-layer input table");
        p.w_proj = L.lin(q.proj);
        p.norm = norm(L, q.norm);
        p.table_scale = q.table_scale;
        p.proj_scale = q.proj_scale;
        p.mix = q.mix;
        put_block(m, i, std::move(p));
        break;
      }
      default:
        // Any remaining non-paged block (e.g. non-paged ATTN/MLP/HC of an unpaged MTP, DSpine's and EAGLE-4's blocks)
        // bound directly.
        m->blocks[size_t(i)] = bind_single_block(L, sd, i, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(i)] != 0,
                                                 nullptr, nullptr, -1, nullptr);
        break;
    }
    L.trim_read();
  }

  // 3. Unowned 1D [hidden] vectors referenced by FLYX_NODE_RES_MIX (e.g. Inkling-2 output_res_query).
  {
    const std::vector<char> owned = block_owned_weights(sd);
    for (int w = 0; w < sd.n_weights; ++w) {
      const flyx_tensor_view* v = sd.weights[w].t;
      if (v && v->ndim == 1 && v->shape[0] == sd.hidden && WeightLoader::numbers(v) && !L.asked(w) &&
          !owned[size_t(w)])
        m->vec_weights[w] = L.vec(w);
    }
  }

  m->vision_disk.flush_clean();
  m->packing = false;
  L.finish();

  if (any_moe_block) {
    m->cpu_execution = std::make_unique<CpuExecution>();
    paged::size_cpu_mailbox(m);
    describe_skeleton_profile(m, d, sk);
  }
  m->layer_major_model_refusal = layer_major_refusal(sd);
  m->skeleton = std::move(sk_ptr);
}

int resolve_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram,
                          uint64_t* resident_bytes, std::vector<char>* vision_weights) {
  enum class Linear { none, native_packed, convert, convert_exact };
  std::vector<char> is_vis(size_t(desc.n_weights), 0);
  std::vector<Linear> linear(size_t(desc.n_weights), Linear::none);
  uint64_t padded_bias = 0;
  auto mv = [&](int w) {
    if (w >= 0 && w < desc.n_weights) is_vis[size_t(w)] = 1;
  };
  // exact: held as vision_quant=exact holds it whatever the option (flyx_vision_merge_block::exact_weights)
  auto ml = [&](std::initializer_list<int> ws, bool exact = false) {
    // vision_lin_stack keeps file blocks only when every member of the stack is packable.
    const bool packed = opt.packed_blocks && std::all_of(ws.begin(), ws.end(), [&](int w) {
      const auto* t = w >= 0 && w < desc.n_weights ? desc.weights[w].t : nullptr;
      return t && t->ndim == 2 && blocks_supported(t->dtype, int(t->shape[1]));
    });
    for (int w : ws) {
      if (w < 0 || w >= desc.n_weights) continue;
      mv(w);
      linear[size_t(w)] = packed ? Linear::native_packed : exact ? Linear::convert_exact : Linear::convert;
    }
  };
  auto mn = [&](const flyx_vnorm& n) { mv(n.w), mv(n.b); };
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_VISION_STEM) {
      mv(b.vision_stem.patch_w), mv(b.vision_stem.patch_w2), mv(b.vision_stem.patch_b), mv(b.vision_stem.pos_w),
          mv(b.vision_stem.cls_token);
      if (b.vision_stem.cls_token >= 0) mv(b.vision_stem.cls_position);
      mn(b.vision_stem.pre_norm);
    } else if (b.kind == FLYX_BLOCK_VIT_ATTN) {
      // Separate Q/K/V biases are uploaded as one vector, with missing lanes zero-filled.
      if (b.vit_attn.qkv < 0) {
        ml({b.vit_attn.q, b.vit_attn.k, b.vit_attn.v});
        const int biases = int(b.vit_attn.q_b >= 0) + int(b.vit_attn.k_b >= 0) + int(b.vit_attn.v_b >= 0);
        if (biases) padded_bias += uint64_t(3 - biases) * b.vit_attn.n_heads * b.vit_attn.head_dim * sizeof(float);
      } else {
        ml({b.vit_attn.qkv});
      }
      mn(b.vit_attn.norm), mn(b.vit_attn.q_norm), mn(b.vit_attn.k_norm);
      ml({b.vit_attn.o});
      mv(b.vit_attn.qkv_b), mv(b.vit_attn.q_b), mv(b.vit_attn.k_b), mv(b.vit_attn.v_b), mv(b.vit_attn.o_b),
          mv(b.vit_attn.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VIT_MLP) {
      mn(b.vit_mlp.norm);
      ml({b.vit_mlp.fc1}), ml({b.vit_mlp.gate}), ml({b.vit_mlp.fc2});
      mv(b.vit_mlp.fc1_b), mv(b.vit_mlp.gate_b), mv(b.vit_mlp.fc2_b), mv(b.vit_mlp.layer_scale);
    } else if (b.kind == FLYX_BLOCK_VISION_MERGE) {
      mn(b.vision_merge.norm);
      const bool exact = b.vision_merge.exact_weights != 0;
      ml({b.vision_merge.fc1}, exact), ml({b.vision_merge.fc2}, exact);
      mv(b.vision_merge.fc1_b), mv(b.vision_merge.fc2_b);
      if (b.vision_merge.fc2_out > 0)
        ml({b.vision_merge.fc3}, exact), mv(b.vision_merge.fc3_b), mn(b.vision_merge.out_norm);
    }
  }
  uint64_t llm = 0, vis = padded_bias;
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_tensor_view* t = desc.weights[i].t;
    if (!t) continue;
    if (!is_vis[size_t(i)]) {
      llm += t->nbytes;
      continue;
    }
    uint64_t nb = WeightLoader::numel(t) * sizeof(float);  // stem, biases and norms are uploaded as float
    if (linear[size_t(i)] != Linear::none && t->ndim == 2) {
      const size_t rows = size_t(t->shape[0]), cols = size_t(t->shape[1]);
      if (linear[size_t(i)] == Linear::native_packed) {
        const auto lo = blocks_layout(t->dtype);
        nb = rows * (cols / lo.values) * (lo.stride + lo.scales * sizeof(uint16_t));
      } else if (t->dtype == FLYX_DT_NVFP4 || t->dtype == FLYX_DT_GGML_NVFP4) {
        nb = rows * (cols / 2 + cols / 16 + sizeof(float));
      } else if (linear[size_t(i)] == Linear::convert_exact) {
        nb = rows * cols * sizeof(uint16_t);
      } else if (opt.vision_quant == FLYX_VISION_QUANT_Q8) {
        nb = VisionQuantLayout::q8(rows, cols).bytes();
      } else if (opt.vision_quant == FLYX_VISION_QUANT_NVFP4) {
        nb = VisionQuantLayout::nvfp4(rows, cols).bytes();
      } else {
        nb = rows * cols * sizeof(uint16_t);
      }
    }
    vis += nb;
  }
  if (vision_weights) *vision_weights = std::move(is_vis);
  int placement = opt.vision;
  if (placement == FLYX_VISION_DEV_AUTO) {
    const bool roomy = free_vram >= llm && free_vram - llm >= vis &&
                       free_vram - llm - vis >= uint64_t(8) * 1000000000;
    placement = vis && roomy ? FLYX_VISION_DEV_GPU : FLYX_VISION_DEV_DISK;
  }
  if (resident_bytes) *resident_bytes = placement == FLYX_VISION_DEV_GPU ? vis : 0;
  return placement;
}

// The host bytes a position of the target's QSA layers takes (backend.h): K's and V's rows in the store
// qsa_host_store resolves to, and an 8-bit cache's scales, for each KV state a QSA attention block reads.
int qsa_host_bytes_per_position(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t* out_bytes) try {
  if (!desc || !out_bytes) return fail("qsa_host_bytes_per_position: null argument");
  *out_bytes = 0;
  BackendOptions bo{};
  std::string err;
  if (!resolve_options(opts ? opts->options : nullptr, &bo, &err)) return fail("options: " + err);
  if (bo.qsa_host == 0) return 0;
  std::vector<char> qsa_kv(size_t(std::max(0, desc->n_states)), 0);
  // The caches attention() keeps binary16 under --kv fp8: an attention block's window's (its per-head kernel's).
  std::vector<char> window16(size_t(std::max(0, desc->n_states)), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind != FLYX_BLOCK_ATTN || b.attn.kv < 0 || b.attn.kv >= desc->n_states) continue;
    // (a DSA layer's K/V stays on the device: state.cpp's qsa_shape)
    if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_QSA && b.attn.group_size > 0 &&
        b.attn.token_budget > 0)
      qsa_kv[size_t(b.attn.kv)] = 1;
    if (b.attn.window > 0) window16[size_t(b.attn.kv)] = 1;
  }
  const int32_t kv_fmt = opts ? opts->kv_format : 0;
  if (kv_fmt < 0 || kv_fmt > int32_t(kv_storage::KvFormat::nvfp4))
    return fail("qsa_host_bytes_per_position: unknown kv_format " + std::to_string(kv_fmt));
  const auto req_fmt = static_cast<kv_storage::KvFormat>(kv_fmt);
  uint64_t bytes = 0;
  for (int i = 0; i < desc->n_states; ++i) {
    const flyx_state& state = desc->states[i];
    if (state.kind != FLYX_STATE_KV || state.draft || !qsa_kv[size_t(i)]) continue;
    const kv_storage::KvFormat fmt =
        (req_fmt != kv_storage::KvFormat::binary16 && state.layers == 1 && !window16[size_t(i)])
            ? req_fmt
            : kv_storage::KvFormat::binary16;
    if (fmt == kv_storage::KvFormat::nvfp4 && bo.qsa_host_store != kQsaStoreAuto &&
        bo.qsa_host_store != kQsaStoreExact)
      return fail("qsa_host_store other than auto/exact is not supported with --kv nvfp4 "
                  "(NVFP4 K/V is already 4-bit packed in host memory)");
    const int mode = qsa_store_resolve(bo.qsa_host_store, state.head_dim, fmt);
    const uint64_t k_row = uint64_t(qsa_host_k_row(mode, state.n_kv, state.head_dim, fmt));
    const uint64_t v_row = uint64_t(qsa_host_v_row(mode, state.n_kv, state.head_dim, fmt));
    const uint64_t sc = fmt != kv_storage::KvFormat::binary16 ? 2ull * uint64_t(state.n_kv) * sizeof(float) : 0;
    bytes += uint64_t(std::max(1, state.layers)) * (k_row + v_row + sc);
  }
  *out_bytes = bytes;
  return 0;
} catch (const std::exception& error) {
  return fail_exception(error, "qsa_host_bytes_per_position: ");
}


}  // namespace flyx::cuda
