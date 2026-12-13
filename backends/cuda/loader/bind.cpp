// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The binder: the description's tables (backend_abi.h) -> blocks and the
// state table (blocks.h), one block for each of the description's, with the
// weights uploaded as the kernels want them: projections that share an input
// stacked (q|k|v, gate|up, the GDN in-projection, every DFlash2 layer's
// context k|v, DV's adapters on one input), norms as float.  Knows block
// kinds, not models.
#include "backends/common/target_stacks.h"
#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/load_layout.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "core/interfaces/adapter_sizing.h"
#include "ops/dtype/ref.h"
#include "ops/rope/ref.h"
#include "ops/sampling/sampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>

namespace flyx::cuda {
namespace {

Norm norm(WeightLoader& L, const flyx_norm& n) { return {L.vec(n.w), float(n.offset), float(n.eps)}; }
// An attention block's q or k norm: none (weight -1, Norm::w null) where the block names none.
Norm head_norm(WeightLoader& L, const flyx_norm& n) { return n.w < 0 ? Norm{} : norm(L, n); }

void expect(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

// The readers a PLE store off the device may grow to: every page one decode round's rows can miss read at once
// (ple_io_depth=N: at most N, for measurement).  Each holds a page of host memory (PackedRows::storage_bytes), which
// the load and its estimate both count.
size_t ple_io_depth(const flyx_ple_block& ple, size_t stride, const BackendOptions& opt) {
  if (opt.ple_io_depth > 0) return size_t(opt.ple_io_depth);
  const size_t pages_per_row = (stride + backends::PackedRows::kPageSize - 1) / backends::PackedRows::kPageSize + 1;
  return size_t(FLYX_MAX_ROWS) * size_t((ple.ngram - 1) * ple.heads_per_order) * pages_per_row;
}

// Whether cold experts on the CPU make the tokens depend on the split: always, now that the GPU-bits reproduction
// kernels are gone in Gate 4 (the CPU path always uses its own arithmetic). expert_split_strict is a deprecated
// no-op (it used to restore the report before q8x); the load says so whatever -v, once a process for each reason.
bool cpu_path_moves_tokens(const flyx_model_desc& d, const BackendOptions& bo, const LoadLayout& plan) {
  (void)d;
  (void)bo;
  (void)plan;
  return true;
}

// Cold experts on the CPU compute with its own arithmetic, so the tokens depend on the split (mapped experts give
// every split the same): the load says so whatever -v, once a process for each reason.
void say_cpu_path(const std::string& why) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lock(mu);
  if (!said.insert(why).second) return;
  std::fprintf(stderr, "flyx-cuda: cold experts on the CPU path, its arithmetic: the tokens depend on the split (%s)\n",
               why.empty() ? "mapped expert pages unavailable" : why.c_str());
}

// MoE layers kept whole: every expert on the device (LoadLayout::kept_whole), `layers` of them for `refusal`
// (cpu_refusal: what the CPU path's kernels do not compute).
void say_kept_whole(int layers, const std::string& refusal, const std::string& why) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lock(mu);
  if (!said.insert(std::to_string(layers) + refusal + why).second) return;
  std::fprintf(stderr,
               "flyx-cuda: %d MoE layers keep every expert on the GPU (%s): their cold experts take mapped expert "
               "pages only, the CPU path's kernels computing a stored gate|up, or gate and up run apart, of SiTU or "
               "SwiGLU with no expert bias, on its format's or 8-bit inputs (%s)\n",
               layers, refusal.c_str(), why.empty() ? "mapped expert pages unavailable" : why.c_str());
}

// What a load keeps whole on the GPU where its split asked for less, no offload path taking it (LoadLayout::
// resident_only_why, ::stream_refusal): said whatever -v, as the two above, once a process for each text.
void say_whole(const std::string& text) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lock(mu);
  if (said.insert(text).second) std::fprintf(stderr, "flyx-cuda: %s\n", text.c_str());
}

// StateMap is declared in loader.h.

StateMap bind_states(flyx_bmodel* m, const flyx_model_desc& d) {
  StateMap sm;
  // The caches block drafters keep their context in (DFlash2's, DSpine's): their kernels write and read binary16, one
  // layer or more.
  std::vector<bool> dflash_kv(size_t(std::max(d.n_states, 0)), false);
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    // EAGLE-4's too: its draft steps attend over a window (attention's per-head kernel reads binary16)
    const int kv = blk.kind == FLYX_BLOCK_DFLASH2  ? blk.dflash2.kv
                   : blk.kind == FLYX_BLOCK_DSPINE ? blk.dspine.kv
                   : blk.kind == FLYX_BLOCK_EAGLE4 ? blk.eagle4.kv
                                                   : -1;
    if (kv >= 0 && kv < d.n_states) dflash_kv[size_t(kv)] = true;
  }
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& s = d.states[i];
    sm.kv.push_back(-1);
    sm.index.push_back(-1);
    sm.gdn.push_back(-1);
    sm.sconv.push_back(-1);
    sm.ring.push_back(false);
    sm.canvas.push_back(false);
    switch (s.kind) {
      case FLYX_STATE_KV:
        sm.kv.back() = int(m->states.kv.size());
        // FP8 for the target's caches and the MTP layer's beside them (only drafting reads it, so its
        // rounding moves how many drafts are accepted, never the output); a stacked drafter's, and a block
        // drafter's of any number of layers, stay binary16.
        m->states.kv.push_back({s.layers, s.n_kv, s.head_dim,
                                m->kv_fp8 && s.layers == 1 && !(s.draft && m->opt.draft_kv16) && !dflash_kv[size_t(i)],
                                s.draft != 0, s.window});
        break;
      case FLYX_STATE_INDEXER:
        expect(s.head_dim > 0 && s.head_dim <= 256, "indexer key width");
        sm.index.back() = int(m->states.index.size());
        m->states.index.push_back({s.head_dim, 0});
        break;
      case FLYX_STATE_GDN:
        sm.gdn.back() = int(m->states.gdn.size());
        m->states.gdn.push_back({s.nk, s.nv, s.dk, s.dv, s.conv, s.head_order == FLYX_GDN_HEADS_TILED});
        break;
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
      case FLYX_STATE_CANVAS:  // DV's: a sequence keeps one once DV's rounds run here (docs/design/dv.md)
        expect(s.slots >= 2 && s.width == d.hidden && s.topk == 16 && s.rank >= 1, "a DV canvas of these sizes");
        sm.canvas.back() = true;
        break;
      default: throw std::runtime_error("state kind " + std::to_string(s.kind) + ": not implemented by this backend");
    }
  }
  return sm;
}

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

AdapterPiece weights_piece(const WeightLoader& L, const std::vector<int>& ws) {
  AdapterPiece p;
  for (int w : ws) p.push_back({w, WeightLoader::numel(L.t(w)), {}, {}});
  return p;
}

// A DV layer's adapters as uploaded, in order: the a's that read one input stacked (q|k|v, gate|up), then each b.
std::vector<AdapterPiece> dv_adapters(const WeightLoader& L, const flyx_dv_layer_block& b) {
  const flyx_lora* a = b.lora;
  std::vector<AdapterPiece> pieces;
  for (const std::vector<int>& ws : std::vector<std::vector<int>>{
           {a[FLYX_LIN_Q].a, a[FLYX_LIN_K].a, a[FLYX_LIN_V].a},
           {a[FLYX_LIN_O].a},
           {a[FLYX_LIN_GATE].a, a[FLYX_LIN_UP].a},
           {a[FLYX_LIN_DOWN].a},
           {a[FLYX_LIN_Q].b}, {a[FLYX_LIN_K].b}, {a[FLYX_LIN_V].b}, {a[FLYX_LIN_O].b},
           {a[FLYX_LIN_GATE].b}, {a[FLYX_LIN_UP].b}, {a[FLYX_LIN_DOWN].b}})
    pieces.push_back(weights_piece(L, ws));
  return pieces;
}

// A block's adapted rank: its linears' with an adapter, one rank and scale (0: none on any), the scale to *scale.
int block_rank(const flyx_lora* l, int n, float* scale_out = nullptr) {
  int rank = 0;
  float scale = 0.f;
  for (int i = 0; i < n; ++i) {
    expect(l[i].rank >= 0, "an adapter of a negative rank");
    if (l[i].rank == 0) continue;  // none on this linear (a block built zeroed has none on any)
    if (!rank) rank = l[i].rank, scale = l[i].scale;
    expect(l[i].rank == rank && l[i].scale == scale, "a block's adapters of ranks or scales apart");
  }
  if (scale_out && rank) *scale_out = scale;
  return rank;
}

// The inputs and outputs of an attention block's q, k, v, o and of an MLP block's gate, up, down.
void attn_dims(const flyx_attn_block& b, int in[4], int out[4]) {
  const int q = b.n_heads * b.head_dim, kv = b.n_kv * b.head_dim, qg = b.gate != FLYX_GATE_NONE ? 2 * q : q;
  const int i[4] = {b.hidden, b.hidden, b.hidden, q}, o[4] = {qg, kv, kv, b.hidden};
  std::copy(i, i + 4, in);
  std::copy(o, o + 4, out);
}
// A gated delta net's qkv, z, b, a and out.
void gdn_dims(const flyx_gdn_block& b, int in[5], int out[5]) {
  const int v = b.nv * b.dv, C = 2 * b.nk * b.dk + v;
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

// An adapter's rank as uploaded: its stored rank's up to a multiple of 8 (the second GEMM's K: gemm() takes those),
// the a's rows past it and the b's columns zeros, so that B(Ax) is the same (r 1, 3 and 4 are on the Hub).
int padded_rank(int rank) { return interfaces::adapter_sizing::padded_rank(rank); }

// A target block's own adapters as uploaded (ABI 43; n linears, the last one's input its own): the a's of the n - 1
// linears that read the block's input stacked, the last one's a, then each b, of the padded rank; a linear without an
// adapter in an adapted block as zeros of its shape (in[i] inputs, out[i] outputs).  None on any linear: nothing.
std::vector<AdapterPiece> block_adapters(const WeightLoader& L, const flyx_lora* l, int n, const int* in,
                                         const int* out, const AdapterOrder& order = {}) {
  const int stored = block_rank(l, n);
  if (!stored) return {};
  const size_t rank = size_t(padded_rank(stored)), more = rank - size_t(stored);
  auto part = [&](int i, bool a) {
    AdapterPiece p;
    // None on this linear: rank 0 (a block built zeroed leaves a and b at 0, weight 0, which is no adapter's).
    const int w = l[i].rank <= 0 ? -1 : a ? l[i].a : l[i].b;
    if (w < 0) return AdapterPiece{AdapterPart{-1, rank * size_t(a ? in[i] : out[i])}};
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

// Every adapter in one allocation, carved in order (each piece on 256 bytes, as cudaMalloc places them): past 1 MiB,
// Windows' driver gives an allocation whole 2 MiB, and DV's adapters of rank 256 are 1.1 to 2.3 MiB each (MiniCPM5-1B:
// one allocation each took 190 MiB more than their 0.37 GB, which memory() never counted); a V-LoRA's of rank 64 are
// 264 pieces of 32 KiB to 0.6 MiB.
// A piece of the same weights (the blocks of a looped layer's visits share their physical layer's adapters) is
// uploaded once: the first take's.
struct AdapterCarve {
  bf16* next = nullptr;
  size_t left = 0;  // elements
  static size_t piece(const AdapterPiece& parts) {
    size_t n = 0;
    for (const AdapterPart& p : parts) n += p.n;
    return (n + 127) / 128 * 128;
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
  std::set<Key> sized;
  std::map<Key, bf16*> taken;
  void size(const AdapterPiece& parts) {
    if (const Key k = key(parts); k.empty() || sized.insert(k).second) left += piece(parts);
  }
  bf16* take(WeightLoader& L, const AdapterPiece& parts) {
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) return nullptr;
    struct SuspendSlab {
      flyx_bmodel* m;
      SlabSink* saved;
      explicit SuspendSlab(flyx_bmodel* model) : m(model), saved(model->slab_sink) { m->slab_sink = nullptr; }
      ~SuspendSlab() { m->slab_sink = saved; }
    } suspend_slab(L.model());
    const Key k = key(parts);
    if (const auto it = taken.find(k); !k.empty() && it != taken.end()) return it->second;
    const size_t n = piece(parts);
    expect(n <= left, "adapters: more than their allocation holds");
    bf16* p = next;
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
    next += n;
    left -= n;
    return p;
  }
};

// A target block's own adapters (ABI 43): one rank and scale on the linears that have one, zeros on the others; each
// of its linear's shape (in[i] inputs, out[i] outputs), stored bf16, f16 or f32 (uploaded as bf16); carved from
// `carve`.
Adapters block_lora(WeightLoader& L, const flyx_lora* l, int n, const int* in, const int* out, AdapterCarve& carve,
                    const AdapterOrder& order = {}) {
  Adapters a;
  const int stored = block_rank(l, n, &a.scale);
  if (!stored) return a;
  a.rank = padded_rank(stored);
  expect(std::isfinite(a.scale), "an adapter's scale is not finite");
  for (int i = 0; i < n; ++i) {
    if (l[i].rank <= 0) continue;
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

// A sparse MoE's routed experts' adapters (ABI 92) as uploaded, of the padded rank: gate's and up's a's stacked (the
// experts share them), down's a (an expert's own, each expert's rows widened), then gate's, up's (an expert's own) and
// down's b, widened with zero columns; a linear without one zeros of its shape.
std::vector<AdapterPiece> moe_adapters(const flyx_moe_block& b) {
  const flyx_lora* l = b.lora;
  const int stored = block_rank(l, 3);
  if (!stored) return {};
  const size_t rank = size_t(padded_rank(stored)), more = rank - size_t(stored);
  const size_t E = size_t(b.n_experts), I = size_t(b.inter), H = size_t(b.hidden);
  auto b_piece = [&](int i, size_t rows) {
    if (l[i].rank <= 0) return AdapterPiece{AdapterPart{-1, rank * rows}};
    AdapterPart p{l[i].b, rank * rows};
    if (more) p.width = rank;
    return AdapterPiece{p};
  };
  std::vector<AdapterPiece> pieces(2);
  for (int i : {0, 1}) {
    if (l[i].rank <= 0) {
      pieces[0].push_back(AdapterPart{-1, rank * H});
      continue;
    }
    pieces[0].push_back(AdapterPart{l[i].a, size_t(stored) * H});
    if (more) pieces[0].push_back(AdapterPart{-1, more * H});
  }
  AdapterPart down_a{l[2].a, E * rank * I};
  if (l[2].rank > 0 && more) down_a.depth = rank;
  if (l[2].rank <= 0) down_a.w = -1;
  pieces[1] = {down_a};
  pieces.push_back(b_piece(0, E * I));
  pieces.push_back(b_piece(1, E * I));
  pieces.push_back(b_piece(2, H));
  return pieces;
}

Adapters moe_lora(WeightLoader& L, const flyx_moe_block& b, AdapterCarve& carve) {
  Adapters a;
  const int stored = block_rank(b.lora, 3, &a.scale);
  if (!stored) return a;
  a.rank = padded_rank(stored);
  expect(std::isfinite(a.scale), "an adapter's scale is not finite");
  const int64_t E = b.n_experts, I = b.inter, H = b.hidden, r = stored;
  auto is = [&](const flyx_tensor_view* t, std::initializer_list<int64_t> dims) {
    const bool floats = t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32;
    return floats && t->ndim == int(dims.size()) && std::equal(dims.begin(), dims.end(), t->shape);
  };
  for (int i = 0; i < 3; ++i) {
    if (b.lora[i].rank <= 0) continue;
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
    expect(b.rope_kind == FLYX_ROPE_PLAIN, "unknown rotary kind");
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
  const WeightLoader::RowOrder q_rows = gate_rows(b.gate);
  int rows = 0;
  expect(!a.v_from_k || (b.v < 0 && b.v_b < 0 && b.lora[FLYX_LIN_V].rank <= 0 && b.lora[FLYX_LIN_K].rank <= 0),
         "v from k's projection beside a v weight, bias or adapter (or an adapter on k)");
  a.kv_shared = b.kv_shared != 0;
  expect(!a.kv_shared || (b.k < 0 && b.v < 0 && b.k_norm.w < 0 && !b.v_norm && !a.v_from_k && b.q_b < 0 &&
                          !a.gate && b.sinks < 0 && block_rank(b.lora, 4) == 0),
         "an attention block reading another's K/V with a k or v (or biases, a gate, sinks, adapters) of its own");
  a.w_in = a.kv_shared ? L.lin_stack_quant({b.q}, dq, &rows, {q_rows})
           : a.v_from_k ? L.lin_stack_quant({b.q, b.k}, dq, &rows, {q_rows})
                        : L.lin_stack_quant({b.q, b.k, b.v}, dq, &rows, {q_rows});
  expect(rows == a.n_in(), "attention q|k|v rows do not match its dimensions");
  a.w_out = L.lin_quant(b.o, dq);
  a.q_norm = head_norm(L, b.q_norm);
  a.k_norm = head_norm(L, b.k_norm);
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
    a.index_q_norm = norm(L, b.index_q_norm);
    a.index_k_norm = norm(L, b.index_k_norm);
    a.index_in = L.lin_stack_quant({b.index_q, b.index_k}, dq, &rows);
  }
  expect((b.q_b >= 0) == (b.k_b >= 0) && (b.k_b >= 0) == (b.v_b >= 0) && (b.q_b < 0 || !a.gate),
         "an attention block's q, k and v biases: all three or none, never with an output gate");
  if (b.q_b >= 0) {  // stacked as w_in's rows
    if (L.model()->slab_sink && L.model()->slab_sink->measure_only) {
      a.qkv_b = L.model()->alloc<float>(size_t(a.n_in()));
    } else {
      std::vector<float> qkv;
      for (int w : {b.q_b, b.k_b, b.v_b}) {
        const std::vector<float> v = L.host_f32(w);
        qkv.insert(qkv.end(), v.begin(), v.end());
      }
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
  if (b.window > 0) L.model()->states.kv[size_t(a.kv)].fp8 = false;
  int in[4], out[4];
  attn_dims(b, in, out);
  expect(!a.gate || b.lora[FLYX_LIN_Q].rank <= 0 || b.lora_gate == FLYX_GATE_AFTER_Q ||
             b.lora_gate == FLYX_GATE_PER_HEAD,
         "an adapter on a gated attention's q whose gate rows' layout the block does not say");
  AdapterOrder order;
  if (a.gate) order.b_rows = {gate_rows(b.lora_gate)};
  a.lora = block_lora(L, b.lora, 4, in, out, carve, order);
  // An adapter's GEMM reads its input as the linear's bf16 or NVFP4 GEMM does (three bf16 parts, or prefill's bf16
  // rows); beside GGML block weights, whose kernels stage theirs in 8 bits or binary16 pairs, the generic producers'
  // float32 rows (regions/layers.cpp attn_layer).  Its q adapter covers the gate's rows too, uploaded as the weight's.
  return a;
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

GdnBlock gdn(WeightLoader& L, const flyx_gdn_block& b, const StateMap& sm, AdapterCarve& carve) {
  GdnBlock g;
  g.hidden = b.hidden;
  g.gd = {b.nk, b.nv, b.dk, b.dv, b.conv, b.head_order == FLYX_GDN_HEADS_TILED};
  g.gd.sigmoid_output = b.out_gate_act != 0;
  g.body_only = b.body_only != 0;
  g.norm = g.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  g.w_in = L.lin_stack({b.qkv, b.z, b.b, b.a}, &rows);
  expect(rows == g.n_in(), "GDN qkv|z|b|a rows do not match its dimensions");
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
  g.state = state_of(sm.gdn, b.state, "GDN");
  const GdnDims& sd = L.model()->states.gdn[size_t(g.state)];
  expect(sd.C() == g.gd.C() && sd.dk == g.gd.dk && sd.tiled == g.gd.tiled, "GDN block and its state differ in shape");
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
  expect(!f.body_only || !block_rank(b.lora, 3), "an MLP body (body_only) with adapters");
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  int rows = 0;
  f.w_gu = L.lin_stack_quant({b.gate, b.up}, dq, &rows);
  expect(rows == 2 * f.inter, "MLP gate|up rows do not match its dimensions");
  f.w_down = L.lin_quant(b.down, dq);
  // an MLP's activation: a flyx_moe_act without parameters (an MoE block holds SITU's and SWIGLU_OAI's)
  expect(b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_GELU_TANH,
         "an MLP block's activation is not SwiGLU or GELU (tanh)");
  f.act = b.act;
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
  // mlp_body's body path runs SwiGLU and writes down's rows: nothing after it (backend_abi.h; cpu_ref refuses it too)
  expect(!f.body_only || f.plain(), "an MLP body (body_only) of another activation, a post-norm or an out scale");
  expect(f.plain() || (!b.lora[0].rank && !b.lora[1].rank && !b.lora[2].rank),
         "adapters on an MLP block of another activation, a post-norm or an out scale");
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
  expect(!k.fp8, t + " context cache is not binary16");  // what draft_ctx_kv and the draft block write and read
  return f;
}

DFlashBlock dflash(WeightLoader& L, const flyx_model_desc& d, const flyx_dflash2_block& b, const StateMap& sm,
                   DraftQuant dq) {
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
  f.conv_taps = b.conv_taps;
  f.conv_group = b.conv_group;
  f.sel_rank = b.sel_rank;
  f.sel_topk = b.sel_topk;
  // ABI 52: without a selector (sel_rank 0) its weights are -1: the walk takes the head's candidates by their logits.
  expect(b.sel_rank > 0 || (b.sel_pred < 0 && b.sel_succ < 0 && b.sel_hid < 0), "selector weights of no selector");
  if (b.sel_rank > 0) {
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

// A DV canvas layer: the target blocks it runs, its norms, its adapters (one rank, on every linear) uploaded in
// bf16 with the a's that read one input stacked, carved from `carve`.
DvLayer dv_layer(WeightLoader& L, const flyx_model_desc& d, const flyx_dv_layer_block& b, AdapterCarve& carve) {
  DvLayer l;
  expect(b.attn >= 0 && b.attn < d.n_blocks && d.blocks[b.attn].kind == FLYX_BLOCK_ATTN && b.mlp >= 0 &&
             b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP,
         "a DV layer names no attention and MLP block of the target");
  const flyx_attn_block& at = d.blocks[b.attn].attn;
  const flyx_mlp_block& f = d.blocks[b.mlp].mlp;
  const int q = at.n_heads * at.head_dim, kv = at.n_kv * at.head_dim;
  const int in[FLYX_LINS] = {at.hidden, at.hidden, at.hidden, q, f.hidden, f.hidden, f.inter};
  const int out[FLYX_LINS] = {q, kv, kv, at.hidden, f.inter, f.inter, f.hidden};
  l.attn = b.attn;
  l.mlp = b.mlp;
  l.rank = b.lora[0].rank;
  l.scale = b.lora[0].scale;
  expect(std::isfinite(l.scale), "a DV adapter's scale is not finite");
  for (int i = 0; i < FLYX_LINS; ++i) {
    const flyx_lora& a = b.lora[i];
    expect(a.a >= 0 && a.b >= 0 && a.rank == l.rank && l.rank >= 1 && a.scale == l.scale,
           "a DV layer without an adapter of one rank and scale on every linear");
    const flyx_tensor_view *ta = L.t(a.a), *tb = L.t(a.b);
    expect(ta->ndim == 2 && tb->ndim == 2 && ta->shape[0] == l.rank && ta->shape[1] == in[i] &&
               tb->shape[0] == out[i] && tb->shape[1] == l.rank,
           std::string(ta->name) + ": a DV adapter of another shape than its linear's");
  }
  l.norm = norm(L, b.norm);
  l.post_norm = norm(L, b.post_norm);
  Lin* to[] = {&l.a_qkv, &l.a_o, &l.a_gu, &l.a_down, &l.b_q, &l.b_k, &l.b_v, &l.b_o, &l.b_gate, &l.b_up, &l.b_down};
  const auto pieces = dv_adapters(L, b);
  if (L.model()->slab_sink) {
    for (size_t i = 0; i < pieces.size(); ++i) {
      const size_t n = AdapterCarve::piece(pieces[i]);
      bf16* p = L.model()->alloc<bf16>(n);
      if (!L.model()->slab_sink->measure_only) {
        size_t off = 0;
        for (const AdapterPart& part : pieces[i]) {
          L.put_bf16(p + off, part.w, part.rows);
          off += part.n;
        }
      }
      *to[i] = Lin{p};
    }
  } else {
    for (size_t i = 0; i < pieces.size(); ++i) *to[i] = Lin{carve.take(L, pieces[i])};
  }
  return l;
}

// DV: the canvas's final norm as float, its MASK embedding and residual context in bf16 (stored so: the canvas runs
// in the model's dtype), the selector in float32.
// The selector's tables [vocab, sel_rank] are made from these and the embedding when a plan first drafts with them
// (make_dv_tables).
DvBlock dv(WeightLoader& L, const flyx_model_desc& d, const flyx_dv_block& b, const StateMap& sm) {
  DvBlock v;
  expect(b.hidden == d.hidden && b.vocab == d.vocab, "a DV of another hidden size or vocabulary than the target's");
  v.hidden = b.hidden;
  v.vocab = b.vocab;
  v.slots = b.slots;
  v.tree = b.tree;
  v.tree_width = b.tree_width;
  v.beam = b.beam;
  v.cov = b.cov != 0;
  v.pool_ranks = b.pool_ranks;
  v.topk = b.topk;
  v.res_k = b.res_k;
  v.mask_token = b.mask_token;
  v.causal = b.causal != 0;
  v.fill = b.fill;
  v.sel_temp = b.sel_temp;
  v.embed = b.embed;
  v.head = b.head;
  v.first_layer = b.first_layer;
  v.n_layers = b.layers;
  for (int j = 0; j < b.layers; ++j)
    expect(b.first_layer >= 0 && b.first_layer + j < d.n_blocks &&
               d.blocks[b.first_layer + j].kind == FLYX_BLOCK_DV_LAYER,
           "DV's layers are not its layer blocks");
  v.norm = norm(L, b.norm);
  expect(L.t(b.mask_emb)->ndim == 1 && L.t(b.mask_emb)->shape[0] == b.hidden, "DV's MASK embedding is [hidden]");
  v.mask_emb = L.mat(b.mask_emb);
  v.res_in = Lin{L.mat(b.res_in)};
  v.res_out = Lin{L.mat(b.res_out)};
  v.sel_rank = b.sel_rank;
  for (int w : {b.sel_a, b.sel_h, b.sel_b})
    expect(L.t(w)->dtype == FLYX_DT_F32 && L.t(w)->ndim == 2 && L.t(w)->shape[0] == b.sel_rank &&
               L.t(w)->shape[1] == b.hidden,
           std::string(L.t(w)->name) + ": the DV selector's A, H and B are float32 [rank, hidden]");
  v.sel_a = L.vec(b.sel_a);
  v.sel_h = L.vec(b.sel_h);
  v.sel_b = L.vec(b.sel_b);
  if (L.model()->slab_sink && L.model()->slab_sink->measure_only) {
    v.sel_alpha = 0.f;
  } else {
    const std::vector<float> alpha = L.host_f32(b.sel_alpha);
    expect(alpha.size() == 1, "the DV selector's alpha is one number");
    v.sel_alpha = alpha[0];
  }
  expect(b.canvas >= 0 && b.canvas < int(sm.canvas.size()) && sm.canvas[size_t(b.canvas)], "DV names no canvas state");
  const flyx_state& c = d.states[b.canvas];
  expect(c.slots == b.slots && c.topk == b.topk && c.rank == b.sel_rank, "DV and its canvas differ in shape");
  return v;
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

#ifdef FLYX_TEST_LEGACY_BIND
void bind_mapped_moe(WeightLoader& L, const flyx_moe_block& b, const LoadLayout& plan, MoeBlock* block,
                     std::shared_ptr<const PagedExpertLayer> deferred = nullptr) {
  // Gate and up apart (gate_up -1): run apart (separate_gate_up) or stacked at load (gpt-oss's), the gate naming the
  // layer's mapped planes either way.
  const int gate = b.gate_up < 0 ? b.gate : b.gate_up;
  if (!plan.mapped_experts[size_t(gate)]) return;
  const int up = b.separate_gate_up ? b.up : -1;
  const int hot = plan.hot[gate];
  auto& mapped = L.model()->offload->mapped_experts();
  const std::array views{L.t(b.router), b.router_bias >= 0 ? L.t(b.router_bias) : nullptr, L.t(gate), L.t(b.down)};
  const auto* up_view = b.gate_up < 0 ? L.t(b.up) : nullptr;
  if (block) {
    mapped.attach(L.model(), *block, gate, b.down, hot, views, up, up_view, b.expert_prior, std::move(deferred));
    return;
  }
  for (int weight : {gate, up, b.down})
    if (weight >= 0)
      L.describe_mapped_expert(weight, plan.hot[weight], plan.layer_max_stride[size_t(weight)]);
  mapped.describe_layer(L.model(), gate, b.down, hot, size_t(b.n_experts), views, up, up_view, b.expert_prior);
}

// expert_pack=publish: the layer bind registers and leaves to the first phase-2 resource plan to pack from the file
// into its expert_group objects (bind_weights), or null with *why where it loads as ever.  The one choice: moe_ahead
// queues no read for such a layer, moe binds templates in place of its expert_mat calls, and the packer reads what
// flyx_bmodel::deferred_expert_weights keeps of it.  Taken: a target layer (Pass 1) whose gate|up (or gate), up and
// down are all on movable mapped pages (so the paged runtime migrates the layer), in the file's expert order (no
// expert_hybrid, no profile-ordered load), every expert of them copied (no CPU cold experts: mapped), gate|up stored
// as one matrix or gate and up run apart, without biases, of NVFP4 or GGML blocks with no MXFP8 exponents (the
// planes an expert_group carries, paged_group_geometry), and a geometry the description alone gives.  `globally`: why
// no layer of this load is taken (empty: some may be).
std::shared_ptr<const PagedExpertLayer> deferred_moe_layer(const flyx_bmodel* m, const flyx_model_desc& d,
                                                           const flyx_moe_block& b, const LoadLayout& plan,
                                                           const std::string& globally, std::string* why) {
  auto no = [&](const char* reason) {
    *why = reason;
    return std::shared_ptr<const PagedExpertLayer>{};
  };
  if (!globally.empty()) return no(globally.c_str());
  if ((b.gate_up >= 0) == (b.gate >= 0) || (b.gate >= 0) != (b.up >= 0)) return no("gate and up named both ways");
  const int gate = b.gate_up >= 0 ? b.gate_up : b.gate;
  if (b.gate_up < 0 && !b.separate_gate_up) return no("gate and up stacked at load");
  if (b.gate_b >= 0 || b.up_b >= 0 || b.down_b >= 0) return no("expert biases");
  for (const int w : {gate, b.separate_gate_up ? b.up : -1, b.down}) {
    if (w < 0) continue;
    if (w >= d.n_weights || size_t(w) >= plan.mapped_experts.size() || size_t(w) >= plan.movable_experts.size())
      return no("a weight outside the load's plan");
    if (!plan.mapped_experts[size_t(w)]) return no("experts not on mapped pages");
    if (!plan.movable_experts[size_t(w)]) return no("experts not movable");
    if (!m->offload->mapped_experts().load_order(w).empty()) return no("experts in a profile's order");
  }
  std::shared_ptr<PagedExpertLayer> layer;
  try {
    layer = std::make_shared<PagedExpertLayer>(paged_expert_layer(d.weights, d.n_weights, b, m->opt.packed_blocks));
    layer->group(1);  // the geometry's refusals, which every group count shares
    layer->group(b.n_experts);
  } catch (const std::exception&) {
    return no("a geometry the description alone does not give");
  }
  if (layer->biased || layer->stacked) return no("expert biases or gate and up stacked at load");
  for (const PagedExpertProjection* p : {&layer->gate_up, &layer->down, layer->separate ? &layer->up : &layer->down}) {
    if (p->layout.format != ExpertLayout::nvfp4 && p->layout.format != ExpertLayout::ggml_blocks)
      return no("experts neither NVFP4 nor GGML blocks");
    if (p->shape.e8) return no("MXFP4 experts with MXFP8 exponents");
  }
  why->clear();
  return layer;
}

// Queues the reads of a MoE block's expert tensors as moe() copies them (WeightLoader::expert_ahead).
void moe_ahead(WeightLoader& L, const flyx_moe_block& b, const LoadLayout& plan) {
  const bool mapped = plan.mapped_experts[size_t(b.gate_up >= 0 ? b.gate_up : b.gate)];
  if (b.separate_gate_up) {
    for (const int w : {b.gate, b.up, b.down}) L.expert_ahead(w, plan.hot[b.gate], mapped);
  } else if (b.gate_up >= 0) {
    L.expert_ahead(b.gate_up, plan.hot[b.gate_up], mapped);
    L.expert_ahead(b.down, plan.hot[b.down], mapped);
  } else {  // gate and up stored apart, stacked at load (gpt-oss's)
    L.expert_ahead({b.gate, b.up}, plan.hot[b.gate], mapped);
    L.expert_ahead(b.down, plan.hot[b.gate], mapped);
  }
}

#endif
// A fixed projection packs all experts. A paged projection describes its planes until materialization.
// Only the old binder supplies partial residency or a pre-existing mapping.
struct MoePacking {
  std::span<const int> resident;
  std::span<const size_t> strides;
  bool mapped = false;
  bool movable = false;
  bool pin_archive = true;
};

MoeBlock moe(WeightLoader& L, const flyx_moe_block& b, const StateMap& sm, AdapterCarve& carve,
             const flyx_model_desc& d, std::shared_ptr<const PagedExpertLayer> deferred = nullptr,
             MoePacking pack = {}) {
  auto resident = [&](int w) { return pack.resident.empty() ? b.n_experts : pack.resident[size_t(w)]; };
  auto stride = [&](int w) { return pack.strides.empty() ? size_t(0) : pack.strides[size_t(w)]; };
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
             (b.act == FLYX_MOE_SWIGLU_OAI && b.act_limit > 0.f) || b.act == FLYX_MOE_GELU_TANH,
         "an MoE block's activation out of range");
  const bool oai = b.act == FLYX_MOE_SWIGLU_OAI;
  f.act = MoeAct{b.act, oai ? b.act_alpha : b.situ_beta, oai ? b.act_limit : b.situ_linear_beta, nullptr};
  f.body_only = b.body_only != 0;
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  f.router = L.lin_f32(b.router);
  if (b.router_bias >= 0) f.router_bias = L.vec(b.router_bias);
  if (b.router_logit_b >= 0) f.router_logit_b = L.vec(b.router_logit_b);
  expect((b.gate_up >= 0) != (b.gate >= 0) && (b.gate >= 0) == (b.up >= 0),
         "an MoE block names its gate and up fused or apart, one way");
  const bool slab = L.model()->slab_sink != nullptr;
  const bool measure_only = slab && L.model()->slab_sink->measure_only;
  const bool mapped = pack.mapped;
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
  // The experts' biases on the device, the GEMMs reading them by the slot a route maps to: where the layer maps
  // experts, beside its pages as rows that move with their experts' slots (ExpertAddressSpace::rows, named by the
  // projection they follow: gate_rows for the gate|up biases, the down for the down's); else in model memory.
  auto biases = [&](int gate_rows) {
    auto beside = [&](const std::vector<float>& v, int weight) {
      const size_t bytes = v.size() * sizeof(float), row = v.size() / E;
      auto& mapped_experts = L.model()->offload->mapped_experts();
      auto* rows = static_cast<float*>(mapped_experts.rows(L.model(), weight, bytes, E));
      // A load that puts the experts in their placement's slots at once (load_order, as expert_mat uploads the
      // planes) puts each expert's row at its slot too.
      std::vector<float> placed;
      if (const auto order = mapped_experts.load_order(weight); !order.empty()) {
        placed.resize(v.size());
        for (size_t slot = 0; slot < E; ++slot)
          std::copy_n(v.data() + size_t(order[slot]) * row, row, placed.data() + slot * row);
      }
      L.copy_to_dst(rows, placed.empty() ? v.data() : placed.data(), bytes);
      return rows;
    };
    if (b.gate_b >= 0 || b.up_b >= 0) {
      if (measure_only) f.act.bias = L.model()->alloc<float>(E * 2 * I);
      else if (!gu_b.empty()) f.act.bias = mapped ? beside(gu_b, gate_rows) : L.put(gu_b);
    }
    if (b.down_b >= 0) f.down_b = mapped ? beside(L.host_f32(b.down_b), b.down) : L.vec(b.down_b);
  };
  f.separate_gate_up = b.separate_gate_up != 0;
  const int gate = b.gate_up >= 0 ? b.gate_up : b.gate;
  if (mapped && pack.movable) {
    auto& pages = L.model()->offload->mapped_experts();
    pages.describe_move_step(gate, b.expert_residency_step);
    pages.describe_move_step(b.down, b.expert_residency_step);
    if (f.separate_gate_up) pages.describe_move_step(b.up, b.expert_residency_step);
  }
  if (deferred) {
    // expert_pack=publish (deferred_moe_layer) or paged_skeleton (SlabSink): the matrices expert_mat would make,
    // holding nothing; their weights noted as the block's (t(): asked, and trimmed from the working set as read ones
    // are, though none is read here).
    if (!slab) expect(mapped && pack.movable, "a deferred MoE layer off movable mapped pages");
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
    biases(gate);  // in the block's own memory, in expert order (a deferred layer maps no pages): gpt-oss's
  } else if (f.separate_gate_up) {
    expect(b.gate >= 0 && (b.act == FLYX_MOE_SWIGLU || b.act == FLYX_MOE_SITU) && b.gate_b < 0 && b.up_b < 0,
           "an MoE block's separately run gate and up: SwiGLU or SiTU without biases");
    const int hot = resident(b.gate);
    if (hot < b.n_experts && (resident(b.up) != hot || resident(b.down) != hot))
      throw std::logic_error("separately stored gate, up and down must share one expert split");
    f.gate_up = L.expert_mat(b.gate, hot, mapped, f.cold_gu, pack.pin_archive, stride(b.gate));
    f.up = L.expert_mat(b.up, hot, mapped, f.cold_up, pack.pin_archive, stride(b.up));
    f.down = L.expert_mat(b.down, hot, mapped, f.cold_down, pack.pin_archive, stride(b.down));
    biases(b.gate);
  } else if (b.gate_up >= 0) {
    f.gate_up = L.expert_mat(b.gate_up, resident(b.gate_up), mapped, f.cold_gu, pack.pin_archive,
                             stride(b.gate_up));
    f.down = L.expert_mat(b.down, resident(b.down), mapped, f.cold_down, pack.pin_archive,
                          stride(b.down));
    biases(b.gate_up);
  } else {
    // Gate and up stored apart, stacked here as one gate|up matrix (the gate naming its planes): its cold experts take
    // mapped pages as a stored gate|up's do; off the mapped path the layer stays whole on the device
    // (LoadLayout::kept_whole: the CPU path computes no stack made at load).
    const int hot = resident(b.gate);
    if (hot < b.n_experts && (!mapped || resident(b.up) != hot || resident(b.down) != hot))
      throw std::logic_error("gate and up stacked at load take cold experts only on mapped pages, all at one split");
    // Their per-expert scales may differ: the stack takes gate's (first_scales), the routed weights up's over them
    // (up_over_gate above).
    std::shared_ptr<ColdMatrix> gate_cold, down_cold;
    f.gate_up = L.expert_mat(std::vector<int>{b.gate, b.up}, hot, mapped, gate_cold, pack.pin_archive,
                             stride(b.gate), true);
    f.down = L.expert_mat(b.down, hot, mapped, down_cold, pack.pin_archive,
                          stride(b.down));
    biases(b.gate);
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
  if (!moe_act_base(f.act) || f.down_b) {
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
    f.shared_gu = L.lin_stack({b.shared_gate, b.shared_up});
    f.shared_down = L.lin(b.shared_down);
    f.shared_router = L.vec(b.shared_router);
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
  // else follows the experts)
  const bool beside_mlp = b.has_mlp || b.has_post_norm || b.has_out_norm;
  expect(!beside_mlp || (b.has_mlp && b.has_post_norm && b.has_out_norm && b.post_conv < 0 && b.res_query < 0 &&
                         b.loop_rank == 0 && b.down_b < 0 && !b.has_shared),
         "an MoE block with some but not all of an MLP beside its experts, the norm after them and the norm after "
         "their sum (CUDA takes the three together), or with them beside a ShortConv, a depth-residual mix, a loop "
         "controller, down biases or shared experts");
  if (beside_mlp) {
    // what mlp_body runs beside experts (its branch): an MLP block of this width with its norm after down, without a
    // layer scalar or a per-layer stage
    const bool is_mlp = b.mlp >= 0 && b.mlp < d.n_blocks && d.blocks[b.mlp].kind == FLYX_BLOCK_MLP;
    const flyx_mlp_block* g = is_mlp ? &d.blocks[b.mlp].mlp : nullptr;
    expect(g && g->hidden == b.hidden && g->has_post_norm && !g->has_out_scale && !g->has_per_layer,
           "an MoE block's MLP beside its experts: not an MLP block of its width with its norm after down, or one "
           "with a layer scalar or a per-layer stage");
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
  expect(!f.lora || !f.cold_gu, "an MoE layer with adapters whose cold experts the CPU computes");
  // nor stacks gate and up under gate's scale (up_over_gate): up's delta would come out times up's over gate's
  expect(!f.lora || up_over_gate.empty(), "an MoE layer with adapters whose gate and up have scales apart");
  return f;
}

#ifdef FLYX_TEST_LEGACY_BIND
MoeBlock legacy_moe(WeightLoader& L, const flyx_moe_block& b, const StateMap& sm, const LoadLayout& plan,
                    AdapterCarve& carve, const flyx_model_desc& d,
                    std::shared_ptr<const PagedExpertLayer> deferred = nullptr) {
  const size_t gate = size_t(b.gate_up >= 0 ? b.gate_up : b.gate);
  const bool mapped = !L.model()->slab_sink && gate < plan.mapped_experts.size() && plan.mapped_experts[gate];
  const bool movable = gate < plan.movable_experts.size() && plan.movable_experts[gate];
  auto block = moe(L, b, sm, carve, d, deferred, {plan.hot, plan.layer_max_stride, mapped, movable, !plan.cold.bounce});
  if (mapped) bind_mapped_moe(L, b, plan, &block, std::move(deferred));
  return block;
}

#endif
// A DSpark layer; its linears stream-quantized to `dq` as DFlash2's are (a file in GGML blocks keeps them unless
// nvfp4 is asked for and smaller).  Its block's Markov head and joint projection stay as stored: the head's 1-bit
// copy is made of them (make_draft_weights).
DSparkLayer dspark_layer(WeightLoader& L, const flyx_dspark_layer_block& b, const StateMap& sm, DraftQuant dq) {
  DSparkLayer l;
  l.window = b.window;
  l.kv = state_of(sm.kv, b.kv, "K/V");
  KvSpec& k = L.model()->states.kv[size_t(l.kv)];
  expect(k.layers == 1, "DSpark layer cache must have 1 layer");
  k.fp8 = false;  // DSpark draft kernels (draft_ctx_kv / dspark_block_attention) read binary16 KV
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
    if (s.pos_mode == FLYX_VPOS_BILINEAR_2D || s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL) {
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
  if (b.fc1 >= 0) mg.w_fc1 = L.vision_lin(b.fc1);
  if (b.fc1_b >= 0) mg.fc1_b = L.vision_vec(b.fc1_b);
  if (b.fc2 >= 0) mg.w_fc2 = L.vision_lin(b.fc2);
  if (b.fc2_b >= 0) mg.fc2_b = L.vision_vec(b.fc2_b);
  return mg;
}

template <class B>
void put_block(flyx_bmodel* m, int i, B b) {
  m->blocks[size_t(i)].emplace<B>(std::move(b));
}

// Whether a head reads this table too (a tied head reads all of it every token).
bool head_reads(const flyx_model_desc& d, int table) {
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_HEAD && d.blocks[i].head.w == table) return true;
  return false;
}

// Where a table whose rows a pass gathers by token lives (an embedding's, Gemma 4's per-layer inputs'), with embed
// the option as resolved (open_model: auto is host unless the GPU has room).  Every kernel that reads it gathers the
// rows of a pass's tokens, a few kilobytes: in host memory it frees its size on the GPU, unless a head reads it whole.
// bind() puts it there and estimate_load counts it there.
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
// layers).  bind() and estimate_load both read them: what the load binds as a drafter's the estimate counts as one.
struct DrafterBlocks {
  std::vector<char> draft, mtp;  // by block index
};

// The blocks of every MTP layer's drafter_weights parts (models/drafters/drafter_tree.h, drafter_weight_parts: its
// MTP block, optional HC blocks, attention, MLP or MoE, and any dedicated embed/head not shared with the target).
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
    if (t.has_hc) {
      for (int j : {t.hc_attn, t.hc_ffn, t.hc_head}) out[size_t(j)] = 1;
    }
    if (t.embed != target_embed) out[size_t(t.embed)] = 1;
    if (t.head != target_head) out[size_t(t.head)] = 1;
  }
  return out;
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
    } else if (b.kind == FLYX_BLOCK_GDN) {
      linears({b.gdn.out});
    } else if (b.kind == FLYX_BLOCK_MOE) {
      const auto& e = b.moe;
      if (e.gate_up < 0)
        linears({e.gate, e.up, e.down, e.router});
      else
        linears({e.gate_up, e.down, e.router});
      if (e.has_shared) linears({e.shared_down});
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

// ---- Sizing a model's runtime from its shapes (estimate_load) -------------------------------------------------------
// The load estimate's runtime: what a session at the context keeps on the device with its K/V and low-bit copies in
// host memory, and the shared prefill buffers, sized by the session code itself (seq_size's dry build, alloc_rows) on a
// model of the description's shapes: its states as bind_states declares them and every block with the dimensions and
// weight kinds its binder reads from the description, no weight allocated.  A block kind sized otherwise (DV, vision)
// or an adapter leaves the estimate to min_runtime_bytes.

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

// A block's adapters as the size model holds them: the padded rank alone, which is all a pass's row buffers read of
// them (row_needs: the adapter scratch rows, the down-projection's partials, the MoE's expert ids).  The adapters'
// own weights are the loader's (block_lora), counted with the weights.  A block without any has rank 0.
Adapters shape_adapters(const flyx_lora* l, int n) {
  Adapters a;
  if (const int stored = block_rank(l, n)) a.rank = padded_rank(stored);
  return a;
}

// Every block of `d` by its shape alone (into m->blocks, sized to the description); false at a kind not sized so.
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
        h.lora = shape_adapters(&b.head.lora, 1);
        h.hidden = b.head.hidden;
        h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
        h.softcap = b.head.softcap;
        if (const Lin w = shape_lin(d, o, {b.head.w}); !w.blk.empty()) h.wb = w.blk[0], h.wb.rows = h.vocab;
        put_block(m, i, std::move(h));
        break;
      }
      case FLYX_BLOCK_ATTN: {
        const flyx_attn_block& x = b.attn;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        AttnBlock a;
        a.lora = shape_adapters(x.lora, 4);
        a.hidden = x.hidden;
        a.nh = x.n_heads;
        a.nkv = x.n_kv;
        a.hd = x.head_dim;
        a.rot = x.rot_dim;
        a.gate = x.gate != FLYX_GATE_NONE;
        a.body_only = x.body_only != 0;
        // as attention(): q alone where the block reads another's K/V, q|k where v is k's projection (n_in's rows)
        a.kv_shared = x.kv_shared != 0;
        a.v_from_k = x.v_from_k != 0;
        a.w_in = shape_lin_quant(d, o,
                                 a.kv_shared  ? std::vector<int>{x.q}
                                 : a.v_from_k ? std::vector<int>{x.q, x.k}
                                              : std::vector<int>{x.q, x.k, x.v},
                                 q);
        a.w_out = shape_lin_quant(d, o, {x.o}, q);
        a.kv = state_of(sm.kv, x.kv, "K/V");
        if (x.has_indexer) {
          a.index_state = state_of(sm.index, x.index_state, "indexer");
          a.index_dim = x.index_dim;
          a.index_heads = x.index_heads;
          a.group = x.group_size;
          a.budget = x.token_budget;
          a.index_in = shape_lin(d, o, {x.index_q, x.index_k});
          m->states.index.at(size_t(a.index_state)).group = a.group;
        }
        m->states.kv.at(size_t(a.kv)).sparse = a.index_state >= 0;
        a.window = x.window;
        // as attention(): a window's cache binary16 (its per-head kernel's); sinks marked where it has them
        // (strata_takes: the low-bit copy's kernels take none), never read
        if (x.window > 0) m->states.kv.at(size_t(a.kv)).fp8 = false;
        if (x.sinks >= 0) a.sinks = reinterpret_cast<float*>(const_cast<uint8_t*>(kShaped));
        // proportional rotary's own factors marked too (strata_takes takes no low-bit copy behind them), never read
        if (x.rope_kind == FLYX_ROPE_PROPORTIONAL) a.rope = reinterpret_cast<const double*>(kShaped);
        put_block(m, i, std::move(a));
        break;
      }
      case FLYX_BLOCK_GDN: {
        const flyx_gdn_block& x = b.gdn;
        GdnBlock g;
        g.lora = shape_adapters(x.lora, FLYX_GDN_LINS);
        g.hidden = x.hidden;
        g.gd = {x.nk, x.nv, x.dk, x.dv, x.conv, x.head_order == FLYX_GDN_HEADS_TILED};
        g.gd.sigmoid_output = x.out_gate_act != 0;
        g.body_only = x.body_only != 0;
        g.w_in = shape_lin(d, o, {x.qkv, x.z, x.b, x.a});
        g.w_out = shape_lin(d, o, {x.out});
        g.state = state_of(sm.gdn, x.state, "GDN");
        put_block(m, i, std::move(g));
        break;
      }
      case FLYX_BLOCK_MLP: {
        const flyx_mlp_block& x = b.mlp;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        MlpBlock f;
        f.lora = shape_adapters(x.lora, 3);
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.body_only = x.body_only != 0;
        f.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, q);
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
        a.lora = shape_adapters(rel_lora_order(x).data(), kRelLoras);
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
        f.lora = shape_adapters(x.lora, 3);
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.n_experts = x.n_experts;
        f.top_k = x.top_k;
        f.conv = x.conv;
        f.body_only = x.body_only != 0;
        f.act.kind = x.act;  // its experts' kernels, as bind gives them (RowNeeds::moe_mxfp4)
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
          f.shared_gu = shape_lin(d, o, {x.shared_gate, x.shared_up});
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
        // Off the device a session stages the rows it reads (alloc_state: ple_stages); the store itself is host memory.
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
        t.fc = shape_lin_quant(d, o, {x.fc}, dq.mtp);
        m->mtp_block = i;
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
        m->kv_shared_mtp_block = i;
        put_block(m, i, std::move(t));
        break;
      }
      case FLYX_BLOCK_DSPARK_LAYER: {
        const flyx_dspark_layer_block& x = b.dspark_layer;
        DSparkLayer l;
        l.window = x.window;
        l.kv = state_of(sm.kv, x.kv, "K/V");
        m->states.kv.at(size_t(l.kv)).fp8 = false;  // matches dspark_layer(): binary16 KV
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
        m->dspark_block = i;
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
        std::vector<int> ctx;
        if (spine) {
          const flyx_dspine_block& x = b.dspine;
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
          f.sel_topk = x.topk;
          f.causal = true;
          f.dspine.code = x.code;
          f.dspine.rank = x.rank;
          for (int j = 0; j < x.layers; ++j) {
            if (x.first_layer < 0 || x.first_layer + j >= d.n_blocks ||
                d.blocks[x.first_layer + j].kind != FLYX_BLOCK_DSPINE_LAYER)
              return false;
            const auto& l = d.blocks[x.first_layer + j].dspine_layer;
            ctx.push_back(l.k);
            ctx.push_back(l.v);
          }
        } else {
          const flyx_dflash2_block& x = b.dflash2;
          f.causal = x.causal != 0;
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
          f.conv_taps = x.conv_taps;
          f.conv_group = x.conv_group;
          f.sel_rank = x.sel_rank;
          f.sel_topk = x.sel_topk;
          f.draft_from = x.draft_from;
          if (x.sel_hid >= 0) f.sel_hid = shape_lin_quant(d, o, {x.sel_hid}, q);
          for (int j = 0; j < x.layers; ++j) {
            if (x.first_layer < 0 || x.first_layer + j >= d.n_blocks ||
                d.blocks[x.first_layer + j].kind != FLYX_BLOCK_DFLASH2_LAYER)
              return false;
            const auto& l = d.blocks[x.first_layer + j].dflash2_layer;
            ctx.push_back(l.k);
            ctx.push_back(l.v);
          }
        }
        f.ctx = shape_lin_quant(d, o, ctx, q);
        m->dflash_block = i;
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
        m->eagle4_block = i;
        put_block(m, i, std::move(e));
        break;
      }
      case FLYX_BLOCK_DV: {
        const flyx_dv_block& x = b.dv;
        DvBlock v;
        v.hidden = x.hidden;
        v.vocab = x.vocab;
        v.slots = x.slots;
        v.tree = x.tree;
        v.tree_width = x.tree_width;
        v.beam = x.beam;
        v.cov = x.cov != 0;
        v.pool_ranks = x.pool_ranks;
        v.topk = x.topk;
        v.res_k = x.res_k;
        v.mask_token = x.mask_token;
        v.causal = x.causal != 0;
        v.fill = x.fill;
        v.sel_temp = x.sel_temp;
        v.sel_rank = x.sel_rank;
        v.embed = x.embed;
        v.head = x.head;
        v.first_layer = x.first_layer;
        v.n_layers = x.layers;
        m->dv_block = i;
        if (m->head_block < 0) m->head_block = v.head;
        put_block(m, i, std::move(v));
        break;
      }
      case FLYX_BLOCK_DV_LAYER: {
        const flyx_dv_layer_block& x = b.dv_layer;
        DvLayer l;
        l.attn = x.attn;
        l.mlp = x.mlp;
        l.rank = x.lora[0].rank;
        l.scale = x.lora[0].scale;
        put_block(m, i, std::move(l));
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

struct RuntimeShape {
  uint64_t session = 0, session_row = 0, prefill_fixed = 0, prefill_row = 0;
  size_t gather_pool = 0, gather_lse = 0;
  bool strata_copy = false;  // FLYX_KV_AUTO keeps a low-bit copy (auto_keeps_copy)
};

// The shape model's least session at opts->max_ctx beside 256-row passes and its growth a row past them (a session's
// window rings and staging hold a pass's rows: alloc_state's rows_cap, the model's prefill_rows), and its prefill
// buffers' line in the rows (prefill_rows_bytes): each the line through 256 and 1,024 rows.  nullopt: not sized this
// way.
std::optional<RuntimeShape> shape_runtime(const flyx_model_desc& d, BackendOptions bo, const flyx_open_options* opts,
                                          int ple_placement, const DraftQuants& dq, DraftQuant hc_dq,
                                          const std::vector<char>& is_mtp_blk,
                                          std::optional<uint64_t> free_after_weights) try {
  if (!opts || opts->max_ctx <= 0) return std::nullopt;
  std::string why;
  if (!nvfp4_inputs(d, &bo.kernels.prefill_fp4, &why)) return std::nullopt;
  bo.keep_expert_archive = bo.expert_prefill_min != 0;
  flyx_bmodel m(bo);
  m.hidden = d.hidden;
  m.vocab = d.vocab;
  m.kv_fp8 = opts->kv_fp8 != 0;
  m.max_ctx = opts->max_ctx;
  m.auto_from = opts->lock_auto_from ? std::max(0, opts->auto_from) : -1;
  m.ple_placement = ple_placement;
  const StateMap sm = bind_states(&m, d);
  m.blocks.resize(size_t(d.n_blocks));
  if (!shape_blocks(&m, d, sm, dq, hc_dq, is_mtp_blk)) return std::nullopt;
  settle_rows(&m, d, free_after_weights);
  init_qsa_stage_shape(&m);
  // A session with its K/V and copies in host memory, read through the open's switch (lock_auto_from: --kv-method
  // auto's) or every position exactly.
  const int ctx = opts->max_ctx;
  const flyx_seq_layout least{ctx, 0, opts->lock_auto_from ? FLYX_KV_AUTO : FLYX_KV_READ_ALL, 0, INT32_MAX,
                              FLYX_STRATA_INHERIT};
  size_t gather_pool = 0, gather_lse = 0;
  auto session_at = [&](int rows) -> std::optional<uint64_t> {
    m.prefill_rows = rows;
    flyx_seq_size size{};
    if (seq_size_with_reuse(&m, &least, &size, &gather_pool, &gather_lse) != 0) return std::nullopt;
    return size.device;
  };
  const auto at_narrow = session_at(256), at_wide = session_at(1024);
  m.prefill_rows = 0;
  if (!at_narrow || !at_wide) return std::nullopt;
  RuntimeShape r;
  r.session = *at_narrow;
  r.session_row = *at_wide > *at_narrow ? (*at_wide - *at_narrow) / 768 : 0;
  r.gather_pool = gather_pool;
  r.gather_lse = gather_lse;
  r.strata_copy = auto_keeps_copy(&m);
  prefill_rows_quote(&m, &r.prefill_fixed, &r.prefill_row);
  return r;
} catch (const std::exception&) {
  return std::nullopt;
}

// Whether lin_f32 keeps a float copy of matrix `w` beside its bf16 one (WeightLoader::round_weight): a float matrix
// (f32, f16, f64) whose values, with the weight's gain, are not all exact in bf16 (a router of random floats; one
// converted from bf16 keeps none).  Decided once a tensor of a model that promises its weights (flyx_model_desc::
// instance, nonzero: its bytes do not change while it lives, and no other model has had it): the fit asks the estimate
// for every split, and a matrix exact in bf16 is read whole each time.  The memo's key is the instance beside the
// matrix's address, size, type and gain; a description without the promise (instance 0) is read again every time, since
// another matrix may lie at the same address with other values.  The memo is emptied when a model closes or fails to
// open (forget_f32_copies) and bounded to 4,096 entries so estimate-only callers do not grow it unboundedly.
std::mutex g_f32_copies_mu;
std::map<std::tuple<uint64_t, const void*, uint64_t, int, double>, bool> g_f32_copies;

bool keeps_f32_copy(const flyx_weight& w, uint64_t instance) {
  const flyx_tensor_view* v = w.t;
  if (!v || !v->data || v->ndim != 2 || (v->dtype != FLYX_DT_F32 && v->dtype != FLYX_DT_F16 && v->dtype != FLYX_DT_F64))
    return false;
  const flyx_tensor_view* s2 = w.scale2;
  const double g = s2 && s2->ndim >= 0 && s2->data && s2->nbytes == sizeof(float) ? flyx::ops::load(s2, 0) : 1;
  const size_t n = size_t(v->shape[0]) * size_t(v->shape[1]);
  const auto key = std::make_tuple(instance, static_cast<const void*>(v->data), v->nbytes, v->dtype, g);
  if (instance) {
    std::lock_guard<std::mutex> lock(g_f32_copies_mu);
    if (const auto it = g_f32_copies.find(key); it != g_f32_copies.end()) return it->second;
  }
  bool exact = true;
  for (size_t i = 0; i < n && exact; ++i) {
    const float f = static_cast<float>(flyx::ops::load(v, i) * g);
    uint32_t word;
    std::memcpy(&word, &f, sizeof(word));
    exact = (word & 0xffffu) == 0;
  }
  if (!instance) return !exact;
  std::lock_guard<std::mutex> lock(g_f32_copies_mu);
  if (g_f32_copies.size() >= 4096) g_f32_copies.clear();
  return g_f32_copies[key] = !exact;
}

// The expert gather buffers a session keeps where the split maps experts (alloc_rows: gather_rows, the widest round
// the load lowers, up to FLYX_MAX_ROWS rows, times top_k pairs of the largest mapped projection's experts, as
// ExpertAddressSpace's gather_bytes lays them out from the projection's planes, then their ids and slots), a round
// row's share at FLYX_MAX_ROWS rows.  0 where no expert is mapped (or expert_gather=0); a layer with expert biases
// gathers none (MappedExpertPair::biased).
uint64_t gather_row_bytes(const flyx_model_desc& d, const LoadLayout& plan, const BackendOptions& bo,
                          size_t gather_pool, size_t gather_lse) {
  if (!plan.direct || !bo.expert_gather) return 0;
  int topk = 0;
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE) topk = std::max(topk, d.blocks[i].moe.top_k);
  const size_t pairs = size_t(FLYX_MAX_ROWS) * size_t(std::max(topk, 0));
  size_t most = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[i].moe;
    if (f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0) continue;  // expert biases: never gathers
    const int first = f.gate_up >= 0 ? f.gate_up : f.gate;
    if (first < 0 || size_t(first) >= plan.hot.size() || plan.hot[size_t(first)] >= f.n_experts) continue;
    for (const auto& bound : bound_experts(d, f, bo.packed_blocks)) {
      const ExpertLayout& l = bound.layout;
      const size_t e = size_t(f.n_experts);
      most = std::max(most, checkpoint_align(size_mul(pairs, l.payload_bytes() / e)) +
                                checkpoint_align(size_mul(pairs, l.scale_bytes() / e)) +
                                checkpoint_align(size_mul(pairs, l.e8_bytes() / e)) + pairs * sizeof(float));
    }
  }
  if (!most) return 0;
  const size_t buf = checkpoint_align(most);
  const size_t extra = gather_lse >= buf ? 0 : (buf > gather_pool ? buf - gather_pool : 0);
  const size_t total = extra + 2 * checkpoint_align(pairs * sizeof(int));
  return (total + FLYX_MAX_ROWS - 1) / FLYX_MAX_ROWS;
}

}  // namespace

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

#ifdef FLYX_TEST_LEGACY_BIND
void bind(flyx_bmodel* m, const flyx_model_desc& d, LoadTimes* times, std::optional<uint64_t> free_pinned_ram_bytes) {
  m->hidden = d.hidden;
  m->vocab = d.vocab;
  WeightLoader L(m, d);
  const StateMap sm = bind_states(m, d);
  m->blocks.resize(size_t(d.n_blocks));
  // The weights the blocks keep for the model's life are carved from one arena (ModelAllocations::packing): each takes
  // what it asks, not cudaMalloc's whole pages.  Not a streamed layer's (its planes go to host memory and are released
  // after), nor what the load makes after bind.
  struct Packing {
    flyx_bmodel* m;
    ~Packing() { m->packing = false; }
  } packing{m};
  m->packing = true;

  // Identify drafter blocks up front so Pass 1 binds all target, vision, and DV blocks first.
  // That establishes target precision and remaining GPU VRAM before Pass 2 stream-quantizes drafter weights.
  const std::vector<char> is_draft = drafter_blocks(d).draft;
  const bool movable_weights = !m->opt.layer_residency.empty();
  auto move_layers = movable_weights ? weight_layers(d, is_draft) : std::vector<WeightLayer>{};
  std::vector<int> move_layer(size_t(d.n_blocks), -1);
  if (movable_weights) {
    expect(move_layers.size() == m->opt.layer_residency.size(), "wrong exact weight layer count");
    for (size_t l = 0; l < move_layers.size(); ++l) {
      const auto& layer = move_layers[l];
      expect(m->opt.layer_residency[l].dense_on_device || !layer.blocks.empty(), "no weights in this layer");
      for (const int block : layer.blocks) move_layer[size_t(block)] = int(l);
    }
  }
  auto keep = [&](int block) { if (block >= 0) move_layer.at(size_t(block)) = -1; };
  for (int i = 0; movable_weights && i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    // These references execute inside another node, without a staging lease
    // of their own. A layer containing one cannot be staged independently.
    switch (b.kind) {
      case FLYX_BLOCK_MOE: if (b.moe.has_mlp) keep(b.moe.mlp); break;
      case FLYX_BLOCK_MTP: keep(b.mtp.embed); keep(b.mtp.head); break;
      case FLYX_BLOCK_DFLASH2: keep(b.dflash2.embed); keep(b.dflash2.head); break;
      case FLYX_BLOCK_DSPINE: keep(b.dspine.embed); keep(b.dspine.head); break;
      // DSpark's token gather can read the embedding's stable pinned alias.
      case FLYX_BLOCK_DSPARK: keep(b.dspark.head); break;
      case FLYX_BLOCK_EAGLE4: keep(b.eagle4.embed); break;
      case FLYX_BLOCK_KV_SHARED_MTP: keep(b.kv_shared_mtp.embed); keep(b.kv_shared_mtp.head);
        keep(b.kv_shared_mtp.target_head); break;
      case FLYX_BLOCK_DV: keep(b.dv.embed); keep(b.dv.head); break;
      case FLYX_BLOCK_DV_LAYER: keep(b.dv_layer.attn); keep(b.dv_layer.mlp); break;
      case FLYX_BLOCK_HEAD: if (m->opt.kernels.head_fp8) keep(i); break;
      default: break;
    }
  }
  auto ref = [&](int owner, int j, int kind, const char* what) {
    expect(j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind,
           "block " + std::to_string(owner) + " names no " + what + " block");
    return j;
  };
  const TargetQuant tq = target_quant(d, is_draft, m->opt.packed_blocks);
  const DraftQuant hc_dq = resolve_hc_quant(m->opt, tq);

  auto offload = plan_offload(d, m->opt, 0, 0, free_pinned_ram_bytes);
  m->layer_major_model_refusal = offload.layer_major_refusal;
  m->can_place_dense_layers = !streamed_blocks(d, is_draft, 0).empty();
  m->can_place_experts = offload.can_place_experts;
  m->cpu_expert_arithmetic = offload.cold.pairs && cpu_path_moves_tokens(d, m->opt, offload);
  if (m->cpu_expert_arithmetic) say_cpu_path(offload.cpu_why);
  for (const auto& [refusal, layers] : offload.kept_whole_why) say_kept_whole(layers, refusal, offload.cpu_why);
  for (const auto& [refusal, layers] : offload.resident_only_why)
    say_whole(std::to_string(layers) + " MoE layers keep every expert on the GPU (" + refusal +
              "): no cold-expert path, mapped expert pages or the CPU's kernels, takes such a layer");
  if (offload.stream_refusal)
    say_whole(std::string("every layer stays on the GPU where gpu_layers asks for fewer: layer streaming does not "
                          "take ") + offload.stream_refusal);
  // Pre-grow the page file once for the load's planned page-locked bytes (offload plan, the token tables in host
  // memory: an embedding's, the per-layer inputs'; and any pinned PLE table) before the first page-locked allocation,
  // matching the growth-inclusive budget they were planned against so WDDM does not refuse an allocation mid-load
  // before Windows extends the page file.
  size_t embed_pins = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const int kind = d.blocks[i].kind;
    if (is_draft[size_t(i)] || (kind != FLYX_BLOCK_EMBED && kind != FLYX_BLOCK_PER_LAYER_INPUT)) continue;
    const int w = kind == FLYX_BLOCK_EMBED ? d.blocks[i].embed.table : d.blocks[i].per_layer_input.table;
    const int movable = move_layer[size_t(i)];
    const bool exact_embed = kind == FLYX_BLOCK_EMBED && movable_weights;
    const bool host = exact_embed ? movable >= 0 && !m->opt.layer_residency[size_t(movable)].dense_on_device
                                  : token_table_on_host(d, w, m->opt.embed);
    if (!host) continue;
    const auto* t = L.t(w);
    if (L.packable(w)) {
      const BlockLayout lo = blocks_layout(t->dtype);
      const size_t per_row = size_t(t->shape[1]) / size_t(lo.values);
      embed_pins = size_add(embed_pins,
                            size_mul(size_mul(size_t(t->shape[0]), per_row),
                                     size_t(lo.stride) + size_t(lo.scales) * sizeof(uint16_t)));
    } else {
      size_t nel = 1;
      for (int dim = 0; dim < t->ndim; ++dim) nel = size_mul(nel, size_t(std::max<int64_t>(0, t->shape[dim])));
      embed_pins = size_add(embed_pins, size_mul(nel, sizeof(bf16)));
    }
  }
  const size_t required_pinned = size_add(offload.pinned_bytes, embed_pins);
  size_t ple_pins = 0;
  if (m->ple_placement == FLYX_PLE_HOST) {
    uint64_t ple_room = ple_pinned_room(query_pinned_budget(m->opt), 0, required_pinned);
    for (int i = 0; i < d.n_blocks; ++i) {
      if (is_draft[size_t(i)] || d.blocks[i].kind != FLYX_BLOCK_PLE) continue;
      const uint64_t nb = L.t(d.blocks[i].ple.table)->nbytes;
      if (nb <= ple_room) {
        ple_pins = size_add(ple_pins, size_t(nb));
        if (ple_room != UINT64_MAX) ple_room -= nb;
      }
    }
  }
  const size_t planned_pinned = size_add(required_pinned, ple_pins);
  bool ple_commit_ok = true;
  if (planned_pinned > 0 && !ensure_commit_headroom(planned_pinned)) {
    if (ple_pins > 0 && (required_pinned == 0 || ensure_commit_headroom(required_pinned))) {
      ple_commit_ok = false;
    } else {
      char size[32];
      std::snprintf(size, sizeof(size), "%.2f GB", double(required_pinned) / 1e9);
      throw OutOfHostMemory(std::string("out of host memory: ") + size +
                            " of page-locked host memory for this model could not be committed (system commit limit "
                            "reached). Close other programs to free commit memory, or use a smaller quantization");
    }
  }
  const auto& streamed = offload.stream.blocks;
  if (movable_weights || !streamed.empty() || offload.cold.pairs || offload.direct)
    m->offload = std::make_unique<OffloadRuntime>();
  // A wholly deferred load never allocates legacy planes. Set the slot policy before attaching any layers
  // so the planner owns the profile blend and the load does not rank or reorder its experts independently.
  if (offload.direct) m->offload->mapped_experts().set_movable(movable_weights);
  bool experts_reordered = false;  // mapped experts copied in the order of a profile (expert_load_order)
  bool preordered = movable_weights && m->opt.expert_hybrid;
#ifdef _WIN32
  preordered |= !movable_weights && m->opt.expert_load_order;
#endif
  if (preordered && offload.direct && m->opt.expert_adapt &&
      m->opt.expert_profile != "0") {
    experts_reordered = true;
    // Match the binder's target-then-drafter order for the profile fingerprint and page-score ties.
    for (bool draft : {false, true})
      for (int i = 0; i < d.n_blocks; ++i)
        if (bool(is_draft[size_t(i)]) == draft && d.blocks[i].kind == FLYX_BLOCK_MOE)
          bind_mapped_moe(L, d.blocks[i].moe, offload, nullptr);
    m->offload->mapped_experts().prepare_load();
    L.forget_read();  // the routers' fingerprints: their blocks read them again (moe)
  }
  std::unique_ptr<WeightLoader> streaming;
  if (movable_weights || !streamed.empty()) {
    auto& ring = m->offload->init_layers(size_t(d.n_blocks), !movable_weights && offload.bounce_layers);
    ring.set_weight_layers(move_layers);
    streaming = std::make_unique<WeightLoader>(m, d);
  }
  AdapterCarve carve;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    std::vector<AdapterPiece> pieces;
    int in[kRelLoras], out[kRelLoras];
    if (b.kind == FLYX_BLOCK_DV_LAYER) pieces = dv_adapters(L, b.dv_layer);
    if (b.kind == FLYX_BLOCK_ATTN) attn_dims(b.attn, in, out), pieces = block_adapters(L, b.attn.lora, 4, in, out);
    if (b.kind == FLYX_BLOCK_MLP) mlp_dims(b.mlp, in, out), pieces = block_adapters(L, b.mlp.lora, 3, in, out);
    if (b.kind == FLYX_BLOCK_GDN) gdn_dims(b.gdn, in, out), pieces = block_adapters(L, b.gdn.lora, 5, in, out);
    if (b.kind == FLYX_BLOCK_REL_ATTN)
      rel_dims(b.rel_attn, in, out), pieces = block_adapters(L, rel_lora_order(b.rel_attn).data(), kRelLoras, in, out);
    if (b.kind == FLYX_BLOCK_MOE) pieces = moe_adapters(b.moe);
    if (b.kind == FLYX_BLOCK_HEAD) {
      in[0] = b.head.hidden, out[0] = b.head.vocab;
      pieces = block_adapters(L, &b.head.lora, 1, in, out);
    }
    // The loader carves all adapters into shared allocations, including ones
    // used by another layer. A layer cannot release a slice independently.
    if (!pieces.empty()) keep(i);
    for (const auto& p : pieces) carve.size(p);
  }
  // The load estimate, the models' trees and the core's opening entries size adapters by adapter_sizing: the carve
  // these pieces make is the one they bill.
  expect(carve.left == interfaces::adapter_sizing::carve_elems(d),
         "adapters: the carve differs from adapter_sizing's (" + std::to_string(carve.left) + " vs " +
             std::to_string(interfaces::adapter_sizing::carve_elems(d)) + " elements)");
  for (size_t l = 0; l < move_layers.size(); ++l)
    if (!m->opt.layer_residency[l].dense_on_device)
      for (const int block : move_layers[l].blocks)
        expect(move_layer[size_t(block)] >= 0, "layer has weights used outside a staging lease");
  if (carve.left) carve.next = m->alloc<bf16>(carve.left);

  std::vector<int> host_ple;                            // PLE blocks whose table stays off the GPU
  const uint64_t pinned_before_bind = m->pinned_bytes;  // what the plan's pinned pages add from here
  uint64_t unplanned_pins = 0;                          // and pins the plan leaves out (a token table in host memory)
  // Where the core reads the file (flyx_file_reads), the target's experts, most of a MoE model's bytes, are queued in
  // the order pass 1 copies them, on the loader that copies them, so that the disk reads them while it binds
  // everything else: the core reads them in turn, as far ahead of their copies as its few buffers allow, and a read
  // the loader waits for goes first.  Not where experts are copied in another order: those come from the mapping,
  // whose page reads wait behind unbuffered reads of the same file in flight (NTFS: core/modelfile/load_reads.h), so
  // nothing is queued across tensors then.
  // expert_pack=publish: the target's MoE layers open registers only (deferred_moe_layer), by block; a layer's visits
  // share one description.  Their reads are not queued: the packer reads them after open.
  std::vector<std::shared_ptr<const PagedExpertLayer>> deferred_moe(size_t(d.n_blocks));
  if (m->opt.expert_pack_publish) {
    std::string globally;
    if (!movable_weights) globally = "no paged weight layers (layer_residency)";
    else if (!m->offload || !offload.direct) globally = "experts not on mapped pages";
    else if (m->opt.expert_hybrid) globally = "expert_hybrid";
    else if (experts_reordered) globally = "experts in a profile's order";
    std::map<std::pair<int, int>, std::shared_ptr<const PagedExpertLayer>> by_weights;
    std::map<std::string, int> legacy;  // why the others load as ever, and how many
    for (int i = 0; i < d.n_blocks; ++i) {
      if (is_draft[size_t(i)] || d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
      const flyx_moe_block& b = d.blocks[i].moe;
      const std::pair key{b.gate_up >= 0 ? b.gate_up : b.gate, b.down};
      if (const auto it = by_weights.find(key); it != by_weights.end()) {
        deferred_moe[size_t(i)] = it->second;
        if (!it->second) ++legacy["a visit of a layer loaded as ever"];
        continue;
      }
      std::string why;
      deferred_moe[size_t(i)] = by_weights[key] = deferred_moe_layer(m, d, b, offload, globally, &why);
      if (!deferred_moe[size_t(i)]) ++legacy[why];
    }
    if (m->verbose) {
      size_t layers = 0;
      for (const auto& [key, layer] : by_weights) layers += layer != nullptr;
      std::string others;
      for (const auto& [why, n] : legacy) others += (others.empty() ? "" : "; ") + why + " (" + std::to_string(n) + ")";
      std::fprintf(stderr, "flyx-cuda: expert_pack=publish: %zu MoE layers' experts left to their paged groups%s%s\n",
                   layers, others.empty() ? "" : ", the others loaded as legacy: ", others.c_str());
    }
  }
  if (L.reads_file() && !experts_reordered)
    for (int i = 0; i < d.n_blocks; ++i)
      if (!is_draft[size_t(i)] && d.blocks[i].kind == FLYX_BLOCK_MOE && !deferred_moe[size_t(i)])
        moe_ahead(move_layer[size_t(i)] >= 0 ? *streaming : L, d.blocks[i].moe, offload);
  // Pass 1: target, DV, and vision blocks.
  for (int i = 0; i < d.n_blocks; ++i) {
    if (is_draft[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    const bool archive = !streamed.empty() && streamed[size_t(i)];
    const int movable = move_layer[size_t(i)];
    const bool resident = movable < 0 || m->opt.layer_residency[size_t(movable)].dense_on_device;
    const bool host_embed = b.kind == FLYX_BLOCK_EMBED && !resident;
    WeightLoader& layers = archive || movable >= 0 ? *streaming : L;
    if (archive || movable >= 0) layers.select_resident_cache(!archive && resident);
    // A drafter can share either end of the target. Keep these planes independently
    // releasable so the paged binder can transfer ownership without keeping an arena copy.
    const bool separate = movable_weights && (b.kind == FLYX_BLOCK_HEAD || b.kind == FLYX_BLOCK_EMBED);
    m->packing = !archive && movable < 0 && !separate;
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: {
        EmbedBlock e;
        e.hidden = b.embed.hidden;
        e.vocab = b.embed.vocab;
        e.has_norm = b.embed.has_norm != 0;
        if (e.has_norm) e.norm = norm(layers, b.embed.norm);
        if (b.embed.scale > 0.f) e.scale = b.embed.scale;
        expect(e.scale == 1.f || !e.has_norm, "an embedding scaled and normed");
        e.host = !movable_weights && token_table_on_host(d, b.embed.table, m->opt.embed);
        const uint64_t pinned_before = m->pinned_bytes;
        // Host placement installs a directly readable pinned alias for row gathers.
        if (!host_embed) place_token_table(layers, d, b.embed.table, e, "the embedding", movable_weights);
        put_block(m, i, std::move(e));
        if (host_embed)
          m->offload->layers()->bind_host_embed(m, i, layers, b.embed.table, d.weights[b.embed.table].activations);
        unplanned_pins += m->pinned_bytes - pinned_before;
        break;
      }
      case FLYX_BLOCK_PLE: {
        // The table and its hash constants are the model's whatever the layer's placement: packed into the model's
        // arena as before (or the store off the card).  Only the layer's own weights below (key, value, norms, conv)
        // are its weight layer's (weight_layers(): the PLE leads its mixer), bound by that layer's loader.
        m->packing = !archive;
        PleBlock p;
        p.dims = b.ple;
        p.state = state_of(sm.sconv, b.ple.state, "PLE");
        const auto& t = *L.t(b.ple.table);
        p.dtype = t.dtype;
        p.scale = t.dtype == FLYX_DT_F8E4M3 ? float(L.scale_of(b.ple.table)) : 1.f;
        p.stride = size_t(t.nbytes / t.shape[0]);
        expect(t.dtype == FLYX_DT_F32 || t.dtype == FLYX_DT_BF16 || t.dtype == FLYX_DT_F16 ||
                   t.dtype == FLYX_DT_F8E4M3 || t.dtype == FLYX_DT_GGML_Q4_0 || t.dtype == FLYX_DT_GGML_Q5_0 ||
                   t.dtype == FLYX_DT_GGML_Q8_0 || t.dtype == FLYX_DT_GGML_IQ4_NL ||
                   t.dtype == FLYX_DT_GGML_Q5_1 || t.dtype == FLYX_DT_GGML_Q4_1,
               "unsupported packed PLE table dtype");
        auto upload = [&](const uint64_t* src, int count) {
          auto* dst = m->alloc<uint64_t>(count);
          L.upload_staged(dst, src, size_t(count) * sizeof(uint64_t));
          return dst;
        };
        p.dims.multipliers = upload(b.ple.multipliers, b.ple.ngram);
        p.dims.moduli = upload(b.ple.moduli, p.heads());
        p.dims.offsets = upload(b.ple.offsets, p.heads());
        if (m->ple_placement == FLYX_PLE_GPU) {
          auto* data = m->alloc<uint8_t>(t.nbytes);
          L.upload_staged(data, t.data, t.nbytes);
          p.table = data;
        } else {
          host_ple.push_back(i);  // its storage once the target's expert pages hold their pinned memory (below)
        }
        m->packing = !archive && movable < 0;
        p.key = layers.lin(b.ple.key);
        p.value = layers.lin(b.ple.value);
        p.nk = norm(layers, b.ple.norm_key);
        p.nq = norm(layers, b.ple.norm_query);
        p.nc = norm(layers, b.ple.norm_conv);
        p.conv = layers.vec(b.ple.conv_w);
        put_block(m, i, std::move(p));
        break;
      }
      case FLYX_BLOCK_HC:
        put_block(m, i, bind_hc(layers, b.hc, hc_dq));
        break;
      case FLYX_BLOCK_HEAD: {
        HeadBlock h;
        h.hidden = b.head.hidden;
        // replay_head's pre-head vector is the target head's input, the model's width.  The one head of another
        // width is the kv-shared MTP drafter's own (Gemma 4's assistant's), bound here beside the target's; its block
        // checks it in Pass 2.
        bool drafters_own = false;
        for (int j = 0; j < d.n_blocks && !drafters_own; ++j)
          drafters_own = d.blocks[j].kind == FLYX_BLOCK_KV_SHARED_MTP && d.blocks[j].kv_shared_mtp.head == i &&
                         d.blocks[j].kv_shared_mtp.target_head != i;
        expect(h.hidden == m->hidden || drafters_own, "head hidden width does not match model hidden width");
        h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
        h.softcap = b.head.softcap;
        h.norm = head_norm(layers, b.head.norm);
        if (layers.packable(b.head.w)) {
          h.wb = layers.pack(b.head.w);  // a tied head: the embedding's blocks
          h.wb.rows = h.vocab;      // truncate padded output rows to vocab_out
        } else {
          h.w = layers.mat(b.head.w);
        }
        const int in = b.head.hidden, out = b.head.vocab;  // its adapter's b: every row of w's
        h.lora = block_lora(L, &b.head.lora, 1, &in, &out, carve);
        put_block(m, i, std::move(h));
        break;
      }
      case FLYX_BLOCK_ATTN: {
        auto a = attention(layers, b.attn, sm, carve);
        m->states.kv.at(a.kv).sparse = a.index_state >= 0;
        put_block(m, i, std::move(a));
        break;
      }
      case FLYX_BLOCK_GDN: put_block(m, i, gdn(layers, b.gdn, sm, carve)); break;
      case FLYX_BLOCK_MLP: put_block(m, i, mlp(layers, b.mlp, carve, DraftQuant::kNone, &d)); break;
      case FLYX_BLOCK_PER_LAYER_INPUT: {  // Gemma 4's E2B / E4B
        const auto& q = b.per_layer_input;
        PerLayerInputBlock p;
        p.layers = q.layers;
        p.dim = q.dim;
        p.table.hidden = q.layers * q.dim;
        p.table.vocab = q.vocab;
        const uint64_t pinned_before = m->pinned_bytes;
        place_token_table(L, d, q.table, p.table, "the per-layer input table");  // its rows gathered as an embedding's
        unplanned_pins += m->pinned_bytes - pinned_before;
        p.w_proj = L.lin(q.proj);
        p.norm = norm(L, q.norm);
        p.table_scale = q.table_scale;
        p.proj_scale = q.proj_scale;
        p.mix = q.mix;
        expect(q.dim > 0 && q.layers > 0 && q.hidden == d.hidden && q.norm.w >= 0,
               "a per-layer input block's dimensions, or its norm without a weight");
        put_block(m, i, std::move(p));
        break;
      }
      case FLYX_BLOCK_REL_ATTN: put_block(m, i, rel_attn(layers, b.rel_attn, sm, carve)); break;
      case FLYX_BLOCK_MOE:
        put_block(m, i, legacy_moe(layers, b.moe, sm, offload, carve, d, deferred_moe[size_t(i)]));
        break;
      case FLYX_BLOCK_DV: {
        const int e = ref(i, b.dv.embed, FLYX_BLOCK_EMBED, "embedding");
        const int head = ref(i, b.dv.head, FLYX_BLOCK_HEAD, "head");
        expect(block<EmbedBlock>(m, e).table && block<HeadBlock>(m, head).w,
               "the DV drafter reads a bf16 embedding and head");
        expect(m->dv_block < 0, "more than one DV drafter");
        expect(m->head_block < 0 || m->head_block == head, "drafters that read different heads");
        m->dv_block = i;
        m->head_block = head;
        put_block(m, i, dv(L, d, b.dv, sm));
        break;
      }
      case FLYX_BLOCK_DV_LAYER: put_block(m, i, dv_layer(L, d, b.dv_layer, carve)); break;
      case FLYX_BLOCK_VISION_STEM: put_block(m, i, vision_stem(L, b.vision_stem)); break;
      case FLYX_BLOCK_VIT_ATTN: put_block(m, i, vit_attn(L, b.vit_attn)); break;
      case FLYX_BLOCK_VIT_MLP: put_block(m, i, vit_mlp(L, b.vit_mlp)); break;
      case FLYX_BLOCK_VISION_MERGE: put_block(m, i, vision_merge(L, b.vision_merge)); break;
      default: throw std::runtime_error("block kind " + std::to_string(b.kind) + ": not implemented by this backend");
    }
    if (archive) {
      streaming->finish_stream_block();
      m->offload->layers()->archive(m, i);
    }
    if (movable >= 0) {
      if (!resident) streaming->finish_stream_block(true);
      if (!host_embed) m->offload->layers()->bind_movable(m, i, resident);
    }
    L.trim_read();
    if (streaming) streaming->trim_read();
  }
  m->packing = true;
  if (streaming) {
    streaming->finish();
    m->offload->layers()->allocate(m);
  }
  // A PLE table off the GPU.  Whole on the host it is pinned for the kernels to read its rows in place, out of the
  // page-locked memory the plan's pinned pages leave (ple_pinned_room, as the estimate chose): the experts' are taken
  // above, a drafter's still owed.  Short of that, auto's table is read from its file on demand (host_ple_placement:
  // rather than a pageable copy of its size); one the options keep on the host, or with no file, is copied whole.
  for (const int i : host_ple) {
    auto& p = block<PleBlock>(m, i);
    const auto& t = *L.t(d.blocks[i].ple.table);
    const uint64_t pinned_since = m->pinned_bytes - std::min<uint64_t>(m->pinned_bytes, pinned_before_bind);
    const uint64_t taken = pinned_since - std::min(pinned_since, unplanned_pins);
    const uint64_t owed = offload.pinned_bytes - std::min<uint64_t>(offload.pinned_bytes, taken);
    // A budget the options fix (pinned_host_mb) is not net of what this model pinned; the live one is.
    const uint64_t pinned_room = ple_pinned_room(
        query_pinned_budget(m->opt), 0, m->opt.pinned_host_mb >= 0 ? size_add(m->pinned_bytes, owed) : owed);
    int placement = m->ple_placement;
    if (placement == FLYX_PLE_HOST && ple_commit_ok && t.nbytes <= pinned_room) {
      void* host = nullptr;
      if (cudaHostAlloc(&host, t.nbytes, cudaHostAllocMapped) == cudaSuccess) {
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
    if (!p.table) {
      if (placement == FLYX_PLE_HOST && m->ple_auto)
        placement = interfaces::host_ple_placement(t.nbytes, t.read_at != nullptr, UINT64_MAX, m->ple_hot_bytes, 0);
      backends::PackedRows::Options io;
      io.io_depth = ple_io_depth(d.blocks[i].ple, p.stride, m->opt);
      io.io_threads = std::min(io.io_threads, io.io_depth);
      p.store = std::make_shared<backends::PackedRows>(t, placement, m->ple_hot_bytes, 0, io);
      m->ple_stores.push_back(p.store);
      m->host_bytes += p.store->storage_bytes();
    }
    if (m->verbose) {
      const char* where = p.table                         ? "pinned host memory, its rows read in place"
                          : placement == FLYX_PLE_HOST    ? "a pageable copy in host memory"
                          : placement == FLYX_PLE_HYBRID ? "its file, rows read on demand through a row cache"
                                                          : "its file, rows read on demand";
      const std::string room = pinned_room == UINT64_MAX ? "unbounded" : std::to_string(pinned_room / 1000000) + " MB";
      std::fprintf(stderr, "flyx-cuda: n-gram table %.2f GB in %s (%.2f GB of host memory; pinned room left %s)\n",
                   double(t.nbytes) / 1e9, where, double(p.table ? t.nbytes : p.store->storage_bytes()) / 1e9,
                   room.c_str());
    }
  }
  L.trim_read();  // a table copied whole (read on demand through its file otherwise)

  // Decide drafter quantization for Pass 2 from draft_weights policy, target precision, and remaining VRAM.
  const DraftQuants q = resolve_draft_quant(d, m->opt.draft_weights, tq);

  // Pass 2: MTP and block drafters, stream-quantized directly into final VRAM allocations. The
  // embedding and head they read were bound in Pass 1.
  const size_t pre_draft_bytes = m->bytes;
  const std::vector<char> mtp_part_block = movable_weights ? mtp_part_blocks_of(d) : std::vector<char>{};
  m->mtp_part_allocs.clear();
  for (int i = 0; i < d.n_blocks; ++i) {
    if (!is_draft[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    // On the paged path, bind Inkling-2 drafters with individual m->allocs entries so bind_paged_weights migrates them
    // into the drafter_weights ObjectTable object (rather than permanently packing them in m->arena).  So too the
    // blocks of an MTP layer's drafter parts, whose new allocations are recorded as the MTP layer's own.
    const bool unpack_mtp = !mtp_part_block.empty() && mtp_part_block[size_t(i)];
    const bool unpack_drafter =
        unpack_mtp || (movable_weights && (b.kind == FLYX_BLOCK_DSPARK || b.kind == FLYX_BLOCK_DSPARK_LAYER ||
                                           b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER));
    std::set<const void*> allocs_before;
    if (unpack_mtp)
      for (const auto& entry : m->allocs) allocs_before.insert(entry.first);
    if (unpack_drafter) m->packing = false;
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: put_block(m, i, attention(L, b.attn, sm, carve, q.mtp)); break;
      case FLYX_BLOCK_MLP: put_block(m, i, mlp(L, b.mlp, carve, q.mtp)); break;
      case FLYX_BLOCK_MOE: put_block(m, i, legacy_moe(L, b.moe, sm, offload, carve, d)); break;  // the plan's, as the target's
      case FLYX_BLOCK_HC: put_block(m, i, bind_hc(L, b.hc, hc_dq)); break;
      case FLYX_BLOCK_MTP: {
        MtpBlock t;
        t.embed = ref(i, b.mtp.embed, FLYX_BLOCK_EMBED, "embedding");
        t.head = ref(i, b.mtp.head, FLYX_BLOCK_HEAD, "head");
        t.attn = ref(i, b.mtp.attn, FLYX_BLOCK_ATTN, "attention");
        expect(b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
                   (d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MLP || d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE),
               "block " + std::to_string(i) + " names no MLP or MoE block");
        t.mlp = b.mtp.mlp;
        expect(!block_rank(d.blocks[t.attn].attn.lora, 4) &&
                   (d.blocks[t.mlp].kind != FLYX_BLOCK_MLP || !block_rank(d.blocks[t.mlp].mlp.lora, 3)) &&
                   (d.blocks[t.mlp].kind != FLYX_BLOCK_MOE || !block_rank(d.blocks[t.mlp].moe.lora, 3)),
               "an MTP layer with adapters (its draft steps run its blocks without them)");
        if (b.mtp.has_hc) {
          t.has_hc = true;
          t.hc_attn = ref(i, b.mtp.hc_attn, FLYX_BLOCK_HC, "HC attn");
          t.hc_ffn = ref(i, b.mtp.hc_ffn, FLYX_BLOCK_HC, "HC ffn");
          t.hc_head = ref(i, b.mtp.hc_head, FLYX_BLOCK_HC, "HC head");
          const auto& ha = d.blocks[t.hc_attn].hc;
          const auto& hf = d.blocks[t.hc_ffn].hc;
          const auto& hh = d.blocks[t.hc_head].hc;
          expect(ha.phase == FLYX_HC_MIX && hf.phase == FLYX_HC_MIX && hh.phase == FLYX_HC_COLLAPSE &&
                     ha.streams >= 2 && ha.streams <= FLYX_MAX_ROWS && ha.streams == hf.streams &&
                     ha.streams == hh.streams && ha.hidden == m->hidden && hf.hidden == m->hidden &&
                     hh.hidden == m->hidden,
                 "invalid HC blocks on MTP drafter");
        }
        expect(t.has_hc || (b.mtp.norm.w >= 0 && d.blocks[t.mlp].kind == FLYX_BLOCK_MLP),
               "non-HC MTP block requires an MLP block and output norm");
        // mtp_draft runs an HC layer's MLP as a body (no norm) and a plain layer's with its norm and residual add.
        if (d.blocks[t.mlp].kind == FLYX_BLOCK_MLP)
          expect(bool(d.blocks[t.mlp].mlp.body_only) == t.has_hc,
                 "an MTP layer's MLP is a body (body_only) exactly when the layer has hyper-connections");
        else
          expect(d.blocks[t.mlp].moe.body_only != 0, "an HC MTP layer's MoE block must be body_only");
        t.norm_emb = norm(L, b.mtp.norm_emb);
        t.norm_hidden = norm(L, b.mtp.norm_hidden);
        t.norm = b.mtp.norm.w >= 0 ? norm(L, b.mtp.norm) : Norm{nullptr, 0.f, float(b.mtp.norm.eps)};
        t.fc = L.lin_quant(b.mtp.fc, q.mtp);
        expect(b.mtp.ring >= 0 && b.mtp.ring < d.n_states && sm.ring[size_t(b.mtp.ring)], "MTP block names no ring");
        expect(m->mtp_block < 0, "more than one MTP drafter");
        m->mtp_block = i;
        if (m->head_block < 0) m->head_block = t.head;
        put_block(m, i, std::move(t));
        break;
      }
      case FLYX_BLOCK_DFLASH2:
      case FLYX_BLOCK_DSPINE: {  // the block drafter (m->dflash_block): DFlash2's block, or DSpine's with its bridge
        const bool spine = b.kind == FLYX_BLOCK_DSPINE;
        const int e = ref(i, spine ? b.dspine.embed : b.dflash2.embed, FLYX_BLOCK_EMBED, "embedding");
        const int head = ref(i, spine ? b.dspine.head : b.dflash2.head, FLYX_BLOCK_HEAD, "head");
        const auto& E = block<EmbedBlock>(m, e);
        const auto& Hd = block<HeadBlock>(m, head);
        expect((E.table || E.blk.data) && (Hd.w || Hd.wb.data),
               std::string("the ") + (spine ? "DSpine" : "DFlash2") +
                   " drafter reads an embedding and a head of bf16 or packed GGML blocks");
        expect(m->dflash_block < 0, "more than one block drafter");
        m->dflash_block = i;
        if (m->head_block < 0) m->head_block = head;
        put_block(m, i, spine ? dspine(L, d, b.dspine, sm, q.dspine) : dflash(L, d, b.dflash2, sm, q.dflash));
        break;
      }
      case FLYX_BLOCK_DFLASH2_LAYER: put_block(m, i, dflash_layer(L, b.dflash2_layer, q.dflash)); break;
      case FLYX_BLOCK_DSPARK: {
        const int e = ref(i, b.dspark.embed, FLYX_BLOCK_EMBED, "embedding");
        const int head = ref(i, b.dspark.head, FLYX_BLOCK_HEAD, "head");
        const auto& E = block<EmbedBlock>(m, e);
        const auto& Hd = block<HeadBlock>(m, head);
        expect((E.table || E.blk.data) && (Hd.w || Hd.wb.data),
               "the DSpark drafter reads an embedding and a head of bf16 or packed GGML blocks");
        expect(m->dspark_block < 0, "more than one DSpark drafter");
        m->dspark_block = i;
        if (m->head_block < 0) m->head_block = head;
        put_block(m, i, dspark(L, d, b.dspark, sm));
        break;
      }
      case FLYX_BLOCK_DSPARK_LAYER: put_block(m, i, dspark_layer(L, b.dspark_layer, sm, q.dspark)); break;
      case FLYX_BLOCK_DSPINE_LAYER: put_block(m, i, dspine_layer(L, b.dspine_layer, q.dspine)); break;
      case FLYX_BLOCK_EAGLE4: {
        ref(i, b.eagle4.embed, FLYX_BLOCK_EMBED, "embedding");
        expect(m->eagle4_block < 0 && m->dflash_block < 0, "more than one drafter of the target's taps");
        expect(b.eagle4.ring >= 0 && b.eagle4.ring < d.n_states && sm.ring[size_t(b.eagle4.ring)],
               "EAGLE-4 block names no ring");
        m->eagle4_block = i;
        put_block(m, i, eagle4(L, d, b.eagle4, sm, q.eagle4));
        break;
      }
      case FLYX_BLOCK_KV_SHARED_MTP: {
        const auto& g = b.kv_shared_mtp;
        KvSharedMtpBlock t;
        t.hidden = g.hidden;
        t.target_hidden = g.target_hidden;
        t.vocab = g.vocab;
        t.embed = ref(i, g.embed, FLYX_BLOCK_EMBED, "embedding");
        t.head = ref(i, g.head, FLYX_BLOCK_HEAD, "head");
        t.target_head = ref(i, g.target_head, FLYX_BLOCK_HEAD, "head");
        t.first_layer = g.first_layer;
        t.layers = g.layers;
        if (g.centroids >= 0) {  // its clustered head (E2B / E4B)
          const int V = g.vocab;
          expect(g.n_centroids > 0 && V % g.n_centroids == 0 && g.top_k > 0 &&
                     g.top_k <= std::min(g.n_centroids, kWalkMax) &&
                     cluster_pick_room(g.n_centroids, g.top_k, V / g.n_centroids, ops::kMtpCands).end <=
                         std::max(V, kDraftPickFloats),
                 "the kv-shared MTP drafter: clusters that do not split its vocabulary, or more than its pick's room");
          t.centroids = L.lin(g.centroids);
          t.n_centroids = g.n_centroids;
          t.top_k = g.top_k;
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
          t.token_order = m->alloc<int>(order.size());
          L.copy_to_dst(t.token_order, order.data(), order.size() * sizeof(int));
        }
        expect(g.target_hidden == d.hidden && d.blocks[t.head].head.hidden == g.hidden &&
                   d.blocks[t.head].head.vocab == g.vocab,
               "the kv-shared MTP drafter: its widths are not its head's and its target's");
        for (int j = 0; j < g.layers; ++j) {
          const flyx_attn_block& a = d.blocks[g.first_layer + 2 * j].attn;
          const flyx_mlp_block& f = d.blocks[g.first_layer + 2 * j + 1].mlp;
          expect(a.kv_shared && a.hidden == g.hidden && f.hidden == g.hidden,
                 "the kv-shared MTP drafter: a layer of another width, or one with K/V of its own");
          // Its draft steps (regions/layers.cpp kv_shared_mtp_draft) run q, its norms, rotary and window, o, the norm
          // after o and mlp_body; kv_shared refused an output gate, q's bias, sinks and the attention's adapters.
          expect(a.o_b < 0 && a.mrope_section[0] == 0 && a.mrope_section[1] == 0 && a.mrope_section[2] == 0 &&
                     !a.has_indexer && !a.body_only && a.has_post_norm && !block_rank(f.lora, 3) && !f.has_per_layer,
                 "the kv-shared MTP drafter: a layer with what its draft steps do not run (o's bias, 3D rotary, an "
                 "indexer, adapters, a per-layer stage), or without its norm after o");
        }
        expect(g.float_weights == FLYX_DRAFT_WEIGHTS_AUTO || g.float_weights == FLYX_DRAFT_WEIGHTS_EXACT ||
                   g.float_weights == FLYX_DRAFT_WEIGHTS_Q8 || g.float_weights == FLYX_DRAFT_WEIGHTS_NVFP4,
               "the kv-shared MTP drafter's float linears: the backend's own, as stored, Q8_0 or NVFP4");
        t.pre_proj = L.lin_quant(g.pre_proj, q.mtp);
        t.post_proj = L.lin_quant(g.post_proj, q.mtp);
        expect(g.ring >= 0 && g.ring < d.n_states && sm.ring[size_t(g.ring)] &&
                   d.states[g.ring].width == g.target_hidden,
               "the kv-shared MTP drafter names no ring of its target's width");
        expect(m->mtp_block < 0 && m->eagle4_block < 0 && m->kv_shared_mtp_block < 0,
               "the kv-shared MTP drafter beside another drafter of its kind (MTP's, EAGLE-4's)");
        m->kv_shared_mtp_block = i;
        put_block(m, i, std::move(t));
        break;
      }
      default: throw std::runtime_error("unexpected draft block kind " + std::to_string(b.kind));
    }
    if (unpack_drafter) m->packing = true;
    if (unpack_mtp)
      for (const auto& entry : m->allocs)
        if (!allocs_before.count(entry.first)) m->mtp_part_allocs.insert(entry.first);
    L.trim_read();
  }
  // EAGLE-4 keeps its state where MTP keeps its own (the sequence's ring, its draft tokens and candidates): never both
  // (models/model.cpp leaves an MTP layer out beside EAGLE-4)
  expect(m->eagle4_block < 0 || m->mtp_block < 0, "an EAGLE-4 drafter beside an MTP layer");
  // The precision the drafts run at, as their linears hold it (not the policy asked: a packed file can stay as it is):
  // a block drafter's when there is one (DFlash2's before DSpark's), else MTP's.
  const std::string mtp_held = held_precision(drafter_lins(m, m->mtp_block));
  const std::string dflash_held = held_precision(drafter_lins(m, m->dflash_block));
  const std::string dspark_held = held_precision(drafter_lins(m, m->dspark_block));
  const std::string eagle4_held = held_precision(drafter_lins(m, m->eagle4_block));
  const std::string kv_shared_mtp_held = held_precision(drafter_lins(m, m->kv_shared_mtp_block));
  if (m->kv_shared_mtp_block >= 0) m->active_draft_weights = kv_shared_mtp_held;
  else if (m->eagle4_block >= 0) m->active_draft_weights = eagle4_held;
  else if (m->dflash_block >= 0) m->active_draft_weights = dflash_held;
  else if (m->dspark_block >= 0) m->active_draft_weights = dspark_held;
  else if (m->mtp_block >= 0) m->active_draft_weights = mtp_held;
  else if (m->dv_block >= 0) m->active_draft_weights = "exact";
  if (m->verbose && (m->mtp_block >= 0 || m->dflash_block >= 0 || m->dspark_block >= 0 || m->eagle4_block >= 0 ||
                     m->kv_shared_mtp_block >= 0)) {
    std::string what;
    auto say = [&](const char* name, const std::string& held) {
      what += (what.empty() ? "" : ", ") + std::string(name) + "=" + held;
    };
    if (m->mtp_block >= 0) say("mtp", mtp_held);
    if (m->dflash_block >= 0) say(block<DFlashBlock>(m, m->dflash_block).name(), dflash_held);
    if (m->dspark_block >= 0) say("dspark", dspark_held);
    if (m->eagle4_block >= 0) say("eagle4", eagle4_held);
    if (m->kv_shared_mtp_block >= 0) say("kv-shared mtp", kv_shared_mtp_held);
    std::fprintf(stderr, "flyx-cuda: drafter weights %s (%.2f GB on GPU)\n", what.c_str(),
                 double(m->bytes - pre_draft_bytes) / 1e9);
  }
  // Assign disjoint per-row tap offsets so multiple tap-consuming drafters (e.g. DSpark + DFlash2) can coexist.
  int64_t tap_off = 0;  // kernel_limits checked the total before binding
  for (Block& blk : m->blocks) {
    if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      df->feats_offset = int(tap_off);
      tap_off += int64_t(df->n_taps) * df->target_hidden;
    } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
      ds->feats_offset = int(tap_off);
      tap_off += int64_t(ds->n_taps) * m->hidden;
    } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
      e->feats_offset = int(tap_off);
      tap_off += int64_t(e->n_taps) * e->target_hidden;
    }
  }
  // FLYX_NODE_RES_MIX names a [hidden] vector by its weight index (Inkling-2's output_res_query), and no block
  // owns it: the vectors of that shape that no block's binding read go on the device for it.  A block's own vectors
  // stay where the block put them (a vision block's in host memory or on disk when the options say so, a drafter's
  // in the layout its kernels read), so a model without such a node holds nothing more for it.
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_tensor_view* v = d.weights[w].t;
    if (v && v->ndim == 1 && v->shape[0] == d.hidden && WeightLoader::numbers(v) && !L.asked(w) &&
        (!streaming || !streaming->asked(w)))
      m->vec_weights[w] = L.vec(w);
  }
  // What the packer of the deferred layers reads (flyx_bmodel::deferred_expert_weights): every weight's description,
  // index for index, copied; the bytes of those the deferred layers name, none of the others'.
  m->clear_deferred_expert_weights();
  if (std::any_of(deferred_moe.begin(), deferred_moe.end(), [](const auto& l) { return l != nullptr; })) {
    std::vector<char> named(size_t(std::max(d.n_weights, 0)), 0);
    for (const auto& layer : deferred_moe)
      if (layer)
        for (const PagedExpertProjection* p : {&layer->gate_up, &layer->up, &layer->down})
          for (const int w : p->weights) named.at(size_t(w)) = 1;
    auto copy = [&](const flyx_tensor_view* v, bool bytes) -> const flyx_tensor_view* {
      if (!v) return nullptr;
      auto& [view, name] = m->deferred_expert_views.emplace_back(*v, v->name ? std::string(v->name) : std::string());
      if (v->name) view.name = name.c_str();
      if (!bytes) {
        view.data = nullptr;
        view.file = nullptr;
        view.file_offset = 0;
        view.read_at = nullptr;
      }
      return &view;
    };
    m->deferred_expert_weights.resize(named.size());
    for (size_t w = 0; w < named.size(); ++w) {
      const flyx_weight& from = d.weights[w];
      flyx_weight& to = m->deferred_expert_weights[w];
      to = from;
      to.t = copy(from.t, named[w]);
      to.scale = copy(from.scale, named[w]);
      to.scale2 = copy(from.scale2, named[w]);
    }
  }
  m->vision_disk.flush_clean();
  m->packing = false;
  L.finish();
  if (offload.cold.pairs) m->offload->init_experts(m, offload);
  if (offload.prefill_slots[0]) m->offload->mapped_experts().init_prefill(m, offload.prefill_slots);
  if (m->offload && m->offload->maps_experts()) {
    m->offload->mapped_experts().set_split(std::move(offload.groups));
    m->offload->mapped_experts().load_profile();
    m->offload->mapped_experts().start_hybrid(m);
    m->offload->mapped_experts().measure_reads(m);
  }
  if (m->offload) m->offload->init_cold_executor(m);
  if (times) {
    *times = L.times();
    if (streaming) {
      times->pack_s += streaming->times().pack_s;
      times->copy_s += streaming->times().copy_s;
      times->read_s += streaming->times().read_s;
      times->file_bytes += streaming->times().file_bytes;
    }
  }
}

#endif
void SkeletonDataDeleter::operator()(SkeletonData* p) const noexcept { delete p; }

Block bind_single_block(WeightLoader& L, const flyx_model_desc& d, int block_index, const StateMap& sm,
                        const DraftQuants& dq, DraftQuant hc_dq, bool is_draft,
                        const std::shared_ptr<const PagedExpertLayer>& deferred,
                        const EmbedBlock* tied_embed_src, int tied_embed_weight,
                        const PleBlock* existing_ple) {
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
      h.softcap = b.head.softcap;
      h.norm = head_norm(L, b.head.norm);
      if (tied_embed_src && tied_embed_weight >= 0 && b.head.w == tied_embed_weight) {
        h.w = tied_embed_src->table;
        h.wb = tied_embed_src->blk;
        if (h.wb.data) h.wb.rows = h.vocab;
      } else if (L.packable(b.head.w)) {
        h.wb = L.pack(b.head.w);
        h.wb.rows = h.vocab;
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
    case FLYX_BLOCK_HC:
      return Block{bind_hc(L, b.hc, hc_dq)};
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
      t.fc = L.lin_quant(b.mtp.fc, dq.mtp);
      return Block{std::move(t)};
    }
    case FLYX_BLOCK_DFLASH2: {
      DFlashBlock f = dflash(L, d, b.dflash2, sm, dq.dflash);
      if (size_t(block_index) < m->blocks.size())
        if (const auto* prev = std::get_if<DFlashBlock>(&m->blocks[size_t(block_index)]))
          f.feats_offset = prev->feats_offset;
      return Block{std::move(f)};
    }
    case FLYX_BLOCK_DFLASH2_LAYER:
      return Block{dflash_layer(L, b.dflash2_layer, dq.dflash)};
    case FLYX_BLOCK_DSPARK: {
      DSparkBlock f = dspark(L, d, b.dspark, sm);
      if (size_t(block_index) < m->blocks.size())
        if (const auto* prev = std::get_if<DSparkBlock>(&m->blocks[size_t(block_index)]))
          f.feats_offset = prev->feats_offset;
      return Block{std::move(f)};
    }
    case FLYX_BLOCK_DSPARK_LAYER:
      return Block{dspark_layer(L, b.dspark_layer, sm, dq.dspark)};
    case FLYX_BLOCK_DSPINE: {
      DFlashBlock f = dspine(L, d, b.dspine, sm, dq.dspine);
      if (size_t(block_index) < m->blocks.size())
        if (const auto* prev = std::get_if<DFlashBlock>(&m->blocks[size_t(block_index)]))
          f.feats_offset = prev->feats_offset;
      return Block{std::move(f)};
    }
    case FLYX_BLOCK_DSPINE_LAYER:
      return Block{dspine_layer(L, b.dspine_layer, dq.dspine)};
    case FLYX_BLOCK_EAGLE4: {
      Eagle4Block e = eagle4(L, d, b.eagle4, sm, dq.eagle4);
      if (size_t(block_index) < m->blocks.size())
        if (const auto* prev = std::get_if<Eagle4Block>(&m->blocks[size_t(block_index)]))
          e.feats_offset = prev->feats_offset;
      return Block{std::move(e)};
    }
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
    case FLYX_BLOCK_DV:
      return Block{dv(L, d, b.dv, sm)};
    case FLYX_BLOCK_DV_LAYER:
      return Block{dv_layer(L, d, b.dv_layer, carve)};
    default:
      throw std::runtime_error("bind_single_block: unsupported block kind " + std::to_string(b.kind));
  }
}

void queue_block_dense_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host) {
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
    case FLYX_BLOCK_ATTN:
      q(b.attn.q); q(b.attn.k); q(b.attn.v); q(b.attn.o);
      if (b.attn.has_indexer) { q(b.attn.index_q); q(b.attn.index_k); }
      break;
    case FLYX_BLOCK_GDN:
      q(b.gdn.qkv); q(b.gdn.z); q(b.gdn.b); q(b.gdn.a); q(b.gdn.out);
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
    case FLYX_BLOCK_DFLASH2: q(b.dflash2.fc); q(b.dflash2.sel_hid); q(b.dflash2.sel_pred); q(b.dflash2.sel_succ); break;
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
    case FLYX_BLOCK_DV:
      q(b.dv.mask_emb); q(b.dv.res_in); q(b.dv.res_out); q(b.dv.sel_a); q(b.dv.sel_h); q(b.dv.sel_b);
      break;
    case FLYX_BLOCK_DV_LAYER:
      for (int li = 0; li < FLYX_LINS; ++li) { q(b.dv_layer.lora[li].a); q(b.dv_layer.lora[li].b); }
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
    for (Norm* n : {&a->norm, &a->q_norm, &a->k_norm, &a->index_q_norm, &a->index_k_norm, &a->post_norm})
      track_norm(*n);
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
  } else if (auto* hc = std::get_if<HcBlock>(&blk)) {
    track_lin(hc->down_inject);
    track_lin(hc->down);
    track_lin(hc->inject);
    track_lin(hc->up);
    track_norm(hc->norm);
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
    for (Lin* l : {&f->shared_gu, &f->shared_down, &f->router}) track_lin(*l);
    for (Norm* n : {&f->norm, &f->post_norm, &f->out_norm}) track_norm(*n);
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
  } else if (auto* v = std::get_if<DvBlock>(&blk)) {
    track_norm(v->norm);
    track(v->mask_emb);
    track_lin(v->res_in);
    track_lin(v->res_out);
    track(v->sel_a);
    track(v->sel_h);
    track(v->sel_b);
    track(v->sel_ta);
    track(v->sel_tb);
  } else if (auto* vl = std::get_if<DvLayer>(&blk)) {
    track_norm(vl->norm);
    track_norm(vl->post_norm);
    for (Lin* x : {&vl->a_qkv, &vl->a_o, &vl->a_gu, &vl->a_down, &vl->b_q, &vl->b_k, &vl->b_v, &vl->b_o, &vl->b_gate,
                   &vl->b_up, &vl->b_down})
      track_lin(*x);
  }
}

size_t paged_gather_bytes(const flyx_bmodel* m, int pairs) {
  if (!m || pairs <= 0) return 0;
  if (m->offload && m->offload->maps_experts()) return m->offload->mapped_experts().gather_bytes(pairs);
  size_t most = 0;
  auto proj_bytes = [&](const PagedExpertProjection& p) -> size_t {
    if (p.experts <= 0) return 0;
    const size_t e = size_t(p.experts);
    return checkpoint_align(size_mul(size_t(pairs), p.layout.payload_bytes() / e)) +
           checkpoint_align(size_mul(size_t(pairs), p.layout.scale_bytes() / e)) +
           checkpoint_align(size_mul(size_t(pairs), p.layout.e8_bytes() / e)) + size_t(pairs) * sizeof(float);
  };
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || !moe->described_experts || moe->described_experts->biased) continue;
    const PagedExpertLayer& dl = *moe->described_experts;
    most = std::max({most, proj_bytes(dl.gate_up), proj_bytes(dl.down)});
    if (dl.separate) most = std::max(most, proj_bytes(dl.up));
  }
  return most;
}

// This machine's decode expert profile for a skeleton load's paged expert layers (flyx_bmodel::expert_profile):
// described as a mapped load describes its layers (bind_mapped_moe: the same views, keys and order, so the same file
// where it maps them all), read for the planner's seed (expert_prior_scores) and merged at the paged runtime's request
// boundaries (paged::profile_request_boundary).  Without it the planner places a skeleton load's experts by the model's
// prior alone, and no request adds to the file.
static void describe_skeleton_profile(flyx_bmodel* m, const flyx_model_desc& d, const SkeletonData& sk) {
  if (sk.expert_layers.empty()) return;
  m->skeleton_profile = std::make_shared<ExpertAddressSpace>();
  ExpertAddressSpace& profile = *m->skeleton_profile;
  auto t = [&](int w) { return w >= 0 && w < d.n_weights ? d.weights[w].t : nullptr; };
  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    if (!sk.expert_layers.count(int(p))) continue;
    const flyx_moe_block* moe = nullptr;
    for (int wl : sk.phys_wls[p]) {
      for (int bi : sk.weight_layers[size_t(wl)].blocks)
        if (!moe && sk.blocks[size_t(bi)].kind == FLYX_BLOCK_MOE) moe = &sk.blocks[size_t(bi)].moe;
    }
    if (!moe) continue;
    const flyx_moe_block& b = *moe;
    const int gate = b.gate_up < 0 ? b.gate : b.gate_up;
    const std::array views{t(b.router), b.router_bias >= 0 ? t(b.router_bias) : nullptr, t(gate), t(b.down)};
    profile.describe_layer(m, gate, b.down, /*resident=*/0, size_t(b.n_experts), views,
                           b.separate_gate_up ? b.up : -1, b.gate_up < 0 ? t(b.up) : nullptr, b.expert_prior);
  }
  profile.set_movable(true);  // the planner ranks: load_profile reads the file's blend for it alone
  profile.load_profile();
}

void bind_skeleton(flyx_bmodel* m, const flyx_model_desc& d, std::optional<uint64_t> free_pinned_ram_bytes) {
  (void)free_pinned_ram_bytes;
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

  sk.weight_layers = weight_layers(sd, sk.is_draft);
  std::vector<int> dense_wl;
  for (size_t i = 0; i < sk.weight_layers.size(); ++i) {
    if (sk.weight_layers[i].kind == FLYX_WEIGHT_EMBED) sk.embed_wl = int(i);
    else if (sk.weight_layers[i].kind == FLYX_WEIGHT_HEAD) sk.head_wl = int(i);
    else if (sk.weight_layers[i].kind == FLYX_WEIGHT_DENSE_LAYER) dense_wl.push_back(int(i));
  }
  std::unordered_map<uint64_t, int> phys_key_map;
  for (int wl : dense_wl) {
    uint64_t key = 0;
    for (int bi : sk.weight_layers[size_t(wl)].blocks) {
      const flyx_block& b = sd.blocks[bi];
      if (b.kind == FLYX_BLOCK_MOE) {
        const int gate = b.moe.gate_up >= 0 ? b.moe.gate_up : b.moe.gate;
        key = (uint64_t(1u) << 61) | (uint64_t(uint32_t(gate)) << 32) | uint64_t(uint32_t(b.moe.down));
        break;
      }
    }
    if (!key) {
      for (int bi : sk.weight_layers[size_t(wl)].blocks) {
        const flyx_block& b = sd.blocks[bi];
        if (b.kind == FLYX_BLOCK_ATTN && b.attn.q >= 0) {
          key = (uint64_t(2u) << 61) | uint64_t(uint32_t(b.attn.q));
          break;
        }
        if (b.kind == FLYX_BLOCK_GDN && b.gdn.qkv >= 0) {
          key = (uint64_t(3u) << 61) | uint64_t(uint32_t(b.gdn.qkv));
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
    for (int bi : sk.weight_layers[size_t(sk.embed_wl)].blocks) sk.block_is_paged[size_t(bi)] = 1;
  if (sk.head_wl >= 0)
    for (int bi : sk.weight_layers[size_t(sk.head_wl)].blocks) sk.block_is_paged[size_t(bi)] = 1;
  bool any_moe_block = false;
  for (int i = 0; i < sd.n_blocks; ++i)
    if (sd.blocks[i].kind == FLYX_BLOCK_MOE) any_moe_block = true;

  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    bool packable_moe_checked = false;
    bool packable_moe_ok = true;
    for (int wl : sk.phys_wls[p]) {
      for (int bi : sk.weight_layers[size_t(wl)].blocks) {
        const flyx_block& b = sd.blocks[bi];
        if (b.kind == FLYX_BLOCK_MOE && !packable_moe_checked) {
          packable_moe_checked = true;
          try {
            auto layer = std::make_shared<PagedExpertLayer>(
                paged_expert_layer(sd.weights, sd.n_weights, b.moe, m->opt.packed_blocks));
            layer->group(1);  // the geometry's refusals: what a group cannot hold
            layer->group(b.moe.n_experts);
            // expert_into packs NVFP4 and GGML blocks without E8M0 exponent planes.  Gate and up stored apart
            // (gpt-oss's) are stacked expert by expert as they are read (expert_into's parts), and a layer's expert
            // biases stay with its MoE block in model memory, in expert order, read by the routed expert (moe_layer's
            // paged groups).
            bool ok = true;
            for (const PagedExpertProjection* pr :
                 {&layer->gate_up, &layer->down, layer->separate ? &layer->up : &layer->down}) {
              if (pr->layout.format != ExpertLayout::nvfp4 && pr->layout.format != ExpertLayout::ggml_blocks) ok = false;
              if (pr->shape.e8) ok = false;
            }
            if (ok) {
              sk.expert_layers[int(p)] = std::move(layer);
              const int gate = b.moe.gate_up >= 0 ? b.moe.gate_up : b.moe.gate;
              sk.expert_weight_keys[int(p)] = {gate, b.moe.down};
              if (b.moe.expert_prior && b.moe.n_experts > 0) {
                sk.expert_priors[int(p)].assign(b.moe.expert_prior, b.moe.expert_prior + b.moe.n_experts);
              }
            } else {
              packable_moe_ok = false;
            }
          } catch (const std::exception&) {
            packable_moe_ok = false;
          }
        }
        if (b.kind == FLYX_BLOCK_MOE && !packable_moe_ok) {
          sk.block_is_paged[size_t(bi)] = 0;  // e.g. bf16_rows MoE in tiny golden_test: bind fixed on GPU
        } else {
          sk.block_is_paged[size_t(bi)] = 1;
        }
      }
    }
  }
  // Force EVERY in-model drafter block (MTP, KV-shared MTP, DFlash2, DSpine, DSpark, EAGLE-4, DV and all of their
  // layer/child/dedicated-IO blocks) into paged drafter_weights: zero silent fallback to fixed VRAM.
  const std::vector<char> mtp_parts = mtp_part_blocks_of(sd);
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    const int k = b.kind;
    if (mtp_parts[size_t(i)] || k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_DSPARK_LAYER ||
        k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DFLASH2_LAYER || k == FLYX_BLOCK_DSPINE ||
        k == FLYX_BLOCK_DSPINE_LAYER || k == FLYX_BLOCK_EAGLE4 || k == FLYX_BLOCK_DV || k == FLYX_BLOCK_DV_LAYER) {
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
           k == FLYX_BLOCK_DSPINE_LAYER || k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_DSPARK_LAYER ||
           k == FLYX_BLOCK_DV || k == FLYX_BLOCK_DV_LAYER;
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
      if (!h->wb.data) h->w = sent_b;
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
      fill_lin_w(g->w_in, b.gdn.qkv);
      fill_lin_w(g->w_out, b.gdn.out);
    } else if (auto* f = std::get_if<MlpBlock>(&blk)) {
      f->act = b.mlp.act;
      if (!f->body_only) f->norm = fill_norm(b.mlp.norm);
      if (b.mlp.has_post_norm) f->post_norm = fill_norm(b.mlp.post_norm);
      if (b.mlp.has_out_scale) f->out_scale = sent_f;
      fill_lin_w(f->w_gu, b.mlp.gate);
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
      if (x.post_conv >= 0) f->post_conv = sent_f;
      if (x.res_query >= 0) f->res_query = sent_f;
      if (x.has_post_norm) f->post_norm = fill_norm(x.post_norm);
      if (x.has_out_norm) f->out_norm = fill_norm(x.out_norm);
      f->router = shape_lin(sd, m->opt, {x.router}); fill_lin_w(f->router, x.router);
      if (x.has_shared) {
        fill_lin_w(f->shared_gu, x.shared_gate);
        fill_lin_w(f->shared_down, x.shared_down);
      }
      // Attach described_experts for packable target layers.
      for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
        auto it = sk.expert_layers.find(int(p));
        if (it == sk.expert_layers.end()) continue;
        for (int wl : sk.phys_wls[p]) {
          for (int wbi : sk.weight_layers[size_t(wl)].blocks) {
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
      fill_lin_w(t->fc, b.mtp.fc);
    } else if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      if (b.kind == FLYX_BLOCK_DFLASH2) {
        df->theta = b.dflash2.theta;
        df->softcap = b.dflash2.softcap;
        df->softcap_mode = b.dflash2.softcap_mode;
        rope_register(df->theta, df->hd);
        if (b.dflash2.sel_rank > 0 && b.dflash2.sel_hid < 0) df->unit_hid = sent_f;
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
    } else if (auto* v = std::get_if<DvBlock>(&blk)) {
      v->norm = fill_norm(b.dv.norm);
      v->mask_emb = sent_b;
      v->res_in = Lin{sent_b};
      v->res_out = Lin{sent_b};
      v->sel_a = sent_f;
      v->sel_h = sent_f;
      v->sel_b = sent_f;
      v->sel_tables_paged = true;
    } else if (auto* vl = std::get_if<DvLayer>(&blk)) {
      vl->norm = fill_norm(b.dv_layer.norm);
      vl->post_norm = fill_norm(b.dv_layer.post_norm);
      for (Lin* x : {&vl->a_qkv, &vl->a_o, &vl->a_gu, &vl->a_down, &vl->b_q, &vl->b_k, &vl->b_v, &vl->b_o, &vl->b_gate,
                     &vl->b_up, &vl->b_down})
        *x = Lin{sent_b};
    }
  }

  // Initialize GGML block lookup tables before any graph capture if needed.
  if (m->opt.packed_blocks || nvfp4_rounds_of(m->opt.kernels) == kNvfp4RoundsQ8) blocks_init();

  // Assign disjoint per-row tap offsets (same loop as bind()).
  int64_t tap_off = 0;
  for (Block& blk : m->blocks) {
    if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      df->feats_offset = int(tap_off);
      tap_off += int64_t(df->n_taps) * df->target_hidden;
    } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
      ds->feats_offset = int(tap_off);
      tap_off += int64_t(ds->n_taps) * m->hidden;
    } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
      e->feats_offset = int(tap_off);
      tap_off += int64_t(e->n_taps) * e->target_hidden;
    }
  }

  // Record active_draft_weights from shaped drafter linears.
  const std::string mtp_held = held_precision(drafter_lins(m, m->mtp_block));
  const std::string dflash_held = held_precision(drafter_lins(m, m->dflash_block));
  const std::string dspark_held = held_precision(drafter_lins(m, m->dspark_block));
  const std::string eagle4_held = held_precision(drafter_lins(m, m->eagle4_block));
  const std::string kv_shared_mtp_held = held_precision(drafter_lins(m, m->kv_shared_mtp_block));
  if (m->kv_shared_mtp_block >= 0) m->active_draft_weights = kv_shared_mtp_held;
  else if (m->eagle4_block >= 0) m->active_draft_weights = eagle4_held;
  else if (m->dflash_block >= 0) m->active_draft_weights = dflash_held;
  else if (m->dspark_block >= 0) m->active_draft_weights = dspark_held;
  else if (m->mtp_block >= 0) m->active_draft_weights = mtp_held;
  else if (m->dv_block >= 0) m->active_draft_weights = "exact";

  // Bind fixed (non-paged) weights and stores immediately so free VRAM is exact before solving plan_0.
  WeightLoader L(m, sd);
  struct PackingGuard {
    flyx_bmodel* m;
    ~PackingGuard() { m->packing = false; }
  } packing_guard{m};
  m->packing = true;

  // Allocate AdapterCarve if any block has LoRA adapters.
  auto carve_sp = std::make_shared<AdapterCarve>();
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    std::vector<AdapterPiece> pieces;
    int in[kRelLoras], out[kRelLoras];
    if (b.kind == FLYX_BLOCK_DV_LAYER && !sk.block_is_paged[size_t(i)]) pieces = dv_adapters(L, b.dv_layer);
    if (b.kind == FLYX_BLOCK_ATTN) attn_dims(b.attn, in, out), pieces = block_adapters(L, b.attn.lora, 4, in, out);
    if (b.kind == FLYX_BLOCK_MLP) mlp_dims(b.mlp, in, out), pieces = block_adapters(L, b.mlp.lora, 3, in, out);
    if (b.kind == FLYX_BLOCK_GDN) gdn_dims(b.gdn, in, out), pieces = block_adapters(L, b.gdn.lora, 5, in, out);
    if (b.kind == FLYX_BLOCK_REL_ATTN)
      rel_dims(b.rel_attn, in, out), pieces = block_adapters(L, rel_lora_order(b.rel_attn).data(), kRelLoras, in, out);
    if (b.kind == FLYX_BLOCK_MOE) pieces = moe_adapters(b.moe);
    if (b.kind == FLYX_BLOCK_HEAD) {
      in[0] = b.head.hidden, out[0] = b.head.vocab;
      pieces = block_adapters(L, &b.head.lora, 1, in, out);
    }
    for (const auto& p : pieces) carve_sp->size(p);
  }
  if (carve_sp->left) {
    carve_sp->next = m->alloc<bf16>(carve_sp->left);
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
          if (cudaHostAlloc(&host, t.nbytes, cudaHostAllocMapped) == cudaSuccess) {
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
        backends::PackedRows::Options io;
        io.io_depth = ple_io_depth(pb, p.stride, m->opt);
        io.io_threads = std::min(io.io_threads, io.io_depth);
        p.store = std::make_shared<backends::PackedRows>(t, placement, m->ple_hot_bytes, 0, io);
        m->ple_stores.push_back(p.store);
        m->host_bytes += p.store->storage_bytes();
      }
      if (m->verbose) {
        const char* where = p.table                         ? "pinned host memory, its rows read in place"
                            : placement == FLYX_PLE_HOST    ? "a pageable copy in host memory"
                            : placement == FLYX_PLE_HYBRID ? "its file, rows read on demand through a row cache"
                                                            : "its file, rows read on demand";
        std::fprintf(stderr, "flyx-cuda: n-gram table %.2f GB in %s (%.2f GB of host memory)\n",
                     double(t.nbytes) / 1e9, where, double(p.table ? t.nbytes : p.store->storage_bytes()) / 1e9);
      }
    }
  }

  // 2. Non-paged fixed blocks (MTP MoE, Vision*, DSpine, EAGLE4, DV, KV_SHARED_MTP, PerLayerInput, non-packable MoE).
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
      case FLYX_BLOCK_DSPINE: {
        DFlashBlock f = dspine(L, sd, b.dspine, sk.sm, sk.dq.dspine);
        if (const auto* prev = std::get_if<DFlashBlock>(&m->blocks[size_t(i)])) f.feats_offset = prev->feats_offset;
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_DSPINE_LAYER: put_block(m, i, dspine_layer(L, b.dspine_layer, sk.dq.dspine)); break;
      case FLYX_BLOCK_EAGLE4: {
        Eagle4Block e = eagle4(L, sd, b.eagle4, sk.sm, sk.dq.eagle4);
        if (const auto* prev = std::get_if<Eagle4Block>(&m->blocks[size_t(i)])) e.feats_offset = prev->feats_offset;
        put_block(m, i, std::move(e));
        break;
      }
      case FLYX_BLOCK_DV: put_block(m, i, dv(L, sd, b.dv, sk.sm)); break;
      case FLYX_BLOCK_DV_LAYER: put_block(m, i, dv_layer(L, sd, b.dv_layer, *carve_sp)); break;
      default:
        // Any remaining non-paged block (e.g. non-paged ATTN/MLP/HC of an unpaged MTP) bound directly.
        m->blocks[size_t(i)] = bind_single_block(L, sd, i, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(i)] != 0,
                                                 nullptr, nullptr, -1, nullptr);
        break;
    }
    L.trim_read();
  }

  // 3. Unowned 1D [hidden] vectors referenced by FLYX_NODE_RES_MIX (e.g. Inkling-2 output_res_query).
  //    Determine owned weights via a zero-I/O measure_only dry pass over paged blocks.
  {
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
          break;
        case FLYX_BLOCK_ATTN:
          mark_w(b.attn.norm.w); mark_w(b.attn.q_norm.w); mark_w(b.attn.k_norm.w); mark_w(b.attn.post_norm.w);
          mark_w(b.attn.q_b); mark_w(b.attn.k_b); mark_w(b.attn.v_b); mark_w(b.attn.o_b); mark_w(b.attn.sinks);
          if (b.attn.has_indexer) { mark_w(b.attn.index_q_norm.w); mark_w(b.attn.index_k_norm.w); }
          break;
        case FLYX_BLOCK_GDN:
          mark_w(b.gdn.norm.w); mark_w(b.gdn.out_norm.w); mark_w(b.gdn.conv_w); mark_w(b.gdn.A_log); mark_w(b.gdn.dt_bias);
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
          break;
        case FLYX_BLOCK_MTP:
          mark_w(b.mtp.norm_emb.w); mark_w(b.mtp.norm_hidden.w); mark_w(b.mtp.norm.w);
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
        case FLYX_BLOCK_DV:
          mark_w(b.dv.norm.w); mark_w(b.dv.mask_emb); mark_w(b.dv.sel_alpha);
          break;
        case FLYX_BLOCK_DV_LAYER:
          mark_w(b.dv_layer.norm.w); mark_w(b.dv_layer.post_norm.w);
          break;
        default: break;
      }
    }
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
  m->can_place_dense_layers = !sk.phys_wls.empty();
  m->can_place_embed = sk.embed_wl >= 0;
  m->can_place_experts = !sk.expert_layers.empty();
  m->skeleton_mode = true;
  m->skeleton = std::move(sk_ptr);
}

int resolve_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram,
                          uint64_t* resident_bytes, std::vector<char>* vision_weights) {
  enum class Linear { none, native_packed, convert };
  std::vector<char> is_vis(size_t(desc.n_weights), 0);
  std::vector<Linear> linear(size_t(desc.n_weights), Linear::none);
  uint64_t padded_bias = 0;
  auto mv = [&](int w) {
    if (w >= 0 && w < desc.n_weights) is_vis[size_t(w)] = 1;
  };
  auto ml = [&](std::initializer_list<int> ws) {
    // vision_lin_stack keeps file blocks only when every member of the stack is packable.
    const bool packed = opt.packed_blocks && std::all_of(ws.begin(), ws.end(), [&](int w) {
      const auto* t = w >= 0 && w < desc.n_weights ? desc.weights[w].t : nullptr;
      return t && t->ndim == 2 && blocks_supported(t->dtype, int(t->shape[1]));
    });
    for (int w : ws) {
      if (w < 0 || w >= desc.n_weights) continue;
      mv(w);
      linear[size_t(w)] = packed ? Linear::native_packed : Linear::convert;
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
      ml({b.vision_merge.fc1}), ml({b.vision_merge.fc2});
      mv(b.vision_merge.fc1_b), mv(b.vision_merge.fc2_b);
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

// The options an estimate prices: the open's, resolved as open_model resolves them (draft weights, the residency caps,
// the core's CPU ledger, the NVFP4 decode and the cold-expert path).  -1 (with the error set) where they do not parse.
bool read_weight_residency_options(const flyx_open_layout_options* exact, BackendOptions* out) {
  if (!exact) return true;
  if (exact->n_layer_residency) {
    if (!exact->layer_residency || exact->n_layer_residency < 2 || exact->n_layer_gpu_experts) return false;
    const auto* first = exact->layer_residency;
    const auto* end = first + exact->n_layer_residency;
    if (first->resident_experts || end[-1].resident_experts) return false;
    for (auto* layer = first; layer != end; ++layer) {
      if ((layer->dense_on_device != 0 && layer->dense_on_device != 1) || layer->resident_experts < 0) return false;
      if (layer != first && layer != end - 1) out->layer_gpu_experts.push_back(layer->resident_experts);
    }
    out->layer_residency.assign(first, end);
    out->gpu_layers = INT_MAX;
  } else if (exact->n_layer_gpu_experts) {
    if (!exact->layer_gpu_experts) return false;
    out->layer_gpu_experts.assign(exact->layer_gpu_experts, exact->layer_gpu_experts + exact->n_layer_gpu_experts);
  }
  return true;
}

static int estimate_options(const flyx_model_desc& desc, const flyx_open_options* opts, BackendOptions* out,
                            size_t held_pinned = 0, uint64_t free_vram = 0,
                            const flyx_open_layout_options* exact = nullptr) {
  BackendOptions& bo = *out;
  if (opts) {
    bo.vision = opts->vision_device;
    bo.vision_quant = opts->vision_quant;
    if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_NVFP4)
      bo.draft_weights = interfaces::DraftWeightsMode::kNvfp4;
    else if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_Q8)
      bo.draft_weights = interfaces::DraftWeightsMode::kQ8;
    else if (opts->draft_weights == FLYX_DRAFT_WEIGHTS_EXACT)
      bo.draft_weights = interfaces::DraftWeightsMode::kExact;
    else
      bo.draft_weights = interfaces::DraftWeightsMode::kAuto;
  }
  std::string err;
  if (!resolve_options(opts ? opts->options : nullptr, &bo, &err)) return -1;
  if (!apply_weight_caps(opts, &bo)) return fail("GPU residency cap exceeds INT_MAX");
  if (!read_weight_residency_options(exact, &bo)) return fail("invalid exact layer residency");
  if (opts) {  // the core's CPU ledger (ABI 65), as open_model takes it: the rates' machine key and threads
    bo.cpu_cap = opts->cpu_cap;
    bo.cpu_brand = opts->cpu_brand ? opts->cpu_brand : "";
    bo.cpu_quota_milli = opts->cpu_quota_milli;
    bo.host_room = opts->ple_host_room;
    bo.round_rows = opts->round_rows > 0 ? opts->round_rows : 1;
  }
  bo.keep_expert_archive = bo.expert_prefill_min != 0;
  resolve_nvfp4_decode(desc, &bo);  // the load's own choices (expert_path.h): the same options, rates and path
  resolve_expert_path(desc, &bo, nullptr, held_pinned, free_vram);
  return 0;
}

static int estimate_load_impl(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t free_vram,
                              uint64_t total_vram, flyx_load_estimate* out, const flyx_open_layout_options* exact,
                              flyx_dense_stream_estimate* dense,
                              std::optional<uint64_t> free_pinned_ram_bytes = std::nullopt) try {
  if (!desc || !out) return -1;
  *out = {};
  if (dense) *dense = {};
  if (opts && opts->verbose) set_commit_room_verbose(true);
  BackendOptions bo{};
  const size_t held_pinned = open_models_pinned();
  if (estimate_options(*desc, opts, &bo, held_pinned, free_vram, exact) != 0) return -1;
  // Draft-only experts as the open holds them (draft_experts.h): sized in their new type, the options resolved on it.
  DraftExperts held;
  if (draft_experts(*desc, bo, false, &held)) {
    desc = &held.desc;
    bo = BackendOptions{};
    if (estimate_options(*desc, opts, &bo, held_pinned, free_vram, exact) != 0) return -1;
  }
  // The open's tuning table: a session's round scratch holds its NVFP4 planes that far in (gemm_tuning_nvfp4_planes_at).
  std::string err;
  if (!resolve_tuning(&bo, &err)) return fail(err);

  if (desc->n_weights < 0 || (desc->n_weights && !desc->weights) || desc->n_blocks < 0 ||
      (desc->n_blocks && !desc->blocks))
    return fail("invalid model tables");
  if (!nvfp4_inputs(*desc, &bo.kernels.prefill_fp4, &err)) return fail(err);
  // The automatic prefill passes wider than the engine's own that this GPU's table names for the model (ABI 88).
  int32_t wide_rows = 0;
  uint64_t wide_free = 0;
  if (wide_prefill_for(*desc, bo, &wide_rows, &wide_free)) {
    out->wide_prefill_rows = wide_rows;
    out->wide_prefill_free = wide_free;
  }
  const int nw = desc->n_weights;
  std::vector<char> is_vis, is_drafter(size_t(nw), 0), is_dv_w(size_t(nw), 0), is_host_embed(size_t(nw), 0);
  std::vector<std::optional<DraftQuant>> linear_quant(static_cast<size_t>(nw));
  // DV's weights dv() holds otherwise than tensor_dev_bytes() counts them (a vector float32, a matrix bf16): their
  // device bytes.
  std::vector<std::optional<uint64_t>> dv_held(static_cast<size_t>(nw));
  auto mark = [&](std::vector<char>& vec, int w) {
    if (w >= 0 && w < nw) vec[size_t(w)] = 1;
  };
  auto mark_norm = [&](std::vector<char>& vec, const flyx_norm& n) { mark(vec, n.w); };

  // The drafters' blocks as bind() binds them, their weights accounted as drafter weights rather than target weights.
  const DrafterBlocks drafters = drafter_blocks(*desc);
  const std::vector<char>& is_draft_blk = drafters.draft;
  const std::vector<char>& is_mtp_blk = drafters.mtp;

  // The open this estimates follows the close of the models open now (an engine's next split): their expert pages' pins
  // back in the budget, which Windows counts them against while they are open.
  auto offload = plan_offload(*desc, bo, open_models_pinned(), free_vram, free_pinned_ram_bytes);
  const auto& streamed = offload.stream;
  if (dense) {
    if (offload.bounce_layers) {
      dense->pageable_weight_bytes = streamed.host_bytes;
      dense->pinned_staging_bytes = streamed.ring_bytes;
    } else {
      dense->pinned_weight_bytes = streamed.host_bytes;
    }
  }
  const TargetQuant tq = target_quant(*desc, is_draft_blk, bo.packed_blocks);
  const DraftQuants q = resolve_draft_quant(*desc, bo.draft_weights, tq);
  const DraftQuant hc_dq = resolve_hc_quant(bo, tq);
  std::vector<DraftQuant> hc_q(size_t(nw), DraftQuant::kNone);
  auto mark_linear = [&](int w, DraftQuant quant) {
    if (w >= 0 && w < nw) {
      is_drafter[size_t(w)] = 1;
      linear_quant[size_t(w)] = quant;
    }
  };

  // Resolve embed=auto (same 32 GB rule as open_model) and vision=auto (same 8 GB rule as open_model).
  uint64_t raw_weights = 0;
  for (int i = 0; i < nw; ++i)
    if (desc->weights[i].t) raw_weights += desc->weights[i].t->nbytes;
  if (bo.embed == 0) {
    const bool roomy = free_vram > raw_weights && free_vram - raw_weights >= uint64_t(32) * 1000000000;
    bo.embed = roomy ? 2 : 1;
  }
  uint64_t vision_gpu_bytes = 0;
  out->vision_device = resolve_vision_device(*desc, bo, free_vram, &vision_gpu_bytes, &is_vis);

  // A target stack's members held in another format than their own: the stack's (stack_format).
  std::vector<std::optional<TargetQuant>> held_as(static_cast<size_t>(nw));
  for (int i = 0; i < desc->n_blocks; ++i) {
    if (is_draft_blk[size_t(i)]) continue;
    const auto& b = desc->blocks[i];
    auto stack = [&](std::initializer_list<int> ws) {
      const TargetQuant q = stack_format(*desc, ws, bo.packed_blocks);
      for (int w : ws)
        if (w >= 0 && w < nw && linear_format(*desc, w, bo.packed_blocks) != q) held_as[size_t(w)] = q;
    };
    flyx::backends::for_each_target_stack(b, stack);
  }

  const auto& is_expert = offload.experts;
  uint64_t dv_extra = 0, block_extra = 0, ple_bytes = 0, ple_tables = 0, ple_reader_pages = 0;
  std::vector<char> is_moe_bias(static_cast<size_t>(nw), 0);  // an MoE block's expert biases, counted with the block
  uint64_t moe_bias_target = 0, moe_bias_draft = 0;
  bool file_backed = true;
  // the token tables bind pins in host memory (place_token_table: an embedding's, the per-layer inputs')
  std::vector<int> host_embeds;
  std::vector<int> dflash_ctx_ws;  // stacked second copy of each DFlash2 or DSpine layer's k|v (f.ctx)
  // The dense layers a split may stream: none where layer streaming does not take the description (stream_refusal),
  // so no fit asks for a split the load would keep whole.
  const bool stream_offered = !stream_refusal(*desc);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (stream_offered && !is_draft_blk[size_t(i)] && (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN))
      ++out->dense_layers;
    if (b.kind == FLYX_BLOCK_EMBED) {
      if (token_table_on_host(*desc, b.embed.table, bo.embed)) {
        mark(is_host_embed, b.embed.table);
        host_embeds.push_back(b.embed.table);
      }
    } else if (b.kind == FLYX_BLOCK_PER_LAYER_INPUT) {
      const int table = b.per_layer_input.table;
      if (token_table_on_host(*desc, table, bo.embed)) {
        mark(is_host_embed, table);
        host_embeds.push_back(table);
      }
    } else if (b.kind == FLYX_BLOCK_PLE) {
      mark(is_host_embed, b.ple.table);
      const auto& table = *desc->weights[b.ple.table].t;
      ple_tables = size_add(ple_tables, table.nbytes);
      ple_reader_pages += ple_io_depth(b.ple, size_t(table.nbytes / uint64_t(std::max<int64_t>(1, table.shape[0]))), bo);
      file_backed = file_backed && table.read_at;
      ple_bytes += sizeof(uint64_t) * (b.ple.ngram + 2ull * (b.ple.ngram - 1) * b.ple.heads_per_order);
    } else if (b.kind == FLYX_BLOCK_MTP) {
      mark_norm(is_drafter, b.mtp.norm_emb), mark_norm(is_drafter, b.mtp.norm_hidden), mark_norm(is_drafter, b.mtp.norm);
      mark_linear(b.mtp.fc, q.mtp);
    } else if (b.kind == FLYX_BLOCK_HC) {
      if (is_mtp_blk[size_t(i)]) {
        mark_norm(is_drafter, b.hc.norm);
        for (int w : {b.hc.down, b.hc.up, b.hc.inject}) mark(is_drafter, w);
      }
      if (hc_dq != DraftQuant::kNone) {
        for (int w : {b.hc.down, b.hc.up, b.hc.inject})
          if (w >= 0 && w < nw) hc_q[size_t(w)] = hc_dq;
      }
    } else if (b.kind == FLYX_BLOCK_ATTN) {
      if (is_mtp_blk[size_t(i)]) {
        mark_norm(is_drafter, b.attn.norm), mark_norm(is_drafter, b.attn.q_norm), mark_norm(is_drafter, b.attn.k_norm);
        if (b.attn.has_post_norm) mark_norm(is_drafter, b.attn.post_norm);
        for (int w : {b.attn.q, b.attn.k, b.attn.v, b.attn.o}) mark_linear(w, q.mtp);
      }
    } else if (b.kind == FLYX_BLOCK_MLP) {
      if (is_mtp_blk[size_t(i)]) {
        mark_norm(is_drafter, b.mlp.norm);
        if (b.mlp.has_post_norm) mark_norm(is_drafter, b.mlp.post_norm);
        if (b.mlp.has_out_scale) mark(is_drafter, b.mlp.out_scale);
        for (int w : {b.mlp.gate, b.mlp.up, b.mlp.down}) mark_linear(w, q.mtp);
      }
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      // Its projections at its layers' precision; its own head (bound with the target's, as stored), its clusters'
      // centroids (as stored) and their token order (int32 on the device) beside them.
      const flyx_kv_shared_mtp_block& g = b.kv_shared_mtp;
      mark_linear(g.pre_proj, q.mtp), mark_linear(g.post_proj, q.mtp);
      const bool own_head = g.head >= 0 && g.head < desc->n_blocks && g.head != g.target_head &&
                            desc->blocks[g.head].kind == FLYX_BLOCK_HEAD;
      if (own_head) {
        const flyx_head_block& h = desc->blocks[g.head].head;
        mark(is_drafter, h.w), mark_norm(is_drafter, h.norm);
      }
      mark(is_drafter, g.centroids), mark(is_drafter, g.token_order);
    } else if (b.kind == FLYX_BLOCK_MOE) {
      // The experts' biases go up as float32 (moe(): the gate's and up's as one [E, 2 I] table, the down's [E, H]),
      // in model memory whether the layer maps experts or not (ExpertAddressSpace::rows carves them there too).
      const uint64_t gu = b.moe.gate_b >= 0 || b.moe.up_b >= 0 ? 2 * uint64_t(b.moe.inter) : 0;
      const uint64_t E = uint64_t(b.moe.n_experts), dn = b.moe.down_b >= 0 ? uint64_t(b.moe.hidden) : 0;
      (is_mtp_blk[size_t(i)] ? moe_bias_draft : moe_bias_target) += E * (gu + dn) * sizeof(float);
      for (int w : {b.moe.gate_b, b.moe.up_b, b.moe.down_b})
        if (w >= 0 && w < nw) is_moe_bias[size_t(w)] = 1;
      // The experts are the offload plan's (offload.experts: every MoE block's, an MTP drafter's included).
      // A layer the CPU path does not compute (gpt-oss's) gives up experts on mapped pages only
      // (LoadLayout::kept_whole); whether the driver maps them is asked only where the split leaves the layer cold
      // experts, as make_plan asks it.  A layer no cold path takes (cold_refusal) gives up none at any split: it is
      // not an axis of the fit.
      if (cold_refusal(b.moe).empty() &&
          (cpu_computes_experts(*desc, b.moe) || bo.gpu_experts >= b.moe.n_experts ||
           (bo.expert_direct && expert_pages_supported())))
        out->experts_per_layer = std::max(out->experts_per_layer, b.moe.n_experts);
      if (is_mtp_blk[size_t(i)]) {
        mark_norm(is_drafter, b.moe.norm);
        for (int w : {b.moe.router, b.moe.router_bias, b.moe.shared_router, b.moe.shared_gate, b.moe.shared_up,
                      b.moe.shared_down})
          mark(is_drafter, w);
      }
    } else if (b.kind == FLYX_BLOCK_DSPARK) {
      // Its block's norms, vectors, Markov head and joint projection stay as stored (dspark(): not quantized).
      mark_norm(is_drafter, b.dspark.tok_norm), mark_norm(is_drafter, b.dspark.norm),
          mark_norm(is_drafter, b.dspark.markov_ctx_norm);
      for (int w : {b.dspark.mask_embd, b.dspark.markov_ctx_mix, b.dspark.markov_w1, b.dspark.markov_w2,
                    b.dspark.markov_w2_b, b.dspark.joint_proj, b.dspark.joint_proj_b})
        mark(is_drafter, w);
    } else if (b.kind == FLYX_BLOCK_DSPARK_LAYER) {
      const flyx_dspark_layer_block& l = b.dspark_layer;
      for (const flyx_norm& n : {l.norm, l.post_norm, l.q_norm, l.k_norm, l.k_ctx_norm, l.ctx_norm})
        mark_norm(is_drafter, n);
      mark(is_drafter, l.ctx_mix);
      for (int w : {l.q, l.k, l.v, l.o, l.k_ctx, l.v_ctx, l.gate, l.up, l.down})
        mark_linear(w, q.dspark);
    } else if (b.kind == FLYX_BLOCK_DFLASH2) {
      block_extra += uint64_t(b.dflash2.layers) * b.dflash2.head_dim * sizeof(float);  // stacked context K norms
      mark_norm(is_drafter, b.dflash2.hidden_norm), mark_norm(is_drafter, b.dflash2.norm);
      for (int w : {b.dflash2.fc, b.dflash2.sel_hid}) mark_linear(w, q.dflash);
      // sel_pred / sel_succ are uploaded via L.mat() as BF16 tables (never quantized).
      mark(is_drafter, b.dflash2.sel_pred), mark(is_drafter, b.dflash2.sel_succ);
    } else if (b.kind == FLYX_BLOCK_DFLASH2_LAYER) {
      mark_norm(is_drafter, b.dflash2_layer.norm), mark_norm(is_drafter, b.dflash2_layer.q_norm),
          mark_norm(is_drafter, b.dflash2_layer.k_norm), mark_norm(is_drafter, b.dflash2_layer.post_norm);
      mark(is_drafter, b.dflash2_layer.attn_conv_base), mark(is_drafter, b.dflash2_layer.mlp_conv_base);
      for (int w : {b.dflash2_layer.attn_conv_proj, b.dflash2_layer.q, b.dflash2_layer.k, b.dflash2_layer.v,
                    b.dflash2_layer.o, b.dflash2_layer.mlp_conv_proj, b.dflash2_layer.gate, b.dflash2_layer.up,
                    b.dflash2_layer.down})
        mark_linear(w, q.dflash);
      dflash_ctx_ws.push_back(b.dflash2_layer.k);
      dflash_ctx_ws.push_back(b.dflash2_layer.v);
    } else if (b.kind == FLYX_BLOCK_DSPINE) {
      block_extra += uint64_t(b.dspine.hidden) * b.dspine.rank * sizeof(bf16);  // transposed last write
      block_extra += uint64_t(b.dspine.layers) * b.dspine.head_dim * sizeof(float);  // stacked context K norms
      // Its fc is quantized as the block's; the bridge's tables stay bf16 (dspine()).
      mark_norm(is_drafter, b.dspine.hidden_norm), mark_norm(is_drafter, b.dspine.norm);
      mark_linear(b.dspine.fc, q.dspine);
      for (int w : {b.dspine.codebook, b.dspine.gate, b.dspine.pred, b.dspine.prev, b.dspine.gate_bias})
        mark(is_drafter, w);
    } else if (b.kind == FLYX_BLOCK_DSPINE_LAYER) {
      const flyx_dspine_layer_block& l = b.dspine_layer;
      for (const flyx_norm& n : {l.norm, l.post_norm, l.q_norm, l.k_norm}) mark_norm(is_drafter, n);
      for (int w : {l.q, l.k, l.v, l.o, l.gate, l.up, l.down}) mark_linear(w, q.dspine);
      mark(is_drafter, l.read), mark(is_drafter, l.write);
      dflash_ctx_ws.push_back(l.k);
      dflash_ctx_ws.push_back(l.v);
    } else if (b.kind == FLYX_BLOCK_EAGLE4) {
      // Its layer's linears and fc quantized as asked (eagle4()); its head and candidate head stay bf16.
      const flyx_eagle4_block& e = b.eagle4;
      for (int t = 0; t < e.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) mark_norm(is_drafter, e.fc_norm[t]);
      for (const flyx_norm& n : {e.in_norm, e.hidden_norm, e.post_norm, e.norm}) mark_norm(is_drafter, n);
      for (int w : {e.fc, e.q, e.k, e.v, e.o, e.gate, e.up, e.down}) mark_linear(w, q.eagle4);
      for (int w : {e.head, e.cand_down, e.cand_up}) mark(is_drafter, w);
    } else if (b.kind == FLYX_BLOCK_DV) {
      mark_norm(is_dv_w, b.dv.norm);
      for (int w : {b.dv.mask_emb, b.dv.res_in, b.dv.res_out, b.dv.sel_a, b.dv.sel_h, b.dv.sel_b, b.dv.sel_alpha})
        mark(is_dv_w, w);
      // As dv() holds them: the MASK embedding bf16 as stored (mat), the selector's A, H and B float32 (vec), alpha a
      // number on the host (host_f32).
      auto hold = [&](int w, uint64_t value_bytes) {
        if (w >= 0 && w < nw && desc->weights[w].t)
          dv_held[size_t(w)] = uint64_t(WeightLoader::numel(desc->weights[w].t)) * value_bytes;
      };
      hold(b.dv.mask_emb, sizeof(bf16));
      for (int w : {b.dv.sel_a, b.dv.sel_h, b.dv.sel_b}) hold(w, sizeof(float));
      hold(b.dv.sel_alpha, 0);
      dv_extra += uint64_t(b.dv.vocab) * uint64_t(b.dv.sel_rank) * 2 * sizeof(float);
    } else if (b.kind == FLYX_BLOCK_DV_LAYER) {
      mark_norm(is_dv_w, b.dv_layer.norm), mark_norm(is_dv_w, b.dv_layer.post_norm);
      for (int l = 0; l < FLYX_LINS; ++l) mark(is_dv_w, b.dv_layer.lora[l].a), mark(is_dv_w, b.dv_layer.lora[l].b);
    }
  }

  // Exact device byte formula mirroring WeightLoader::lin_stack / lin_stack_quant / mat / vec.
  auto tensor_dev_bytes = [&](const flyx_tensor_view* v, bool is_lin, DraftQuant q, bool compact = false) -> uint64_t {
    if (!v) return 0;
    uint64_t nel = 1;
    for (int d = 0; d < v->ndim; ++d) nel *= uint64_t(v->shape[d]);
    if (nel == 0) return 0;
    if (v->dtype == FLYX_DT_NVFP4 || v->dtype == FLYX_DT_GGML_NVFP4) {
      if (v->ndim == 2) {
        const uint64_t R = uint64_t(v->shape[0]), K = uint64_t(v->shape[1]);
        return R * K / 2 + R * K / 16 + R * sizeof(float);
      }
      return v->nbytes;
    }
    if (v->ndim >= 3) return v->nbytes;
    if (is_lin && v->ndim == 2) {
      const uint64_t R = uint64_t(v->shape[0]), K = uint64_t(v->shape[1]);
      const uint64_t nvfp4_b = R * K / 2 + R * K / 16 + R * sizeof(float);
      const uint64_t q8_b = R * K + R * (K / 32) * sizeof(uint16_t);
      if (bo.packed_blocks && blocks_supported(v->dtype, int(K))) {
        const BlockLayout lo = blocks_layout(v->dtype);
        const uint64_t per_row = K / uint64_t(lo.values);
        const uint64_t packed_b = R * per_row * (uint64_t(lo.stride) + uint64_t(lo.scales) * sizeof(uint16_t));
        if (compact && K % 64 == 0 && packed_b * 10 >= nvfp4_b * 11) return nvfp4_b;
        return packed_b;
      }
      if (q == DraftQuant::kNvfp4 && K % 64 == 0) return nvfp4_b;
      if (q == DraftQuant::kQ8 && K % 32 == 0) return q8_b;
      return R * K * sizeof(uint16_t);
    }
    if (v->ndim == 1) return nel * sizeof(float);
    if (v->ndim == 2 && bo.packed_blocks && blocks_supported(v->dtype, int(v->shape[1]))) {
      const BlockLayout lo = blocks_layout(v->dtype);
      const uint64_t R = uint64_t(v->shape[0]), K = uint64_t(v->shape[1]);
      const uint64_t per_row = K / uint64_t(lo.values);
      return R * per_row * (uint64_t(lo.stride) + uint64_t(lo.scales) * sizeof(uint16_t));
    }
    return nel * sizeof(uint16_t);
  };
  // The device bytes of a matrix quantized into a stack's format: Q8_0 beside packed blocks, NVFP4 beside NVFP4,
  // bf16 beside floats.
  auto held_bytes = [](const flyx_tensor_view& v, TargetQuant q) -> uint64_t {
    const uint64_t R = uint64_t(v.shape[0]), K = uint64_t(v.shape[1]);
    return q == TargetQuant::kPacked  ? R * K + R * (K / 32) * sizeof(uint16_t)
           : q == TargetQuant::kNvfp4 ? R * K / 2 + R * K / 16 + R * sizeof(float)
                                      : R * K * sizeof(uint16_t);
  };
  // A drafter's stack with an NVFP4 member among others is held as a target's is, in its stack's format whatever
  // draft_weights asks (lin_stack_quant hands it to lin_stack): each member costs the same in either mode. (DSpark's
  // layer stacks only members that agree, can_stack.)
  auto drafter_stack_bytes = [&](const std::vector<int>& ws) -> std::optional<std::vector<uint64_t>> {
    bool fp4 = false, other = false;
    for (int w : ws) {
      if (w < 0 || w >= nw || !desc->weights[w].t || desc->weights[w].t->ndim != 2) return std::nullopt;
      (linear_format(*desc, w, bo.packed_blocks) == TargetQuant::kNvfp4 ? fp4 : other) = true;
    }
    if (!fp4 || !other) return std::nullopt;
    const TargetQuant q = stack_format(*desc, ws, bo.packed_blocks);
    std::vector<uint64_t> bytes;
    for (int w : ws) {
      const flyx_tensor_view& v = *desc->weights[w].t;
      bytes.push_back(linear_format(*desc, w, bo.packed_blocks) == q ? tensor_dev_bytes(&v, true, DraftQuant::kNone)
                                                                     : held_bytes(v, q));
    }
    return bytes;
  };
  std::vector<std::optional<uint64_t>> drafter_held(static_cast<size_t>(nw));
  auto drafter_stack = [&](const std::vector<int>& ws) {
    if (const auto bytes = drafter_stack_bytes(ws))
      for (size_t j = 0; j < ws.size(); ++j) drafter_held[size_t(ws[j])] = (*bytes)[j];
  };
  for (int i = 0; i < desc->n_blocks; ++i) {
    if (!is_draft_blk[size_t(i)]) continue;
    const auto& b = desc->blocks[i];
    flyx::backends::for_each_target_stack(b, [&](std::initializer_list<int> ws) { drafter_stack(ws); });
    if (b.kind == FLYX_BLOCK_DFLASH2_LAYER) {
      drafter_stack({b.dflash2_layer.q, b.dflash2_layer.k, b.dflash2_layer.v});
      drafter_stack({b.dflash2_layer.gate, b.dflash2_layer.up});
    } else if (b.kind == FLYX_BLOCK_DSPINE_LAYER) {
      drafter_stack({b.dspine_layer.q, b.dspine_layer.k, b.dspine_layer.v});
      drafter_stack({b.dspine_layer.gate, b.dspine_layer.up});
    } else if (b.kind == FLYX_BLOCK_EAGLE4) {
      drafter_stack({b.eagle4.q, b.eagle4.k, b.eagle4.v});
      drafter_stack({b.eagle4.gate, b.eagle4.up});
    }
  }

  // The adapters bind carves (every block's but DV's canvas adapters, which DV's bytes hold as stored): their carve's
  // elements at the padded rank, a linear without one as zeros (adapter_sizing, which bind checks its carve against),
  // in model memory whether their layer streams or not -- never their stored tensors' bytes.
  std::vector<char> is_adapter(size_t(nw), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    if (desc->blocks[i].kind == FLYX_BLOCK_DV_LAYER) continue;
    for (const auto& piece : interfaces::adapter_sizing::block_pieces(*desc, i))
      for (const auto& part : piece) mark(is_adapter, part.w);
  }
  uint64_t target_bytes = moe_bias_target + interfaces::adapter_sizing::carve_bytes(*desc, /*include_dv=*/false),
           dv_bytes = dv_extra, cur_draft_bytes = moe_bias_draft, nvfp4_draft_bytes = moe_bias_draft;
  const bool compact = bo.draft_weights == interfaces::DraftWeightsMode::kNvfp4;
  for (int i = 0; i < nw; ++i) {
    const flyx_tensor_view* v = desc->weights[i].t;
    if (!v || is_vis[size_t(i)] || is_moe_bias[size_t(i)] || is_adapter[size_t(i)]) continue;
    if (!streamed.host_weight.empty() && streamed.host_weight[size_t(i)] && !is_drafter[size_t(i)] &&
        !is_dv_w[size_t(i)] && !is_expert[size_t(i)]) continue;
    if (is_expert[size_t(i)]) {
      continue;
    } else if (is_drafter[size_t(i)] && drafter_held[size_t(i)]) {
      cur_draft_bytes += *drafter_held[size_t(i)];
      nvfp4_draft_bytes += *drafter_held[size_t(i)];
    } else if (is_drafter[size_t(i)]) {
      const auto quant = linear_quant[size_t(i)];
      const DraftQuant dq_i = quant.value_or(hc_q[size_t(i)]);
      const bool is_lin = quant.has_value() || hc_q[size_t(i)] != DraftQuant::kNone;
      cur_draft_bytes += tensor_dev_bytes(v, is_lin, dq_i, compact && quant.has_value());
      nvfp4_draft_bytes += tensor_dev_bytes(v, is_lin, quant.has_value() ? DraftQuant::kNvfp4 : hc_q[size_t(i)],
                                            quant.has_value());
    } else if (is_dv_w[size_t(i)]) {
      dv_bytes += dv_held[size_t(i)] ? *dv_held[size_t(i)] : tensor_dev_bytes(v, false, DraftQuant::kNone);
    } else if (const auto held = held_as[size_t(i)]; held && v->ndim == 2) {
      target_bytes += held_bytes(*v, *held);
    } else if (!is_host_embed[size_t(i)]) {
      target_bytes += tensor_dev_bytes(v, v->ndim == 2, hc_q[size_t(i)]);
    }
  }
  // lin_f32's float copies (a MoE block's router, a relative attention's sink and conv projections) beside the bf16
  // copies counted above, where their values are not all exact in bf16; none of a streamed layer's (host memory).
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    std::vector<int> ws;
    if (b.kind == FLYX_BLOCK_MOE) ws = {b.moe.router};
    if (b.kind == FLYX_BLOCK_REL_ATTN) ws = {b.rel_attn.sink_proj, b.rel_attn.k_conv_proj, b.rel_attn.v_conv_proj};
    for (const int w : ws) {
      if (w < 0 || w >= nw || !desc->weights[w].t || is_vis[size_t(w)] ||
          (!streamed.host_weight.empty() && streamed.host_weight[size_t(w)] && !is_drafter[size_t(w)]) ||
          !keeps_f32_copy(desc->weights[w], desc->instance))
        continue;
      const uint64_t bytes = uint64_t(desc->weights[w].t->shape[0]) * uint64_t(desc->weights[w].t->shape[1]) *
                             sizeof(float);
      if (is_drafter[size_t(w)]) {
        cur_draft_bytes += bytes;
        nvfp4_draft_bytes += bytes;
      } else {
        target_bytes += bytes;
      }
    }
  }
  if (const auto held = drafter_stack_bytes(dflash_ctx_ws)) {  // the context k|v stack, as the layers' above
    for (uint64_t bytes : *held) cur_draft_bytes += bytes, nvfp4_draft_bytes += bytes;
  } else {
    for (int w : dflash_ctx_ws) {
      if (w < 0 || w >= nw || !desc->weights[w].t) continue;
      cur_draft_bytes += tensor_dev_bytes(desc->weights[w].t, true, *linear_quant[size_t(w)], compact);
      nvfp4_draft_bytes += tensor_dev_bytes(desc->weights[w].t, true, DraftQuant::kNvfp4, true);
    }
  }
  std::vector<int> index_group(size_t(desc->n_states), 0);
  std::vector<bool> qsa_kv(size_t(desc->n_states), false);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN && b.attn.has_indexer) {
      if (b.attn.index_state >= 0 && b.attn.index_state < desc->n_states)
        index_group[size_t(b.attn.index_state)] = b.attn.group_size;
      if (b.attn.group_size > 0 && b.attn.token_budget > 0 && b.attn.kv >= 0 && b.attn.kv < desc->n_states)
        qsa_kv[size_t(b.attn.kv)] = true;
    }
  }
  // The caches attention() keeps binary16 under --kv fp8: an attention block's window's (its per-head kernel's).
  std::vector<char> window16(size_t(std::max(0, desc->n_states)), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN && b.attn.window > 0 && b.attn.kv >= 0 && b.attn.kv < desc->n_states)
      window16[size_t(b.attn.kv)] = 1;
  }
  for (int i = 0; i < desc->n_states; ++i) {
    const flyx_state& state = desc->states[i];
    if (state.kind == FLYX_STATE_INDEXER) {
      const int g = std::max(1, index_group[size_t(i)]);
      const uint64_t gbytes = bo.kernels.index_prec == kIndexFp8
                                  ? uint64_t(state.head_dim) + sizeof(float)
                                  : uint64_t(state.head_dim) *
                                        (bo.kernels.index_prec == kIndexFp16 ? sizeof(kv16) : sizeof(float));
      const uint64_t per_pos = (gbytes + uint64_t(g) - 1) / uint64_t(g);
      out->target_kv_bytes_per_position += per_pos;
      out->qsa_index_bytes_per_position += per_pos;
    }
    if (state.kind != FLYX_STATE_KV || state.draft) continue;
    const bool fp8 = opts && opts->kv_fp8 && state.layers == 1 && !window16[size_t(i)];
    const uint64_t head_bytes = fp8 ? state.head_dim + sizeof(float) : state.head_dim * sizeof(uint16_t);
    // A sliding window's cache is a ring of its window's slots once the context passes them (KvBuf::swa_ring): fixed
    // state, as a gated delta net's, not a position's K/V (Inkling-2's 40 window visits beside its 8 global ones).
    // AUTO's compatibility switch counts it as the estimate did before ABI 60 (window_kv_bytes_per_position).
    (state.window > 0 ? out->window_kv_bytes_per_position : out->target_kv_bytes_per_position) +=
        2ull * state.layers * state.n_kv * head_bytes;
    if (qsa_kv[size_t(i)] && bo.qsa_host != 0) {
      const int mode = qsa_store_resolve(bo.qsa_host_store, state.head_dim, fp8);
      const uint64_t k_row = uint64_t(qsa_host_k_row(mode, state.n_kv, state.head_dim, fp8));
      const uint64_t v_row = uint64_t(qsa_host_v_row(mode, state.n_kv, state.head_dim, fp8));
      const uint64_t sc = fp8 ? 2ull * uint64_t(state.n_kv) * sizeof(float) : 0;
      out->qsa_host_bytes_per_position += uint64_t(std::max(1, state.layers)) * (k_row + v_row + sc);
      out->qsa_tile_rows = kQsaCacheTile;
    }
  }
  target_bytes = size_add(target_bytes, ple_bytes);
  out->draft_weights_bytes = cur_draft_bytes + dv_bytes + block_extra;
  out->draft_compact_savings = cur_draft_bytes > nvfp4_draft_bytes ? cur_draft_bytes - nvfp4_draft_bytes : 0;
  out->offload_pinned_bytes = offload.pinned_bytes;
  out->offload_pageable_bytes = offload.pageable_bytes;
  // ColdShape::include: a layer's cold experts on the CPU, whose own arithmetic makes the tokens depend on the split
  // (Gate 4: the GPU-bits reproduction is gone, so the estimate always reports them).
  out->cpu_experts = offload.cold.pairs != 0 && cpu_path_moves_tokens(*desc, bo, offload);
  // DeviceArena maps physical VRAM in weight_arena_piece() chunks for weights carved while m->packing is true;
  // mapped expert pages and post-packing allocations bypass the arena.
  const uint64_t arena_base = size_add(
      size_add(target_bytes, vision_gpu_bytes),
      size_add(out->draft_weights_bytes - dv_extra,
               size_add(offload.resident_expert_bytes - offload.mapped_expert_bytes,
                        offload.workspace_bytes - offload.post_bind_workspace_bytes)));
  const uint64_t direct_bytes =
      size_add(dv_extra, size_add(offload.mapped_expert_bytes, offload.post_bind_workspace_bytes));
  const uint64_t piece = weight_arena_piece();
  auto packed_total = [&](uint64_t arena) {
    if (arena > 0 && piece > 0) arena = size_add(arena, piece - 1) / piece * piece;
    return size_add(arena, direct_bytes);
  };
  out->weights_bytes = packed_total(arena_base);
  // Minimum non-weight device headroom: CUDA context + kernel modules + workspace + minimal KV/graphs.
  if (ple_tables) {
    const uint64_t resident = packed_total(size_add(arena_base, ple_tables));
    const uint64_t hot_bytes = opts ? opts->ple_hot_bytes : 0;
    out->ple_placement = opts ? opts->ple_placement : FLYX_PLE_AUTO;
    if (out->ple_placement == FLYX_PLE_AUTO) {
      const int ctx = std::max<int>(FLYX_MAX_ROWS, opts ? opts->max_ctx : 0);
      // On the host the table takes the room the split's offloaded weights leave, and whole there it is pinned (bind):
      // out of the page-locked memory the split's pinned pages and a host embedding's leave, as the load gives it
      // (ple_pinned_room; bind pins the embedding before the table).
      const uint64_t room = opts ? opts->ple_host_room : 0;
      const uint64_t left = room - std::min(room, size_add(offload.pinned_bytes, offload.pageable_bytes));
      uint64_t embed_pins = 0;
      for (const int w : host_embeds)
        embed_pins = size_add(embed_pins, tensor_dev_bytes(desc->weights[w].t, false, DraftQuant::kNone));
      uint64_t pinned_left =
          ple_pinned_room(query_pinned_budget(bo), bo.pinned_host_mb >= 0 ? 0 : held_pinned,
                          size_add(offload.pinned_bytes, embed_pins));
      // Where device memory is charged to host commit (Windows), the pinned copy is too: the CPU path's commit guard,
      // its host-room share aside (the room is checked above), with the table beside the split's host bytes.
      BackendOptions commit_only = bo;
      commit_only.host_room = 0;
      if (!check_cpu_path_host_commit(commit_only, size_add(size_add(offload.pinned_bytes, offload.pageable_bytes),
                                                            ple_tables),
                                      free_vram))
        pinned_left = 0;
      out->ple_placement = ple_fits_gpu(free_vram, total_vram, resident, out->target_kv_bytes_per_position, ctx)
                               ? FLYX_PLE_GPU
                               : interfaces::host_ple_placement(ple_tables, file_backed, left, hot_bytes, pinned_left);
    }
    if (out->ple_placement == FLYX_PLE_GPU) out->weights_bytes = resident;
    // And beside them, it is host storage the load needs: the caller's host check counts both.
    out->offload_pageable_bytes = size_add(out->offload_pageable_bytes,
                                           interfaces::ple_host_bytes(out->ple_placement, ple_tables, hot_bytes));
    // A table read from its file: its readers' pages (ple_io_depth), as the load counts them.
    if (out->ple_placement == FLYX_PLE_DISK || out->ple_placement == FLYX_PLE_HYBRID)
      out->offload_pageable_bytes =
          size_add(out->offload_pageable_bytes, ple_reader_pages * backends::PackedRows::kPageSize);
  }
  out->min_runtime_bytes = min_runtime(out->weights_bytes);
  std::optional<uint64_t> free_after_weights;
  if (free_vram > 0) {
    free_after_weights = free_vram - std::min(free_vram, out->weights_bytes);
  } else if (opts && opts->max_ctx > 0) {
    // 0 means unknown VRAM (ABI 48): mirror open_model()'s post-weight live query so wide_rows matches open().
    size_t live_free = 0, live_total = 0;
    if (gpu_memory(&live_free, &live_total)) {
      free_after_weights = live_free - std::min<uint64_t>(live_free, out->weights_bytes);
    } else {
      cudaGetLastError();
    }
  }
  out->strata_copy = -1;
  if (const auto r = shape_runtime(*desc, bo, opts, out->ple_placement ? out->ple_placement : FLYX_PLE_GPU, q, hc_dq,
                                   is_mtp_blk, free_after_weights)) {
    out->strata_copy = r->strata_copy ? 1 : 0;
    out->session_bytes = r->session;
    out->session_row_bytes = r->session_row;
    out->prefill_fixed_bytes = r->prefill_fixed;
    out->prefill_row_bytes = r->prefill_row;
    out->gather_row_bytes = gather_row_bytes(*desc, offload, bo, r->gather_pool, r->gather_lse);
  }
  out->kv_mapping_granularity = uint32_t(vmm_granularity());
  // ABI 72: the path this plan actually takes (0 when all experts are resident, else mapped/hybrid/cpu including any
  // mapped -> CPU fallback in plan_offload) and, where auto chose from the machine's rates (kept: no probe here), them.
  out->cold_path = offload.cold.pairs ? int32_t(ExpertPath::cpu)
                   : offload.direct   ? int32_t(bo.expert_hybrid ? ExpertPath::hybrid : ExpertPath::mapped)
                                      : 0;
  if (bo.expert_path_chosen) {
    const int round_rows = std::max(1, bo.round_rows);
    BackendOptions probe_o = bo;
    if (!expert_path_ticket_eligible(*desc, bo, round_rows)) probe_o.expert_ticket = false;
    const PathRates r = expert_path_rates(probe_o);
    out->link_rate = r.link * 1e9;
    out->cold_dot_rate = r.cpu_ggml * 1e9;
  }
  // Extra headroom above hard_need to keep drafter weights at full auto precision (vs compacting to NVFP4).
  out->comfort_margin_bytes =
      total_vram > 0 ? std::clamp<uint64_t>(total_vram / 8, 1ull << 30, 2560ull << 20) : (1536ull << 20);
  return 0;
} catch (const std::exception& error) {
  return fail_exception(error, "");
}

int estimate_load(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t free_vram,
                  uint64_t total_vram, flyx_load_estimate* out) {
  return estimate_load_impl(desc, opts, free_vram, total_vram, out, nullptr, nullptr);
}

bool estimate_prefill_quote(const flyx_model_desc& desc, const BackendOptions& bo, const flyx_open_options* opts,
                            uint64_t* fixed, uint64_t* row) {
  const DrafterBlocks drafters = drafter_blocks(desc);
  const TargetQuant tq = target_quant(desc, drafters.draft, bo.packed_blocks);
  const auto shape = shape_runtime(desc, bo, opts, FLYX_PLE_GPU, resolve_draft_quant(desc, bo.draft_weights, tq),
                                   resolve_hc_quant(bo, tq), drafters.mtp, /*free_after_weights=*/uint64_t(0));
  if (!shape) return false;
  *fixed = shape->prefill_fixed;
  *row = shape->prefill_row;
  return true;
}

int estimate_load_layout(const flyx_model_desc* desc, const flyx_open_layout_options* opts, uint64_t free_vram,
                         uint64_t total_vram, flyx_load_estimate* out, flyx_dense_stream_estimate* dense) {
  if (!opts || !dense) return fail("estimate_load_layout: missing options or dense stream output");
  return estimate_load_impl(desc, &opts->open, free_vram, total_vram, out, opts, dense);
}

int estimate_load_layout_with_pinned_room(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                                         uint64_t free_vram, uint64_t total_vram, uint64_t free_pinned_ram_bytes,
                                         flyx_load_estimate* out, flyx_dense_stream_estimate* dense) {
  if (!opts || !dense) return fail("estimate_load_layout_with_pinned_room: missing options or dense stream output");
  return estimate_load_impl(desc, &opts->open, free_vram, total_vram, out, opts, dense, free_pinned_ram_bytes);
}

int qsa_fetch_rate(const flyx_model_desc* desc, const flyx_open_options* opts, double* bytes_per_ms) try {
  if (!desc || !bytes_per_ms) return fail("qsa_fetch_rate: null argument");
  *bytes_per_ms = 0;
  BackendOptions bo{};
  if (estimate_options(*desc, opts, &bo, open_models_pinned()) != 0) return -1;
  if (bo.qsa_host == 0) return fail("qsa_fetch_rate: QSA host memory off (qsa_host=0)");
  // The widest QSA layer's tile: its kept groups, each its positions of every KV head (K's and V's rows apart).
  int group = 0, keep = 0, kv = -1;
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind != FLYX_BLOCK_ATTN || !b.attn.has_indexer || b.attn.group_size <= 0 || b.attn.token_budget <= 0 ||
        b.attn.kv < 0 || b.attn.kv >= desc->n_states)
      continue;
    const int k = b.attn.token_budget / b.attn.group_size;
    if (k * b.attn.group_size > keep * group) group = b.attn.group_size, keep = k, kv = b.attn.kv;
  }
  if (kv < 0) return fail("qsa_fetch_rate: no QSA layer");
  const flyx_state& state = desc->states[kv];
  const bool fp8 = opts && opts->kv_fp8 && state.layers == 1;
  const int mode = qsa_store_resolve(bo.qsa_host_store, state.head_dim, fp8);
  const int k_row = qsa_host_k_row(mode, 1, state.head_dim, fp8), v_row = qsa_host_v_row(mode, 1, state.head_dim, fp8);
  const int lane_bytes = qsa_store_packed(mode) || fp8 ? 1 : 2;
  return measure_qsa_fetch(k_row, v_row, lane_bytes, group * state.n_kv, keep, bytes_per_ms);
} catch (const std::exception& error) {
  return fail_exception(error, "qsa_fetch_rate: ");
}

int32_t estimate_cold_routes(const flyx_model_desc* desc, const flyx_open_options* opts, int32_t rows, double* out,
                             int32_t n_out) try {
  if (!desc || !out || n_out <= 0 || rows <= 0) return 0;
  BackendOptions bo{};
  const size_t held_pinned = open_models_pinned();
  if (estimate_options(*desc, opts, &bo, held_pinned) != 0) return 0;
  DraftExperts held;  // as estimate_load
  if (draft_experts(*desc, bo, false, &held)) {
    desc = &held.desc;
    bo = BackendOptions{};
    if (estimate_options(*desc, opts, &bo, held_pinned) != 0) return 0;
  }
  const LoadLayout plan = plan_offload(*desc, bo, held_pinned);
  // A fully resident split can still price mapped alternatives. Where the requested split fell back to the
  // CPU, use the CPU placement's profile.
  if (plan.direct || (bo.expert_direct && !plan.cold.pairs))
    return mapped_profile_routes(*desc, bo, rows, out, n_out);
  if (plan.cpu_profile.empty()) return 0;
  // The layers the placement tracks (placement_weights: some of their experts resident and some not, after
  // expert_cpu_profile's split across layers), each with the routes its profile gives every expert, its MoE visits a
  // token (a program can visit one layer's weights again) and its routes a visit: the open model's own count
  // (OffloadRuntime::expert_cold_routes).  A layer the split leaves wholly resident or wholly cold is not placed, so
  // not counted there or here.
  struct Layer {
    int visits = 0, top_k = 0;
    const std::vector<uint64_t>* routes = nullptr;
  };
  std::vector<Layer> layers;
  int most = 0;
  for (size_t k = 0; k < plan.placement_weights.size(); ++k) {
    const auto it = plan.cpu_profile.find(plan.placement_weights[k]);
    if (it == plan.cpu_profile.end()) continue;
    layers.push_back({plan.placement_visits[k], desc->blocks[plan.placement_blocks[k]].moe.top_k, &it->second});
    most = std::max(most, int(it->second.size()));
  }
  if (!most || layers.empty()) return 0;
  const int n = std::min(n_out, most + 1);
  std::fill(out, out + n, 0.0);
  for (const Layer& l : layers) {
    const std::vector<double> tail = route_tail(*l.routes, l.top_k, rows);
    const int e = int(tail.size()) - 1;
    for (int experts = 0; experts < n; ++experts) out[experts] += double(l.visits) * tail[size_t(std::min(experts, e))];
  }
  return n;
} catch (const std::exception& error) {
  g_error = error.what();
  return 0;
}

void make_dv_tables(flyx_bmodel* m, int i) {
  DvBlock& v = block<DvBlock>(m, i);
  if (v.sel_ta || v.sel_tables_paged) return;
  const size_t n = size_t(v.vocab) * size_t(v.sel_rank);
  float* t = m->alloc<float>(2 * n);  // out of GPU memory: lowering fails, and the engine has the backend trim
  dv_selector_tables(v.sel_a, v.sel_b, v.sel_rank, block<EmbedBlock>(m, v.embed).table, v.vocab, v.hidden, t, t + n,
                     nullptr);
  CK(cudaDeviceSynchronize());  // before any session's stream (non-blocking) reads them
  v.sel_ta = t;
  v.sel_tb = t + n;
}

bool build_dv_tables_into(flyx_bmodel* m, int i, float* dst_ta, float* dst_tb, bool to_device) {
  if (!m || i < 0 || size_t(i) >= m->blocks.size() || !dst_ta || !dst_tb) return false;
  const DvBlock& v = block<DvBlock>(m, i);
  const EmbedBlock& E = block<EmbedBlock>(m, v.embed);
  if (!v.sel_a || !v.sel_b || !E.table || v.vocab <= 0 || v.sel_rank <= 0 || v.hidden <= 0) return false;
  struct DevGuard {
    void* p = nullptr;
    ~DevGuard() { if (p) cudaFree(p); }
  };
  auto is_dev = [](const void* p) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return attr.type == cudaMemoryTypeDevice;
  };
  const size_t ab_bytes = size_t(v.sel_rank) * size_t(v.hidden) * sizeof(float);
  DevGuard a_g, b_g, e_g, ta_g, tb_g;
  const float* da = v.sel_a;
  const float* db = v.sel_b;
  if (!is_dev(da)) {
    if (cudaMalloc(&a_g.p, ab_bytes) != cudaSuccess) { cudaGetLastError(); return false; }
    CK(cudaMemcpy(a_g.p, da, ab_bytes, cudaMemcpyHostToDevice));
    da = static_cast<const float*>(a_g.p);
  }
  if (!is_dev(db)) {
    if (cudaMalloc(&b_g.p, ab_bytes) != cudaSuccess) { cudaGetLastError(); return false; }
    CK(cudaMemcpy(b_g.p, db, ab_bytes, cudaMemcpyHostToDevice));
    db = static_cast<const float*>(b_g.p);
  }
  const bool e_on_dev = is_dev(E.table);
  if (e_on_dev && to_device) {
    dv_selector_tables(da, db, v.sel_rank, E.table, v.vocab, v.hidden, dst_ta, dst_tb, nullptr);
    CK(cudaDeviceSynchronize());
    return true;
  }
  constexpr int kRun = 4096;
  const int chunk = std::min(kRun, v.vocab);
  if (!e_on_dev) {
    if (cudaMalloc(&e_g.p, size_t(chunk) * size_t(v.hidden) * sizeof(bf16)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  if (!to_device) {
    const size_t out_bytes = size_t(chunk) * size_t(v.sel_rank) * sizeof(float);
    if (cudaMalloc(&ta_g.p, out_bytes) != cudaSuccess || cudaMalloc(&tb_g.p, out_bytes) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
  }
  for (int r0 = 0; r0 < v.vocab; r0 += chunk) {
    const int n = std::min(chunk, v.vocab - r0);
    const bf16* de = E.table + size_t(r0) * size_t(v.hidden);
    if (!e_on_dev) {
      CK(cudaMemcpy(e_g.p, de, size_t(n) * size_t(v.hidden) * sizeof(bf16), cudaMemcpyHostToDevice));
      de = static_cast<const bf16*>(e_g.p);
    }
    float* ota = to_device ? (dst_ta + size_t(r0) * size_t(v.sel_rank)) : static_cast<float*>(ta_g.p);
    float* otb = to_device ? (dst_tb + size_t(r0) * size_t(v.sel_rank)) : static_cast<float*>(tb_g.p);
    dv_selector_tables(da, db, v.sel_rank, de, n, v.hidden, ota, otb, nullptr);
    if (!to_device) {
      const size_t bytes = size_t(n) * size_t(v.sel_rank) * sizeof(float);
      CK(cudaMemcpy(dst_ta + size_t(r0) * size_t(v.sel_rank), ota, bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(dst_tb + size_t(r0) * size_t(v.sel_rank), otb, bytes, cudaMemcpyDeviceToHost));
    }
  }
  CK(cudaDeviceSynchronize());
  return true;
}

void forget_f32_copies() {
  std::lock_guard<std::mutex> lock(g_f32_copies_mu);
  g_f32_copies.clear();
}

}  // namespace flyx::cuda
