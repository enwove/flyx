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
#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/runtime/offload/offload_plan.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "ops/dtype/ref.h"

#include <algorithm>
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

// Whether cold experts on the CPU make the tokens depend on the split: not under q8x on an NVFP4 expert file
// (resolve_nvfp4_decode: the q8 rounds, the exact SiTU and the CPU path in the GPU's order give the GPU's bits at every
// placement), unless expert_split_strict asks for the report before q8x.
bool cpu_path_moves_tokens(const flyx_model_desc& d, const BackendOptions& bo, const OffloadPlan& plan) {
  if (bo.expert_split_strict || !cpu_path_bit_identical(d, bo)) return true;
  for (int i = 0; i < d.n_weights; ++i) {
    if (!plan.experts[i] || plan.hot[i] >= d.weights[i].t->shape[0]) continue;
    const auto& w = d.weights[i];
    const auto format = expert_layout(w, bo.packed_blocks).format;
    if (format != ExpertLayout::nvfp4 &&
        (format != ExpertLayout::ggml_blocks || w.t->dtype != FLYX_DT_GGML_Q8_0 || w.activations != FLYX_ACT_Q8))
      return true;
  }
  return false;
}

// Cold experts on the CPU compute with its own arithmetic, so the tokens depend on the split (mapped experts give
// every split the same): the load says so whatever -v, once a process for each reason (an elastic load opens again).
// Under q8x they give the GPU's bits, so there is nothing to say.
void say_cpu_path(const std::string& why) {
  static std::mutex mu;
  static std::set<std::string> said;
  std::lock_guard<std::mutex> lock(mu);
  if (!said.insert(why).second) return;
  std::fprintf(stderr, "flyx-cuda: cold experts on the CPU path, its arithmetic: the tokens depend on the split (%s)\n",
               why.empty() ? "mapped expert pages unavailable" : why.c_str());
}

// The state indices of the description -> this backend's tables.
struct StateMap {
  std::vector<int> kv, gdn, sconv, index;  // per description state: index in StateTable::kv / ::gdn / ::sconv, else -1
  std::vector<bool> ring, canvas;
};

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
int padded_rank(int rank) { return (rank + 7) / 8 * 8; }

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
    const int w = a ? l[i].a : l[i].b;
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
struct AdapterCarve {
  bf16* next = nullptr;
  size_t left = 0;  // elements
  static size_t piece(const AdapterPiece& parts) {
    size_t n = 0;
    for (const AdapterPart& p : parts) n += p.n;
    return (n + 127) / 128 * 128;
  }
  bf16* take(WeightLoader& L, const AdapterPiece& parts) {
    const size_t n = piece(parts);
    expect(n <= left, "adapters: more than their allocation holds");
    bf16* p = next;
    size_t off = 0;
    for (const AdapterPart& part : parts) {
      if (part.width) {  // a b [out, rank] widened with zero columns on the host (its rows gathered, if ordered)
        const std::vector<float> f = L.host_f32(part.w);
        const size_t R = size_t(L.t(part.w)->shape[1]), O = f.size() / R;
        std::vector<uint16_t> h(O * part.width, 0);
        for (size_t o = 0; o < O; ++o) {
          const size_t from = part.rows ? part.rows(o) : o;
          for (size_t c = 0; c < R; ++c) h[o * part.width + c] = float_to_bf16(f[from * R + c]);
        }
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
  rope_register(a.theta, a.rot, a.yarn);  // attn_prep's rotary factors, once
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
  a.w_in = L.lin_stack_quant({b.q, b.k, b.v}, dq, &rows, {q_rows});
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
    std::vector<float> a = L.host_f32(b.A_log);
    for (float& v : a) {
      expect(v < 0.f && std::isfinite(v), "GDN decay -exp(A_log) must be negative");
      v = float(std::log(-double(v)));
    }
    g.A_log = L.put(a);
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

MlpBlock mlp(WeightLoader& L, const flyx_mlp_block& b, AdapterCarve& carve, DraftQuant dq = DraftQuant::kNone) {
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
  const std::vector<float> f = L.host_f32(w);
  expect(f.size() == size_t(rows) * size_t(cols), "a matrix to transpose of another size");
  std::vector<uint16_t> t(f.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) t[size_t(c) * rows + r] = float_to_bf16(f[size_t(r) * cols + c]);  // exact
  bf16* out = L.model()->alloc<bf16>(t.size());
  CK(cudaMemcpy(out, t.data(), t.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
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
  for (size_t i = 0; i < pieces.size(); ++i) *to[i] = Lin{carve.take(L, pieces[i])};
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
  const std::vector<float> alpha = L.host_f32(b.sel_alpha);
  expect(alpha.size() == 1, "the DV selector's alpha is one number");
  v.sel_alpha = alpha[0];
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

RelAttnBlock rel_attn(WeightLoader& L, const flyx_rel_attn_block& b, const StateMap& sm) {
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
  return a;
}

void bind_mapped_moe(WeightLoader& L, const flyx_moe_block& b, const OffloadPlan& plan, MoeBlock* block,
                     bool is_draft) {
  if (!plan.direct) return;
  const int gate = b.separate_gate_up ? b.gate : b.gate_up;
  const int up = b.separate_gate_up ? b.up : -1;
  const int hot = plan.hot[gate];
  auto& mapped = L.model()->offload->mapped_experts();
  if (hot >= b.n_experts) {
    // A target layer the split keeps whole: counted beside the mapped ones (cold_host_share, resident_ms_per_token).
    if (block && !is_draft) {
      ExpertAddressSpace::ResidentBankSpec spec{gate, b.down, size_t(b.n_experts)};
      mapped.note_resident_layer(L.model(), *block, &spec);
    }
    return;
  }
  const std::array views{L.t(b.router), b.router_bias >= 0 ? L.t(b.router_bias) : nullptr, L.t(gate), L.t(b.down)};
  const auto* up_view = up >= 0 ? L.t(up) : nullptr;
  if (block) {
    mapped.attach(L.model(), *block, gate, b.down, hot, views, up, up_view, b.expert_prior, is_draft);
    return;
  }
  for (int weight : {gate, up, b.down})
    if (weight >= 0)
      L.describe_mapped_expert(weight, plan.hot[weight], plan.layer_max_stride[size_t(weight)]);
  mapped.describe_layer(L.model(), gate, b.down, hot, size_t(b.n_experts), views, up, up_view, b.expert_prior,
                        is_draft);
}

// Queues the reads of a MoE block's expert tensors as moe() copies them (WeightLoader::expert_ahead).
void moe_ahead(WeightLoader& L, const flyx_moe_block& b, const OffloadPlan& plan) {
  if (b.separate_gate_up) {
    for (const int w : {b.gate, b.up, b.down}) L.expert_ahead(w, plan.hot[b.gate], plan.direct);
  } else {
    L.expert_ahead(b.gate_up, plan.hot[b.gate_up], plan.direct);
    L.expert_ahead(b.down, plan.hot[b.down], plan.direct);
  }
}

MoeBlock moe(WeightLoader& L, const flyx_moe_block& b, const StateMap& sm, const OffloadPlan& plan,
             bool is_draft = false) {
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
  f.situ_beta = b.situ_beta;
  f.situ_linear_beta = b.situ_linear_beta;
  f.body_only = b.body_only != 0;
  f.norm = f.body_only ? Norm{} : norm(L, b.norm);
  f.router = L.lin_f32(b.router);
  if (b.router_bias >= 0) f.router_bias = L.vec(b.router_bias);
  f.separate_gate_up = b.separate_gate_up != 0;
  if (f.separate_gate_up) {
    const int hot = plan.hot[b.gate];
    if (hot < b.n_experts && (plan.hot[b.up] != hot || plan.hot[b.down] != hot))
      throw std::logic_error("separately stored gate, up and down must share one expert split");
    f.gate_up = L.expert_mat(b.gate, hot, plan.direct, f.cold_gu, !plan.cold.bounce, plan.layer_max_stride[size_t(b.gate)]);
    f.up = L.expert_mat(b.up, hot, plan.direct, f.cold_up, !plan.cold.bounce, plan.layer_max_stride[size_t(b.up)]);
    f.down = L.expert_mat(b.down, hot, plan.direct, f.cold_down, !plan.cold.bounce, plan.layer_max_stride[size_t(b.down)]);
  } else {
    f.gate_up = L.expert_mat(b.gate_up, plan.hot[b.gate_up], plan.direct, f.cold_gu, !plan.cold.bounce,
                             plan.layer_max_stride[size_t(b.gate_up)]);
    f.down = L.expert_mat(b.down, plan.hot[b.down], plan.direct, f.cold_down, !plan.cold.bounce,
                          plan.layer_max_stride[size_t(b.down)]);
  }
  bind_mapped_moe(L, b, plan, &f, is_draft);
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
  return f;
}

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
      if (e.separate_gate_up)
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

// Each block family chooses its own precision beside a floating target. A packed target sets the precision
// for all block drafters; an explicit draft_weights option overrides AUTO for every drafter, including MTP.
struct DraftQuants {
  DraftQuant mtp, dflash, dspine, dspark, eagle4;
};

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
  for (const int w : ws) {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) continue;
    const flyx_tensor_view& t = *d.weights[w].t;
    if (t.dtype == FLYX_DT_NVFP4 || t.dtype == FLYX_DT_GGML_NVFP4) {
      l.q = const_cast<uint8_t*>(kShaped);
    } else if (o.packed_blocks && t.ndim == 2 && blocks_supported(t.dtype, int(t.shape[1]))) {
      BlockMat b;
      b.data = kShaped;
      b.dtype = t.dtype;
      b.rows = int(t.shape[0]);
      b.q8 = d.weights[w].activations == FLYX_ACT_Q8;
      l.blk.push_back(b);
    }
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
    e.blk.data = kShaped;
    e.blk.dtype = t.dtype;
    e.blk.q8 = d.weights[w].activations == FLYX_ACT_Q8;
  }
  return e;
}

bool has_adapters(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0) return true;
  return false;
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
        h.hidden = b.head.hidden;
        h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
        h.softcap = b.head.softcap;
        if (const Lin w = shape_lin(d, o, {b.head.w}); !w.blk.empty()) h.wb = w.blk[0], h.wb.rows = h.vocab;
        put_block(m, i, std::move(h));
        break;
      }
      case FLYX_BLOCK_ATTN: {
        const flyx_attn_block& x = b.attn;
        if (has_adapters(x.lora, 4)) return false;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        AttnBlock a;
        a.hidden = x.hidden;
        a.nh = x.n_heads;
        a.nkv = x.n_kv;
        a.hd = x.head_dim;
        a.rot = x.rot_dim;
        a.gate = x.gate != FLYX_GATE_NONE;
        a.body_only = x.body_only != 0;
        a.w_in = shape_lin_quant(d, o, {x.q, x.k, x.v}, q);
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
        put_block(m, i, std::move(a));
        break;
      }
      case FLYX_BLOCK_GDN: {
        const flyx_gdn_block& x = b.gdn;
        if (has_adapters(x.lora, FLYX_GDN_LINS)) return false;
        GdnBlock g;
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
        if (has_adapters(x.lora, 3)) return false;
        const DraftQuant q = is_mtp_blk[size_t(i)] ? dq.mtp : DraftQuant::kNone;
        MlpBlock f;
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.body_only = x.body_only != 0;
        f.w_gu = shape_lin_quant(d, o, {x.gate, x.up}, q);
        f.w_down = shape_lin_quant(d, o, {x.down}, q);
        put_block(m, i, std::move(f));
        break;
      }
      case FLYX_BLOCK_REL_ATTN: {
        const flyx_rel_attn_block& x = b.rel_attn;
        RelAttnBlock a;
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
        f.hidden = x.hidden;
        f.inter = x.inter;
        f.n_experts = x.n_experts;
        f.top_k = x.top_k;
        f.conv = x.conv;
        f.body_only = x.body_only != 0;
        f.separate_gate_up = x.separate_gate_up != 0;
        if (f.separate_gate_up) {
          f.gate_up = shape_experts(d, o, x.gate, x.n_experts);
          f.up = shape_experts(d, o, x.up, x.n_experts);
        } else {
          f.gate_up = shape_experts(d, o, x.gate_up, x.n_experts);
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
  int wide_rows = FLYX_MAX_ROWS;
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
  r.wide_rows = m.wide_rows;
  const uint64_t narrow = prefill_rows_bytes(&m, 256), wide = prefill_rows_bytes(&m, 1024);
  r.prefill_row = wide > narrow ? (wide - narrow) / 768 : 0;
  r.prefill_fixed = narrow - std::min<uint64_t>(narrow, 256 * r.prefill_row);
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
// row's share at FLYX_MAX_ROWS rows.  0 where no expert is mapped (or expert_gather=0).
uint64_t gather_row_bytes(const flyx_model_desc& d, const OffloadPlan& plan, const BackendOptions& bo,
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
    const int first = f.separate_gate_up ? f.gate : f.gate_up;
    if (first < 0 || size_t(first) >= plan.hot.size() || plan.hot[size_t(first)] >= f.n_experts) continue;
    const std::vector<int> ws = f.separate_gate_up ? std::vector<int>{f.gate, f.up, f.down}
                                                   : std::vector<int>{f.gate_up, f.down};
    for (const int w : ws) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t || d.weights[w].t->ndim != 3) continue;
      const ExpertLayout l = expert_layout(d.weights[w], bo.packed_blocks);
      const size_t e = size_t(d.weights[w].t->shape[0]);
      most = std::max(most, checkpoint_align(size_mul(pairs, l.payload_bytes() / e)) +
                                checkpoint_align(size_mul(pairs, l.scale_bytes() / e)) + pairs * sizeof(float));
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


size_t count_split_spans(const flyx_model_desc& desc, const OffloadPlan& offload) {
  if (!desc.blocks || desc.n_blocks <= 0) return 0;
  std::vector<char> is_draft(size_t(desc.n_blocks), 0);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      is_draft[size_t(i)] = 1;
      for (int ref : {b.mtp.attn, b.mtp.mlp, b.mtp.has_hc ? b.mtp.hc_attn : -1, b.mtp.has_hc ? b.mtp.hc_ffn : -1,
                      b.mtp.has_hc ? b.mtp.hc_head : -1})
        if (ref >= 0 && ref < desc.n_blocks) is_draft[size_t(ref)] = 1;
    } else if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER || b.kind == FLYX_BLOCK_DSPARK ||
               b.kind == FLYX_BLOCK_DSPARK_LAYER || b.kind == FLYX_BLOCK_DSPINE || b.kind == FLYX_BLOCK_DSPINE_LAYER ||
               b.kind == FLYX_BLOCK_EAGLE4 || b.kind == FLYX_BLOCK_DV || b.kind == FLYX_BLOCK_DV_LAYER) {
      is_draft[size_t(i)] = 1;
    }
  }
  int target_kv_visits = 0;
  for (int i = 0; i < desc.n_states; ++i)
    if (desc.states[i].kind == FLYX_STATE_KV && !desc.states[i].draft)
      target_kv_visits += std::max(1, desc.states[i].layers);
  int target_attn_blocks = 0;
  size_t extra_spans = 0;
  bool prev_streamed = false;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (is_draft[size_t(i)]) continue;
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_REL_ATTN) ++target_attn_blocks;
    const bool streamed = size_t(i) < offload.stream.blocks.size() && offload.stream.blocks[size_t(i)] != 0;
    if (streamed) {
      ++extra_spans;
      prev_streamed = true;
      continue;
    }
    if (prev_streamed) {
      ++extra_spans;
      prev_streamed = false;
    }
    if (!offload.direct && b.kind == FLYX_BLOCK_MOE) {
      const int fw = b.moe.separate_gate_up ? b.moe.gate : b.moe.gate_up;
      if (fw >= 0 && size_t(fw) < offload.hot.size() && offload.hot[size_t(fw)] < b.moe.n_experts) ++extra_spans;
    }
  }
  if (prev_streamed) ++extra_spans;  // trailing head/sample span after the last streamed block
  const int loop_factor =
      (target_attn_blocks > 0 && target_kv_visits > target_attn_blocks) ? (target_kv_visits / target_attn_blocks) : 1;
  return extra_spans * size_t(loop_factor);
}

DraftQuant resolve_hc_quant(const flyx_model_desc& d, const std::vector<char>& draft, const BackendOptions& options) {
  return resolve_hc_quant(options, options.packed_blocks && options.hc_quant < 0
                                       ? target_quant(d, draft, options.packed_blocks)
                                       : TargetQuant::kFloat);
}

static HybridMatDesc hybrid_mat_desc_of(const flyx_model_desc& desc, int w, bool packed_blocks) {
  if (w < 0 || w >= desc.n_weights || !desc.weights[w].t) return {};
  const flyx_weight& wt = desc.weights[w];
  const flyx_tensor_view& t = *wt.t;
  if (t.ndim != 3) return {};
  const int N = int(t.shape[1]), K = int(t.shape[2]);
  if (t.dtype == FLYX_DT_GGML_NVFP4 && K % 64 == 0) return {false, false, true, t.dtype, N};
  if (t.dtype == FLYX_DT_NVFP4 && wt.scale != nullptr && wt.scale2 != nullptr && K % 16 == 0)
    return {false, false, true, t.dtype, N};
  if (packed_blocks && blocks_supported(t.dtype, K))
    return {true, wt.activations == FLYX_ACT_Q8, false, t.dtype, N};
  return {};
}

static MappedModelSpec build_mapped_model_spec(const flyx_model_desc& d, const BackendOptions& o,
                                               const std::vector<char>& is_draft) {
  MappedModelSpec spec;
  spec.n_weights = d.n_weights;
  spec.profiles_enabled = o.expert_adapt && o.expert_profile != "0";
  if (spec.profiles_enabled) spec.profile_dir = expert_profile_folder(o.expert_profile);
  spec.expert_hybrid = o.expert_hybrid;
  spec.expert_hybrid_share = o.expert_hybrid_share;
  const int rounds = nvfp4_rounds_of(o.kernels);
  spec.nvfp4_vec = rounds == kNvfp4RoundsVec;
  spec.nvfp4_q8 = rounds == kNvfp4RoundsQ8;
  spec.situ_exact = o.kernels.moe_situ == kSituExact;

  std::vector<const flyx_moe_block*> visit_blocks;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[i].moe;
    MappedMoeVisitSpec v;
    v.block_index = i;
    v.n_experts = f.n_experts;
    v.top_k = f.top_k;
    v.hidden = f.hidden;
    v.inter = f.inter;
    v.separate = f.separate_gate_up != 0;
    v.gate = v.separate ? f.gate : f.gate_up;
    v.up = v.separate ? f.up : -1;
    v.down = f.down;
    v.is_draft = size_t(i) < is_draft.size() && is_draft[size_t(i)] != 0;
    if (f.expert_prior && f.n_experts > 0 &&
        std::any_of(f.expert_prior, f.expert_prior + f.n_experts, [](uint16_t val) { return val != 0; })) {
      v.prior.assign(f.expert_prior, f.expert_prior + f.n_experts);
    }
    const std::vector<int> ws = v.separate ? std::vector<int>{v.gate, v.up, v.down} : std::vector<int>{v.gate, v.down};
    for (int w : ws) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t || spec.weights.count(w) != 0) continue;
      const auto layout = expert_layout(d.weights[w], o.packed_blocks);
      MappedWeightSpec mws;
      mws.total_bytes = layout.bytes();
      mws.hybrid = hybrid_mat_desc_of(d, w, o.packed_blocks);
      if (const size_t pb = layout.payload_bytes()) mws.planes.push_back({MappedPlaneRole::kPayload, pb});
      if (const size_t sb = layout.scale_bytes()) mws.planes.push_back({MappedPlaneRole::kBlockScales, sb});
      if (const size_t eb = layout.expert_scales * sizeof(float))
        mws.planes.push_back({MappedPlaneRole::kExpertScales, eb});
      spec.weights.emplace(w, std::move(mws));
    }
    spec.visits.push_back(std::move(v));
    visit_blocks.push_back(&f);
  }

  if (spec.profiles_enabled && !spec.profile_dir.empty()) {
    precompute_mapped_fingerprints(spec, [&](uint64_t h, int vi) -> uint64_t {
      const flyx_moe_block& f = *visit_blocks[size_t(vi)];
      const int g = f.separate_gate_up ? f.gate : f.gate_up;
      const flyx_tensor_view* views[4] = {
          (f.router >= 0 && f.router < d.n_weights) ? d.weights[f.router].t : nullptr,
          (f.router_bias >= 0 && f.router_bias < d.n_weights) ? d.weights[f.router_bias].t : nullptr,
          (g >= 0 && g < d.n_weights) ? d.weights[g].t : nullptr,
          (f.down >= 0 && f.down < d.n_weights) ? d.weights[f.down].t : nullptr,
      };
      for (int k = 0; k < 4; ++k) h = fingerprint_tensor(h, views[k], k < 2);
      const flyx_tensor_view* up_view =
          (f.separate_gate_up && f.up >= 0 && f.up < d.n_weights) ? d.weights[f.up].t : nullptr;
      h = fingerprint_tensor(h, up_view, false);
      return h;
    });
  }
  return spec;
}

void bind(flyx_bmodel* m, const flyx_model_desc& d, LoadTimes* times) {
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
  std::vector<char> is_mtp(size_t(d.n_blocks), 0), is_dflash(size_t(d.n_blocks), 0), is_dspark(size_t(d.n_blocks), 0);
  auto ref = [&](int owner, int j, int kind, const char* what) {
    expect(j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind,
           "block " + std::to_string(owner) + " names no " + what + " block");
    return j;
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      is_mtp[size_t(i)] = 1;
      is_mtp[size_t(ref(i, b.mtp.attn, FLYX_BLOCK_ATTN, "attention"))] = 1;
      expect(b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
                 (d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MLP || d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE),
             "block " + std::to_string(i) + " names no MLP or MoE block");
      is_mtp[size_t(b.mtp.mlp)] = 1;
      if (b.mtp.has_hc) {
        is_mtp[size_t(ref(i, b.mtp.hc_attn, FLYX_BLOCK_HC, "HC attn"))] = 1;
        is_mtp[size_t(ref(i, b.mtp.hc_ffn, FLYX_BLOCK_HC, "HC ffn"))] = 1;
        is_mtp[size_t(ref(i, b.mtp.hc_head, FLYX_BLOCK_HC, "HC head"))] = 1;
      }
    } else if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER || b.kind == FLYX_BLOCK_DSPINE ||
               b.kind == FLYX_BLOCK_DSPINE_LAYER) {
      is_dflash[size_t(i)] = 1;
    } else if (b.kind == FLYX_BLOCK_DSPARK || b.kind == FLYX_BLOCK_DSPARK_LAYER) {
      is_dspark[size_t(i)] = 1;
    } else if (b.kind == FLYX_BLOCK_EAGLE4) {
      is_dflash[size_t(i)] = 1;  // bound beside the block drafters, after the target
    }
  }
  std::vector<char> is_draft(size_t(d.n_blocks), 0);
  for (int i = 0; i < d.n_blocks; ++i)
    is_draft[size_t(i)] = is_mtp[size_t(i)] || is_dflash[size_t(i)] || is_dspark[size_t(i)];
  const TargetQuant tq = target_quant(d, is_draft, m->opt.packed_blocks);
  const DraftQuant hc_dq = resolve_hc_quant(m->opt, tq);

  auto offload = plan_offload(d, m->opt);
  m->layer_major_model_refusal = offload.layer_major_refusal;
  m->cpu_expert_arithmetic = offload.cold.pairs && cpu_path_moves_tokens(d, m->opt, offload);
  if (m->cpu_expert_arithmetic) say_cpu_path(offload.cpu_why);
  const auto& streamed = offload.stream.blocks;
  if (!streamed.empty() || offload.cold.pairs || offload.direct) {
    m->offload = std::make_unique<OffloadRuntime>();
    m->offload->set_split_spans(count_split_spans(d, offload));
  }
  bool experts_reordered = false;  // mapped experts copied in the order of a profile (expert_load_order)
#ifdef _WIN32
  if (offload.direct && m->opt.expert_load_order && m->opt.expert_adapt && m->opt.expert_profile != "0") {
    experts_reordered = true;
    // Match the binder's target-then-drafter order for the profile fingerprint and page-score ties.
    for (bool draft : {false, true})
      for (int i = 0; i < d.n_blocks; ++i)
        if (bool(is_draft[size_t(i)]) == draft && d.blocks[i].kind == FLYX_BLOCK_MOE)
          bind_mapped_moe(L, d.blocks[i].moe, offload, nullptr, draft);
    m->offload->mapped_experts().prepare_load();
    L.forget_read();  // the routers' fingerprints: their blocks read them again (moe)
  }
#endif
  std::unique_ptr<WeightLoader> streaming;
  if (!streamed.empty()) {
    m->offload->init_layers(size_t(d.n_blocks), offload.bounce_layers);
    streaming = std::make_unique<WeightLoader>(m,d);
  }
  AdapterCarve carve;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    std::vector<AdapterPiece> pieces;
    int in[5], out[5];
    if (b.kind == FLYX_BLOCK_DV_LAYER) pieces = dv_adapters(L, b.dv_layer);
    if (b.kind == FLYX_BLOCK_ATTN) attn_dims(b.attn, in, out), pieces = block_adapters(L, b.attn.lora, 4, in, out);
    if (b.kind == FLYX_BLOCK_MLP) mlp_dims(b.mlp, in, out), pieces = block_adapters(L, b.mlp.lora, 3, in, out);
    if (b.kind == FLYX_BLOCK_GDN) gdn_dims(b.gdn, in, out), pieces = block_adapters(L, b.gdn.lora, 5, in, out);
    for (const auto& p : pieces) carve.left += AdapterCarve::piece(p);
  }
  if (carve.left) carve.next = m->alloc<bf16>(carve.left);

  std::vector<int> host_ple;                            // PLE blocks whose table stays off the GPU
  const uint64_t pinned_before_bind = m->pinned_bytes;  // what the plan's pinned pages add from here
  uint64_t unplanned_pins = 0;                          // and pins the plan leaves out (an embedding in host memory)
  // Where the core reads the file (flyx_file_reads), the target's experts, most of a MoE model's bytes, are queued in
  // the order pass 1 copies them, on the loader that copies them, so that the disk reads them while it binds
  // everything else: the core reads them in turn, as far ahead of their copies as its few buffers allow, and a read
  // the loader waits for goes first.  Not where experts are copied in another order: those come from the mapping,
  // whose page reads wait behind unbuffered reads of the same file in flight (NTFS: core/modelfile/load_reads.h), so
  // nothing is queued across tensors then.
  if (L.reads_file() && !experts_reordered)
    for (int i = 0; i < d.n_blocks; ++i)
      if (!is_draft[size_t(i)] && d.blocks[i].kind == FLYX_BLOCK_MOE)
        moe_ahead(streaming && streamed[size_t(i)] ? *streaming : L, d.blocks[i].moe, offload);
  // Pass 1: target, DV, and vision blocks.
  for (int i = 0; i < d.n_blocks; ++i) {
    if (is_draft[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    const bool archive = streaming && streamed[size_t(i)];
    WeightLoader& layers = archive ? *streaming : L;
    m->packing = !archive;
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: {
        EmbedBlock e;
        e.hidden = b.embed.hidden;
        e.vocab = b.embed.vocab;
        e.has_norm = b.embed.has_norm != 0;
        if (e.has_norm) e.norm = norm(L, b.embed.norm);
        // Every kernel that reads the table gathers the rows of a pass's tokens, a few kilobytes: a table no head
        // reads stays in host memory and frees its size on the GPU, unless the GPU has room (embed=auto, open_model).
        const bool host = m->opt.embed == 1 && !head_reads(d, b.embed.table);
        const uint64_t pinned_before = m->pinned_bytes;
        try {
          if (L.packable(b.embed.table)) e.blk = host ? L.pack_host(b.embed.table) : L.pack(b.embed.table);
          else e.table = host ? L.mat_host(b.embed.table) : L.mat(b.embed.table);
        } catch (const OutOfDeviceMemory&) {
          throw;  // Packed host embeddings can still require tables on the device.
        } catch (const CudaError& err) {
          if (!host) throw;
          throw std::runtime_error(std::string("the embedding in host memory: ") + err.what() +
                                   " (backend option embed=gpu keeps it on the GPU)");
        }
        unplanned_pins += m->pinned_bytes - pinned_before;
        put_block(m, i, std::move(e));
        break;
      }
      case FLYX_BLOCK_PLE: {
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
        p.key = L.lin(b.ple.key);
        p.value = L.lin(b.ple.value);
        p.nk = norm(L, b.ple.norm_key);
        p.nq = norm(L, b.ple.norm_query);
        p.nc = norm(L, b.ple.norm_conv);
        p.conv = L.vec(b.ple.conv_w);
        put_block(m, i, std::move(p));
        break;
      }
      case FLYX_BLOCK_HC:
        put_block(m, i, bind_hc(layers, b.hc, hc_dq));
        break;
      case FLYX_BLOCK_HEAD: {
        HeadBlock h;
        h.hidden = b.head.hidden;
        expect(h.hidden == m->hidden, "head hidden width does not match model hidden width");
        h.vocab = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
        h.softcap = b.head.softcap;
        h.norm = head_norm(L, b.head.norm);
        if (L.packable(b.head.w)) {
          h.wb = L.pack(b.head.w);  // a tied head: the embedding's blocks
          h.wb.rows = h.vocab;      // truncate padded output rows to vocab_out
        } else {
          h.w = L.mat(b.head.w);
        }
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
      case FLYX_BLOCK_MLP: put_block(m, i, mlp(layers, b.mlp, carve)); break;
      case FLYX_BLOCK_REL_ATTN: put_block(m, i, rel_attn(L, b.rel_attn, sm)); break;
      case FLYX_BLOCK_MOE:
        put_block(m, i, moe(L, b.moe, sm, offload));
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
    if (placement == FLYX_PLE_HOST && t.nbytes <= pinned_room) {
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
  for (int i = 0; i < d.n_blocks; ++i) {
    if (!is_draft[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: put_block(m, i, attention(L, b.attn, sm, carve, q.mtp)); break;
      case FLYX_BLOCK_MLP: put_block(m, i, mlp(L, b.mlp, carve, q.mtp)); break;
      case FLYX_BLOCK_MOE:
        put_block(m, i, moe(L, b.moe, sm, offload, /*is_draft=*/true));
        break;  // the plan's, as the target's, but excluded from target offload metrics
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
                   (d.blocks[t.mlp].kind != FLYX_BLOCK_MLP || !block_rank(d.blocks[t.mlp].mlp.lora, 3)),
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
      default: throw std::runtime_error("unexpected draft block kind " + std::to_string(b.kind));
    }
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
  if (m->eagle4_block >= 0) m->active_draft_weights = eagle4_held;
  else if (m->dflash_block >= 0) m->active_draft_weights = dflash_held;
  else if (m->dspark_block >= 0) m->active_draft_weights = dspark_held;
  else if (m->mtp_block >= 0) m->active_draft_weights = mtp_held;
  else if (m->dv_block >= 0) m->active_draft_weights = "exact";
  if (m->verbose && (m->mtp_block >= 0 || m->dflash_block >= 0 || m->dspark_block >= 0 || m->eagle4_block >= 0)) {
    std::string what;
    auto say = [&](const char* name, const std::string& held) {
      what += (what.empty() ? "" : ", ") + std::string(name) + "=" + held;
    };
    if (m->mtp_block >= 0) say("mtp", mtp_held);
    if (m->dflash_block >= 0) say(block<DFlashBlock>(m, m->dflash_block).name(), dflash_held);
    if (m->dspark_block >= 0) say("dspark", dspark_held);
    if (m->eagle4_block >= 0) say("eagle4", eagle4_held);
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
  m->vision_disk.flush_clean();
  m->packing = false;
  L.finish();
  if (offload.cold.pairs) m->offload->init_experts(m, offload);
  if (offload.prefill_slots[0]) m->offload->mapped_experts().init_prefill(m, offload.prefill_slots);
  if (m->offload && m->offload->maps_experts()) {
    m->offload->mapped_experts().set_split(std::move(offload.groups));
    m->offload->mapped_experts().set_spec(build_mapped_model_spec(d, m->opt, is_draft));
    m->offload->mapped_experts().load_profile();
    m->offload->mapped_experts().start_hybrid(m);
    m->offload->mapped_experts().measure_reads(m);
  }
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
static int estimate_options(const flyx_model_desc& desc, const flyx_open_options* opts, BackendOptions* out,
                            size_t held_pinned = 0, uint64_t free_vram = 0) {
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

namespace {

struct HybridLayerAnalysis {
  bool any_cpu = false;
  bool any_down = false;
  bool any_unverified = false;
};

// Match ExpertAddressSpace::start_hybrid()'s executable cold-layer eligibility predicate from pre-open descriptor,
// options, proposed cold placement, and the shared per-device host-read (grant_host_reads) capability so both
// graph-room multiplicity and estimate_load().cold_path match live plan_facts().
HybridLayerAnalysis analyze_hybrid_layers(const flyx_model_desc& desc, const BackendOptions& bo, bool mapped_experts,
                                          const OffloadPlan* offload) {
  if (!mapped_experts || !bo.expert_direct || bo.expert_hybrid <= 0 || !desc.blocks || !desc.weights) return {};
  const int rounds = nvfp4_rounds_of(bo.kernels);
  const bool nvfp4_vec = rounds == kNvfp4RoundsVec;
  const bool nvfp4_q8 = rounds == kNvfp4RoundsQ8;
  const bool situ_exact = bo.kernels.moe_situ == kSituExact;
  const size_t gran = offload ? vmm_granularity() : 0;
  const bool warm_promote = bo.expert_adapt && bo.expert_profile != "0";
  std::optional<HostReadsCap> host_reads_cap;
  auto get_host_reads_cap = [&]() -> HostReadsCap {
    if (!host_reads_cap) host_reads_cap = expert_host_reads_capability();
    return *host_reads_cap;
  };
  struct MatGrantInfo {
    bool readable = false;
    bool needs_grant = true;
  };
  auto mat_grant_info = [&](int w, int n_experts) -> MatGrantInfo {
    if (!offload) return {true, true};
    if (w < 0 || w >= desc.n_weights || !desc.weights[w].t || size_t(w) >= offload->hot.size() || n_experts <= 0)
      return {false, false};
    const size_t experts = size_t(n_experts);
    const size_t hot = std::min(experts, size_t(std::max(0, offload->hot[size_t(w)])));
    const ExpertLayout layout = expert_layout(desc.weights[w], bo.packed_blocks);
    const size_t payload_bytes = layout.payload_bytes();
    const size_t scale_bytes = layout.scale_bytes();
    if (!payload_bytes || !scale_bytes) return {false, false};
    if (gran == 0) return {true, true};
    const size_t max_stride =
        (size_t(w) < offload->layer_max_stride.size() && offload->layer_max_stride[size_t(w)] > 0)
            ? offload->layer_max_stride[size_t(w)]
            : (payload_bytes / experts);
    const MappedPlanePlan pp_pay = plan_mapped_plane(payload_bytes, experts, hot, max_stride, gran);
    if (pp_pay.in_model_memory) return {false, false};
    const MappedPlanePlan pp_scl = plan_mapped_plane(scale_bytes, experts, hot, max_stride, gran);
    // Small scale planes in model memory are copied to host by start_hybrid(); no VMM grant needed.
    const bool needs_grant =
        (pp_pay.device_pages < pp_pay.total_pages) || (!pp_scl.in_model_memory && pp_scl.device_pages < pp_scl.total_pages);
    return {true, needs_grant};
  };
  auto mat_desc = [&](int w) -> HybridMatDesc { return hybrid_mat_desc_of(desc, w, bo.packed_blocks); };
  HybridLayerAnalysis out;
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = b.moe;
    const bool sep = f.separate_gate_up != 0;
    const int first_w = sep ? f.gate : f.gate_up;
    if (offload && (first_w < 0 || size_t(first_w) >= offload->hot.size() || offload->hot[size_t(first_w)] >= f.n_experts))
      continue;
    const MatGrantInfo g_info = mat_grant_info(first_w, f.n_experts);
    const MatGrantInfo u_info = sep ? mat_grant_info(f.up, f.n_experts) : MatGrantInfo{true, false};
    if (!g_info.readable || (sep && !u_info.readable)) continue;
    const HybridMatDesc g = mat_desc(first_w);
    const HybridMatDesc u = sep ? mat_desc(f.up) : g;
    const HybridMatDesc d = mat_desc(f.down);
    const HybridLayerEligibility elig =
        hybrid_layer_eligibility(sep, f.hidden, g, u, d, nvfp4_vec, nvfp4_q8, bo.expert_hybrid, situ_exact);
    if (!elig.gate_up) continue;
    const bool gu_needs_grant = g_info.needs_grant || (sep && u_info.needs_grant);
    bool gu_confirmed = false;
    bool gu_unverified = false;
    if (!gu_needs_grant) {
      if (!warm_promote || get_host_reads_cap() == HostReadsCap::supported)
        gu_confirmed = true;
      else
        gu_unverified = true;  // load-time promotion could demote a gate/up page to host before start_hybrid()
    } else {
      const HostReadsCap cap = get_host_reads_cap();
      if (cap == HostReadsCap::supported)
        gu_confirmed = true;
      else if (cap == HostReadsCap::unknown)
        gu_unverified = true;
    }
    if (gu_confirmed) {
      out.any_cpu = true;
      if (elig.down) {
        const MatGrantInfo d_info = mat_grant_info(f.down, f.n_experts);
        if (d_info.readable && (!d_info.needs_grant || get_host_reads_cap() != HostReadsCap::refused))
          out.any_down = true;
      }
    } else if (gu_unverified) {
      out.any_unverified = true;
      if (elig.down && mat_grant_info(f.down, f.n_experts).readable) out.any_down = true;
    }
  }
  return out;
}

}  // namespace

int estimate_load(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t free_vram,
                  uint64_t total_vram, flyx_load_estimate* out) try {
  if (!desc || !out) return -1;
  *out = {};
  BackendOptions bo{};
  const size_t held_pinned = open_models_pinned();
  if (estimate_options(*desc, opts, &bo, held_pinned, free_vram) != 0) return -1;
  // Draft-only experts as the open holds them (draft_experts.h): sized in their new type, the options resolved on it.
  DraftExperts held;
  if (draft_experts(*desc, bo, false, &held)) {
    desc = &held.desc;
    bo = BackendOptions{};
    if (estimate_options(*desc, opts, &bo, held_pinned, free_vram) != 0) return -1;
  }
  // The open's tuning table: a session's round scratch holds its NVFP4 planes that far in (gemm_tuning_nvfp4_planes_at).
  std::string err;
  if (!resolve_tuning(&bo, &err)) return fail(err);

  if (desc->n_weights < 0 || (desc->n_weights && !desc->weights) || desc->n_blocks < 0 ||
      (desc->n_blocks && !desc->blocks))
    return fail("invalid model tables");
  const int nw = desc->n_weights;
  std::vector<char> is_vis, is_drafter(size_t(nw), 0), is_dv_w(size_t(nw), 0), is_host_embed(size_t(nw), 0);
  std::vector<std::optional<DraftQuant>> linear_quant(static_cast<size_t>(nw));
  auto mark = [&](std::vector<char>& vec, int w) {
    if (w >= 0 && w < nw) vec[size_t(w)] = 1;
  };
  auto mark_norm = [&](std::vector<char>& vec, const flyx_norm& n) { mark(vec, n.w); };

  // Identify MTP's referenced attn/mlp blocks so they are accounted as drafter weights rather than target weights.
  std::vector<char> is_draft_blk(size_t(desc->n_blocks), 0), is_mtp_blk(size_t(desc->n_blocks), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      is_draft_blk[size_t(i)] = is_mtp_blk[size_t(i)] = 1;
      if (b.mtp.attn >= 0 && b.mtp.attn < desc->n_blocks)
        is_draft_blk[size_t(b.mtp.attn)] = is_mtp_blk[size_t(b.mtp.attn)] = 1;
      if (b.mtp.mlp >= 0 && b.mtp.mlp < desc->n_blocks)
        is_draft_blk[size_t(b.mtp.mlp)] = is_mtp_blk[size_t(b.mtp.mlp)] = 1;
      if (b.mtp.has_hc) {
        for (int hb : {b.mtp.hc_attn, b.mtp.hc_ffn, b.mtp.hc_head})
          if (hb >= 0 && hb < desc->n_blocks) is_draft_blk[size_t(hb)] = is_mtp_blk[size_t(hb)] = 1;
      }
    } else if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER || b.kind == FLYX_BLOCK_DSPARK ||
               b.kind == FLYX_BLOCK_DSPARK_LAYER || b.kind == FLYX_BLOCK_DSPINE || b.kind == FLYX_BLOCK_DSPINE_LAYER ||
               b.kind == FLYX_BLOCK_EAGLE4) {
      is_draft_blk[size_t(i)] = 1;
    }
  }

  // The open this estimates follows the close of the models open now (an engine's next split): their expert pages' pins
  // back in the budget, which Windows counts them against while they are open.
  auto offload = plan_offload(*desc, bo, open_models_pinned(), free_vram);
  const auto& streamed = offload.stream;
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
  bool file_backed = true;
  std::vector<int> host_embeds;  // the embedding tables bind pins in host memory (pack_host / mat_host)
  std::vector<int> dflash_ctx_ws;  // stacked second copy of each DFlash2 or DSpine layer's k|v (f.ctx)
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (!is_draft_blk[size_t(i)] && (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN)) ++out->dense_layers;
    if (b.kind == FLYX_BLOCK_EMBED) {
      if (bo.embed == 1 && !head_reads(*desc, b.embed.table)) {
        mark(is_host_embed, b.embed.table);
        host_embeds.push_back(b.embed.table);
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
        for (int w : {b.attn.q, b.attn.k, b.attn.v, b.attn.o}) mark_linear(w, q.mtp);
      }
    } else if (b.kind == FLYX_BLOCK_MLP) {
      if (is_mtp_blk[size_t(i)]) {
        mark_norm(is_drafter, b.mlp.norm);
        for (int w : {b.mlp.gate, b.mlp.up, b.mlp.down}) mark_linear(w, q.mtp);
      }
    } else if (b.kind == FLYX_BLOCK_MOE) {
      // The experts are the offload plan's (offload.experts: every MoE block's, an MTP drafter's included).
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

  uint64_t target_bytes = 0, dv_bytes = dv_extra, cur_draft_bytes = 0, nvfp4_draft_bytes = 0;
  const bool compact = bo.draft_weights == interfaces::DraftWeightsMode::kNvfp4;
  for (int i = 0; i < nw; ++i) {
    const flyx_tensor_view* v = desc->weights[i].t;
    if (!v || is_vis[size_t(i)]) continue;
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
      dv_bytes += tensor_dev_bytes(v, false, DraftQuant::kNone);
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
    const bool fp8 = opts && opts->kv_fp8 && state.layers == 1;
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
  out->offload_stream_bytes = streamed.host_bytes;
  // ColdShape::include: a layer's cold experts on the CPU, whose own arithmetic makes the tokens depend on the split;
  // not under q8x on an NVFP4 expert file (resolve_nvfp4_decode: the q8 rounds, the exact SiTU and the CPU path in the
  // GPU's order give the GPU's bits at every placement), unless expert_split_strict asks for the report before q8x.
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
  int settled_wide_rows = FLYX_MAX_ROWS;
  if (const auto r = shape_runtime(*desc, bo, opts, out->ple_placement ? out->ple_placement : FLYX_PLE_GPU, q, hc_dq,
                                   is_mtp_blk, free_after_weights)) {
    out->session_bytes = r->session;
    out->session_row_bytes = r->session_row;
    out->prefill_fixed_bytes = r->prefill_fixed;
    out->prefill_row_bytes = r->prefill_row;
    out->gather_row_bytes = gather_row_bytes(*desc, offload, bo, r->gather_pool, r->gather_lse);
    settled_wide_rows = r->wide_rows;
  }
  out->kv_mapping_granularity = uint32_t(vmm_granularity());
  const bool allows_graphs = streamed.host_bytes == 0 && offload.cold.pairs == 0;
  {
    cudaDeviceProp prop{};
    int cc = 90;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
      cc = prop.major * 10 + prop.minor;
    else
      (void)cudaGetLastError();
    const bool split_rounds = !allows_graphs;
    const size_t split_spans = split_rounds ? count_split_spans(*desc, offload) : 0;
    out->graph_room_bytes = estimate_graph_room(*desc, bo, cc, offload.direct, allows_graphs,
                                                opts ? opts->lookup_plans : 0, opts ? opts->round_fixed_width : 0,
                                                opts && opts->round_adaptive_off != 0, 0,
                                                opts ? opts->round_drafters : nullptr,
                                                opts ? opts->n_round_drafters : 0, -1,
                                                opts ? opts->lookup_wide_plans : 0, settled_wide_rows, split_rounds,
                                                split_spans, &offload);
  }
  // ABI 72: the executable path this plan actually takes (0 when all experts are resident, else mapped/hybrid/cpu
  // including any mapped -> CPU fallback in plan_offload and hybrid -> mapped fallback when no cold layer is eligible
  // for CPU gate|up or grant_host_reads is refused on this device; unresolved when an eligible layer needs a host-read
  // grant whose device capability could not be verified) and, where auto chose from the machine's rates, them.
  const HybridLayerAnalysis hybrid_analysis =
      (offload.direct && bo.expert_hybrid > 0) ? analyze_hybrid_layers(*desc, bo, offload.direct, &offload)
                                               : HybridLayerAnalysis{};
  const bool cold_path_unresolved = !offload.cold.pairs && offload.direct && bo.expert_hybrid > 0 &&
                                    !hybrid_analysis.any_cpu && hybrid_analysis.any_unverified;
  out->cold_pad = cold_path_unresolved ? 0 : FLYX_ESTIMATE_COLD_PATH_RESOLVED;
  out->cold_path = offload.cold.pairs        ? int32_t(ExpertPath::cpu)
                   : !offload.direct         ? 0
                   : cold_path_unresolved    ? 0
                   : hybrid_analysis.any_cpu ? int32_t(ExpertPath::hybrid)
                                             : int32_t(ExpertPath::mapped);
  if (bo.expert_path_chosen) {
    const bool drafter_free = cpu_path_bit_identical(*desc, bo);
    const int round_rows = drafter_free ? std::max(1, bo.round_rows) : 1;
    BackendOptions probe_o = bo;
    if (!expert_path_ticket_eligible(*desc, bo, round_rows)) probe_o.expert_ticket = false;
    const PathRates r = expert_path_rates(probe_o);
    out->link_rate = r.link * 1e9;
    out->cold_dot_rate = (bo.cpu_uses_gpu_order() ? r.cpu_gpu : r.cpu_ggml) * 1e9;
  }
  // Extra headroom above hard_need to keep drafter weights at full auto precision (vs compacting to NVFP4).
  out->comfort_margin_bytes =
      total_vram > 0 ? std::clamp<uint64_t>(total_vram / 8, 1ull << 30, 2560ull << 20) : (1536ull << 20);
  return 0;
} catch (const std::exception& error) {
  return fail_exception(error, "");
}

namespace {

// Match runtime/graphs.cpp graph_keep() hybrid round-graph multiplicity (1 + hybrid_timed + hybrid_down) from
// pre-open descriptor, options, and proposed cold placement using the same layer eligibility predicate as
// ExpertAddressSpace::start_hybrid().
size_t estimate_hybrid_graph_mult(const flyx_model_desc& desc, const BackendOptions& bo, bool mapped_experts,
                                  int ddr_available, const OffloadPlan* offload) {
  const HybridLayerAnalysis a = analyze_hybrid_layers(desc, bo, mapped_experts, offload);
  if (!a.any_cpu && !a.any_unverified) return 1;
  const bool hybrid_timed =
      bo.expert_hybrid_share == -3 &&
      (ddr_available >= 0 ? (ddr_available != 0) : (cached_ddr_envelope_available(bo) != 0));
  return 1 + size_t(hybrid_timed) + size_t(a.any_down);
}

}  // namespace

uint64_t estimate_graph_room(const flyx_model_desc& desc, const BackendOptions& bo, int cc, bool mapped_experts,
                             bool allows_batch, int lookup_plans, int round_fixed_width, bool round_adaptive_off,
                             size_t hybrid_mult_override, const flyx_round_drafter_plan* round_drafters,
                             int n_round_drafters, int ddr_available, int lookup_wide_plans, int wide_rows,
                             bool split_rounds, size_t split_spans, const OffloadPlan* offload) {
  if (!bo.graphs || bo.profile) return 0;
  const GraphPrices price = graph_prices(cc);
  const size_t base_spans = split_rounds ? (1 + split_spans) : 1;
  auto graph_bytes = [&](size_t kernels, size_t forks) -> uint64_t {
    const size_t first_forks = std::min(base_spans, forks);
    const uint64_t fork_b =
        first_forks ? uint64_t(first_forks) * uint64_t(kGraphForkBytes) +
                          uint64_t(forks - first_forks) * uint64_t(kGraphForkMoreBytes)
                    : 0;
    return uint64_t(base_spans) * uint64_t(kGraphBytes) + uint64_t(kernels) * uint64_t(price.kernel) + fork_b;
  };

  // Mark drafter-owned blocks (MTP's referenced attn/mlp/hc blocks and dedicated drafter blocks) so target pass
  // kernel counts reflect only target layers.
  std::vector<char> is_draft(size_t(std::max(0, desc.n_blocks)), 0);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      is_draft[size_t(i)] = 1;
      for (int ref : {b.mtp.attn, b.mtp.mlp, b.mtp.has_hc ? b.mtp.hc_attn : -1, b.mtp.has_hc ? b.mtp.hc_ffn : -1,
                      b.mtp.has_hc ? b.mtp.hc_head : -1})
        if (ref >= 0 && ref < desc.n_blocks) is_draft[size_t(ref)] = 1;
    } else if (b.kind == FLYX_BLOCK_DFLASH2 || b.kind == FLYX_BLOCK_DFLASH2_LAYER || b.kind == FLYX_BLOCK_DSPARK ||
               b.kind == FLYX_BLOCK_DSPARK_LAYER || b.kind == FLYX_BLOCK_DSPINE || b.kind == FLYX_BLOCK_DSPINE_LAYER ||
               b.kind == FLYX_BLOCK_EAGLE4 || b.kind == FLYX_BLOCK_DV || b.kind == FLYX_BLOCK_DV_LAYER) {
      is_draft[size_t(i)] = 1;
    }
  }

  // Looped architectures (e.g. Inkling-2) reuse physical blocks across multiple KV visits: infer the loop count
  // purely from target KV states vs target attention blocks without architecture-specific logic.
  int target_kv_visits = 0;
  for (int i = 0; i < desc.n_states; ++i)
    if (desc.states[i].kind == FLYX_STATE_KV && !desc.states[i].draft)
      target_kv_visits += std::max(1, desc.states[i].layers);
  int target_attn_blocks = 0;
  size_t target_moe_blocks = 0;
  size_t target_layer_blocks = 0;
  size_t layer_kernels = 0, layer_forks = 0;
  bool target_supports_trees = true;
  bool has_mtp = false, has_dflash2 = false, has_dspine = false, has_dspark = false, has_eagle4 = false, has_dv = false;
  int dspark_layers = 0, dspark_block = 0, dflash2_layers = 0, dflash2_block = 0, dflash2_draft_from = 1;
  int dflash2_sel_topk = 0, dspine_layers = 0, dspine_block = 0, dv_layers = 0;
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (is_draft[size_t(i)]) {
      if (b.kind == FLYX_BLOCK_MTP) has_mtp = true;
      else if (b.kind == FLYX_BLOCK_DSPARK) {
        has_dspark = true;
        dspark_layers = std::max(1, b.dspark.layers);
        dspark_block = std::max(2, b.dspark.block);
      } else if (b.kind == FLYX_BLOCK_DFLASH2) {
        has_dflash2 = true;
        dflash2_layers = std::max(1, b.dflash2.layers);
        dflash2_block = b.dflash2.block;
        dflash2_draft_from = b.dflash2.draft_from == 0 ? 0 : 1;
        dflash2_sel_topk = b.dflash2.sel_topk;
      } else if (b.kind == FLYX_BLOCK_DSPINE) {
        has_dspine = true;
        dspine_layers = std::max(1, b.dspine.layers);
        dspine_block = std::max(2, b.dspine.block);
      } else if (b.kind == FLYX_BLOCK_EAGLE4) {
        has_eagle4 = true;
      } else if (b.kind == FLYX_BLOCK_DV) {
        has_dv = true;
        dv_layers = std::max(1, b.dv.layers);
      }
      continue;
    }
    switch (b.kind) {
      case FLYX_BLOCK_ATTN:
        ++target_attn_blocks;
        ++target_layer_blocks;
        layer_kernels += 12;
        layer_forks += 2;
        break;
      case FLYX_BLOCK_REL_ATTN:
        ++target_attn_blocks;
        ++target_layer_blocks;
        target_supports_trees = false;
        layer_kernels += 14;
        layer_forks += 3;
        break;
      case FLYX_BLOCK_GDN:
        ++target_layer_blocks;
        layer_kernels += 8;
        layer_forks += 1;
        break;
      case FLYX_BLOCK_MLP:
        ++target_layer_blocks;
        layer_kernels += 5;
        layer_forks += 1;
        break;
      case FLYX_BLOCK_MOE:
        ++target_moe_blocks;
        ++target_layer_blocks;
        if (b.moe.sconv >= 0) target_supports_trees = false;
        layer_kernels += mapped_experts ? 14 : 10;
        layer_forks += mapped_experts ? 4 : 2;
        break;
      case FLYX_BLOCK_HC:
        layer_kernels += 3;
        break;
      case FLYX_BLOCK_PLE:
        layer_kernels += 4;
        break;
      default:
        break;
    }
  }
  // SplitRound::capture() returns false when DV is active (ps.s->dv.body != nullptr).
  if (split_rounds && has_dv) return 0;

  const int loop_factor =
      (target_attn_blocks > 0 && target_kv_visits > target_attn_blocks) ? (target_kv_visits / target_attn_blocks) : 1;
  // Base per-pass kernels (embed, head, sampling/accept/commit, plus kGraphHeadNodes margin as in graph_keep).
  const size_t target_kernels = 24 + kGraphHeadNodes + layer_kernels * size_t(loop_factor);
  const size_t target_forks = layer_forks * size_t(loop_factor);
  const uint64_t plain_graph = graph_bytes(target_kernels, target_forks);
  // Multi-row verification rounds on mapped MoE models add per-visit gather/overlap kernels and forks beyond 1-row plain.
  const size_t moe_visits = target_moe_blocks * size_t(loop_factor);
  const size_t gather_k = (mapped_experts && bo.expert_gather) ? moe_visits * 9 : 0;
  const size_t gather_f = (mapped_experts && bo.expert_gather) ? moe_visits * 4 : 0;
  const uint64_t lookup_graph = graph_bytes(target_kernels + gather_k, target_forks + gather_f);
  // Wide lookup rounds (> FLYX_MAX_ROWS) lower generic regions with slightly more kernels per layer than narrow fused ones.
  const uint64_t wide_lookup_graph =
      graph_bytes(target_kernels + gather_k + target_layer_blocks * size_t(loop_factor) * 2, target_forks + gather_f);

  // Sum the round plans lowered by core/plan/plans.cpp: plain (when auto, --width 0, or no drafter), drafter
  // fixed/tree/adaptive plans according to round_fixed_width / round_adaptive_off / round_drafters, and active narrow
  // plus wide lookup plans; multiply round graphs by hybrid multiplicity (matching runtime/graphs.cpp graph_keep()),
  // then add 1 batch-graph share when batched rounds are enabled.
  uint64_t keep = 0;
  uint64_t largest_fixed = 0;
  const bool has_drafter = has_mtp || has_dflash2 || has_dspine || has_dspark || has_eagle4 || has_dv;
  const bool plain_only = round_fixed_width < 0;
  const bool fixed_pos = round_fixed_width > 0;
  const bool auto_widths = round_fixed_width == 0;
  const bool effective_adaptive_off = round_adaptive_off || split_rounds;
  if (auto_widths || plain_only || !has_drafter) {
    keep += plain_graph;
    largest_fixed = std::max(largest_fixed, plain_graph);
  }
  const bool dv_pinned = fixed_pos && has_dv;
  int max_wide_fit = 0;
  for (int w : {31, 47, 63})
    if (w + 1 <= wide_rows) ++max_wide_fit;
  const int n_lookup =
      dv_pinned ? 0 : (lookup_plans < 0 ? 0 : (lookup_plans > 0 ? lookup_plans : (has_drafter ? 0 : 3)));
  const int n_wide_lookup =
      dv_pinned ? 0
                : (lookup_plans < 0
                       ? 0
                       : (lookup_plans > 0 ? std::min(std::clamp(lookup_wide_plans, 0, 3), max_wide_fit)
                                           : (has_drafter ? 0 : max_wide_fit)));
  if (n_lookup > 0) {
    keep += uint64_t(n_lookup) * lookup_graph;
    largest_fixed = std::max(largest_fixed, lookup_graph);
  }
  if (n_wide_lookup > 0) {
    keep += uint64_t(n_wide_lookup) * wide_lookup_graph;
    largest_fixed = std::max(largest_fixed, wide_lookup_graph);
  }
  if (has_drafter && !plain_only) {
    auto find_plan = [&](int32_t kind) -> const flyx_round_drafter_plan* {
      if (!round_drafters || n_round_drafters <= 0) return nullptr;
      const int n = std::min(n_round_drafters, 4);
      for (int i = 0; i < n; ++i)
        if (round_drafters[i].block_kind == kind) return &round_drafters[i];
      return nullptr;
    };
    auto build_ladder = [](const std::vector<int>& base, int widest, bool stretch) {
      std::vector<int> out;
      const int w = std::max(1, widest);
      for (int k : base)
        if (k < w) out.push_back(k);
      out.push_back(w);
      if (stretch && w < FLYX_MAX_ROWS - 1) out.push_back(FLYX_MAX_ROWS - 1);
      return out;
    };
    auto extract_widths = [](const flyx_round_drafter_plan* p, std::vector<int> fallback) {
      if (p && p->n_widths > 0) {
        std::vector<int> out;
        const int n = std::min<int>(p->n_widths, 8);
        for (int i = 0; i < n; ++i)
          if (p->widths[i] > 0) out.push_back(p->widths[i]);
        if (!out.empty()) return out;
      }
      return fallback;
    };
    auto add_sequential = [&](int draft_layers, const std::vector<int>& widths, int adaptive_bodies,
                              int adaptive_max_w, const flyx_round_drafter_plan* p, bool supports_tree,
                              int min_tree_width) {
      if (widths.empty()) return;
      const size_t step_k = size_t(draft_layers) * 18 + 20;
      const size_t step_f = size_t(draft_layers) * 4 + 4;
      const int max_steps = std::max(1, widths.back());
      if (fixed_pos) {
        const size_t steps = size_t(std::clamp(round_fixed_width, 1, max_steps));
        const uint64_t fixed_g =
            graph_bytes(target_kernels + gather_k + steps * step_k, target_forks + gather_f + steps * step_f);
        keep += fixed_g;
        largest_fixed = std::max(largest_fixed, fixed_g);
        return;
      }
      for (int w : widths) {
        const size_t steps = size_t(std::max(1, w));
        const uint64_t g =
            graph_bytes(target_kernels + gather_k + steps * step_k, target_forks + gather_f + steps * step_f);
        keep += g;
        largest_fixed = std::max(largest_fixed, g);
      }
      if (supports_tree && target_supports_trees && p && p->n_tree_widths > 0) {
        const int nt = std::min<int>(p->n_tree_widths, 3);
        for (int i = 0; i < nt; ++i) {
          const int tw = p->tree_widths[i];
          if (tw < min_tree_width || tw > FLYX_MAX_ROWS - 1) continue;
          // Drafted tree rounds contribute to room but never inflate the batch-graph share (graphs.cpp:370).
          keep += graph_bytes(target_kernels + gather_k + size_t(tw) * step_k,
                              target_forks + gather_f + size_t(tw) * step_f);
        }
      }
      if (!effective_adaptive_off && adaptive_bodies > 1) {
        // Adaptive conditional round graph: outer draft steps plus one conditional verify body per checkpoint.
        const size_t ad_steps = size_t(std::max(1, adaptive_max_w > 0 ? adaptive_max_w : max_steps));
        const uint64_t draft_outer =
            graph_bytes(ad_steps * step_k + size_t(adaptive_bodies) * 4, ad_steps * step_f);
        keep += draft_outer + uint64_t(adaptive_bodies) * lookup_graph;
      }
    };
    auto add_block = [&](int draft_layers, const std::vector<int>& widths, int adaptive_bodies, int adaptive_max_w,
                         size_t per_step_k, const flyx_round_drafter_plan* p, bool supports_tree) {
      if (widths.empty()) return;
      const size_t block_k = size_t(draft_layers) * 16 + 24;
      const size_t block_f = size_t(draft_layers) * 3 + 4;
      const int max_steps = std::max(1, widths.back());
      if (fixed_pos) {
        const size_t steps = size_t(std::clamp(round_fixed_width, 1, max_steps));
        const uint64_t fixed_g =
            graph_bytes(target_kernels + gather_k + block_k + steps * per_step_k, target_forks + gather_f + block_f);
        keep += fixed_g;
        largest_fixed = std::max(largest_fixed, fixed_g);
        return;
      }
      for (int w : widths) {
        const size_t steps = size_t(std::max(1, w));
        const uint64_t g =
            graph_bytes(target_kernels + gather_k + block_k + steps * per_step_k, target_forks + gather_f + block_f);
        keep += g;
        largest_fixed = std::max(largest_fixed, g);
      }
      if (supports_tree && target_supports_trees && p && p->n_tree_widths > 0) {
        const int nt = std::min<int>(p->n_tree_widths, 3);
        for (int i = 0; i < nt; ++i) {
          const int tw = p->tree_widths[i];
          if (tw < 1 || tw > FLYX_MAX_ROWS - 1) continue;
          keep += graph_bytes(target_kernels + gather_k + block_k + size_t(tw) * per_step_k,
                              target_forks + gather_f + block_f);
        }
      }
      if (!effective_adaptive_off && adaptive_bodies > 1) {
        const size_t ad_steps = size_t(std::max(1, adaptive_max_w > 0 ? adaptive_max_w : max_steps));
        const uint64_t draft_outer =
            graph_bytes(block_k + ad_steps * per_step_k + size_t(adaptive_bodies) * 4, block_f);
        keep += draft_outer + uint64_t(adaptive_bodies) * lookup_graph;
      }
    };
    const bool sparse_target = target_moe_blocks > 0;
    const std::vector<int> block_base = sparse_target ? std::vector<int>{1, 2, 3, 5, 7} : std::vector<int>{3, 7};
    const std::vector<int> seq_default = {1, 3, 5, 7, FLYX_MAX_ROWS - 1};
    if (has_dspark) {
      const auto* p = find_plan(FLYX_BLOCK_DSPARK);
      const int max_drafts = std::min(FLYX_MAX_ROWS - 1, std::max(1, dspark_block - 1));
      const std::vector<int> widths = extract_widths(p, build_ladder(block_base, max_drafts, false));
      const int ad_cps = p ? p->adaptive_checkpoints : (sparse_target && widths.size() > 1 ? int(widths.size()) : 0);
      const int ad_max = p ? p->adaptive_max_width : max_drafts;
      add_block(dspark_layers, widths, ad_cps, ad_max, 16, p, false);
    }
    if (has_mtp) {
      const auto* p = find_plan(FLYX_BLOCK_MTP);
      const std::vector<int> widths = extract_widths(p, seq_default);
      const int ad_cps = p ? p->adaptive_checkpoints : int(widths.size());
      const int ad_max = p ? p->adaptive_max_width : widths.back();
      add_sequential(1, widths, ad_cps, ad_max, p, false, FLYX_MAX_ROWS);
    }
    if (has_eagle4) {
      const auto* p = find_plan(FLYX_BLOCK_EAGLE4);
      const std::vector<int> widths = extract_widths(p, seq_default);
      const int ad_cps = p ? p->adaptive_checkpoints : int(widths.size());
      const int ad_max = p ? p->adaptive_max_width : widths.back();
      add_sequential(1, widths, ad_cps, ad_max, p, true, FLYX_MAX_ROWS - 1);
    }
    if (has_dflash2) {
      const auto* p = find_plan(FLYX_BLOCK_DFLASH2);
      const int trained = dflash2_block > 1 ? std::max(1, dflash2_block - dflash2_draft_from) : 7;
      const int max_drafts = std::min(FLYX_MAX_ROWS - 1, trained);
      const std::vector<int> widths = extract_widths(p, build_ladder(block_base, max_drafts, true));
      int fallback_cps = 0;
      if (sparse_target) {
        for (int w : widths)
          if (w <= max_drafts) ++fallback_cps;
        if (fallback_cps <= 1) fallback_cps = 0;
      }
      const int ad_cps = p ? p->adaptive_checkpoints : fallback_cps;
      const int ad_max = p ? p->adaptive_max_width : max_drafts;
      add_block(dflash2_layers, widths, ad_cps, ad_max, 0, p, dflash2_sel_topk > 1);
    }
    if (has_dspine) {
      const auto* p = find_plan(FLYX_BLOCK_DSPINE);
      const int max_drafts = std::min(FLYX_MAX_ROWS - 1, std::max(1, dspine_block - 1));
      const std::vector<int> widths = extract_widths(p, build_ladder(block_base, max_drafts, false));
      const int ad_cps = p ? p->adaptive_checkpoints : (sparse_target && widths.size() > 1 ? int(widths.size()) : 0);
      const int ad_max = p ? p->adaptive_max_width : max_drafts;
      add_block(dspine_layers, widths, ad_cps, ad_max, 0, p, false);
    }
    if (has_dv) {
      const auto* p = find_plan(FLYX_BLOCK_DV);
      const size_t dv_k = size_t(dv_layers) * 16 + 32;
      const uint64_t dv_graph =
          graph_bytes(target_kernels + gather_k + dv_k, target_forks + gather_f + size_t(dv_layers) * 2);
      const int n_dv = fixed_pos ? 1 : (p && p->n_widths > 0 ? p->n_widths : 6);
      keep += uint64_t(n_dv) * dv_graph;
      if (!dv_pinned) largest_fixed = std::max(largest_fixed, dv_graph);
    }
  }
  const size_t hybrid_mult =
      hybrid_mult_override > 0 ? hybrid_mult_override
                               : estimate_hybrid_graph_mult(desc, bo, mapped_experts, ddr_available, offload);
  keep *= uint64_t(std::max<size_t>(1, hybrid_mult));
  if (allows_batch && !split_rounds) keep += largest_fixed;
  return keep + keep / kGraphPoolPart;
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
  const OffloadPlan plan = plan_offload(*desc, bo, held_pinned);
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
  if (v.sel_ta) return;
  const size_t n = size_t(v.vocab) * size_t(v.sel_rank);
  float* t = m->alloc<float>(2 * n);  // out of GPU memory: lowering fails, and the engine has the backend trim
  dv_selector_tables(v.sel_a, v.sel_b, v.sel_rank, block<EmbedBlock>(m, v.embed).table, v.vocab, v.hidden, t, t + n,
                     nullptr);
  CK(cudaDeviceSynchronize());  // before any session's stream (non-blocking) reads them
  v.sel_ta = t;
  v.sel_tb = t + n;
}

void forget_f32_copies() {
  std::lock_guard<std::mutex> lock(g_f32_copies_mu);
  g_f32_copies.clear();
}

}  // namespace flyx::cuda
