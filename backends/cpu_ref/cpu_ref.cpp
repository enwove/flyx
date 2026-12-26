// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// cpu_ref: the float64 reference backend.
//
// Implements the full backend contract (prefill, rounds, accept, commit,
// rewind, checkpoints) for the blocks of backend_abi.h with the ops in
// ops/ops.h and the same state layout ideas as the device backends: a ring
// of FLYX_ROUND_SLOTS recurrent states with the replay inputs of each
// round, so rollback inside the window is a fold.  Slow by design; used for
// tests and as the ground truth for kernels.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/common/snapshot_format.h"
#include "backends/common/packed_rows.h"
#include "backends/common/abi_checks.h"
#include "backends/common/target_stacks.h"
#include "core/interfaces/adapter_sizing.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/ops.h"
#include "ops/ple/ref.h"
#include "ops/qsa/ref.h"

namespace {

namespace ac = flyx::backends::abi_checks;

thread_local std::string g_error;

int fail(const std::string& msg) {
  g_error = msg;
  return -1;
}

using Vec = std::vector<double>;

struct RefModel {
  int hidden = 0, vocab = 0;
  std::vector<flyx_block> blocks;
  std::vector<flyx_state> states;
  // Per weight; every floating-point one (bf16, f16, f32, NVFP4, GGML blocks) decoded to float64 at open, so the
  // ops read doubles instead of decoding each element again in every call.
  std::vector<const flyx_tensor_view*> W;
  std::unordered_map<int, std::unique_ptr<flyx::backends::PackedRows>> packed;
  std::unordered_map<int, double> packed_scale;
  std::vector<std::unique_ptr<std::vector<double>>> owned;
  std::vector<std::unique_ptr<flyx_tensor_view>> owned_views;
  std::unordered_set<const flyx_tensor_view*> a16;   // inputs rounded to bf16 (NVFP4 weights)
  std::unordered_set<const flyx_tensor_view*> a16h;  // ... and held as binary16 over a row's scale (GGML blocks)
  std::unordered_set<const flyx_tensor_view*> q8;    // ... or, in every pass, as 8-bit integers with a scale per
                                                         // 32 values (FLYX_ACT_Q8)
  std::unordered_set<const flyx_tensor_view*> a4;    // NVFP4 weights whose inputs are NVFP4 in those passes
  std::unordered_set<const flyx_tensor_view*> amxfp8;  // MXFP4 weights whose inputs are MXFP8 (FLYX_ACT_MXFP8)
  std::unordered_set<const flyx_tensor_view*> amxfp8_q8;  // ... MXFP8 in passes of more rows, 8 bits in rounds
  std::unordered_set<int> packed_lora;  // weight indices decoded from FLYX_DT_LORA_Q4_64 / FLYX_DT_LORA_Q8_64 (B^T)
  mutable std::unordered_map<int, Vec> cache;
  // A clustered head's token order (flyx_kv_shared_mtp_block token_order) as int32, by weight: checked at open.
  std::unordered_map<int, std::vector<int32_t>> token_orders;
  int dflash = -1;  // the tapped drafter's block (DFlash2's, DSpine's or EAGLE-4's), -1: none
  int dspark = -1;  // the DSpark drafter block, -1: none
  int dflash_tap_off = 0, dspark_tap_off = 0, total_taps = 0;
  int ring_width = 0;
  // Every residual add of the stack a weight with NVFP4 inputs, its product added as it is, and the embedding a bf16
  // table, its rows as stored: the engine keeps a prefill pass's residual in bf16 (as vLLM, SGLang and basalt do),
  // each sum in float32 then rounded.
  bool res16 = false;
  // Option profile=1: milliseconds by kind of node, printed when the model closes.
  bool profile = false;
  // Option vision_room=N (tests): the encoder holds N patches of one image, as a GPU short of memory would, so a test
  // caps an image without one (vision_room).  -1: no bound, its buffers being host memory.
  int vision_room = -1;
  bool resource_plan_active = false;
  uint32_t resource_plan_phase = 0;
  uint32_t resource_plan_objects = 0;
  uint32_t resource_plan_steps = 0;
  flyx::kv_storage::KvFormat kv_format = flyx::kv_storage::KvFormat::binary16;
  mutable std::unordered_map<std::string, double> profile_ms;
  mutable std::mutex mu;  // cache and profile_ms: sessions may run on several threads

  ~RefModel() {
    if (!profile || profile_ms.empty()) return;
    std::vector<std::pair<double, std::string>> by;
    double total = 0;
    for (const auto& [what, ms] : profile_ms) by.emplace_back(ms, what), total += ms;
    std::sort(by.rbegin(), by.rend());
    std::fprintf(stderr, "cpu_ref profile: %.0f ms in the nodes\n", total);
    for (const auto& [ms, what] : by) std::fprintf(stderr, "  %9.1f ms  %s\n", ms, what.c_str());
  }
  // Adds the time since t0 to `what` when profiling.
  void timed(const char* what, std::chrono::steady_clock::time_point t0) const {
    if (!profile) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lock(mu);
    profile_ms[what] += ms;
  }

  const flyx_tensor_view* w(int i) const {
    if (i < 0 || i >= int(W.size())) throw std::runtime_error("weight " + std::to_string(i) + " missing");
    return W[size_t(i)];
  }
  // Small tensors (norm weights, conv kernels, gate params) as doubles.
  const Vec& vec(int i) const {  // an element's reference outlives later insertions
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(i);
    if (it != cache.end()) return it->second;
    return cache.emplace(i, flyx::ops::to_vec(w(i))).first->second;
  }
  const flyx_block& block(int i) const { return blocks[size_t(i)]; }
};

// x + y as the engine adds to the residual: in a pass of more than FLYX_MAX_ROWS rows of a res16 model, the sum
// (float32 in the engine) rounded to bf16.
double residual_add(const RefModel* M, int rows, double x, double y) {
  return rows > FLYX_MAX_ROWS && M->res16 ? flyx::ops::round_bf16(x + y) : x + y;
}

// A linear layer as the engine runs it: NVFP4 weights see bf16-rounded inputs, GGML block weights those inputs
// as binary16 over a row's scale, or 8-bit inputs in every pass when the weight says so; NVFP4 weights NVFP4
// inputs when the weight says so and the engine's GEMM takes more than FLYX_MAX_ROWS rows at once.  This
// reference computes some layers a row at a time: `rows` are the rows of this call, `gemm_rows` those the engine's
// GEMM takes together (the pass's, for a layer it runs over the whole pass).  This backend lowers no wide rounds (a
// round has at most FLYX_MAX_ROWS rows): more rows than that are a prefill pass's.  An F32 or BF16 weight held as
// the file has it takes its inputs as they are in every pass: FLYX_ACT_F32's meaning (open refuses it on other
// dtypes).
void lin(const RefModel* M, int wi, const double* x, int rows, int K, int N, double* y, int gemm_rows) {
  const flyx_tensor_view* w = M->w(wi);
  if (M->q8.count(w)) flyx::ops::linear_a8(x, rows, K, w, N, y);
  else if (M->amxfp8.count(w)) flyx::ops::linear_amxfp8(x, rows, K, w, N, y);
  else if (M->amxfp8_q8.count(w) && gemm_rows > FLYX_MAX_ROWS) flyx::ops::linear_amxfp8(x, rows, K, w, N, y);
  else if (M->amxfp8_q8.count(w)) flyx::ops::linear_a8(x, rows, K, w, N, y);
  else if (gemm_rows > FLYX_MAX_ROWS && M->a4.count(w)) flyx::ops::linear_a4(x, rows, K, w, N, y);
  else if (M->a16h.count(w)) flyx::ops::linear_a16h(x, rows, K, w, N, y);
  else if (M->a16.count(w)) flyx::ops::linear_a16(x, rows, K, w, N, y);
  else flyx::ops::linear(x, rows, K, w, N, y);
}

// Single-row linear against expert `e` of a 3D weight [E, N, K] decoded to FLYX_DT_F64, with the same input rounding.
void lin_expert(const RefModel* M, int wi, int e, const double* x, int K, int N, double* y, int gemm_rows) {
  const flyx_tensor_view* w = M->w(wi);
  flyx_tensor_view slice = *w;
  slice.ndim = 2;
  slice.shape[0] = N;
  slice.shape[1] = K;
  slice.data = static_cast<const double*>(w->data) + size_t(e) * size_t(N) * size_t(K);
  slice.nbytes = uint64_t(N) * uint64_t(K) * sizeof(double);
  if (M->q8.count(w)) flyx::ops::linear_a8(x, 1, K, &slice, N, y);
  else if (M->amxfp8.count(w)) flyx::ops::linear_amxfp8(x, 1, K, &slice, N, y);
  else if (M->amxfp8_q8.count(w) && gemm_rows > FLYX_MAX_ROWS) flyx::ops::linear_amxfp8(x, 1, K, &slice, N, y);
  else if (M->amxfp8_q8.count(w)) flyx::ops::linear_a8(x, 1, K, &slice, N, y);
  else if (gemm_rows > FLYX_MAX_ROWS && M->a4.count(w)) flyx::ops::linear_a4(x, 1, K, &slice, N, y);
  else if (M->a16h.count(w)) flyx::ops::linear_a16h(x, 1, K, &slice, N, y);
  else if (M->a16.count(w)) flyx::ops::linear_a16(x, 1, K, &slice, N, y);
  else flyx::ops::linear(x, 1, K, &slice, N, y);
}

// A linear's adapter (ABI 43 / ABI 146 packed, flyx_lora; rank 0: none): y += scale b (a x) over the same rows, in float64.
void lora(const RefModel* M, const flyx_lora& l, const double* x, int rows, int K, int N, double* y) {
  if (l.rank <= 0) return;
  if (M->packed_lora.count(l.a)) {
    flyx::ops::linear_lora_packed(x, rows, K, M->w(l.a), M->w(l.b), l.rank, l.rank8 > 0 ? M->w(l.a8) : nullptr,
                                  l.rank8 > 0 ? M->w(l.b8) : nullptr, l.rank8, l.scale, N, y);
  } else {
    flyx::ops::linear_lora(x, rows, K, M->w(l.a), M->w(l.b), l.rank, l.scale, N, y);
  }
}

// Whether a block has an adapter on any of its n linears.
bool any_adapter(const flyx_lora* l, int n) {
  for (int i = 0; i < n; ++i)
    if (l[i].rank > 0 || l[i].rank8 > 0) return true;
  return false;
}

bool attn_has_adapter(const flyx_attn_block& a) {
  return any_adapter(a.lora, 4) || a.gate_lora.rank > 0 || a.gate_lora.rank8 > 0;
}

// An MLP block's SwiGLU added as it is (the CUDA backend's MlpBlock::plain): no other activation, no norm after down,
// no layer scalar, no per-layer stage.
bool mlp_plain(const flyx_mlp_block& f) {
  return f.act == FLYX_MOE_SWIGLU && !f.has_post_norm && !f.has_out_scale && !f.has_per_layer;
}

bool mlp_takes_lora(const flyx_mlp_block& f) {
  return f.act == FLYX_MOE_SWIGLU && !f.body_only && !f.has_out_scale && !f.has_per_layer;
}

void norm(const RefModel* M, const flyx_norm& n, const double* x, int len, double* y) {
  if (n.w < 0) {
    if (x != y) std::copy_n(x, len, y);
    return;
  }
  flyx::ops::rmsnorm(x, M->vec(n.w).data(), len, n.eps, n.offset, y);
}

void vnorm(const RefModel* M, const flyx_vnorm& n, const double* x, int len, double* y) {
  if (n.w < 0 && n.b < 0) {
    if (y != x) std::copy(x, x + len, y);
    return;
  }
  const double* w = n.w >= 0 ? M->vec(n.w).data() : nullptr;
  const double* b = n.b >= 0 ? M->vec(n.b).data() : nullptr;
  if (n.kind == FLYX_NORM_LAYER) {
    flyx::ops::layernorm(x, w, b, len, n.eps, y);
  } else {
    if (!w) throw std::runtime_error("vnorm: RMSNorm with bias requires weight");
    flyx::ops::rmsnorm(x, w, len, n.eps, n.offset, y);
    if (b)
      for (int i = 0; i < len; ++i) y[i] += b[i];
  }
}

bool has_mrope(const flyx_attn_block& B) {
  return B.mrope_section[0] > 0 || B.mrope_section[1] > 0 || B.mrope_section[2] > 0;
}

// One head of an attention block's q or k as attention takes it (ops::prep_head): its norm, none where the block
// names none (weight -1), then the rotary at pos (or 3D MRoPE coordinates when pos_3d is given).
void prep_head(const RefModel* M, const flyx_attn_block& B, const flyx_norm& n, const double* x, int pos,
               double* y, const int32_t* pos_3d = nullptr) {
  const double* w = n.w < 0 ? nullptr : M->vec(n.w).data();
  if (B.rope_kind == FLYX_ROPE_PROPORTIONAL) {  // the whole head's halves, pairs past rot_dim / 2 not turned
    if (has_mrope(B) || flyx::ops::rope_yarn_active(B.yarn) || B.rot_dim <= 0 || B.rot_dim > B.head_dim ||
        B.rot_dim % 2)
      throw std::runtime_error("proportional rotary: 3D, with YaRN or over more dims than the head's");
    if (w) flyx::ops::rmsnorm(x, w, B.head_dim, n.eps, n.offset, y);
    else if (y != x) std::copy(x, x + B.head_dim, y);
    flyx::ops::rope_proportional(y, pos, B.theta, B.head_dim, B.rot_dim);
    return;
  }
  if (B.rope_kind == FLYX_ROPE_INTERLEAVED) {  // adjacent dims as pairs (llama.cpp's GGUF q and k rows)
    if (has_mrope(B) || flyx::ops::rope_yarn_active(B.yarn) || B.rot_dim < 0 || B.rot_dim > B.head_dim ||
        B.rot_dim % 2 || B.v_from_k || B.has_indexer)  // the CUDA backend's limits too (its indexer's rows as stored)
      throw std::runtime_error(
          "interleaved rotary: 3D, with YaRN, v from k, an indexer or over more dims than the head's");
    if (w) flyx::ops::rmsnorm(x, w, B.head_dim, n.eps, n.offset, y);
    else if (y != x) std::copy(x, x + B.head_dim, y);
    flyx::ops::rope_interleaved(y, pos, B.theta, B.rot_dim);
    return;
  }
  if (B.rope_kind != FLYX_ROPE_PLAIN) throw std::runtime_error("unknown rotary kind");
  if (pos_3d && has_mrope(B)) {
    flyx::ops::prep_head_3d(x, w, B.head_dim, n.eps, n.offset, pos_3d[0], pos_3d[1], pos_3d[2], B.theta, B.rot_dim,
                            B.mrope_section, B.mrope_interleaved != 0, y, B.yarn);
  } else {
    flyx::ops::prep_head(x, w, B.head_dim, n.eps, n.offset, pos, B.theta, B.rot_dim, y, B.yarn);
  }
}

struct RefPlan {
  RefModel* m;
  int phase, width, max_rows;
  bool given_tree = false;
  std::vector<flyx_node> nodes;
};

// Per state of the description (empty where the state is of another kind).
struct Slot {
  std::vector<Vec> S, conv;                  // GDN
  std::vector<Vec> sc;                       // SHORTCONV: [(conv - 1) * channels]
  bool replay_valid = false;                 // replay below describes the round that started here
  int start_pos = 0, rows = 0;               // committed rows of that round
  int rope_delta = 0;                        // decode rope_delta when this round ran
  std::vector<Vec> k, v, beta, g, mixed;     // GDN, [max_rows * ...]
  std::vector<Vec> sc_in;                    // SHORTCONV, [rows * channels]
};

struct Ckpt {
  bool valid = false;
  int pos = 0;
  int rope_delta = 0;
  std::vector<Vec> S, conv;
  std::vector<Vec> sc;
  Vec ring_h;  // the ring's vector at pos - 1 (the MTP / DSpark drafter's next input)
  bool has_head = false;
  Vec head_h;  // post-norm pre-head hidden vector at pos (for replay_head)
};

struct RefSeq {
  RefModel* m;
  int max_ctx;
  std::vector<std::vector<Vec>> K, V;  // per KV state: per layer, by position
  Vec hidden_at;                       // the ring: per-position vector (MTP hidden or DSpark f_rnn)
  Slot slot[FLYX_ROUND_SLOTS];
  Ckpt ck[FLYX_CHECKPOINTS];
  int position = 0, anchor = 0, round = 0;
  int rope_delta = 0;                  // ABI 44: scalar MRoPE decode offset (0 for text-only)
  int32_t prev_pos3d[3] = {0, 0, 0};   // last prefill token's 3D pos (for cross-chunk MTP row 0)
  int prev_pos3d_at = -1;              // sequence position that prev_pos3d corresponds to (-1: none)
  Vec head_h;                          // saved post-norm pre-head hidden vector at head_pos
  int head_pos = -1;                   // sequence position head_h was captured for (-1: none)
  Vec head_logits;  // the head's rows of the last pass, vocab each (logits())
  bool stopped = false;
  std::deque<flyx_round_result> ring;
  // A launch_batch member's failure after a member before it ran: read from it where its round's result would be,
  // after the results queued when it failed (failed_launch_after: the last one's seq_no) and before any queued since.
  std::string failed_launch;
  uint64_t failed_launch_after = 0;
  uint64_t seq_no = 0;
  std::vector<int32_t> oracle;
  std::vector<int> counts;   // how often each token was chosen in this reply (set_reply; for the penalties)
  flyx_gen_params gen{};  // gen.mask is the caller's, valid during prefill() / launch() only
  // per-run scratch
  int rows = 0, start = 0;
  bool noop = false, sample_last = false;
  std::vector<int32_t> tok, drafts, choice;
  // ABI 44: optional external embeddings & 3D positions for the current prefill pass only
  std::unordered_map<int, const float*> embed_override;
  const int32_t* pos_3d = nullptr;
  const flyx_activation_capture* capture = nullptr;  // ABI 144: active during prefill_ex only
  const flyx_score_spec* score = nullptr;            // ABI 145: active during prefill_ex only
  std::vector<flyx_token_logprob> row_logprobs;      // per-row logprobs from head_rows / head_sample_one
  std::unordered_map<uint64_t, std::vector<flyx_token_logprob>> ring_logprobs;  // keyed by seq_no (bounded)
  Vec x, feats;
  Vec streams, inject;  // Hyper-connection residuals [rows, streams, hidden] and per-stream injection gains.
  // The pass's side rows [rows, hidden], an HC READ's second read (has_side), which an MoE with
  // routed_from_side reads later in the layer.  Pass scratch: never saved, never rolled back.
  Vec side;
  Vec pli;  // ABI 91: the pass's per-layer inputs (FLYX_BLOCK_PER_LAYER_INPUT), rows x layers x dim
  // Pass-local depth-residual and looped-pass scratch (ABI 45).
  std::vector<Vec> res_bank, prelude_blocks, loop_bank;
  Vec prelude_cur, loop_bank_out, loop_msg;
  int last_n = 0, last_slot = 0;
};

using namespace flyx::ops;

int cur_slot(const RefSeq* s) { return flyx_round_slot(s->round); }

int cdim_of(const flyx_state& g) { return flyx_gdn_state_channels(&g); }

void reset_state(RefSeq* s) {
  const auto& states = s->m->states;
  for (auto& sl : s->slot) {
    sl.S.assign(states.size(), {});
    sl.conv.assign(states.size(), {});
    sl.sc.assign(states.size(), {});
    sl.replay_valid = false;
    for (size_t i = 0; i < states.size(); ++i) {
      if (states[i].kind == FLYX_STATE_GDN) {
        const auto& g = states[i];
        sl.S[i].assign(size_t(g.nv) * g.dv * g.dk, 0.0);
        sl.conv[i].assign(size_t(g.conv - 1) * cdim_of(g), 0.0);
      } else if (states[i].kind == FLYX_STATE_PLE) {
        const auto& st = states[i];
        sl.sc[i].assign(size_t(st.conv - 1) * st.channels, 0.0);
        sl.sc[i].insert(sl.sc[i].end(), st.width, -1.0);
      } else if (states[i].kind == FLYX_STATE_SHORTCONV) {
        const auto& sc = states[i];
        sl.sc[i].assign(size_t(sc.conv - 1) * size_t(sc.channels), 0.0);
      }
    }
  }
  s->position = 0;
  s->round = 0;
  s->rope_delta = 0;
  s->prev_pos3d_at = -1;
  s->head_pos = -1;
  s->stopped = false;
  s->ring_logprobs.clear();
}

// What an embedding multiplies each row by (flyx_embed_block.scale, 0: 1).
double embed_scale(const flyx_embed_block& e) { return e.scale > 0.f ? double(e.scale) : 1.0; }

// residual16: a target pass whose residual is bf16 (residual_add), where an injected row is stored so too.
// raw: the table's rows without the block's norm (a DFlash drafter's of a target with a normed embedding, ABI 133).
void embed_rows(RefSeq* s, const flyx_embed_block& e, const int32_t* ids, int n, Vec* x, bool residual16 = false,
                bool raw = false) {
  const auto* E = s->m->w(e.table);
  const int H = e.hidden;
  x->assign(size_t(n) * H, 0.0);
  for (int r = 0; r < n; ++r) {
    double* row = &(*x)[size_t(r) * H];
    auto ov = s->embed_override.find(r);
    if (ov != s->embed_override.end()) {
      for (int c = 0; c < H; ++c)
        row[c] = residual16 ? flyx::ops::round_bf16(double(ov->second[c])) : double(ov->second[c]);
    } else {
      const double scale = embed_scale(e);
      for (int c = 0; c < H; ++c) row[c] = load(E, size_t(ids[r]) * H + c) * scale;
      if (e.has_norm && !raw) norm(s->m, e.norm, row, H, row);
    }
  }
}

// Every layer's input of its own (ABI 91, Gemma 4's E2B / E4B): pli[r] = (norm(proj(x[r]) * proj_scale)
// + table[token[r]] * table_scale) * mix, each layer's dim-wide slice normed alone (ops::per_layer_input_row).
void per_layer_inputs(RefSeq* s, const flyx_per_layer_input_block& B) {
  const auto* M = s->m;
  const int H = B.hidden, W = B.layers * B.dim;
  const auto* T = M->w(B.table);
  s->pli.assign(size_t(s->rows) * size_t(W), 0.0);
  Vec y(static_cast<size_t>(W)), table(static_cast<size_t>(W));
  for (int r = 0; r < s->rows; ++r) {
    const int t = s->tok[size_t(r)];
    if (t < 0 || t >= B.vocab) throw std::runtime_error("per-layer inputs: a token outside their table");
    lin(M, B.proj, &s->x[size_t(r) * H], 1, H, W, y.data(), s->rows);
    for (double& v : y) v *= double(B.proj_scale);
    for (int j = 0; j < W; ++j) table[size_t(j)] = load(T, size_t(t) * W + size_t(j));
    flyx::ops::per_layer_input_row(y.data(), table.data(), B.layers, B.dim, M->vec(B.norm.w).data(), B.norm.offset,
                                   B.norm.eps, double(B.table_scale), double(B.mix), &s->pli[size_t(r) * size_t(W)]);
  }
}

// ---- target layers ----------------------------------------------------------

void group_norm(const RefModel* m, const flyx_norm& norm, const double* x, int streams, int hidden, double* out) {
  const auto& gamma = m->vec(norm.w);
  for (int c = 0; c < streams; ++c) {
    const size_t offset = size_t(c) * hidden;
    rmsnorm(x + offset, gamma.data() + offset, hidden, norm.eps, norm.offset, out + offset);
  }
}

void hc_mix_row(const RefModel* M, const flyx_hc_block& b, const double* wide, double* out, double* inject_out,
                int gemm_rows) {
  const int H = b.hidden, C = b.streams, W = H * C;
  Vec u(W), down(b.rank), gain(W);
  group_norm(M, b.norm, wide, C, H, u.data());
  lin(M, b.down, u.data(), 1, W, b.rank, down.data(), gemm_rows);
  for (double& v : down) v = silu(v / C);
  lin(M, b.up, down.data(), 1, b.rank, W, gain.data(), gemm_rows);
  std::fill_n(out, H, 0.0);
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < H; ++i) out[i] += sigmoid(gain[c * H + i]) * u[c * H + i];
  for (int i = 0; i < H; ++i) out[i] /= C;
  if (inject_out) {
    lin(M, b.inject, u.data(), 1, W, C, inject_out, gemm_rows);
    for (int c = 0; c < C; ++c) inject_out[c] = 2 * sigmoid(inject_out[c] / C);
  }
}

void hc_scatter_row(double* wide, const double* x, const double* inject, int C, int H) {
  for (int c = 0; c < C; ++c)
    for (int i = 0; i < H; ++i) wide[size_t(c) * H + i] += inject[c] * x[i];
}

// A WRITE's retention: the diagonal of its [streams, streams] matrix, the only entries it reads (flyx_hc_block).
Vec retain_diagonal(const RefModel* M, int retain, int streams) {
  const Vec& matrix = M->vec(retain);
  Vec diag(static_cast<size_t>(streams));
  for (int c = 0; c < streams; ++c) diag[size_t(c)] = matrix[size_t(c) * size_t(streams) + size_t(c)];
  return diag;
}

void hyper_connection(RefSeq* s, const flyx_hc_block& b) {
  const int rows = s->rows, H = b.hidden, C = b.streams, W = H * C;
  if (b.phase == FLYX_HC_EXPAND) {
    s->streams.resize(size_t(rows) * W);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < C; ++c)
        std::copy_n(s->x.data() + size_t(r) * H, H, s->streams.data() + (size_t(r) * C + c) * H);
    return;
  }
  if (b.phase == FLYX_HC_READ) {  // the body's input (or the head's) and, with has_side, the pass's side rows
    const RefModel* M = s->m;
    const double* weights = M->vec(b.weights).data();
    const double* gamma = b.norm.w >= 0 ? M->vec(b.norm.w).data() : nullptr;
    const double* side_weights = b.has_side ? M->vec(b.side_weights).data() : nullptr;
    const double* side_gamma = b.has_side ? M->vec(b.side_norm.w).data() : nullptr;
    s->x.resize(size_t(rows) * H);
    if (b.has_side) s->side.resize(size_t(rows) * H);
    for (int r = 0; r < rows; ++r) {
      const double* X = s->streams.data() + size_t(r) * W;
      flyx::ops::hc_read_row(X, weights, C, H, gamma, b.norm.offset, b.norm.eps, s->x.data() + size_t(r) * H);
      if (b.has_side)
        flyx::ops::hc_read_row(X, side_weights, C, H, side_gamma, b.side_norm.offset, b.side_norm.eps,
                               s->side.data() + size_t(r) * H);
    }
    return;
  }
  if (b.phase == FLYX_HC_WRITE) {  // the body's output x into every stream
    const Vec diag = retain_diagonal(s->m, b.retain, C);
    const double* weights = s->m->vec(b.weights).data();
    for (int r = 0; r < rows; ++r)
      flyx::ops::hc_write_row(s->streams.data() + size_t(r) * W, diag.data(), weights, s->x.data() + size_t(r) * H, C,
                              H);
    return;
  }
  if (b.phase == FLYX_HC_SCATTER) {
    for (int r = 0; r < rows; ++r)
      hc_scatter_row(s->streams.data() + size_t(r) * W, s->x.data() + size_t(r) * H,
                     s->inject.data() + size_t(r) * C, C, H);
    return;
  }
  if (b.phase == FLYX_HC_MIX) s->inject.resize(size_t(rows) * C);
  for (int r = 0; r < rows; ++r) {
    hc_mix_row(s->m, b, s->streams.data() + size_t(r) * W, s->x.data() + size_t(r) * H,
               b.phase == FLYX_HC_MIX ? s->inject.data() + size_t(r) * C : nullptr, rows);
  }
}

// Oldest normalized activation first, followed by the newest token ID first. The unused ID tail starts at -1.
void ple_push(Vec& state, const flyx_state& st, const double* activation, int32_t id) {
  const size_t conv = size_t(st.conv - 1) * st.channels;
  conv_push(state.data(), activation, st.channels, st.conv);
  auto* ids = state.data() + conv;
  std::copy_backward(ids, ids + st.width - 1, ids + st.width);
  ids[0] = id;
}

void ple_layer(RefSeq* s, const flyx_ple_block& b, bool verify) {
  const int H = b.hidden, C = b.streams, W = C * H, heads = (b.ngram - 1) * b.heads_per_order;
  const int Z = heads * b.row_width;
  const auto& st = s->m->states[b.state];
  auto& slot = s->slot[cur_slot(s)];
  auto win = slot.sc[b.state];
  auto& replay = slot.sc_in[b.state];
  if (verify) replay.resize(size_t(s->rows) * (W + 1));
  auto table = *s->m->w(b.table);
  auto& store = *s->m->packed.at(b.table);
  constexpr int tile = 16;
  const int batch = std::min(tile, s->rows);
  std::vector<int32_t> indices(size_t(batch) * heads), prior(st.width);
  std::vector<uint8_t> packed(indices.size() * store.stride());
  table.shape[0] = heads;
  table.nbytes = size_t(heads) * store.stride();
  const auto& conv = s->m->vec(b.conv_w);
  Vec z(Z), key(W), query(W), value(H), y(W), u(W);
  const auto* committed = win.data() + size_t(st.conv - 1) * W;
  for (int r = 0; r < s->rows; ++r) {
    if (r % tile == 0) {
      const int count = std::min(tile, s->rows - r);
      for (int j = 0; j < count; ++j) {
        int n = 0;
        for (; n < st.width; ++n) {
          const int in_tile = j - n - 1;
          if (in_tile >= 0)
            prior[n] = s->tok[r + in_tile];
          else if (committed[-1 - in_tile] >= 0)
            prior[n] = int32_t(committed[-1 - in_tile]);
          else
            break;
        }
        ple_indices(s->tok[r + j], prior.data(), n, b, indices.data() + size_t(j) * heads);
      }
      store.gather(indices.data(), size_t(count) * heads, packed.data());
    }
    table.data = packed.data() + size_t(r % tile) * table.nbytes;
    const double pscale = s->m->packed_scale.count(b.table) ? s->m->packed_scale.at(b.table) : 1.0;
    for (int i = 0; i < Z; ++i) z[i] = load(&table, i) * pscale;
    lin(s->m, b.key, z.data(), 1, Z, W, key.data(), s->rows);
    lin(s->m, b.value, z.data(), 1, Z, H, value.data(), s->rows);
    auto* wide = s->streams.data() + size_t(r) * W;
    group_norm(s->m, b.norm_key, key.data(), C, H, key.data());
    group_norm(s->m, b.norm_query, wide, C, H, query.data());
    for (int c = 0; c < C; ++c) {
      const double scale = ple_gate(key.data() + c * H, query.data() + c * H, H);
      for (int i = 0; i < H; ++i) y[c * H + i] = scale * value[i];
    }
    group_norm(s->m, b.norm_conv, y.data(), C, H, u.data());
    for (int i = 0; i < W; ++i)
      wide[i] += y[i] + ple_shortconv(win.data(), u.data(), conv.data(), i, W, b.taps, b.dilation);
    if (verify) {
      auto* row = replay.data() + size_t(r) * (W + 1);
      std::copy(u.begin(), u.end(), row);
      row[W] = s->tok[r];
    }
    ple_push(win, st, u.data(), s->tok[r]);
  }
  if (!verify) slot.sc[b.state] = std::move(win);
}

// A gated delta net's rows kept for a fold (fold_into), zeroed: a row's u steps per value head, k [u][dk], v [u][dv],
// beta [u].
void keep_gdn_rows(Slot& sl, int L, int rows, int nv, int dk, int dv, int cdim, int u = 1) {
  sl.k[L].assign(size_t(rows) * nv * u * dk, 0);
  sl.v[L].assign(size_t(rows) * nv * u * dv, 0);
  sl.beta[L].assign(size_t(rows) * nv * u, 0);
  sl.g[L].assign(size_t(rows) * nv, 0);
  sl.mixed[L].assign(size_t(rows) * cdim, 0);
}

int capture_slot(const flyx_activation_capture* cap, int32_t abs_pos) {
  if (!cap || cap->n_positions <= 0 || !cap->positions) return -1;
  const int32_t* end = cap->positions + cap->n_positions;
  const int32_t* it = std::lower_bound(cap->positions, end, abs_pos);
  return (it != end && *it == abs_pos) ? static_cast<int>(it - cap->positions) : -1;
}

bool block_has_capture(const flyx_activation_capture* cap, int block_idx) {
  if (!cap || block_idx < 0) return false;
  for (int32_t i = 0; i < cap->n_hooks; ++i)
    if (cap->hooks[i].block == block_idx) return true;
  return false;
}

void capture_write(const flyx_activation_capture* cap, int block_idx, int proj, bool is_out, int slot,
                   const double* src, int dim) {
  if (!cap || slot < 0 || block_idx < 0) return;
  for (int32_t i = 0; i < cap->n_hooks; ++i) {
    const flyx_activation_hook& h = cap->hooks[i];
    if (h.block != block_idx || h.proj != proj) continue;
    float* dst = is_out ? (h.want_out ? h.out_dst : nullptr) : (h.want_in ? h.in_dst : nullptr);
    if (!dst) continue;
    float* row = dst + size_t(slot) * size_t(dim);
    for (int d = 0; d < dim; ++d) row[d] = static_cast<float>(src[d]);
  }
}

// Mamba-2's mixer (FLYX_GDN_RULE_SSM) on a gated delta net's state: the rows a round keeps are its k (the head's
// group's B), v (x), beta (dt) and g.
void ssm_mixer(RefSeq* s, int block_idx, const flyx_gdn_block& B, bool verify) {
  const auto* M = s->m;
  const int L = B.state, H = B.hidden, nk = B.nk, nv = B.nv, dk = B.dk, dv = B.dv, ck = B.conv;
  const int kd = nk * dk, vd = nv * dv, cdim = 2 * kd + vd, rep = nv / nk;
  const flyx_activation_capture* cap = !verify && block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Slot& sl = s->slot[cur_slot(s)];
  Vec S = sl.S[L], win = sl.conv[L];  // copies; written back only for prefill
  if (verify) keep_gdn_rows(sl, L, s->rows, nv, dk, dv, cdim);
  const double* cb = B.conv_b >= 0 ? M->vec(B.conv_b).data() : nullptr;
  const Vec &cw = M->vec(B.conv_w), &alog = M->vec(B.A_log), &dtb = M->vec(B.dt_bias), &D = M->vec(B.D);
  Vec h(H), mixed(cdim), conv(cdim), z(vd), b(nv), o(vd), y(H), t(vd);
  for (int r = 0; r < s->rows; ++r) {
    const int cslot = cap ? capture_slot(cap, s->start + r) : -1;
    double* xr = &s->x[size_t(r) * H];
    norm(M, B.norm, xr, H, h.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, false, cslot, h.data(), H);
    }
    lin(M, B.qkv, h.data(), 1, H, cdim, mixed.data(), s->rows);
    lin(M, B.z, h.data(), 1, H, vd, z.data(), s->rows);
    lin(M, B.b, h.data(), 1, H, nv, b.data(), s->rows);
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, true, cslot, mixed.data(), cdim);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, true, cslot, z.data(), vd);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, true, cslot, b.data(), nv);
    }
    conv_row(win.data(), mixed.data(), cw.data(), cdim, ck, conv.data(), cb);
    conv_push(win.data(), mixed.data(), cdim, ck);
    for (int vh = 0; vh < nv; ++vh) {
      const double* v = &conv[size_t(vh) * dv];
      const double* k = &conv[vd + size_t(vh / rep) * dk];
      const double* q = &conv[vd + kd + size_t(vh / rep) * dk];
      const double dt = softplus(b[vh] + dtb[vh]);
      const double g = (B.decay == FLYX_GDN_DECAY_NEG_EXP ? alog[vh] : -std::exp(alog[vh])) * dt;
      ssm_row(&S[size_t(vh) * dv * dk], q, k, v, dt, g, D[vh], dk, dv, &o[size_t(vh) * dv]);
      if (verify) {
        const size_t at = size_t(r) * nv + vh;
        std::copy(k, k + dk, &sl.k[L][at * dk]);
        std::copy(v, v + dv, &sl.v[L][at * dv]);
        sl.beta[L][at] = dt;
        sl.g[L][at] = g;
      }
    }
    ssm_gated_norm(o.data(), z.data(), M->vec(B.out_norm.w).data(), vd, nk, B.out_norm.eps, t.data());
    if (verify) std::copy(mixed.begin(), mixed.end(), &sl.mixed[L][size_t(r) * cdim]);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, false, cslot, t.data(), vd);
    lin(M, B.out, t.data(), 1, vd, H, y.data(), s->rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, true, cslot, y.data(), H);
    for (int c = 0; c < H; ++c) xr[c] = residual_add(M, s->rows, xr[c], y[c]);
  }
  if (!verify) {
    sl.S[L] = std::move(S);
    sl.conv[L] = std::move(win);
  }
}

// A gated delta product of u = max(updates, 1) delta steps a token (u > 1: nk == nv, no adapters, a SiLU
// gate; abi_checks.h gated_delta_product_refusal), its channels [q | k (u nk dk) | v (u nv dv)] with k's, v's and b's
// rows update-major; q, k and v projected apart where qkv is -1; a decay floor; the gate before the norm; a norm per
// head.  At u = 1 with none of them, the plain gated delta net, step for step.
void gdn_mixer(RefSeq* s, const flyx_gdn_block& B, bool verify, int block_idx = -1) {
  if (B.rule == FLYX_GDN_RULE_SSM) return ssm_mixer(s, block_idx, B, verify);
  const auto* M = s->m;
  const int L = B.state;
  const int H = B.hidden, nk = B.nk, nv = B.nv, dk = B.dk, dv = B.dv, ck = B.conv;
  const int u = std::max(B.updates, 1);
  const int kd = nk * dk, cdim = flyx_gdn_channels(&B), rep = nv / nk;
  const flyx_activation_capture* cap = !verify && block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Slot& sl = s->slot[cur_slot(s)];
  Vec S = sl.S[L], win = sl.conv[L];  // copies; written back only for prefill
  if (verify) keep_gdn_rows(sl, L, s->rows, nv, dk, dv, cdim, u);
  const Vec& cw = M->vec(B.conv_w);
  const Vec& alog = M->vec(B.A_log);
  const Vec& dtb = M->vec(B.dt_bias);
  const Vec* out_w = B.out_norm.w >= 0 ? &M->vec(B.out_norm.w) : nullptr;  // [dv], or [nv dv] (out_norm_heads)
  Vec h(H), mixed(cdim), conv(cdim), z(nv * dv), b(size_t(u) * nv), a(nv), o(nv * dv), y(H);
  Vec ks(size_t(u) * dk), vs(size_t(u) * dv), betas(u), head_w(dv);  // a value head's steps; its norm's weights
  for (int r = 0; r < s->rows; ++r) {
    const int cslot = cap ? capture_slot(cap, s->start + r) : -1;
    double* xr = &s->x[size_t(r) * H];
    if (B.body_only) std::copy_n(xr, H, h.data());
    else norm(M, B.norm, xr, H, h.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_A, false, cslot, h.data(), H);
    }
    if (B.qkv >= 0) {
      lin(M, B.qkv, h.data(), 1, H, cdim, mixed.data(), s->rows);
    } else {  // q, k and v apart: their rows the channels' in that order
      lin(M, B.q, h.data(), 1, H, kd, mixed.data(), s->rows);
      lin(M, B.k, h.data(), 1, H, u * kd, mixed.data() + kd, s->rows);
      lin(M, B.v, h.data(), 1, H, u * nv * dv, mixed.data() + size_t(u + 1) * kd, s->rows);
    }
    lin(M, B.z, h.data(), 1, H, nv * dv, z.data(), s->rows);
    lin(M, B.b, h.data(), 1, H, u * nv, b.data(), s->rows);
    lin(M, B.a, h.data(), 1, H, nv, a.data(), s->rows);
    // ABI 50: the block's own adapters, in the weights' head order (open reorders them)
    lora(M, B.lora[FLYX_GDN_LIN_QKV], h.data(), 1, H, cdim, mixed.data());
    lora(M, B.lora[FLYX_GDN_LIN_Z], h.data(), 1, H, nv * dv, z.data());
    lora(M, B.lora[FLYX_GDN_LIN_B], h.data(), 1, H, nv, b.data());
    lora(M, B.lora[FLYX_GDN_LIN_A], h.data(), 1, H, nv, a.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, true, cslot, mixed.data(), cdim);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, true, cslot, z.data(), nv * dv);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, true, cslot, b.data(), u * nv);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_A, true, cslot, a.data(), nv);
    }
    bool adapted = false;
    for (const flyx_lora& l : B.lora) adapted = adapted || l.rank > 0;
    // NVFP4 inputs in a pass: the engine holds the in-projection's rows in bf16 (as vLLM and SGLang do); beside
    // adapters, whose products it adds in float32, and in a gated delta product's pass (u > 1), in float32
    if (u == 1 && s->rows > FLYX_MAX_ROWS && M->a4.count(M->w(B.qkv >= 0 ? B.qkv : B.q)) && !adapted)
      for (Vec* v : {&mixed, &z, &b, &a})
        for (double& e : *v) e = flyx::ops::round_bf16(e);
    conv_row(win.data(), mixed.data(), cw.data(), cdim, ck, conv.data());
    conv_push(win.data(), mixed.data(), cdim, ck);
    for (int kh = 0; kh < nk; ++kh) {  // q's head and every step's key of that head
      l2norm(&conv[size_t(kh) * dk], dk, 1e-6);
      for (int j = 0; j < u; ++j) l2norm(&conv[kd + (size_t(j) * nk + kh) * dk], dk, 1e-6);
      for (int i = 0; i < dk; ++i) conv[size_t(kh) * dk + i] /= std::sqrt(double(dk));
    }
    for (int vh = 0; vh < nv; ++vh) {
      const int kh = B.head_order == FLYX_GDN_HEADS_TILED ? vh % nk : vh / rep;
      const double g = gdn_decay(a[vh], dtb[vh], alog[vh], B.decay, B.decay_min);
      for (int j = 0; j < u; ++j) {  // step j's key, value and beta, gathered from the update-major channels
        std::copy_n(&conv[kd + (size_t(j) * nk + kh) * dk], dk, &ks[size_t(j) * dk]);
        std::copy_n(&conv[size_t(u + 1) * kd + (size_t(j) * nv + vh) * dv], dv, &vs[size_t(j) * dv]);
        betas[j] = sigmoid(b[size_t(j) * nv + vh]);
      }
      double* ov = &o[size_t(vh) * dv];
      gdn_product_row(&S[size_t(vh) * dv * dk], &conv[size_t(kh) * dk], ks.data(), vs.data(), betas.data(), g, u,
                      dk, dv, ov);
      if (verify) {
        const size_t at = size_t(r) * nv + vh;
        std::copy_n(ks.data(), size_t(u) * dk, &sl.k[L][at * u * dk]);
        std::copy_n(vs.data(), size_t(u) * dv, &sl.v[L][at * u * dv]);
        std::copy_n(betas.data(), u, &sl.beta[L][at * u]);
        sl.g[L][at] = g;
      }
      const double* wv = nullptr;  // the head's norm weights with the norm's offset in them (rmsnorm's offset + w)
      if (out_w) {
        const double* w = out_w->data() + (B.out_norm_heads ? size_t(vh) * dv : 0);
        for (int j = 0; j < dv; ++j) head_w[j] = B.out_norm.offset + w[j];
        wv = head_w.data();
      }
      gdn_out_norm(ov, &z[size_t(vh) * dv], wv, dv, B.out_norm.eps, B.gate_first != 0, B.out_gate_act != 0, ov);
    }
    if (verify) std::copy(mixed.begin(), mixed.end(), &sl.mixed[L][size_t(r) * cdim]);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, false, cslot, o.data(), nv * dv);
    lin(M, B.out, o.data(), 1, nv * dv, H, y.data(), s->rows);
    lora(M, B.lora[FLYX_GDN_LIN_OUT], o.data(), 1, nv * dv, H, y.data());
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, true, cslot, y.data(), H);
    for (int c = 0; c < H; ++c) xr[c] = B.body_only ? y[c] : residual_add(M, s->rows, xr[c], y[c]);
  }
  if (!verify) {
    sl.S[L] = std::move(S);
    sl.conv[L] = std::move(win);
  }
}

// Where head hh's q rows and its gate's rows start in a q projection (flyx_gate_layout; q_proj's for
// FLYX_GATE_SEPARATE, as FLYX_GATE_AFTER_Q).
int q_at(const flyx_attn_block& B, int hh) { return (B.gate == FLYX_GATE_PER_HEAD ? 2 * hh : hh) * B.head_dim; }
int gate_at(const flyx_attn_block& B, int hh) {
  return (B.gate == FLYX_GATE_PER_HEAD ? 2 * hh + 1 : B.n_heads + hh) * B.head_dim;
}

// R rows' q projection of h and, with an output gate, the gate's: a row's q and gate rows where q_at and gate_at
// read them (FLYX_GATE_SEPARATE: q's weight's rows, then the gate weight's).
void q_proj(const RefModel* M, const flyx_attn_block& B, const double* h, int R, double* qg, int gemm_rows) {
  const int H = B.hidden, q = B.n_heads * B.head_dim;
  if (B.gate != FLYX_GATE_SEPARATE) {
    lin(M, B.q, h, R, H, (B.gate ? 2 : 1) * q, qg, gemm_rows);
    return;
  }
  Vec qs(size_t(R) * q), gs(size_t(R) * q);
  lin(M, B.q, h, R, H, q, qs.data(), gemm_rows);
  lin(M, B.gate_w, h, R, H, q, gs.data(), gemm_rows);
  for (int r = 0; r < R; ++r) {
    std::copy_n(&qs[size_t(r) * q], q, qg + size_t(r) * 2 * q);
    std::copy_n(&gs[size_t(r) * q], q, qg + size_t(r) * 2 * q + q);
  }
}

// DeepSeek's lightning indexer (index_mode DSA, backend_abi.h), x the normed input of the row at pos, the engine's
// GEMMs taking gemm_rows rows at once.  dsa_write_key: the row's index key, written to index_state (D of a position's
// D + 3 values; the 3 coordinates QSA keeps stay unused).  dsa_select, the key written (so it competes): every position
// while there are no more than token_budget (empty: dense), else the token_budget best by ops::dsa_score.
void dsa_write_key(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows) {
  const RefModel* M = s->m;
  const int D = b.index_dim;
  Vec projected(D);
  lin(M, b.index_k, x, 1, b.hidden, D, projected.data(), gemm_rows);
  dsa_key(projected.data(), M->vec(b.index_k_out.w).data(), M->vec(b.index_k_out.b).data(), b.index_k_out.eps, D,
          b.index_key_bits, s->K[b.index_state][0].data() + size_t(pos) * (D + 3));
}

std::vector<int> dsa_select(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows) {
  if (pos + 1 <= b.token_budget) return {};
  const RefModel* M = s->m;
  const int D = b.index_dim, Q = b.index_heads, H = b.hidden;
  const double* keys = s->K[b.index_state][0].data();
  Vec normed(H), queries(size_t(Q) * D), weights(Q), scores(size_t(pos) + 1);
  vnorm(M, b.index_q_in, x, H, normed.data());
  lin(M, b.index_q, normed.data(), 1, H, Q * D, queries.data(), gemm_rows);
  lin(M, b.index_w, x, 1, H, Q, weights.data(), gemm_rows);
  for (double& w : weights) w /= std::sqrt(double(D) * Q);
  for (int t = 0; t <= pos; ++t)
    scores[size_t(t)] = dsa_score(queries.data(), weights.data(), keys + size_t(t) * (D + 3), Q, D);
  return qsa_positions(scores, pos + 1, 1, b.token_budget);
}

std::vector<int> dsa_positions(RefSeq* s, const flyx_attn_block& b, const double* x, int pos) {
  dsa_write_key(s, b, x, pos, s->rows);
  return dsa_select(s, b, x, pos, s->rows);
}

// QSA: retain raw keys and their RoPE coordinates. Pool before normalization and rotate at each group's first token.
std::vector<int> index_positions(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, const int32_t* coords) {
  if (b.index_mode == FLYX_INDEX_DSA) return dsa_positions(s, b, x, pos);
  const int D = b.index_dim, Q = b.index_heads, G = b.group_size;
  auto& keys = s->K[b.index_state][0];
  auto raw = [&](int i) { return keys.data() + size_t(i) * (D + 3); };
  double* current = raw(pos);
  lin(s->m, b.index_k, x, 1, b.hidden, D, current, s->rows);
  for (int i = 0; i < 3; ++i) current[D + i] = coords ? coords[i] : pos + s->rope_delta;
  const int groups = (pos + 1) / G;
  if (groups <= b.token_budget / G) return {};
  auto rotary = b;
  rotary.head_dim = D;
  Vec queries(size_t(Q) * D), pooled(D), scores(groups);
  auto prep = [&](const flyx_norm& norm, double* head, const double* xyz) {
    const int32_t p[] = {int32_t(xyz[0]), int32_t(xyz[1]), int32_t(xyz[2])};
    Vec tmp(D);
    prep_head(s->m, rotary, norm, head, p[0], tmp.data(), p);
    std::copy(tmp.begin(), tmp.end(), head);
  };
  lin(s->m, b.index_q, x, 1, b.hidden, Q * D, queries.data(), s->rows);
  for (int h = 0; h < Q; ++h) prep(b.index_q_norm, queries.data() + size_t(h) * D, current + D);
  for (int g = 0; g < groups; ++g) {
    std::fill(pooled.begin(), pooled.end(), 0.0);
    for (int j = 0; j < G; ++j)
      for (int i = 0; i < D; ++i) pooled[i] += raw(g * G + j)[i];
    for (auto& v : pooled) v /= G;
    prep(b.index_k_norm, pooled.data(), raw(g * G) + D);
    scores[g] = qsa_score(queries.data(), pooled.data(), Q, D);
  }
  return qsa_positions(scores, pos + 1, G, b.token_budget);
}

void round_kv_nvfp4(int nkv, int hd, double* row_vals) {
  std::vector<float> xf(size_t(nkv) * size_t(hd));
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = static_cast<float>(row_vals[i]);
  std::vector<uint8_t> packed(flyx::ops::kv_nvfp4_row_bytes(nkv, hd));
  std::vector<float> inv(static_cast<size_t>(nkv));
  flyx::ops::kv_nvfp4_pack(xf.data(), nkv, hd, packed.data(), inv.data());
  flyx::ops::kv_nvfp4_unpack(packed.data(), inv.data(), nkv, hd, row_vals);
}

// The K and V rows (width values a position) of the positions a row selected (index_positions), in their order.
void gather_rows(const Vec& KC, const Vec& VC, const std::vector<int>& selected, int width, Vec* k, Vec* v) {
  k->clear();
  v->clear();
  k->reserve(selected.size() * width);
  v->reserve(selected.size() * width);
  for (int i : selected) {
    auto at = size_t(i) * width;
    k->insert(k->end(), KC.data() + at, KC.data() + at + width);
    v->insert(v->end(), VC.data() + at, VC.data() + at + width);
  }
}

void attn_mixer(RefSeq* s, const flyx_attn_block& B, int block_idx = -1) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, R = s->rows;
  const int qw = (B.gate ? 2 : 1) * nh * hd;  // the q projection's rows: q, and the gate's with an output gate
  const flyx_activation_capture* cap = block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Vec h(size_t(R) * H), qg(size_t(R) * qw), k(size_t(R) * nkv * hd), v(size_t(R) * nkv * hd);
  if (B.body_only) h = s->x;
  else for (int r = 0; r < R; ++r) norm(M, B.norm, &s->x[size_t(r) * H], H, &h[size_t(r) * H]);
  if (B.gate == FLYX_GATE_SEPARATE) {
    const int q = nh * hd;
    Vec qs(size_t(R) * q), gs(size_t(R) * q);
    lin(M, B.q, h.data(), R, H, q, qs.data(), R);
    lin(M, B.gate_w, h.data(), R, H, q, gs.data(), R);
    lora(M, B.lora[FLYX_LIN_Q], h.data(), R, H, q, qs.data());
    lora(M, B.gate_lora, h.data(), R, H, q, gs.data());
    for (int r = 0; r < R; ++r) {
      std::copy_n(&qs[size_t(r) * q], q, qg.data() + size_t(r) * 2 * q);
      std::copy_n(&gs[size_t(r) * q], q, qg.data() + size_t(r) * 2 * q + q);
    }
  } else {
    q_proj(M, B, h.data(), R, qg.data(), R);
    lora(M, B.lora[FLYX_LIN_Q], h.data(), R, H, qw, qg.data());  // q's and the gate's rows, the weight's layout (open)
  }
  if (!B.kv_shared) lin(M, B.k, h.data(), R, H, nkv * hd, k.data(), R);
  if (!B.kv_shared && !B.v_from_k) lin(M, B.v, h.data(), R, H, nkv * hd, v.data(), R);
  lora(M, B.lora[FLYX_LIN_K], h.data(), R, H, nkv * hd, k.data());
  if (B.v_from_k) {  // v is k's projection, before k's norm and rotary (Gemma 4's attention_k_eq_v)
    if (B.v >= 0 || B.lora[FLYX_LIN_V].rank || B.v_b >= 0) throw std::runtime_error("v from k beside a v weight");
    v = k;
  }
  lora(M, B.lora[FLYX_LIN_V], h.data(), R, H, nkv * hd, v.data());
  if (B.q_b >= 0 && B.gate) throw std::runtime_error("q biases on a gated attention block");
  for (auto [bw, y, n] : {std::tuple{B.q_b, &qg, nh * hd}, {B.k_b, &k, nkv * hd}, {B.v_b, &v, nkv * hd}})
    if (bw >= 0) {
      const Vec& b = M->vec(bw);
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < n; ++c) (*y)[size_t(r) * n + c] += b[size_t(c)];
    }
  if (cap) {
    const bool interleaved = B.rope_kind == FLYX_ROPE_INTERLEAVED;
    const int perm_dim = B.rot_dim > 0 ? B.rot_dim : hd;
    Vec q_un(size_t(nh) * hd), g_un(B.gate ? size_t(nh) * hd : 0), k_un(size_t(nkv) * hd);
    for (int r = 0; r < R; ++r) {
      const int cslot = capture_slot(cap, s->start + r);
      if (cslot < 0) continue;
      const double* hr = &h[size_t(r) * H];
      capture_write(cap, block_idx, FLYX_PROJ_ATTN_Q, false, cslot, hr, H);
      if (!B.kv_shared) capture_write(cap, block_idx, FLYX_PROJ_ATTN_K, false, cslot, hr, H);
      if (!B.kv_shared && !B.v_from_k) capture_write(cap, block_idx, FLYX_PROJ_ATTN_V, false, cslot, hr, H);
      if (B.gate) capture_write(cap, block_idx, FLYX_PROJ_ATTN_GATE, false, cslot, hr, H);

      for (int hh = 0; hh < nh; ++hh) {
        const double* qsrc = &qg[size_t(r) * qw + q_at(B, hh)];
        for (int d = 0; d < hd; ++d) {
          const int sd = interleaved ? flyx::ops::rope_halves_source(d, perm_dim) : d;
          q_un[size_t(hh) * hd + d] = qsrc[sd];
        }
      }
      capture_write(cap, block_idx, FLYX_PROJ_ATTN_Q, true, cslot, q_un.data(), nh * hd);
      if (B.gate) {
        for (int hh = 0; hh < nh; ++hh)
          std::copy_n(&qg[size_t(r) * qw + gate_at(B, hh)], hd, &g_un[size_t(hh) * hd]);
        capture_write(cap, block_idx, FLYX_PROJ_ATTN_GATE, true, cslot, g_un.data(), nh * hd);
      }
      if (!B.kv_shared) {
        for (int hh = 0; hh < nkv; ++hh) {
          const double* ksrc = &k[(size_t(r) * nkv + hh) * hd];
          for (int d = 0; d < hd; ++d) {
            const int sd = interleaved ? flyx::ops::rope_halves_source(d, perm_dim) : d;
            k_un[size_t(hh) * hd + d] = ksrc[sd];
          }
        }
        capture_write(cap, block_idx, FLYX_PROJ_ATTN_K, true, cslot, k_un.data(), nkv * hd);
        if (!B.v_from_k)
          capture_write(cap, block_idx, FLYX_PROJ_ATTN_V, true, cslot, &v[size_t(r) * nkv * hd], nkv * hd);
      }
    }
  }
  if (B.v_norm)  // each head's v RMS-normed without a weight, at k_norm's eps
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < nkv; ++j) {
        double* vh = &v[(size_t(r) * nkv + j) * hd];
        flyx::ops::rmsnorm(vh, nullptr, hd, B.k_norm.eps, 0.0, vh);
      }
  const double scale = B.scale > 0.f ? double(B.scale) : 1.0 / std::sqrt(double(hd));
  const double* sinks = B.sinks >= 0 ? M->vec(B.sinks).data() : nullptr;
  Vec& KC = s->K[size_t(B.kv)][0];
  Vec& VC = s->V[size_t(B.kv)][0];
  Vec tmp(hd);
  for (int r = 0; r < R && !B.kv_shared; ++r) {  // another block's K/V: that one writes it
    int pos = s->start + r;
    const int32_t* p3 = s->pos_3d ? s->pos_3d + size_t(r) * 3 : nullptr;
    const int rope_pos = pos + (has_mrope(B) ? s->rope_delta : 0);
    for (int j = 0; j < nkv; ++j) {
      prep_head(M, B, B.k_norm, &k[(size_t(r) * nkv + j) * hd], rope_pos, tmp.data(), p3);
      std::copy(tmp.begin(), tmp.end(), &KC[(size_t(pos) * nkv + j) * hd]);
      std::copy(&v[(size_t(r) * nkv + j) * hd], &v[(size_t(r) * nkv + j) * hd] + hd, &VC[(size_t(pos) * nkv + j) * hd]);
    }
    if (M->kv_format == flyx::kv_storage::KvFormat::nvfp4 && B.window == 0 &&
        M->states[size_t(B.kv)].layers == 1 && hd <= 256 && hd % 16 == 0) {
      round_kv_nvfp4(nkv, hd, &KC[size_t(pos) * nkv * hd]);
      round_kv_nvfp4(nkv, hd, &VC[size_t(pos) * nkv * hd]);
    }
  }
  Vec o(size_t(nh) * hd), y(H), q(hd);
  for (int r = 0; r < R; ++r) {
    int pos = s->start + r;
    const int cslot = cap ? capture_slot(cap, pos) : -1;
    const int32_t* p3 = s->pos_3d ? s->pos_3d + size_t(r) * 3 : nullptr;
    const int rope_pos = pos + (has_mrope(B) ? s->rope_delta : 0);
    Vec selected_k, selected_v;
    const auto selected = B.has_indexer ? index_positions(s, B, h.data() + size_t(r) * H, pos, p3) : std::vector<int>{};
    gather_rows(KC, VC, selected, nkv * hd, &selected_k, &selected_v);
    for (int hh = 0; hh < nh; ++hh) {
      prep_head(M, B, B.q_norm, &qg[size_t(r) * qw + q_at(B, hh)], rope_pos, q.data(), p3);
      const int from = B.window > 0 ? std::max(0, pos + 1 - B.window) : 0;  // a sliding window's first position
      if (!selected.empty())
        attend(q.data(), selected_k.data(), selected_v.data(), int(selected.size()), nkv, hd, hh / (nh / nkv), scale,
               &o[size_t(hh) * hd]);
      else if (sinks)
        attend_range_sink(q.data(), KC.data(), VC.data(), from, pos + 1, nkv, hd, hh / (nh / nkv), scale, sinks[hh],
                          &o[size_t(hh) * hd]);
      else
        attend_range(q.data(), KC.data(), VC.data(), from, pos + 1, nkv, hd, hh / (nh / nkv), scale,
                     &o[size_t(hh) * hd]);
    }
    if (B.gate)
      for (int hh = 0; hh < nh; ++hh) {
        const double* gate = &qg[size_t(r) * qw + gate_at(B, hh)];
        for (int i = 0; i < hd; ++i) o[size_t(hh) * hd + i] *= sigmoid(gate[i]);
      }
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_ATTN_O, false, cslot, o.data(), nh * hd);
    lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), R);
    lora(M, B.lora[FLYX_LIN_O], o.data(), 1, nh * hd, H, y.data());
    if (B.o_b >= 0)
      for (int c = 0; c < H; ++c) y[c] += M->vec(B.o_b)[size_t(c)];
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_ATTN_O, true, cslot, y.data(), H);
    if (B.has_post_norm) norm(M, B.post_norm, y.data(), H, y.data());
    for (int c = 0; c < H; ++c) {
      auto& dst = s->x[size_t(r) * H + c];
      dst = B.body_only ? y[c] : residual_add(M, R, dst, y[c]);
    }
  }
}

// An MLP block's output y for one row x, before anything adds it: post_norm(down(act(gate(h)) * up(h))), h = norm(x),
// each linear with its adapter; the engine's GEMMs take gemm_rows rows at once.  RELU2 (NemoChonk's) has no gate:
// down(relu2(up(h))), with neither adapters nor the ABI 91 stages (refused at open).
void mlp_out(const RefModel* M, const flyx_mlp_block& F, const double* x, int gemm_rows, double* y,
             const flyx_activation_capture* cap = nullptr, int block_idx = -1, int cslot = -1) {
  const int H = F.hidden, I = F.inter;
  Vec h(H), g(I), u(I);
  if (F.body_only) std::copy_n(x, H, h.data());  // a hyper-connection's body: its input is mixed already
  else norm(M, F.norm, x, H, h.data());
  if (F.act == FLYX_MOE_RELU2) {
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, false, cslot, h.data(), H);
    lin(M, F.up, h.data(), 1, H, I, u.data(), gemm_rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, true, cslot, u.data(), I);
    for (int i = 0; i < I; ++i) u[i] = flyx::ops::relu2(u[i], F.act_limit);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, false, cslot, u.data(), I);
    lin(M, F.down, u.data(), 1, I, H, y, gemm_rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, true, cslot, y, H);
    return;
  }
  if (cslot >= 0) {
    capture_write(cap, block_idx, FLYX_PROJ_MLP_GATE, false, cslot, h.data(), H);
    capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, false, cslot, h.data(), H);
  }
  lin(M, F.gate, h.data(), 1, H, I, g.data(), gemm_rows);
  lin(M, F.up, h.data(), 1, H, I, u.data(), gemm_rows);
  lora(M, F.lora[0], h.data(), 1, H, I, g.data());
  lora(M, F.lora[1], h.data(), 1, H, I, u.data());
  if (cslot >= 0) {
    capture_write(cap, block_idx, FLYX_PROJ_MLP_GATE, true, cslot, g.data(), I);
    capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, true, cslot, u.data(), I);
  }
  for (int i = 0; i < I; ++i) g[i] = flyx::ops::glu_act(F.act, g[i]) * u[i];
  // NVFP4 inputs in a pass: the engine's gate|up GEMM leaves its activated rows in bf16 (as vLLM's and SGLang's)
  if (gemm_rows > FLYX_MAX_ROWS && M->a4.count(M->w(F.down)))
    for (int i = 0; i < I; ++i) g[i] = flyx::ops::round_bf16(g[i]);
  if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, false, cslot, g.data(), I);
  lin(M, F.down, g.data(), 1, I, H, y, gemm_rows);
  lora(M, F.lora[2], g.data(), 1, I, H, y);
  if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, true, cslot, y, H);
  if (F.has_post_norm) norm(M, F.post_norm, y, H, y);
}

// x += mlp_out(x) for R rows of x (a body, body_only: x = mlp_out(x)); then, with a per-layer stage, x +=
// per_layer_norm(per_layer_proj(act(per_layer_gate(x)) * pli)) (pli: R rows of the pass's per-layer inputs); then
// x *= out_scale where the block has one.
void mlp(const RefModel* M, const flyx_mlp_block& B, double* x, int R, const Vec* pli = nullptr,
         const flyx_activation_capture* cap = nullptr, int block_idx = -1, int start_pos = 0) {
  const int H = B.hidden;
  const flyx_activation_capture* blk_cap = block_has_capture(cap, block_idx) ? cap : nullptr;
  Vec y(H);
  int P = 0, W = 0;
  if (B.has_per_layer) {
    const auto& q = M->block(B.per_layer_input).per_layer_input;
    P = q.dim;
    W = q.layers * q.dim;
    if (!pli || pli->size() < size_t(R) * size_t(W) || B.per_layer_index < 0 || B.per_layer_index >= q.layers)
      throw std::runtime_error("an MLP block's per-layer stage without the pass's per-layer inputs");
  }
  Vec pg(static_cast<size_t>(P));
  for (int r = 0; r < R; ++r) {
    const int cslot = blk_cap ? capture_slot(blk_cap, start_pos + r) : -1;
    double* xr = &x[size_t(r) * H];
    mlp_out(M, B, xr, R, y.data(), blk_cap, block_idx, cslot);
    for (int c = 0; c < H; ++c) xr[c] = B.body_only ? y[c] : residual_add(M, R, xr[c], y[c]);
    if (B.has_per_layer) {
      const double* pr = &(*pli)[size_t(r) * size_t(W) + size_t(B.per_layer_index) * size_t(P)];
      lin(M, B.per_layer_gate, xr, 1, H, P, pg.data(), R);
      for (int k = 0; k < P; ++k) pg[size_t(k)] = flyx::ops::per_layer_gate(B.act, pg[size_t(k)], pr[k]);
      lin(M, B.per_layer_proj, pg.data(), 1, P, H, y.data(), R);
      norm(M, B.per_layer_norm, y.data(), H, y.data());
      for (int c = 0; c < H; ++c) xr[c] = residual_add(M, R, xr[c], y[c]);
    }
    if (B.has_out_scale) {
      const double sc = M->vec(B.out_scale)[0];
      for (int c = 0; c < H; ++c) xr[c] = residual_add(M, R, xr[c] * sc, 0.0);
    }
  }
}

// Depth-wise attention over `bank` blocks plus `cur` (each [R, H]) for `nq` queries [nq, H]; out is [R, nq, H].
void mix_bank(const std::vector<Vec>& bank, const Vec& cur, const double* queries, int nq, int R, int H, Vec* out) {
  Vec res(size_t(R) * size_t(nq) * size_t(H), 0.0);
  const int nb = int(bank.size());
  std::vector<const double*> ptrs(static_cast<size_t>(nb));
  for (int r = 0; r < R; ++r) {
    for (int b = 0; b < nb; ++b) ptrs[size_t(b)] = bank[size_t(b)].data() + size_t(r) * size_t(H);
    attn_res_mix(ptrs.data(), nb, cur.data() + size_t(r) * size_t(H), queries, nq, H,
                 res.data() + size_t(r) * size_t(nq) * size_t(H));
  }
  *out = std::move(res);
}

// Run one causal shortconv slice inside FLYX_STATE_SHORTCONV state L at channel offset `off` (length `len`).
// In prefill (!verify), advances sl.sc[L] in place; in a round (verify), records inputs in sl.sc_in[L].
void run_shortconv_slice(RefSeq* s, int L, int off, int len, int conv, int n_heads, const double* in, int w_idx,
                         const double* dyn, bool verify, Vec* out) {
  const int R = s->rows;
  const int C_tot = s->m->states[size_t(L)].channels;
  const int hist = conv - 1;
  Slot& sl = s->slot[cur_slot(s)];
  Vec sub_st(size_t(hist) * size_t(len), 0.0);
  for (int k = 0; k < hist; ++k)
    std::copy_n(sl.sc[size_t(L)].data() + size_t(k) * size_t(C_tot) + size_t(off), len,
                sub_st.data() + size_t(k) * size_t(len));
  const Vec& w = s->m->vec(w_idx);
  out->assign(size_t(R) * size_t(len), 0.0);
  shortconv(in, w.data(), dyn, sub_st.data(), R, len, conv, n_heads, out->data());
  if (!verify) {
    for (int k = 0; k < hist; ++k)
      std::copy_n(sub_st.data() + size_t(k) * size_t(len), len,
                  sl.sc[size_t(L)].data() + size_t(k) * size_t(C_tot) + size_t(off));
  } else {
    for (int r = 0; r < R; ++r)
      std::copy_n(in + size_t(r) * size_t(len), len,
                  sl.sc_in[size_t(L)].data() + size_t(r) * size_t(C_tot) + size_t(off));
  }
}

void rel_attn_mixer(RefSeq* s, const flyx_rel_attn_block& B, bool verify) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, R = s->rows;
  const int q_dim = nh * hd, kv_dim = nkv * hd, dr = B.d_rel;
  const bool is_swa = B.window > 0;
  const int Lsc = B.sconv;
  if (verify) {
    Slot& sl = s->slot[cur_slot(s)];
    sl.sc_in[size_t(Lsc)].assign(size_t(R) * size_t(M->states[size_t(Lsc)].channels), 0.0);
  }
  const Vec inpSA = s->x;
  if (B.loop_msg_query >= 0) {
    const Vec& mq = M->vec(B.loop_msg_query);
    mix_bank(s->loop_bank, s->loop_bank_out, mq.data(), 4, R, H, &s->loop_msg);
  }
  Vec inputs[3] = {inpSA, inpSA, inpSA};
  if (B.res_query >= 0) {
    const Vec& rq = M->vec(B.res_query);
    const int nq = is_swa ? 1 : 3;
    Vec mixed;
    mix_bank(s->res_bank, inpSA, rq.data(), nq, R, H, &mixed);
    if (is_swa) {
      inputs[0] = inputs[1] = inputs[2] = std::move(mixed);
    } else {
      for (int j = 0; j < 3; ++j) {
        inputs[j].resize(size_t(R) * size_t(H));
        for (int r = 0; r < R; ++r)
          std::copy_n(mixed.data() + (size_t(r) * 3 + size_t(j)) * size_t(H), H,
                      inputs[j].data() + size_t(r) * size_t(H));
      }
    }
  }
  if (B.loop_rank > 0) {
    Vec msg_j(size_t(R) * size_t(H)), out_j(size_t(R) * size_t(H));
    for (int j = 0; j < 3; ++j) {
      for (int r = 0; r < R; ++r)
        std::copy_n(s->loop_msg.data() + (size_t(r) * 4 + size_t(j)) * size_t(H), H,
                    msg_j.data() + size_t(r) * size_t(H));
      loop_control(inputs[j].data(), msg_j.data(), R, H, B.loop_rank, M->w(B.loop_ctrl_down[j]),
                   M->w(B.loop_ctrl_gain[j]), M->w(B.loop_ctrl_forget[j]), out_j.data());
      inputs[j] = out_j;
    }
  }
  const flyx_norm in_norms[3] = {B.q_norm_in, B.k_norm_in, B.v_norm_in};
  for (int j = 0; j < 3; ++j)
    for (int r = 0; r < R; ++r)
      norm(M, in_norms[j], inputs[j].data() + size_t(r) * size_t(H), H, inputs[j].data() + size_t(r) * size_t(H));

  Vec q(size_t(R) * size_t(q_dim)), k_raw(size_t(R) * size_t(kv_dim)), v_raw(size_t(R) * size_t(kv_dim));
  Vec rel_q(size_t(R) * size_t(nh) * size_t(dr)), sink(size_t(R) * size_t(nh)), gate(size_t(R) * size_t(q_dim));
  lin(M, B.q, inputs[0].data(), R, H, q_dim, q.data(), R);
  lin(M, B.k, inputs[1].data(), R, H, kv_dim, k_raw.data(), R);
  lin(M, B.v, inputs[2].data(), R, H, kv_dim, v_raw.data(), R);
  lin(M, B.rel, inputs[0].data(), R, H, nh * dr, rel_q.data(), R);
  lin(M, B.sink_proj, inputs[0].data(), R, H, nh, sink.data(), R);
  lin(M, B.gate, inputs[0].data(), R, H, q_dim, gate.data(), R);
  // Its adapters (ABI 92) on the rows each linear reads: q, rel and gate the q input's, k and v their own.
  lora(M, B.lora[FLYX_REL_LIN_Q], inputs[0].data(), R, H, q_dim, q.data());
  lora(M, B.lora[FLYX_REL_LIN_K], inputs[1].data(), R, H, kv_dim, k_raw.data());
  lora(M, B.lora[FLYX_REL_LIN_V], inputs[2].data(), R, H, kv_dim, v_raw.data());
  lora(M, B.lora[FLYX_REL_LIN_REL], inputs[0].data(), R, H, nh * dr, rel_q.data());
  lora(M, B.lora[FLYX_REL_LIN_GATE], inputs[0].data(), R, H, q_dim, gate.data());

  Vec k_dyn, v_dyn;
  if (B.k_conv_proj >= 0) {
    k_dyn.assign(size_t(R) * size_t(nkv) * size_t(B.conv), 0.0);
    v_dyn.assign(size_t(R) * size_t(nkv) * size_t(B.conv), 0.0);
    lin(M, B.k_conv_proj, inputs[1].data(), R, H, nkv * B.conv, k_dyn.data(), R);
    lin(M, B.v_conv_proj, inputs[2].data(), R, H, nkv * B.conv, v_dyn.data(), R);
  }
  Vec k_conv, v_conv;
  run_shortconv_slice(s, Lsc, 0, kv_dim, B.conv, nkv, k_raw.data(), B.k_conv,
                      k_dyn.empty() ? nullptr : k_dyn.data(), verify, &k_conv);
  run_shortconv_slice(s, Lsc, kv_dim, kv_dim, B.conv, nkv, v_raw.data(), B.v_conv,
                      v_dyn.empty() ? nullptr : v_dyn.data(), verify, &v_conv);

  const Vec& q_clip_w = M->vec(B.q_clip_w);
  const Vec& rel_clip_w = M->vec(B.rel_clip_w);
  const Vec& rel_bias = M->vec(B.rel_bias);
  Vec& KC = s->K[size_t(B.kv)][0];
  Vec& VC = s->V[size_t(B.kv)][0];
  Vec tmp_q(static_cast<size_t>(hd)), tmp_r(static_cast<size_t>(dr));
  for (int r = 0; r < R; ++r) {
    const int pos = s->start + r;
    const double tau = is_swa ? 1.0 : log_pos_scale(pos, B.log_scale_floor, B.log_scale_alpha);
    for (int hh = 0; hh < nh; ++hh) {
      double* qp = &q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)];
      l2_clip(qp, &q_clip_w[size_t(hh) * size_t(hd)], hd, B.qk_clip, tmp_q.data());
      for (int i = 0; i < hd; ++i) qp[i] = tmp_q[size_t(i)] * tau;
      double* rp = &rel_q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(dr)];
      l2_clip(rp, &rel_clip_w[size_t(hh) * size_t(dr)], dr, B.rel_clip, tmp_r.data());
      for (int i = 0; i < dr; ++i) rp[i] = tmp_r[size_t(i)] * tau;
    }
    for (int kh = 0; kh < nkv; ++kh) {
      l2_clip(&k_conv[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], nullptr, hd, B.qk_clip,
              &KC[(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
      rmsnorm(&v_conv[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], nullptr, hd, B.eps, 0.0,
              &VC[(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
    }
  }
  Vec o(size_t(R) * size_t(q_dim), 0.0);
  const double scale = 1.0 / std::sqrt(double(hd));
  for (int r = 0; r < R; ++r) {
    const int pos = s->start + r;
    for (int hh = 0; hh < nh; ++hh) {
      attend_rel(&q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)],
                 &rel_q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(dr)], KC.data(), VC.data(), rel_bias.data(),
                 sink[size_t(r) * size_t(nh) + size_t(hh)], pos, B.window, nkv, hd, dr, B.rel_extent,
                 hh / (nh / nkv), scale, &o[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)]);
    }
  }
  for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoid(gate[i]);
  Vec ao(size_t(R) * size_t(H));
  lin(M, B.o, o.data(), R, q_dim, H, ao.data(), R);
  lora(M, B.lora[FLYX_REL_LIN_O], o.data(), R, q_dim, H, ao.data());
  Vec attn_out;
  run_shortconv_slice(s, Lsc, 2 * kv_dim, H, B.conv, 0, ao.data(), B.post_conv, nullptr, verify, &attn_out);
  if (B.res_push) {
    s->res_bank.push_back(inpSA);
    s->x = std::move(attn_out);
  } else {
    for (size_t i = 0; i < s->x.size(); ++i) s->x[i] = inpSA[i] + attn_out[i];
  }
}

// Latent experts (latent > 0, NemoChonk's; RELU2's alone, gate_up their up [E, I, L]): z = latent_down(r), expert e
// down_e(relu2(up_e(z))) of width L, their outputs summed with the routing's weights w in rank order, and
// latent_up(latent_norm(the sum)) into dst.  (No biases, adapters or shared expert beside them: open refuses those.)
void latent_experts(const RefModel* M, const flyx_moe_block& B, const double* r, const int32_t* eidx, const double* w,
                    double* dst, int gemm_rows) {
  const int H = B.hidden, I = B.inter, L = B.latent;
  Vec z(static_cast<size_t>(L)), t(static_cast<size_t>(I)), o(static_cast<size_t>(L)),
      sum(static_cast<size_t>(L), 0.0);
  lin(M, B.latent_down, r, 1, H, L, z.data(), gemm_rows);
  for (int k = 0; k < B.top_k; ++k) {
    lin_expert(M, B.gate_up, eidx[k], z.data(), L, I, t.data(), gemm_rows);
    for (double& v : t) v = flyx::ops::relu2(v, B.act_limit);
    lin_expert(M, B.down, eidx[k], t.data(), I, L, o.data(), gemm_rows);
    for (int c = 0; c < L; ++c) sum[size_t(c)] += w[k] * o[size_t(c)];
  }
  norm(M, B.latent_norm, sum.data(), L, sum.data());
  lin(M, B.latent_up, sum.data(), 1, L, H, dst, gemm_rows);
}

// One row of an MoE block: its routed experts' sum (and its shared expert's) on hr, the row's normed input, into dst.
// The router reads hr, or (has_router_norm, Gemma 4's) its own input from xr, the block's input row, or
// (routed_from_side, NemoChonk's) the row's side rows `side`, which latent experts' latent_down reads too.  Gateless
// experts (RELU2) read their up alone from gate_up, and so does the shared expert beside them.
void moe_row(const RefModel* M, const flyx_moe_block& B, const double* xr, const double* hr, double* dst,
             int gemm_rows, const double* side = nullptr) {
  const int H = B.hidden, I = B.inter, E = B.n_experts, K = B.top_k;
  const bool gateless = B.act == FLYX_MOE_RELU2;
  if ((B.gate_up >= 0) == (B.gate >= 0) || (B.gate >= 0) != (B.up >= 0))
    throw std::runtime_error("an MoE block names its gate and up fused or apart, one way");
  if (gateless && (B.gate_up < 0 || B.gate_b >= 0 || B.up_b >= 0 || B.down_b >= 0 || B.lora[0].rank > 0 ||
                   B.lora[1].rank > 0 || B.lora[2].rank > 0 || (B.has_shared && B.shared_gate >= 0)))
    throw std::runtime_error("an MoE block of gateless experts with a gate, biases or adapters");
  if (B.act == FLYX_MOE_SITU ? !(B.situ_beta > 0.f)
                              : B.act != FLYX_MOE_SWIGLU && B.act != FLYX_MOE_SWIGLU_OAI &&
                                    B.act != FLYX_MOE_GELU_TANH && !gateless)
    throw std::runtime_error("an MoE block's activation out of range");
  const double* r_in = B.routed_from_side ? side : hr;  // what the router and latent_down read
  Vec r_logits(static_cast<size_t>(E));
  if (B.has_router_norm) {  // the router's own input: router_norm(x) * router_in * router_mul (Gemma 4's)
    Vec ri(static_cast<size_t>(H));
    const double* w = B.router_norm.w >= 0 ? M->vec(B.router_norm.w).data() : nullptr;
    const double* in = B.router_in >= 0 ? M->vec(B.router_in).data() : nullptr;
    const double mul = B.router_mul != 0.f ? double(B.router_mul) : 1.0;
    flyx::ops::rmsnorm(xr, w, H, B.router_norm.eps, B.router_norm.offset, ri.data());
    for (int c = 0; c < H; ++c) ri[size_t(c)] *= (in ? in[c] : 1.0) * mul;
    lin(M, B.router, ri.data(), 1, H, E, r_logits.data(), gemm_rows);
  } else {
    lin(M, B.router, r_in, 1, H, E, r_logits.data(), gemm_rows);
  }
  if (B.router_logit_b >= 0)
    for (int e = 0; e < E; ++e) r_logits[size_t(e)] += M->vec(B.router_logit_b)[size_t(e)];
  const double* r_bias = B.router_bias >= 0 ? M->vec(B.router_bias).data() : nullptr;
  // an expert's bias row (b [E, n]), none where the block names none
  auto bias = [&](int bw, int e, int n) { return bw >= 0 ? M->vec(bw).data() + size_t(e) * size_t(n) : nullptr; };
  std::vector<int32_t> eidx(static_cast<size_t>(K));
  Vec ew(static_cast<size_t>(K)), gu(static_cast<size_t>(2 * I)), act(static_cast<size_t>(I)),
      down_out(static_cast<size_t>(H));
  const double* expert_scale = B.has_expert_scale ? M->vec(B.expert_scale).data() : nullptr;
  moe_route(r_logits.data(), r_bias, E, K, B.gating != 0, B.norm_weights != 0, B.norm_eps, B.route_scale, eidx.data(),
            ew.data(), expert_scale, B.router_bias_on_logits != 0);
  if (B.latent > 0) return latent_experts(M, B, r_in, eidx.data(), ew.data(), dst, gemm_rows);
  std::fill_n(dst, H, 0.0);
  // The routed experts' adapters (ABI 92): gate's and up's first products, one a row (their a every expert's), and
  // down's weighted first product, summed over the row's experts.
  const flyx_lora& lg = B.lora[0];
  const flyx_lora& lu = B.lora[1];
  const flyx_lora& ld = B.lora[2];
  auto f64 = [&](int w) { return static_cast<const double*>(M->w(w)->data); };
  Vec u_gate(size_t(std::max(lg.rank, 0))), u_up(size_t(std::max(lu.rank, 0))), v_down(size_t(std::max(ld.rank, 0)));
  if (lg.rank > 0) linear(hr, 1, H, M->w(lg.a), lg.rank, u_gate.data());
  if (lu.rank > 0) linear(hr, 1, H, M->w(lu.a), lu.rank, u_up.data());
  for (int k = 0; k < K; ++k) {
    const int e = eidx[size_t(k)];
    if (gateless) {
      lin_expert(M, B.gate_up, e, hr, H, I, gu.data() + I, gemm_rows);
    } else if (B.gate_up >= 0) {
      lin_expert(M, B.gate_up, e, hr, H, 2 * I, gu.data(), gemm_rows);
    } else {
      lin_expert(M, B.gate, e, hr, H, I, gu.data(), gemm_rows);
      lin_expert(M, B.up, e, hr, H, I, gu.data() + I, gemm_rows);
    }
    if (lg.rank > 0) moe_lora_gate_up(u_gate.data(), lg.rank, lg.scale, f64(lg.b), e, I, gu.data());
    if (lu.rank > 0) moe_lora_gate_up(u_up.data(), lu.rank, lu.scale, f64(lu.b), e, I, gu.data() + I);
    for (auto [b, off] : {std::pair{bias(B.gate_b, e, I), 0}, {bias(B.up_b, e, I), I}})
      if (b)
        for (int i = 0; i < I; ++i) gu[size_t(off + i)] += b[i];
    for (int i = 0; i < I; ++i) {
      const double g = gu[size_t(i)], u = gu[size_t(I + i)];
      act[size_t(i)] = B.act == FLYX_MOE_SITU         ? situ(g, u, B.situ_beta, B.situ_linear_beta)
                       : B.act == FLYX_MOE_SWIGLU_OAI ? swiglu_oai(g, u, B.act_alpha, B.act_limit)
                       : B.act == FLYX_MOE_GELU_TANH  ? flyx::ops::gelu_tanh(g) * u
                       : gateless                     ? flyx::ops::relu2(u, B.act_limit)
                                                      : silu(g) * u;
    }
    lin_expert(M, B.down, e, act.data(), I, H, down_out.data(), gemm_rows);
    if (const double* b = bias(B.down_b, e, H))
      for (int c = 0; c < H; ++c) down_out[size_t(c)] += b[c];
    const double w = ew[size_t(k)];
    for (int c = 0; c < H; ++c) dst[c] += w * down_out[size_t(c)];
    if (ld.rank > 0) moe_lora_down(act.data(), I, f64(ld.a), e, w, ld.rank, v_down.data());
  }
  if (ld.rank > 0) moe_lora_down_out(v_down.data(), ld.rank, ld.scale, f64(ld.b), H, dst);
  if (B.has_shared) {
    Vec gate(static_cast<size_t>(B.shared_inter)), up(static_cast<size_t>(B.shared_inter));
    if (!gateless) lin(M, B.shared_gate, hr, 1, H, B.shared_inter, gate.data(), gemm_rows);
    lin(M, B.shared_up, hr, 1, H, B.shared_inter, up.data(), gemm_rows);
    for (int i = 0; i < B.shared_inter; ++i)
      gate[i] = gateless ? flyx::ops::relu2(up[i], B.act_limit) : silu(gate[i]) * up[i];
    lin(M, B.shared_down, gate.data(), 1, B.shared_inter, H, down_out.data(), gemm_rows);
    double weight = 1.0;
    if (B.shared_router >= 0) {
      const auto& router = M->vec(B.shared_router);
      weight = sigmoid(std::inner_product(router.begin(), router.end(), hr, 0.0));
    }
    for (int c = 0; c < H; ++c) dst[c] += weight * down_out[c];
  }
}

void moe_ffn(RefSeq* s, const flyx_moe_block& B, bool verify) {
  const auto* M = s->m;
  const int H = B.hidden, R = s->rows;
  const Vec ffn_inp = s->x;
  Vec cur = ffn_inp;
  if (B.res_query >= 0) {
    const Vec& rq = M->vec(B.res_query);
    mix_bank(s->res_bank, cur, rq.data(), 1, R, H, &cur);
  }
  if (B.loop_rank > 0) {
    Vec msg(size_t(R) * size_t(H)), out_c(size_t(R) * size_t(H));
    for (int r = 0; r < R; ++r)
      std::copy_n(s->loop_msg.data() + (size_t(r) * 4 + 3) * size_t(H), H, msg.data() + size_t(r) * size_t(H));
    loop_control(cur.data(), msg.data(), R, H, B.loop_rank, M->w(B.loop_ctrl_down), M->w(B.loop_ctrl_gain),
                 M->w(B.loop_ctrl_forget), out_c.data());
    cur = std::move(out_c);
  }
  Vec h(size_t(R) * size_t(H));
  if (B.body_only) h = cur;
  else for (int r = 0; r < R; ++r)
    norm(M, B.norm, cur.data() + size_t(r) * size_t(H), H, h.data() + size_t(r) * size_t(H));

  // routed_from_side: the router and latent_down read the pass's side rows, which a block before this one in its
  // layer wrote (an HC READ's has_side; open checks that one does)
  Vec moe_raw(size_t(R) * size_t(H), 0.0);
  for (int r = 0; r < R; ++r)
    moe_row(M, B, &cur[size_t(r) * size_t(H)], &h[size_t(r) * size_t(H)], &moe_raw[size_t(r) * size_t(H)], R,
            B.routed_from_side ? &s->side[size_t(r) * size_t(H)] : nullptr);
  Vec moe_out;
  if (B.post_conv >= 0) {
    run_shortconv_slice(s, B.sconv, B.sconv_offset, H, B.conv, 0, moe_raw.data(), B.post_conv, nullptr, verify,
                        &moe_out);
  } else {
    moe_out = std::move(moe_raw);
  }
  if (B.has_post_norm)
    for (int r = 0; r < R; ++r) norm(M, B.post_norm, &moe_out[size_t(r) * H], H, &moe_out[size_t(r) * H]);
  if (B.has_mlp) {  // the MLP beside the experts (checked at open), on the same rows: its output added to theirs
    Vec y(H);
    for (int r = 0; r < R; ++r) {
      mlp_out(M, M->block(B.mlp).mlp, cur.data() + size_t(r) * size_t(H), R, y.data());
      for (int c = 0; c < H; ++c) moe_out[size_t(r) * H + c] += y[size_t(c)];
    }
  }
  if (B.has_out_norm) {  // x = (x + out_norm(the sum)) * out_scale
    const double sc = B.out_scale >= 0 ? M->vec(B.out_scale)[0] : 1.0;
    Vec y(H);
    for (int r = 0; r < R; ++r) {
      norm(M, B.out_norm, &moe_out[size_t(r) * H], H, y.data());
      for (int c = 0; c < H; ++c) s->x[size_t(r) * H + c] = (ffn_inp[size_t(r) * H + c] + y[size_t(c)]) * sc;
    }
    return;
  }
  if (B.body_only) s->x = std::move(moe_out);
  else for (size_t i = 0; i < s->x.size(); ++i) s->x[i] = ffn_inp[i] + moe_out[i];
}

bool penalized(const flyx_gen_params& g) { return g.presence_penalty != 0.f || g.frequency_penalty != 0.f; }

// A token the reply now has (accept, the first token of a reply).
void count_token(RefSeq* s, int32_t t) {
  if (!penalized(s->gen)) return;
  if (s->counts.empty()) s->counts.assign(size_t(s->m->vocab), 0);
  ++s->counts[size_t(t)];
}

// The head's logit scale (ABI 133; 0: 1), then its softcap (ABI 45), in place.
void scale_and_cap(const flyx_head_block& B, double* logits, int V) {
  const double scale = B.logit_scale > 0.f ? double(B.logit_scale) : 1.0;
  for (int v = 0; v < V; ++v) {
    logits[v] *= scale;
    if (B.softcap > 0.f) logits[v] = softcap(logits[v], double(B.softcap));
  }
}

// Keep only recent seq_nos in ring_logprobs so long-lived sessions never accumulate unbounded memory.
void record_ring_logprobs(RefSeq* s, uint64_t seq_no, std::vector<flyx_token_logprob> lps) {
  s->ring_logprobs[seq_no] = std::move(lps);
  constexpr uint64_t kKeep = 16;
  if (s->ring_logprobs.size() > kKeep) {
    for (auto it = s->ring_logprobs.begin(); it != s->ring_logprobs.end();) {
      if (it->first + kKeep <= seq_no) it = s->ring_logprobs.erase(it);
      else ++it;
    }
  }
}

// Evaluate a single post-norm pre-head hidden vector through the output head and sampler.
int32_t head_sample_one(RefSeq* s, const flyx_head_block& B, const double* hn, int dst_row, int64_t sample_pos) {
  const int H = B.hidden, V = B.vocab_out > 0 ? B.vocab_out : B.vocab;
  Vec logits(V);
  lin(s->m, B.w, hn, 1, H, V, logits.data(), 1);
  lora(s->m, B.lora, hn, 1, H, V, logits.data());  // the head's adapter (ABI 92), before the softcap
  scale_and_cap(B, logits.data(), V);
  if (s->head_logits.size() < size_t(dst_row + 1) * V) s->head_logits.resize(size_t(dst_row + 1) * V);
  std::copy(logits.begin(), logits.end(), s->head_logits.begin() + ptrdiff_t(dst_row) * V);
  const double* eval = logits.data();
  Vec pen_logits;
  if (penalized(s->gen)) {
    pen_logits = logits;
    const int n_cnt = std::min(V, int(s->counts.size()));
    for (int v = 0; v < n_cnt; ++v)
      if (s->counts[size_t(v)] > 0)
        pen_logits[size_t(v)] -=
            penalty(double(s->gen.presence_penalty), double(s->gen.frequency_penalty), s->counts[size_t(v)]);
    eval = pen_logits.data();
  }
  const int32_t chosen = sample_token(eval, V, s->gen, sample_pos, s->gen.mask, nullptr);
  if (s->gen.want_logprobs) {
    if (s->row_logprobs.size() <= size_t(dst_row)) s->row_logprobs.resize(size_t(dst_row + 1));
    logprobs_ref(eval, V, chosen, s->gen.top_logprobs, &s->row_logprobs[size_t(dst_row)]);
  }
  return chosen;
}

// round: rows after the first read drafts, which count as the reply for the rows after them.
void head_rows(RefSeq* s, const flyx_head_block& B, int r0, int r1, bool round) {
  const int H = B.hidden, V = B.vocab_out > 0 ? B.vocab_out : B.vocab;
  Vec hn(H), logits(V), pen_logits;
  std::vector<int> counts;
  if (penalized(s->gen)) {
    counts = s->counts;
    counts.resize(size_t(V), 0);
    pen_logits.resize(size_t(V));
  }
  if (s->gen.want_logprobs && int(s->row_logprobs.size()) < r1) s->row_logprobs.resize(size_t(r1));
  for (int r = r0; r < r1; ++r) {
    norm(s->m, B.norm, &s->x[size_t(r) * H], H, hn.data());
    lin(s->m, B.w, hn.data(), 1, H, V, logits.data(), r1 - r0);
    lora(s->m, B.lora, hn.data(), 1, H, V, logits.data());
    scale_and_cap(B, logits.data(), V);
    if (s->head_logits.size() < size_t(r + 1) * V) s->head_logits.resize(size_t(r + 1) * V);
    std::copy(logits.begin(), logits.end(), s->head_logits.begin() + ptrdiff_t(r) * V);
    if (round && r > 0 && !counts.empty()) ++counts[size_t(s->drafts[size_t(r) - 1])];
    const double* eval = logits.data();
    if (!counts.empty()) {
      pen_logits = logits;
      for (int v = 0; v < V; ++v)
        if (counts[size_t(v)] > 0)
          pen_logits[size_t(v)] -=
              penalty(double(s->gen.presence_penalty), double(s->gen.frequency_penalty), counts[size_t(v)]);
      eval = pen_logits.data();
    }
    // The first row the head chooses is the token this call emits first: the mask applies there only.
    s->choice[r] =
        sample_token(eval, V, s->gen, int64_t(s->start) + r + 1, r == r0 ? s->gen.mask : nullptr, nullptr);
    if (s->gen.want_logprobs)
      logprobs_ref(eval, V, s->choice[r], s->gen.top_logprobs, &s->row_logprobs[size_t(r)]);
  }
}

// ---- DFlash2 drafter ----------------------------------------------------------

const flyx_dflash2_layer_block& dlayer(const RefModel* M, const flyx_dflash2_block& d, int j) {
  return M->block(d.first_layer + j).dflash2_layer;
}

// Drafts that replace the drafter's: this launch's (gen.drafts), else the test oracle's.
bool forced_drafts(const RefSeq* s) { return (s->gen.drafts && s->gen.n_drafts > 0) || !s->oracle.empty(); }

int32_t forced_draft(const RefSeq* s, int pos) {
  if (s->gen.drafts && s->gen.n_drafts > 0) {
    const int k = pos - s->gen.drafts_at;
    return k >= 0 && k < s->gen.n_drafts ? s->gen.drafts[k] : 0;
  }
  return pos < static_cast<int>(s->oracle.size()) ? s->oracle[pos] : 0;
}

// A sequential drafter's draft at step `step` of its round (MTP's, EAGLE-4's, Gemma 4's assistant's), from n
// candidates `ids` and their scores, float as the CUDA backend ranks them: their best kMtpCands (the higher score, the
// lower id on ties), the draft as ops::draft_choice takes it over those (the reply's penalties: its counts and this
// round's drafts before it; the sampling and the noise at its position), as the CUDA backend's mtp_choose.  A forced
// draft (forced_drafts) in its place.
int32_t choose_draft(const RefSeq* s, const int32_t* ids, const float* score, int n, int step, int vocab) {
  const int64_t pos = int64_t(s->position) + 1 + step;
  if (forced_drafts(s)) return forced_draft(s, int(pos));
  const int k = std::min(flyx::ops::kMtpCands, n);
  std::vector<int> order(static_cast<size_t>(n));
  for (int c = 0; c < n; ++c) order[size_t(c)] = c;
  // a NaN score below every other (draft_choice skips it), so the order stays a strict weak one
  auto key = [&](int c) { return score[c] != score[c] ? -INFINITY : score[c]; };
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](int a, int b) { return key(a) != key(b) ? key(a) > key(b) : ids[a] < ids[b]; });
  int32_t cand[flyx::ops::kMtpCands];
  int count[flyx::ops::kMtpCands];
  float val[flyx::ops::kMtpCands];
  const bool pen = penalized(s->gen);
  for (int c = 0; c < k; ++c) {
    cand[c] = ids[order[size_t(c)]];
    val[c] = score[order[size_t(c)]];
    count[c] = pen && !s->counts.empty() ? s->counts[size_t(cand[c])] : 0;
    for (int j = 0; pen && j < step; ++j) count[c] += s->drafts[size_t(j)] == cand[c];
  }
  const flyx_gen_params& g = s->gen;
  return flyx::ops::draft_choice(cand, val, pen ? count : nullptr, k, vocab, g.temperature, g.top_p, g.top_k,
                                 g.presence_penalty, g.frequency_penalty, g.seed, pos);
}

// A block drafter's context (DFlash2's, DSpine's; layer: its layer j): fc(the taps) -> hidden_norm -> each layer's k
// (k_norm, rope) and v into its cache at the pass's positions.
template <class Block, class Layer>
void block_context(RefSeq* s, const Block& d, int n_rows, Layer layer) {
  const auto* M = s->m;
  const int H = d.hidden, F = d.n_taps * M->hidden, hd = d.head_dim;
  const int F_row = M->total_taps * M->hidden, F_off = M->dflash_tap_off * M->hidden;
  Vec h(H), hn(H), k(size_t(d.n_kv) * hd), v(k.size()), tmp(hd);
  for (int r = 0; r < n_rows; ++r) {
    int pos = s->start + r;
    lin(M, d.fc, &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)], 1, F, H, h.data(), n_rows);
    norm(M, d.hidden_norm, h.data(), H, hn.data());
    for (int j = 0; j < d.layers; ++j) {
      const auto& l = layer(M, d, j);
      lin(M, l.k, hn.data(), 1, H, d.n_kv * hd, k.data(), n_rows);
      lin(M, l.v, hn.data(), 1, H, d.n_kv * hd, v.data(), n_rows);
      for (int kh = 0; kh < d.n_kv; ++kh) {
        norm(M, l.k_norm, &k[size_t(kh) * hd], hd, tmp.data());
        rope(tmp.data(), pos, d.theta, hd);
        std::copy(tmp.begin(), tmp.end(), &s->K[size_t(d.kv)][size_t(j)][(size_t(pos) * d.n_kv + kh) * hd]);
        std::copy(&v[size_t(kh) * hd], &v[size_t(kh) * hd] + hd,
                  &s->V[size_t(d.kv)][size_t(j)][(size_t(pos) * d.n_kv + kh) * hd]);
      }
    }
  }
}

void draft_conv(const RefModel* M, int proj, int base_w, const Vec& h, int B, int H,
                const flyx_dflash2_block& d, Vec* out, Vec* delta_out) {
  int G = H / d.conv_group, T = d.conv_taps;
  Vec ker(size_t(B) * 2 * T * G);
  lin(M, proj, h.data(), B, H, 2 * T * G, ker.data(), B);
  Vec d0(size_t(B) * T * G);
  delta_out->assign(size_t(B) * T * G, 0);
  for (int r = 0; r < B; ++r)
    for (int i = 0; i < T * G; ++i) {
      d0[size_t(r) * T * G + i] = ker[size_t(r) * 2 * T * G + i];
      (*delta_out)[size_t(r) * T * G + i] = ker[size_t(r) * 2 * T * G + T * G + i];
    }
  const Vec& base = M->vec(base_w);  // [2, T, H]
  out->assign(size_t(B) * H, 0);
  grouped_conv(h.data(), d0.data(), base.data(), B, H, T, d.conv_group, B, out->data());  // the B rows: one block
}

// One layer of a block drafter (DFlash2's, DSpine's) over the block's B rows x, after `ctx` positions of context in
// its cache (dK, dV): attention to them and the block (both ways, within its window; causal: each row its own and
// those before it) and the MLP, DFlash2's token-conditioned convolutions around both where the block has them.
template <class Block, class Layer>
void block_layer(const RefModel* M, const Block& d, const Layer& l, const Vec& dK, const Vec& dV, int ctx, int B,
                 bool causal, Vec& x) {
  const int H = d.hidden, nh = d.n_heads, nkv = d.n_kv, hd = d.head_dim, I = d.inter;
  bool conv = false;
  if constexpr (std::is_same_v<Block, flyx_dflash2_block>) conv = d.conv_taps > 0;
  Vec h(size_t(B) * H), hc, delta, q(size_t(B) * nh * hd), k(size_t(B) * nkv * hd), v(k.size()), tmp(hd);
  // `out` added into x, through the convolution `base` (its second half) where the block has them
  auto add = [&](Vec& out, int base) {
    if constexpr (std::is_same_v<Block, flyx_dflash2_block>) {
      if (conv) {
        Vec fin(size_t(B) * H);
        grouped_conv(out.data(), delta.data(), M->vec(base).data() + size_t(d.conv_taps) * H, B, H, d.conv_taps,
                     d.conv_group, B, fin.data());
        out.swap(fin);
      }
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
  };
  // the rows' inputs to a projection: normed, through the convolution `proj`/`base` where the block has them
  auto inputs = [&](const flyx_norm& n, int proj, int base) {
    for (int r = 0; r < B; ++r) norm(M, n, &x[size_t(r) * H], H, &h[size_t(r) * H]);
    if constexpr (std::is_same_v<Block, flyx_dflash2_block>) {
      if (conv) return draft_conv(M, proj, base, h, B, H, d, &hc, &delta);
    }
    hc = h;
  };
  int attn_proj = -1, attn_base = -1, mlp_proj = -1, mlp_base = -1;
  if constexpr (std::is_same_v<Block, flyx_dflash2_block>)
    attn_proj = l.attn_conv_proj, attn_base = l.attn_conv_base, mlp_proj = l.mlp_conv_proj, mlp_base = l.mlp_conv_base;
  inputs(l.norm, attn_proj, attn_base);
  lin(M, l.q, hc.data(), B, H, nh * hd, q.data(), B);
  lin(M, l.k, hc.data(), B, H, nkv * hd, k.data(), B);
  lin(M, l.v, hc.data(), B, H, nkv * hd, v.data(), B);
  Vec KA(size_t(ctx + B) * nkv * hd), VA(KA.size());
  std::copy(dK.begin(), dK.begin() + size_t(ctx) * nkv * hd, KA.begin());
  std::copy(dV.begin(), dV.begin() + size_t(ctx) * nkv * hd, VA.begin());
  for (int r = 0; r < B; ++r) {
    for (int kh = 0; kh < nkv; ++kh) {
      norm(M, l.k_norm, &k[(size_t(r) * nkv + kh) * hd], hd, tmp.data());
      rope(tmp.data(), ctx + r, d.theta, hd);
      std::copy(tmp.begin(), tmp.end(), &KA[(size_t(ctx + r) * nkv + kh) * hd]);
      std::copy(&v[(size_t(r) * nkv + kh) * hd], &v[(size_t(r) * nkv + kh) * hd] + hd,
                &VA[(size_t(ctx + r) * nkv + kh) * hd]);
    }
  }
  Vec o(size_t(B) * nh * hd);
  for (int r = 0; r < B; ++r) {
    // the keys it sees, a contiguous run: those less than `window` from its position (all without one), both ways
    // or, causal, up to its own
    const int qp = ctx + r, lo = d.window > 0 ? std::max(0, qp - d.window + 1) : 0;
    const int hi = causal ? qp + 1 : d.window > 0 ? std::min(ctx + B, qp + d.window) : ctx + B;
    for (int hh = 0; hh < nh; ++hh) {
      norm(M, l.q_norm, &q[(size_t(r) * nh + hh) * hd], hd, tmp.data());
      rope(tmp.data(), qp, d.theta, hd);
      attend(tmp.data(), KA.data() + size_t(lo) * nkv * hd, VA.data() + size_t(lo) * nkv * hd, hi - lo, nkv, hd,
             hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[(size_t(r) * nh + hh) * hd]);
    }
  }
  Vec ao(size_t(B) * H);
  lin(M, l.o, o.data(), B, nh * hd, H, ao.data(), B);
  add(ao, attn_base);
  inputs(l.post_norm, mlp_proj, mlp_base);
  Vec g(size_t(B) * I), u(size_t(B) * I), mo(size_t(B) * H);
  lin(M, l.gate, hc.data(), B, H, I, g.data(), B);
  lin(M, l.up, hc.data(), B, H, I, u.data(), B);
  for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
  lin(M, l.down, g.data(), B, I, H, mo.data(), B);
  add(mo, mlp_base);
}

void draft_block(RefSeq* s, const flyx_dflash2_block& d, int width) {
  const auto* M = s->m;
  // a chain wider than the block: width + 1 mask rows in one block (the CUDA backend's wide block)
  // ABI 49: from the anchor's row (draft_from 0) or the next; convolutions and the selector's gate optional; ABI 52:
  // the selector optional.
  const int off = d.draft_from;
  const int B = std::min(FLYX_MAX_ROWS, std::max(d.block, width + off));
  const int H = d.hidden, ctx = s->position;
  std::vector<int32_t> ids(B, d.mask_token);
  ids[0] = s->anchor;
  Vec x;
  embed_rows(s, M->block(d.embed).embed, ids.data(), B, &x, false, d.embed_raw != 0);
  for (int j = 0; j < d.layers; ++j)
    block_layer(M, d, dlayer(M, d, j), s->K[size_t(d.kv)][size_t(j)], s->V[size_t(d.kv)][size_t(j)], ctx, B,
                d.causal != 0, x);
  const auto& head = M->block(d.head).head;
  const int V = head.vocab_out > 0 ? head.vocab_out : head.vocab;  // the candidates: no padding row
  const int K = d.sel_topk, Rk = d.sel_rank;
  Vec hn(H), logits(V), hid(Rk), val(K);
  std::vector<int> cand(K);
  // ABI 52: no selector (rank 0): each candidate's score its logit alone
  const auto* pred = Rk ? M->w(d.sel_pred) : nullptr;
  const auto* succ = Rk ? M->w(d.sel_succ) : nullptr;
  int prev = s->anchor;
  s->drafts.assign(width, 0);
  for (int st = 0; st < B - off && st < width; ++st) {
    norm(M, d.norm, &x[size_t(st + off) * H], H, hn.data());
    linear(hn.data(), 1, H, M->w(head.w), V, logits.data());
    topk(logits.data(), V, K, cand.data(), val.data());
    if (d.sel_hid >= 0) lin(M, d.sel_hid, hn.data(), 1, H, Rk, hid.data(), 1);
    else std::fill(hid.begin(), hid.end(), 1.0);  // no sel_hid: a unit gate
    int best = 0;
    double best_score = -INFINITY;
    for (int c = 0; c < K; ++c) {
      double e = 0;
      for (int i = 0; i < Rk; ++i)
        e += load(pred, size_t(prev) * Rk + i) * hid[i] * load(succ, size_t(cand[c]) * Rk + i);
      double sc = flyx::ops::dflash2_selector_score(val[c], e, double(d.softcap), d.softcap_mode);
      if (s->gen.temperature > 0.f)  // sampling: coupled to the target's noise at the draft's position
        sc = flyx::ops::coupled_draft_score(float(sc), s->gen.temperature, s->gen.seed, int64_t(ctx) + 1 + st, cand[c]);
      if (sc > best_score) {
        best_score = sc;
        best = c;
      }
    }
    prev = cand[best];
    s->drafts[st] = prev;
  }
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[i] = forced_draft(s, ctx + 1 + i);
}

// ---- DSpark drafter (Inkling-2) ------------------------------------------------

const flyx_dspark_layer_block& dspark_layer(const RefModel* M, const flyx_dspark_block& d, int j) {
  return M->block(d.first_layer + j).dspark_layer;
}

void dspark_context(RefSeq* s, const flyx_dspark_block& d, int n_rows) {
  const auto* M = s->m;
  const int H = d.hidden, nt = d.n_taps, nkv = d.n_kv, hd = d.head_dim;
  const int F_row = M->total_taps * H, F_off = M->dspark_tap_off * H;
  Vec mixed(static_cast<size_t>(H)), cn(static_cast<size_t>(H)), k(size_t(nkv) * size_t(hd)), v(k.size()),
      tmp(static_cast<size_t>(hd));
  const Vec& m_mix = M->vec(d.markov_ctx_mix);
  for (int r = 0; r < n_rows; ++r) {
    const int pos = s->start + r;
    const double* fr = &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)];
    std::fill(mixed.begin(), mixed.end(), 0.0);
    for (int t = 0; t < nt; ++t) {
      const double a = m_mix[size_t(t)];
      const double* ft = fr + size_t(t) * size_t(H);
      for (int c = 0; c < H; ++c) mixed[size_t(c)] += a * ft[c];
    }
    norm(M, d.markov_ctx_norm, mixed.data(), H, &s->hidden_at[size_t(pos) * size_t(H)]);
  }
  for (int j = 0; j < d.layers; ++j) {
    const auto& l = dspark_layer(M, d, j);
    const Vec& cmix = M->vec(l.ctx_mix);
    for (int r = 0; r < n_rows; ++r) {
      const int pos = s->start + r;
      const double* fr = &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)];
      std::fill(mixed.begin(), mixed.end(), 0.0);
      for (int t = 0; t < nt; ++t) {
        const double a = cmix[size_t(t)];
        const double* ft = fr + size_t(t) * size_t(H);
        for (int c = 0; c < H; ++c) mixed[size_t(c)] += a * ft[c];
      }
      norm(M, l.ctx_norm, mixed.data(), H, cn.data());
      lin(M, l.k_ctx, cn.data(), 1, H, nkv * hd, k.data(), n_rows);
      lin(M, l.v_ctx, cn.data(), 1, H, nkv * hd, v.data(), n_rows);
      for (int kh = 0; kh < nkv; ++kh) {
        norm(M, l.k_ctx_norm, &k[size_t(kh) * size_t(hd)], hd, tmp.data());
        rope(tmp.data(), pos, d.theta, hd);
        std::copy(tmp.begin(), tmp.end(), &s->K[size_t(l.kv)][0][(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
        std::copy_n(&v[size_t(kh) * size_t(hd)], hd,
                    &s->V[size_t(l.kv)][0][(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
      }
    }
  }
}

// ---- DSpine drafter (python/reference/flyx_ref/dspine.py, ops/dspine/ref.h) ------

const flyx_dspine_layer_block& slayer(const RefModel* M, const flyx_dspine_block& d, int j) {
  return M->block(d.first_layer + j).dspine_layer;
}

// A weight's float64 elements, row-major (every weight is decoded to float64 at open).
const double* f64(const RefModel* M, int w) { return static_cast<const double*>(M->w(w)->data); }

void dspark_draft(RefSeq* s, const flyx_dspark_block& d, int width) {
  const auto* M = s->m;
  const int B = std::min(d.block, width + 1);
  const int H = d.hidden, nh = d.n_heads, nkv = d.n_kv, hd = d.head_dim, I = d.inter;
  const int ctx = s->position;
  Vec x(size_t(B) * size_t(H), 0.0);
  // Row 0: anchor embedding followed by DSpark tok_norm; rows 1..B-1: mask_embd[0..B-2].
  const auto* E = M->w(M->block(d.embed).embed.table);
  for (int c = 0; c < H; ++c) x[size_t(c)] = load(E, size_t(s->anchor) * size_t(H) + size_t(c));
  norm(M, d.tok_norm, x.data(), H, x.data());
  const Vec& masks = M->vec(d.mask_embd);
  for (int r = 1; r < B; ++r)
    std::copy_n(masks.data() + size_t(r - 1) * size_t(H), H, x.data() + size_t(r) * size_t(H));

  Vec h(size_t(B) * size_t(H)), q(size_t(B) * size_t(nh) * size_t(hd));
  Vec k(size_t(B) * size_t(nkv) * size_t(hd)), v(k.size()), tmp(static_cast<size_t>(hd));
  Vec o(size_t(B) * size_t(nh) * size_t(hd)), ao(size_t(B) * size_t(H));
  Vec g(size_t(B) * size_t(I)), u(size_t(B) * size_t(I)), mo(size_t(B) * size_t(H));
  const double scale = 1.0 / std::sqrt(double(hd));
  for (int j = 0; j < d.layers; ++j) {
    const auto& l = dspark_layer(M, d, j);
    const Vec& dK = s->K[size_t(l.kv)][0];
    const Vec& dV = s->V[size_t(l.kv)][0];
    for (int r = 0; r < B; ++r) norm(M, l.norm, &x[size_t(r) * size_t(H)], H, &h[size_t(r) * size_t(H)]);
    lin(M, l.q, h.data(), B, H, nh * hd, q.data(), B);
    lin(M, l.k, h.data(), B, H, nkv * hd, k.data(), B);
    lin(M, l.v, h.data(), B, H, nkv * hd, v.data(), B);
    // Block-uniform SWA window: every query in the block sees context [lo, ctx) plus all B block rows.
    const int lo = l.window > 0 ? std::max(0, ctx - l.window + 1) : 0;
    const int n_ctx = ctx - lo;
    const int n_keys = n_ctx + B;
    Vec KA(size_t(n_keys) * size_t(nkv) * size_t(hd)), VA(KA.size());
    if (n_ctx > 0) {
      std::copy_n(dK.data() + size_t(lo) * size_t(nkv) * size_t(hd), size_t(n_ctx) * size_t(nkv) * size_t(hd), KA.data());
      std::copy_n(dV.data() + size_t(lo) * size_t(nkv) * size_t(hd), size_t(n_ctx) * size_t(nkv) * size_t(hd), VA.data());
    }
    for (int r = 0; r < B; ++r)
      for (int kh = 0; kh < nkv; ++kh) {
        norm(M, l.k_norm, &k[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], hd, tmp.data());
        rope(tmp.data(), ctx + r, d.theta, hd);
        std::copy(tmp.begin(), tmp.end(), &KA[(size_t(n_ctx + r) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
        std::copy_n(&v[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], hd,
                    &VA[(size_t(n_ctx + r) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
      }
    for (int r = 0; r < B; ++r) {
      const int qp = ctx + r;
      for (int hh = 0; hh < nh; ++hh) {
        norm(M, l.q_norm, &q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)], hd, tmp.data());
        rope(tmp.data(), qp, d.theta, hd);
        attend(tmp.data(), KA.data(), VA.data(), n_keys, nkv, hd, hh / (nh / nkv), scale,
               &o[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)]);
      }
    }
    lin(M, l.o, o.data(), B, nh * hd, H, ao.data(), B);
    for (size_t i = 0; i < x.size(); ++i) x[i] += ao[i];
    for (int r = 0; r < B; ++r) norm(M, l.post_norm, &x[size_t(r) * size_t(H)], H, &h[size_t(r) * size_t(H)]);
    lin(M, l.gate, h.data(), B, H, I, g.data(), B);
    lin(M, l.up, h.data(), B, H, I, u.data(), B);
    for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
    lin(M, l.down, g.data(), B, I, H, mo.data(), B);
    for (size_t i = 0; i < x.size(); ++i) x[i] += mo[i];
  }
  Vec hn(size_t(B) * size_t(H));
  for (int r = 0; r < B; ++r) norm(M, d.norm, &x[size_t(r) * size_t(H)], H, &hn[size_t(r) * size_t(H)]);

  const auto& head = M->block(d.head).head;
  const int V = d.vocab_out > 0 ? d.vocab_out : head.vocab;
  const int Rk = d.markov_rank;
  const auto* w1 = M->w(d.markov_w1);
  const Vec& jb = M->vec(d.joint_proj_b);
  const double* w2b = d.markov_w2_b >= 0 ? M->vec(d.markov_w2_b).data() : nullptr;
  Vec f_rnn(size_t(H), 0.0);
  if (ctx > 0 && !s->hidden_at.empty())
    std::copy_n(&s->hidden_at[size_t(ctx - 1) * size_t(H)], H, f_rnn.data());

  Vec state(static_cast<size_t>(Rk), 0.0), markov(static_cast<size_t>(Rk)), joint(static_cast<size_t>(2 * Rk + 2 * H)),
      joint_out(static_cast<size_t>(3 * Rk));
  Vec base(static_cast<size_t>(V)), bias(static_cast<size_t>(V)), col(static_cast<size_t>(V));
  int prev = s->anchor;
  s->drafts.assign(size_t(width), 0);
  for (int st = 0; st < B - 1 && st < width; ++st) {
    const int i = st + 1;
    std::copy(state.begin(), state.end(), joint.begin());
    for (int k_i = 0; k_i < Rk; ++k_i) joint[size_t(Rk + k_i)] = load(w1, size_t(prev) * size_t(Rk) + size_t(k_i));
    std::copy_n(&hn[size_t(i) * size_t(H)], H, joint.data() + size_t(2 * Rk));
    std::copy_n(f_rnn.data(), H, joint.data() + size_t(2 * Rk + H));
    lin(M, d.joint_proj, joint.data(), 1, 2 * Rk + 2 * H, 3 * Rk, joint_out.data(), 1);
    for (int k_i = 0; k_i < 3 * Rk; ++k_i) joint_out[size_t(k_i)] += jb[size_t(k_i)];
    dspark_markov_gate(joint_out.data(), Rk, state.data(), markov.data());
    lin(M, d.markov_w2, markov.data(), 1, Rk, V, bias.data(), 1);
    if (w2b)
      for (int v_i = 0; v_i < V; ++v_i) bias[size_t(v_i)] += w2b[v_i];
    lin(M, head.w, &hn[size_t(i) * size_t(H)], 1, H, V, base.data(), B);
    for (int v_i = 0; v_i < V; ++v_i)
      col[size_t(v_i)] = d.softcap > 0.f ? softcap(base[size_t(v_i)] + bias[size_t(v_i)], double(d.softcap))
                                         : base[size_t(v_i)] + bias[size_t(v_i)];
    prev = argmax(col.data(), V);
    s->drafts[size_t(st)] = prev;
  }
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[size_t(i)] = forced_draft(s, ctx + 1 + i);
}

// The block of the rows the round's drafts need (no row reads a row after it), its layers attending causally (within
// the window), each layer's write, then the head's candidates and the walk.
void dspine_block(RefSeq* s, const flyx_dspine_block& d, int width) {
  const auto* M = s->m;
  const int B = std::min(d.block, width + 1), H = d.hidden, ctx = s->position, K = d.topk;
  std::vector<int32_t> ids(B, d.mask_token);
  ids[0] = s->anchor;
  Vec x;
  embed_rows(s, M->block(d.embed).embed, ids.data(), B, &x);
  const flyx::ops::DSpineBridge br{H,           d.code,           d.rank,           d.bridge_eps, f64(M, d.codebook),
                                    f64(M, d.gate), f64(M, d.pred), f64(M, d.prev), M->vec(d.gate_bias).data()};
  Vec before(size_t(B) * H), rms(B), g(size_t(B) * d.rank);
  for (int j = 0; j < d.layers; ++j) {
    const auto& l = slayer(M, d, j);
    block_layer(M, d, l, s->K[size_t(d.kv)][size_t(j)], s->V[size_t(d.kv)][size_t(j)], ctx, B, true, x);
    const bool last = j == d.layers - 1;  // the walk redoes the last write: what it started from
    flyx::ops::dspine_write(br, f64(M, l.read), f64(M, l.write), s->anchor, B, x.data(), last ? rms.data() : nullptr,
                            last ? g.data() : nullptr, last ? before.data() : nullptr);
  }
  const auto& head = M->block(d.head).head;
  const int V = head.vocab_out > 0 ? head.vocab_out : head.vocab;  // the candidates: no padding row
  Vec hn(H), logits(V), val(K);
  std::vector<int> c(K);
  std::vector<int32_t> cand(size_t(B - 1) * K), drafts(size_t(B - 1));
  for (int st = 0; st < B - 1; ++st) {
    norm(M, d.norm, &x[size_t(st + 1) * H], H, hn.data());
    linear(hn.data(), 1, H, M->w(head.w), V, logits.data());
    topk(logits.data(), V, K, c.data(), val.data());
    std::copy(c.begin(), c.end(), cand.begin() + size_t(st) * K);
  }
  const double* hw = f64(M, head.w);
  flyx::ops::dspine_walk(br, f64(M, slayer(M, d, d.layers - 1).write), M->vec(d.norm.w).data(), before.data(),
                         rms.data(), g.data(), cand.data(), K, B - 1, s->anchor,
                         [&](int32_t t) { return hw + size_t(t) * H; }, drafts.data());
  s->drafts.assign(width, 0);
  for (int i = 0; i < width && i < B - 1; ++i) s->drafts[i] = drafts[size_t(i)];
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[i] = forced_draft(s, ctx + 1 + i);
}

// ---- MTP drafter (python/reference/flyx_ref/mtp.py) ----------------------------

// x = fc([norm_emb(embed(tok)), norm_hidden(h)]); the engine's GEMM takes gemm_rows rows at once.
void mtp_input(RefSeq* s, const flyx_mtp_block& B, const double* h, int tok, double* x, int gemm_rows,
               const float* emb_override = nullptr) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const int H = e.hidden;
  Vec emb(H), enorm(H);
  if (emb_override) {
    for (int c = 0; c < H; ++c) emb[c] = double(emb_override[c]);
  } else {
    const auto* E = M->w(e.table);
    for (int c = 0; c < H; ++c) emb[c] = load(E, size_t(tok) * H + c);
  }
  norm(M, B.norm_emb, emb.data(), H, enorm.data());
  if (B.has_hc) {
    const int C = M->block(B.hc_attn).hc.streams;
    Vec hnorm(size_t(C) * H), cat(2 * size_t(H));
    group_norm(M, B.norm_hidden, h, C, H, hnorm.data());
    std::copy_n(enorm.data(), H, cat.data());
    for (int c = 0; c < C; ++c) {
      std::copy_n(hnorm.data() + size_t(c) * H, H, cat.data() + H);
      lin(M, B.fc, cat.data(), 1, 2 * H, H, x + size_t(c) * H, gemm_rows * C);
    }
    return;
  }
  Vec cat(2 * size_t(H));
  std::copy_n(enorm.data(), H, cat.data());
  norm(M, B.norm_hidden, h, H, cat.data() + H);
  lin(M, B.fc, cat.data(), 1, 2 * H, H, x, gemm_rows);
}

// Writes the K/V entry at pos from layer input x, and a DSA indexer's key; q (nh*hd, normed and rotated) and gate if
// given.  The engine's GEMMs take gemm_rows rows at once.
void mtp_qkv(RefSeq* s, const flyx_attn_block& A, const double* x, int pos, double* q, double* gate,
             int gemm_rows, const int32_t* pos_3d = nullptr) {
  const auto* M = s->m;
  const int H = A.hidden, nh = A.n_heads, nkv = A.n_kv, hd = A.head_dim;
  const int qw = (A.gate ? 2 : 1) * nh * hd;
  const int rope_pos = pos + (has_mrope(A) ? s->rope_delta : 0);
  Vec h(H), qg(qw), k(size_t(nkv) * hd), v(size_t(nkv) * hd), tmp(hd);
  Vec& mK = s->K[size_t(A.kv)][0];
  Vec& mV = s->V[size_t(A.kv)][0];
  norm(M, A.norm, x, H, h.data());
  lin(M, A.k, h.data(), 1, H, nkv * hd, k.data(), gemm_rows);
  lin(M, A.v, h.data(), 1, H, nkv * hd, v.data(), gemm_rows);
  for (int j = 0; j < nkv; ++j) {
    prep_head(M, A, A.k_norm, &k[size_t(j) * hd], rope_pos, tmp.data(), pos_3d);
    std::copy(tmp.begin(), tmp.end(), &mK[(size_t(pos) * nkv + j) * hd]);
    std::copy(&v[size_t(j) * hd], &v[size_t(j) * hd] + hd, &mV[(size_t(pos) * nkv + j) * hd]);
  }
  if (M->kv_format == flyx::kv_storage::KvFormat::nvfp4 && A.window == 0 &&
      M->states[size_t(A.kv)].layers == 1 && hd <= 256 && hd % 16 == 0) {
    round_kv_nvfp4(nkv, hd, &mK[size_t(pos) * nkv * hd]);
    round_kv_nvfp4(nkv, hd, &mV[size_t(pos) * nkv * hd]);
  }
  if (A.has_indexer && A.index_mode == FLYX_INDEX_DSA) dsa_write_key(s, A, h.data(), pos, gemm_rows);
  if (!q) return;
  q_proj(M, A, h.data(), 1, qg.data(), gemm_rows);
  for (int hh = 0; hh < nh; ++hh) {
    prep_head(M, A, A.q_norm, &qg[size_t(q_at(A, hh))], rope_pos, &q[size_t(hh) * hd], pos_3d);
    if (A.gate) std::copy_n(&qg[size_t(gate_at(A, hh))], hd, gate + size_t(hh) * hd);
  }
}

// Drafts `width` tokens from the anchor, one MTP step each.  A DSA indexer on the layer's attention picks the
// positions a step attends to as attn_mixer's does (all of them while there are no more than its budget).  An MoE adds
// the MLP beside its experts to theirs, as moe_ffn does; with has_side (no hyper-connections) its experts route from
// side_norm(x0), x0 the step's rows after fc.
void mtp_draft(RefSeq* s, const flyx_mtp_block& B, int width) {
  const auto* M = s->m;
  const auto& A = M->block(B.attn).attn;
  const auto& fblk = M->block(B.mlp);
  const auto& head = M->block(B.head).head;
  const int H = A.hidden, nh = A.n_heads, nkv = A.n_kv, hd = A.head_dim, V = head.vocab;
  const int C = B.has_hc ? M->block(B.hc_attn).hc.streams : 1, W = C * H;
  const int p = s->position;
  const bool dsa = A.has_indexer && A.index_mode == FLYX_INDEX_DSA;
  Vec h(s->hidden_at.begin() + size_t(p - 1) * W, s->hidden_at.begin() + size_t(p) * W);
  Vec x(H), q(size_t(nh) * hd), gate(size_t(nh) * hd), o(size_t(nh) * hd), y(H), tn(H), logits(V);
  Vec res_hc(W), inj(C), head_in(H), side(B.has_side ? H : 0), normed(dsa ? H : 0), beside(H);
  Vec selected_k, selected_v;
  Vec g, u;
  if (fblk.kind == FLYX_BLOCK_MLP) {
    g.resize(size_t(fblk.mlp.inter));
    u.resize(size_t(fblk.mlp.inter));
  }
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  for (int i = 0; i < width; ++i) {
    const int pos = p - 1 + i;
    if (B.has_hc) {
      mtp_input(s, B, h.data(), tok, res_hc.data(), 1);
      hc_mix_row(M, M->block(B.hc_attn).hc, res_hc.data(), x.data(), inj.data(), 1);
    } else {
      mtp_input(s, B, h.data(), tok, x.data(), 1);  // a draft step: one row
      if (B.has_side) norm(M, B.side_norm, x.data(), H, side.data());
    }
    mtp_qkv(s, A, x.data(), pos, q.data(), gate.data(), 1);
    const Vec& mK = s->K[size_t(A.kv)][0];
    const Vec& mV = s->V[size_t(A.kv)][0];
    std::vector<int> selected;
    if (dsa) {  // the step's key is written (mtp_qkv): it competes
      norm(M, A.norm, x.data(), H, normed.data());
      selected = dsa_select(s, A, normed.data(), pos, 1);
      gather_rows(mK, mV, selected, nkv * hd, &selected_k, &selected_v);
    }
    for (int hh = 0; hh < nh; ++hh)
      if (!selected.empty())
        attend(&q[size_t(hh) * hd], selected_k.data(), selected_v.data(), int(selected.size()), nkv, hd,
               hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
      else
        attend(&q[size_t(hh) * hd], mK.data(), mV.data(), pos + 1, nkv, hd, hh / (nh / nkv),
               1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
    if (A.gate)
      for (int k = 0; k < nh * hd; ++k) o[k] *= sigmoid(gate[k]);
    lin(M, A.o, o.data(), 1, nh * hd, H, y.data(), 1);
    if (B.has_hc) {
      hc_scatter_row(res_hc.data(), y.data(), inj.data(), C, H);
      hc_mix_row(M, M->block(B.hc_ffn).hc, res_hc.data(), x.data(), inj.data(), 1);
    } else {
      for (int c = 0; c < H; ++c) x[c] += y[c];
    }
    if (fblk.kind == FLYX_BLOCK_MOE) {
      const auto& F = fblk.moe;
      if (F.body_only) tn = x;
      else norm(M, F.norm, x.data(), H, tn.data());
      moe_row(M, F, x.data(), tn.data(), y.data(), 1, B.has_side ? side.data() : nullptr);
      if (F.has_mlp) {  // mlp_out norms its own input
        mlp_out(M, M->block(F.mlp).mlp, x.data(), 1, beside.data());
        for (int c = 0; c < H; ++c) y[c] += beside[c];
      }
    } else {
      const auto& F = fblk.mlp;
      const int I = F.inter;
      if (F.body_only) tn = x;
      else norm(M, F.norm, x.data(), H, tn.data());
      lin(M, F.gate, tn.data(), 1, H, I, g.data(), 1);
      lin(M, F.up, tn.data(), 1, H, I, u.data(), 1);
      for (int k = 0; k < I; ++k) g[k] = silu(g[k]) * u[k];
      lin(M, F.down, g.data(), 1, I, H, y.data(), 1);
    }
    if (B.has_hc) {
      hc_scatter_row(res_hc.data(), y.data(), inj.data(), C, H);
      h = res_hc;
      hc_mix_row(M, M->block(B.hc_head).hc, res_hc.data(), head_in.data(), nullptr, 1);
      linear(head_in.data(), 1, H, M->w(head.w), V, logits.data());
    } else {
      for (int c = 0; c < H; ++c) x[c] += y[c];
      norm(M, B.norm, x.data(), H, h.data());
      linear(h.data(), 1, H, M->w(head.w), V, logits.data());
    }
    // The head's best kMtpCands (no padding row, at most the vocabulary), the draft from them (choose_draft).
    const int Vc = head.vocab_out > 0 ? head.vocab_out : V, k = std::min(flyx::ops::kMtpCands, Vc);
    int32_t cand[flyx::ops::kMtpCands];
    double val[flyx::ops::kMtpCands];
    float fval[flyx::ops::kMtpCands];
    topk(logits.data(), Vc, k, cand, val);
    for (int c = 0; c < k; ++c) fval[c] = float(val[c]);
    s->drafts[i] = choose_draft(s, cand, fval, k, i, Vc);
    tok = s->drafts[i];
  }
}

// After a pass over `rows` rows starting at position base: keep their
// normalised hidden (or uncollapsed HC streams when B.has_hc) and write the MTP
// K/V entries base-1 .. base+rows-2 from (hidden at j, token at j+1).
void mtp_context(RefSeq* s, const flyx_mtp_block& B, int rows) {
  const auto* M = s->m;
  const auto& head = M->block(B.head).head;
  const int H = head.hidden, base = s->start;
  if (B.has_hc) {
    const auto& hc_attn = M->block(B.hc_attn).hc;
    const int C = hc_attn.streams, W = C * H;
    Vec res_hc(W), x(H);
    for (int r = 0; r < rows; ++r) {
      const int pos = base - 1 + r;
      if (pos < 0) continue;
      const double* h = r == 0 ? &s->hidden_at[size_t(pos) * W] : &s->streams[size_t(r - 1) * W];
      auto ov = s->embed_override.find(r);
      const float* emb = ov != s->embed_override.end() ? ov->second : nullptr;
      const int32_t* p3 = nullptr;
      if (s->pos_3d) {
        if (r > 0) p3 = s->pos_3d + size_t(r - 1) * 3;
        else if (s->prev_pos3d_at == pos) p3 = s->prev_pos3d;
      }
      mtp_input(s, B, h, s->tok[r], res_hc.data(), rows, emb);
      hc_mix_row(M, hc_attn, res_hc.data(), x.data(), nullptr, rows);
      mtp_qkv(s, M->block(B.attn).attn, x.data(), pos, nullptr, nullptr, rows, p3);
    }
    for (int r = 0; r < rows; ++r)
      std::copy_n(&s->streams[size_t(r) * W], W, &s->hidden_at[size_t(base + r) * W]);
    return;
  }
  Vec hn(size_t(rows) * H), x(H);
  for (int r = 0; r < rows; ++r) norm(M, head.norm, &s->x[size_t(r) * H], H, &hn[size_t(r) * H]);
  for (int r = 0; r < rows; ++r) {
    const int pos = base - 1 + r;
    if (pos < 0) continue;
    const double* h = r == 0 ? &s->hidden_at[size_t(pos) * H] : &hn[size_t(r - 1) * H];
    auto ov = s->embed_override.find(r);
    const float* emb = ov != s->embed_override.end() ? ov->second : nullptr;
    const int32_t* p3 = nullptr;
    if (s->pos_3d) {
      if (r > 0) p3 = s->pos_3d + size_t(r - 1) * 3;
      else if (s->prev_pos3d_at == pos) p3 = s->prev_pos3d;
    }
    mtp_input(s, B, h, s->tok[r], x.data(), rows, emb);  // the pass's rows, as the engine runs the context
    mtp_qkv(s, M->block(B.attn).attn, x.data(), pos, nullptr, nullptr, rows, p3);
  }
  for (int r = 0; r < rows; ++r) std::copy(&hn[size_t(r) * H], &hn[size_t(r) * H] + H, &s->hidden_at[size_t(base + r) * H]);
}

// ---- EAGLE-4 drafter (python/reference/flyx_ref/eagle4.py) ---------------------

// h = fc([fc_norm_i(tap_i)]_i) of a pass's row r, from the taps the pass wrote; the engine's GEMM takes gemm_rows rows.
void eagle4_h(RefSeq* s, const flyx_eagle4_block& B, int r, double* h, int gemm_rows) {
  const auto* M = s->m;
  const int Ht = B.target_hidden, F = B.n_taps * Ht;
  const int F_row = M->total_taps * M->hidden, F_off = M->dflash_tap_off * M->hidden;
  Vec cat(F);
  for (int i = 0; i < B.n_taps; ++i)
    norm(M, B.fc_norm[i], &s->feats[size_t(r) * size_t(F_row) + size_t(F_off) + size_t(i) * Ht], Ht,
         cat.data() + size_t(i) * Ht);
  lin(M, B.fc, cat.data(), 1, F, B.hidden, h, gemm_rows);
}

// The layer's input [in_norm(embed[tok]) | hidden_norm(h)] and its k and v at pos into the cache; q (rotated) if given.
void eagle4_qkv(RefSeq* s, const flyx_eagle4_block& B, const double* h, int tok, int pos, double* q, int gemm_rows,
                const float* emb_override = nullptr) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim;
  Vec emb(H), x(2 * size_t(H)), k(size_t(nkv) * hd), v(size_t(nkv) * hd), qq(size_t(nh) * hd);
  if (emb_override) {
    for (int c = 0; c < H; ++c) emb[c] = double(emb_override[c]);
  } else {
    const auto* E = M->w(e.table);
    for (int c = 0; c < H; ++c) emb[c] = load(E, size_t(tok) * H + c);
  }
  norm(M, B.in_norm, emb.data(), H, x.data());
  norm(M, B.hidden_norm, h, H, x.data() + H);
  lin(M, B.k, x.data(), 1, 2 * H, nkv * hd, k.data(), gemm_rows);
  lin(M, B.v, x.data(), 1, 2 * H, nkv * hd, v.data(), gemm_rows);
  Vec& K = s->K[size_t(B.kv)][0];
  Vec& V = s->V[size_t(B.kv)][0];
  for (int j = 0; j < nkv; ++j) {
    rope(&k[size_t(j) * hd], pos, B.theta, hd);
    std::copy_n(&k[size_t(j) * hd], hd, &K[(size_t(pos) * nkv + j) * hd]);
    std::copy_n(&v[size_t(j) * hd], hd, &V[(size_t(pos) * nkv + j) * hd]);
  }
  if (!q) return;
  lin(M, B.q, x.data(), 1, 2 * H, nh * hd, q, gemm_rows);
  for (int hh = 0; hh < nh; ++hh) rope(q + size_t(hh) * hd, pos, B.theta, hd);
}

// Drafts `width` tokens from the anchor, one step each (MTP's timing, mtp_draft): step i at position p - 1 + i from
// (h, the token before), h the ring's at p - 1 for the first step and the step before's normed output after it.
void eagle4_draft(RefSeq* s, const flyx_eagle4_block& B, int width) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, I = B.inter, V = B.vocab;
  const int R = B.cand_rank, C = std::min(B.n_cands, V);
  const int p = s->position;
  Vec h(s->hidden_at.begin() + size_t(p - 1) * H, s->hidden_at.begin() + size_t(p) * H);
  Vec q(size_t(nh) * hd), o(size_t(nh) * hd), y(H), r(H), tn(H), g(I), u(I), z(R), score(V);
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  const auto* head = M->w(B.head);
  for (int i = 0; i < width; ++i) {
    const int pos = p - 1 + i;
    eagle4_qkv(s, B, h.data(), tok, pos, q.data(), 1);
    const Vec& K = s->K[size_t(B.kv)][0];
    const Vec& Vv = s->V[size_t(B.kv)][0];
    const int lo = B.window > 0 ? std::max(0, pos - B.window + 1) : 0;
    for (int hh = 0; hh < nh; ++hh)
      attend(&q[size_t(hh) * hd], K.data() + size_t(lo) * nkv * hd, Vv.data() + size_t(lo) * nkv * hd, pos + 1 - lo,
             nkv, hd, hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[size_t(hh) * hd]);
    lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), 1);
    for (int c = 0; c < H; ++c) r[c] = h[c] + y[c];
    norm(M, B.post_norm, r.data(), H, tn.data());
    lin(M, B.gate, tn.data(), 1, H, I, g.data(), 1);
    lin(M, B.up, tn.data(), 1, H, I, u.data(), 1);
    for (int k = 0; k < I; ++k) g[k] = silu(g[k]) * u[k];
    lin(M, B.down, g.data(), 1, I, H, y.data(), 1);
    for (int c = 0; c < H; ++c) r[c] += y[c];
    norm(M, B.norm, r.data(), H, h.data());
    // The candidate head: its low-rank scores over the vocabulary, their best C (the lower id on ties), each scored
    // exactly by the head; the draft from those (choose_draft), as MTP's from the head's best and as the CUDA
    // backend's.
    lin(M, B.cand_down, h.data(), 1, H, R, z.data(), 1);
    lin(M, B.cand_up, z.data(), 1, R, V, score.data(), 1);
    std::vector<int32_t> cand(C);
    std::vector<double> sval(C);
    std::vector<float> fval(C);
    topk(score.data(), V, C, cand.data(), sval.data());
    for (int c = 0; c < C; ++c) {
      double l = 0;
      for (int k = 0; k < H; ++k) l += load(head, size_t(cand[c]) * H + k) * h[k];
      fval[c] = float(l);
    }
    s->drafts[i] = choose_draft(s, cand.data(), fval.data(), C, i, V);
    tok = s->drafts[i];
  }
}

// After a pass over `rows` rows starting at position base: keep each row's h (fc of its taps) and write the K/V
// entries base-1 .. base+rows-2 from (h at j, token at j+1), as mtp_context.
void eagle4_context(RefSeq* s, const flyx_eagle4_block& B, int rows) {
  const int H = B.hidden, base = s->start;
  Vec hs(size_t(rows) * H);
  for (int r = 0; r < rows; ++r) eagle4_h(s, B, r, &hs[size_t(r) * H], rows);
  for (int r = 0; r < rows; ++r) {
    const int pos = base - 1 + r;
    if (pos < 0) continue;
    const double* h = r == 0 ? &s->hidden_at[size_t(pos) * H] : &hs[size_t(r - 1) * H];
    auto ov = s->embed_override.find(r);
    eagle4_qkv(s, B, h, s->tok[r], pos, nullptr, rows, ov != s->embed_override.end() ? ov->second : nullptr);
  }
  for (int r = 0; r < rows; ++r) std::copy_n(&hs[size_t(r) * H], H, &s->hidden_at[size_t(base + r) * H]);
}

// ---- kv-shared MTP drafter (flyx_kv_shared_mtp_block: Gemma 4's assistant) -----

// One of its layers' attention on its row x, the query at position p: q only, over the target's K/V before p (a
// sliding layer's from p - window + 1); x += post_norm(o(...)).
void kv_shared_mtp_attention(RefSeq* s, const flyx_attn_block& B, double* x, int p) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim;
  Vec h(H), qa(size_t(nh) * hd), q(hd), o(size_t(nh) * hd), y(H);
  norm(M, B.norm, x, H, h.data());
  lin(M, B.q, h.data(), 1, H, nh * hd, qa.data(), 1);
  const double scale = B.scale > 0.f ? double(B.scale) : 1.0 / std::sqrt(double(hd));
  const Vec& KC = s->K[size_t(B.kv)][0];
  const Vec& VC = s->V[size_t(B.kv)][0];
  const int from = B.window > 0 ? std::max(0, p + 1 - B.window) : 0;
  for (int hh = 0; hh < nh; ++hh) {
    prep_head(M, B, B.q_norm, &qa[size_t(hh) * hd], p, q.data(), nullptr);
    attend_range(q.data(), KC.data(), VC.data(), from, p, nkv, hd, hh / (nh / nkv), scale, &o[size_t(hh) * hd]);
  }
  lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), 1);
  if (B.has_post_norm) norm(M, B.post_norm, y.data(), H, y.data());
  for (int c = 0; c < H; ++c) x[c] += y[c];
}

// A clustered head's token order (flyx_kv_shared_mtp_block token_order) as int32, checked as the CUDA bind checks it:
// int32 or int64, one a token, each a token below vocab.
std::vector<int32_t> token_order_ids(const flyx_tensor_view* t, int vocab) {
  size_t n = 1;
  for (int d = 0; d < t->ndim; ++d) n *= size_t(t->shape[d]);
  if ((t->dtype != FLYX_DT_I32 && t->dtype != FLYX_DT_I64) || n != size_t(vocab))
    throw std::runtime_error("kv_shared_mtp: its token order is not one int32 or int64 a token");
  const auto* p = static_cast<const uint8_t*>(t->data);
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; ++i) {
    int64_t v;
    if (t->dtype == FLYX_DT_I32) {
      int32_t v32;
      std::memcpy(&v32, p + 4 * i, 4);
      v = v32;
    } else {
      std::memcpy(&v, p + 8 * i, 8);
    }
    if (v < 0 || v >= vocab)
      throw std::runtime_error("kv_shared_mtp: its token order names a token outside its vocabulary");
    ids[i] = int32_t(v);
  }
  return ids;
}

// The assistant at open, as the CUDA backend's bind takes it: its blocks where it names them, its layers of its own
// width on the target's K/V, its head's width and vocabulary, a ring of its target's width, whole clusters (the token
// order decoded once into m->token_orders).  Its draft steps (kv_shared_mtp_attention, mlp) run its layers' q, norms,
// rotary, window, o, the norm after o and the MLP: a layer with more is refused, as both backends refuse it.
void open_kv_shared_mtp(RefModel* m, const flyx_model_desc& d, const flyx_kv_shared_mtp_block& g) {
  auto is = [&](int j, int kind) { return j >= 0 && j < d.n_blocks && d.blocks[j].kind == kind; };
  auto refuse = [](const std::string& what) { throw std::runtime_error("kv_shared_mtp: " + what); };
  if (!is(g.embed, FLYX_BLOCK_EMBED) || !is(g.head, FLYX_BLOCK_HEAD) || !is(g.target_head, FLYX_BLOCK_HEAD))
    refuse("no embedding or head block where it names one");
  const flyx_head_block& head = d.blocks[g.head].head;
  if (g.target_hidden != d.hidden || head.hidden != g.hidden || head.vocab != g.vocab)
    refuse("its widths are not its head's and its target's");
  if (g.layers < 1 || g.first_layer < 0 || g.first_layer + 2 * g.layers > d.n_blocks)
    refuse("no layers, or layers past the blocks");
  for (int j = 0; j < g.layers; ++j) {
    const int at = g.first_layer + 2 * j;
    if (!is(at, FLYX_BLOCK_ATTN) || !is(at + 1, FLYX_BLOCK_MLP)) refuse("a layer not an attention and an MLP block");
    const flyx_attn_block& a = d.blocks[at].attn;
    const flyx_mlp_block& f = d.blocks[at + 1].mlp;
    if (!a.kv_shared || a.kv < 0 || a.kv >= d.n_states || d.states[a.kv].kind != FLYX_STATE_KV ||
        a.hidden != g.hidden || f.hidden != g.hidden)
      refuse("a layer of another width, or one with K/V of its own");
    if (a.gate != FLYX_GATE_NONE || a.q_b >= 0 || a.o_b >= 0 || a.sinks >= 0 || has_mrope(a) || a.has_indexer ||
        a.body_only || !a.has_post_norm || attn_has_adapter(a) || any_adapter(f.lora, 3) || f.has_per_layer)
      refuse("a layer with what its draft steps do not run (an output gate, biases, sinks, 3D rotary, an indexer, "
             "adapters, a per-layer stage), or without its norm after o");
  }
  if (g.ring < 0 || g.ring >= d.n_states || d.states[g.ring].kind != FLYX_STATE_RING ||
      d.states[g.ring].width != g.target_hidden)
    refuse("no ring of its target's width");
  if (g.centroids < 0) return;
  if (g.n_centroids < 1 || g.vocab % g.n_centroids || g.top_k < 1 || g.top_k > g.n_centroids || g.token_order < 0)
    refuse("clusters that do not split its vocabulary");
  m->token_orders[g.token_order] = token_order_ids(m->w(g.token_order), g.vocab);
}

// Drafts `width` tokens from the anchor at position p, a step each (backend_abi.h): step 1 from the target's
// final-normed hidden at p - 1, step i from the step before's h' and draft.
void kv_shared_mtp_draft(RefSeq* s, const flyx_kv_shared_mtp_block& B, int width) {
  const auto* M = s->m;
  const auto& e = M->block(B.embed).embed;
  const auto& head = M->block(B.head).head;
  const int H = B.hidden, Ht = B.target_hidden, V = B.vocab, p = s->position;
  const auto* E = M->w(e.table);
  const double escale = embed_scale(e);
  Vec h(s->hidden_at.begin() + size_t(p - 1) * Ht, s->hidden_at.begin() + size_t(p) * Ht);
  Vec cat(2 * size_t(Ht)), x(H), g(H);
  const int per = B.centroids >= 0 ? V / B.n_centroids : 0;
  const int C = B.centroids >= 0 ? B.top_k * per : V;  // the tokens scored
  const size_t n_clusters = B.centroids >= 0 ? size_t(B.top_k) : 0;
  Vec cscore(B.centroids >= 0 ? size_t(B.n_centroids) : 0), cval(n_clusters);
  std::vector<float> score(static_cast<size_t>(C));
  std::vector<int32_t> ids(static_cast<size_t>(C)), clusters(n_clusters);
  int tok = s->anchor;
  s->drafts.assign(width, 0);
  for (int i = 0; i < width; ++i) {
    for (int c = 0; c < Ht; ++c) cat[size_t(c)] = load(E, size_t(tok) * Ht + c) * escale;
    std::copy(h.begin(), h.end(), cat.begin() + Ht);
    lin(M, B.pre_proj, cat.data(), 1, 2 * Ht, H, x.data(), 1);
    for (int l = 0; l < B.layers; ++l) {
      kv_shared_mtp_attention(s, M->block(B.first_layer + 2 * l).attn, x.data(), p);
      mlp(M, M->block(B.first_layer + 2 * l + 1).mlp, x.data(), 1);
    }
    norm(M, head.norm, x.data(), H, g.data());
    lin(M, B.post_proj, g.data(), 1, H, Ht, h.data(), 1);
    // its candidates: every token, or the tokens of its top_k clusters (the higher score, the lower index on ties),
    // each scored exactly by the head
    if (B.centroids >= 0) {
      linear(g.data(), 1, H, M->w(B.centroids), B.n_centroids, cscore.data());
      topk(cscore.data(), B.n_centroids, B.top_k, clusters.data(), cval.data());
      flyx::ops::cluster_candidates(clusters.data(), B.top_k, M->token_orders.at(B.token_order).data(), per,
                                    ids.data());
    } else {
      for (int t = 0; t < V; ++t) ids[size_t(t)] = t;
    }
    const auto* W = M->w(head.w);
    for (int c = 0; c < C; ++c) {
      double l = 0;
      for (int k = 0; k < H; ++k) l += load(W, size_t(ids[size_t(c)]) * H + k) * g[size_t(k)];
      score[size_t(c)] = float(l);
    }
    s->drafts[i] = choose_draft(s, ids.data(), score.data(), C, i, V);  // as MTP's and as the CUDA backend's
    tok = s->drafts[i];
  }
}

// After a pass over `rows` rows from position base: each row's final-normed hidden into the ring (the assistant's
// layers read the target's own K/V, which the pass wrote).
void kv_shared_mtp_context(RefSeq* s, const flyx_kv_shared_mtp_block& B, int rows) {
  const auto* M = s->m;
  const auto& head = M->block(B.target_head).head;
  const int Ht = B.target_hidden;
  for (int r = 0; r < rows; ++r)
    norm(M, head.norm, &s->x[size_t(r) * Ht], Ht, &s->hidden_at[size_t(s->start + r) * Ht]);
}

// ---- round bookkeeping ----------------------------------------------------------

void accept(RefSeq* s, int width) {
  const flyx_gen_params& g = s->gen;
  const int n_stop = std::min<int>(g.n_stop_ids, FLYX_MAX_STOP_IDS);
  flyx_round_result r{};
  r.seq_no = ++s->seq_no;
  if (s->stopped) {
    s->noop = true;
    r.stopped = 1;
    r.position = s->position;
    s->ring.push_back(r);
    return;
  }
  const int n = accepted_drafts(s->drafts.data(), s->choice.data(), width, g.stop_ids, n_stop);
  r.n_tokens = n + 1;
  r.n_accepted = n;
  for (int i = 0; i <= n; ++i) {
    r.tokens[i] = s->choice[i];
    count_token(s, s->choice[i]);
  }
  r.n_drafts = width;
  for (int i = 0; i < width; ++i) r.drafts[i] = s->drafts[i], r.parents[i] = i - 1;
  s->last_n = n;
  s->last_slot = cur_slot(s);
  s->start = s->position;
  s->position += n + 1;
  s->anchor = s->choice[n];
  s->round += 1;
  s->stopped = reply_ends(s->choice[n], s->position, g.limit, s->max_ctx, g.stop_ids, n_stop);
  r.stopped = s->stopped;
  r.position = s->position;
  s->ring.push_back(r);
  if (g.want_logprobs && int(s->row_logprobs.size()) >= n + 1) {
    record_ring_logprobs(s, r.seq_no,
                         std::vector<flyx_token_logprob>(s->row_logprobs.begin(), s->row_logprobs.begin() + n + 1));
  }
}

// New state = old slot state advanced by `rows` replayed rows, for every GDN and SHORTCONV state.
void fold_into(RefSeq* s, int from, int to, int rows) {
  const auto& states = s->m->states;
  Slot& a = s->slot[from];
  Slot& b = s->slot[to];
  for (size_t L = 0; L < states.size(); ++L) {
    const auto& st = states[L];
    if (st.kind == FLYX_STATE_GDN) {
      const int nv = st.nv, dk = st.dk, dv = st.dv, cdim = cdim_of(st), u = std::max(st.updates, 1);
      Vec S = a.S[L], win = a.conv[L];
      for (int r = 0; r < rows; ++r) {
        for (int vh = 0; vh < nv; ++vh) {  // the row's u steps of value head vh, as its mixer stored them
          const size_t at = size_t(r) * nv + vh;
          double* Sh = &S[size_t(vh) * dv * dk];
          const double *k = &a.k[L][at * u * dk], *v = &a.v[L][at * u * dv];  // q, unread without an output: k
          if (st.gdn_rule == FLYX_GDN_RULE_SSM) ssm_row(Sh, k, k, v, a.beta[L][at], a.g[L][at], 0.0, dk, dv, nullptr);
          else gdn_product_row(Sh, k, k, v, &a.beta[L][at * u], a.g[L][at], u, dk, dv, nullptr);
        }
        conv_push(win.data(), &a.mixed[L][size_t(r) * cdim], cdim, st.conv);
      }
      b.S[L] = std::move(S);
      b.conv[L] = std::move(win);
    } else if (st.kind == FLYX_STATE_PLE) {
      Vec win = a.sc[L];
      for (int r = 0; r < rows; ++r) {
        const auto* input = a.sc_in[L].data() + size_t(r) * (st.channels + 1);
        ple_push(win, st, input, int32_t(input[st.channels]));
      }
      b.sc[L] = std::move(win);
    } else if (st.kind == FLYX_STATE_SHORTCONV) {
      Vec win = a.sc[L];
      for (int r = 0; r < rows; ++r)
        conv_push(win.data(), &a.sc_in[L][size_t(r) * size_t(st.channels)], st.channels, st.conv);
      b.sc[L] = std::move(win);
    }
  }
}

void commit(RefSeq* s) {
  if (s->noop) return;
  const int from = s->last_slot, to = flyx_round_slot(from + 1);
  fold_into(s, from, to, s->last_n + 1);
  s->slot[from].replay_valid = true;
  s->slot[from].start_pos = s->start;
  s->slot[from].rows = s->last_n + 1;
  s->slot[from].rope_delta = s->rope_delta;
  s->slot[to].replay_valid = false;
}

void ensure_slot_buffers(RefSeq* s) {
  const size_t n = s->m->states.size();
  for (auto& sl : s->slot) {
    sl.k.resize(n);
    sl.v.resize(n);
    sl.beta.resize(n);
    sl.g.resize(n);
    sl.mixed.resize(n);
    sl.sc_in.resize(n);
  }
}

// What run_nodes' profile calls a node.
const char* node_label(const flyx_node& n, const flyx_block* b, int phase) {
  const bool pre = phase == FLYX_PHASE_PREFILL;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      switch (b->kind) {
        case FLYX_BLOCK_EMBED: return pre ? "prefill embed" : "round embed";
        case FLYX_BLOCK_GDN: return pre ? "prefill gdn" : "round gdn";
        case FLYX_BLOCK_ATTN: return pre ? "prefill attention" : "round attention";
        case FLYX_BLOCK_MLP: return pre ? "prefill mlp" : "round mlp";
        case FLYX_BLOCK_REL_ATTN: return pre ? "prefill rel_attn" : "round rel_attn";
        case FLYX_BLOCK_MOE: return pre ? "prefill moe" : "round moe";
        case FLYX_BLOCK_PER_LAYER_INPUT: return pre ? "prefill per-layer inputs" : "round per-layer inputs";
        case FLYX_BLOCK_HEAD: return pre ? "prefill head" : "round head";
        default: return "run";
      }
    case FLYX_NODE_DRAFT:
      if (b->kind == FLYX_BLOCK_MTP) return "draft mtp";
      if (b->kind == FLYX_BLOCK_EAGLE4) return "draft eagle4";
      if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) return "draft kv_shared_mtp";
      return b->kind == FLYX_BLOCK_DSPARK ? "draft dspark" : b->kind == FLYX_BLOCK_DSPINE ? "draft dspine" : "draft dflash2";
    case FLYX_NODE_CONTEXT:
      if (b->kind == FLYX_BLOCK_MTP) return "context mtp";
      if (b->kind == FLYX_BLOCK_EAGLE4) return "context eagle4";
      if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) return "context kv_shared_mtp";
      return b->kind == FLYX_BLOCK_DSPARK   ? "context dspark"
             : b->kind == FLYX_BLOCK_DSPINE ? "context dspine"
                                            : "context dflash2";
    case FLYX_NODE_ACCEPT: return "accept";
    default: return "other nodes";
  }
}

void run_nodes(RefPlan* p, RefSeq* s) {
  const auto* M = s->m;
  const int H = M->hidden;
  const int tap_slots = M->total_taps;
  bool skipped = false;  // blocks of FLYX_RUN_SAMPLED this pass did not run
  for (const auto& n : p->nodes) {
    const flyx_block* b = n.block >= 0 ? &M->block(n.block) : nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    switch (n.kind) {
      case FLYX_NODE_RUN:
        // a prefill pass that samples nothing skips the blocks only the head reads (unless capturing or scoring)
        if ((n.arg1 & FLYX_RUN_SAMPLED) && p->phase == FLYX_PHASE_PREFILL && !s->sample_last && !s->capture &&
            !s->score) {
          skipped = true;
          break;
        }
        switch (b->kind) {
          case FLYX_BLOCK_EMBED:
            if (p->phase == FLYX_PHASE_ROUND) {
              s->tok.assign(1, s->anchor);
              s->tok.insert(s->tok.end(), s->drafts.begin(), s->drafts.begin() + p->width);
              s->rows = p->width + 1;
              s->start = s->position;
            }
            embed_rows(s, b->embed, s->tok.data(), s->rows, &s->x, s->rows > FLYX_MAX_ROWS && M->res16);
            s->feats.assign(size_t(s->rows) * size_t(tap_slots) * size_t(H), 0.0);
            s->choice.assign(s->rows, 0);
            break;
          case FLYX_BLOCK_HC: hyper_connection(s, b->hc); break;
          case FLYX_BLOCK_PLE: ple_layer(s, b->ple, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_GDN: gdn_mixer(s, b->gdn, p->phase == FLYX_PHASE_ROUND, n.block); break;
          case FLYX_BLOCK_ATTN: attn_mixer(s, b->attn, n.block); break;
          case FLYX_BLOCK_MLP:
            mlp(M, b->mlp, s->x.data(), s->rows, &s->pli, p->phase == FLYX_PHASE_PREFILL ? s->capture : nullptr,
                n.block, s->start);
            break;
          case FLYX_BLOCK_PER_LAYER_INPUT: per_layer_inputs(s, b->per_layer_input); break;
          case FLYX_BLOCK_REL_ATTN: rel_attn_mixer(s, b->rel_attn, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_MOE: moe_ffn(s, b->moe, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_HEAD:
            if (n.arg0) {
              const int Hh = b->head.hidden;
              const int Vh = b->head.vocab_out > 0 ? b->head.vocab_out : b->head.vocab;
              if (s->score) {
                Vec shn(static_cast<size_t>(Hh));
                Vec slog(static_cast<size_t>(Vh));
                for (int sr = 0; sr < s->rows; ++sr) {
                  const int32_t target = s->score->targets[sr];
                  if (target < 0) continue;
                  norm(s->m, b->head.norm, &s->x[size_t(sr) * size_t(Hh)], Hh, shn.data());
                  lin(s->m, b->head.w, shn.data(), 1, Hh, Vh, slog.data(), 1);
                  lora(s->m, b->head.lora, shn.data(), 1, Hh, Vh, slog.data());
                  scale_and_cap(b->head, slog.data(), Vh);
                  logprobs_ref(slog.data(), Vh, target, s->score->top_logprobs, &s->score->out[sr]);
                }
              }
              const int r = s->rows - 1;
              s->head_h.resize(size_t(Hh));
              norm(s->m, b->head.norm, &s->x[size_t(r) * size_t(Hh)], Hh, s->head_h.data());
              // replay_head's pre-head vector: none from a pass that skipped blocks, whose row is not the head's input
              if (!skipped) s->head_pos = s->start + s->rows;
              if (s->sample_last)
                s->choice[r] = head_sample_one(s, b->head, s->head_h.data(), r, int64_t(s->start) + s->rows);
            } else {
              head_rows(s, b->head, 0, s->rows, true);
            }
            break;
          default: throw std::runtime_error("cpu_ref: cannot run block kind " + std::to_string(b->kind));
        }
        break;
      case FLYX_NODE_TAP: {
        const int tap_off = b->kind == FLYX_BLOCK_DSPARK ? M->dspark_tap_off : M->dflash_tap_off;
        // EAGLE-4 taps residual rows only (models/drafters/eagle4.cpp: no tap after the final norm)
        const int head_idx = b->kind == FLYX_BLOCK_DSPARK   ? b->dspark.head
                             : b->kind == FLYX_BLOCK_DSPINE ? b->dspine.head
                             : b->kind == FLYX_BLOCK_EAGLE4 ? -1
                                                            : b->dflash2.head;
        if (n.arg1 == FLYX_TAP_NORMED && head_idx < 0) throw std::runtime_error("cpu_ref: a normed tap without a head");
        const int F = M->total_taps * H;
        const int col_off = (tap_off + n.arg0) * H;
        if (n.arg1 == FLYX_TAP_NORMED) {
          const auto& head = M->block(head_idx).head;
          for (int r = 0; r < s->rows; ++r)
            norm(M, head.norm, &s->x[size_t(r) * size_t(H)], H, &s->feats[size_t(r) * size_t(F) + size_t(col_off)]);
        } else if (n.arg1 == FLYX_TAP_HC_MEAN) {
          const int C = s->rows > 0 ? int(s->streams.size() / (size_t(s->rows) * size_t(H))) : 0;
          if (C <= 0 || s->streams.size() != size_t(s->rows) * size_t(C) * size_t(H))
            throw std::runtime_error("cpu_ref: FLYX_TAP_HC_MEAN without active hyper-connection streams");
          const double inv = 1.0 / double(C);
          for (int r = 0; r < s->rows; ++r) {
            double* dst = &s->feats[size_t(r) * size_t(F) + size_t(col_off)];
            std::fill_n(dst, H, 0.0);
            for (int c = 0; c < C; ++c) {
              const double* src = &s->streams[(size_t(r) * size_t(C) + size_t(c)) * size_t(H)];
              for (int d = 0; d < H; ++d) dst[d] += src[d];
            }
            for (int d = 0; d < H; ++d) dst[d] *= inv;
          }
        } else {
          for (int r = 0; r < s->rows; ++r)
            std::copy(&s->x[size_t(r) * H], &s->x[size_t(r) * H] + H, &s->feats[size_t(r) * F + size_t(col_off)]);
        }
        break;
      }
      case FLYX_NODE_DRAFT:
        if (b->kind == FLYX_BLOCK_MTP) mtp_draft(s, b->mtp, n.arg0);
        else if (b->kind == FLYX_BLOCK_EAGLE4) eagle4_draft(s, b->eagle4, n.arg0);
        else if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) kv_shared_mtp_draft(s, b->kv_shared_mtp, n.arg0);
        else if (b->kind == FLYX_BLOCK_DSPARK) dspark_draft(s, b->dspark, n.arg0);
        else if (b->kind == FLYX_BLOCK_DSPINE) dspine_block(s, b->dspine, n.arg0);
        else draft_block(s, b->dflash2, n.arg0);
        break;
      case FLYX_NODE_CONTEXT: {
        const int rows = p->phase == FLYX_PHASE_PREFILL ? s->rows : s->noop ? 0 : s->last_n + 1;
        if (rows == 0) break;
        if (b->kind == FLYX_BLOCK_MTP) mtp_context(s, b->mtp, rows);
        else if (b->kind == FLYX_BLOCK_EAGLE4) eagle4_context(s, b->eagle4, rows);
        else if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) kv_shared_mtp_context(s, b->kv_shared_mtp, rows);
        else if (b->kind == FLYX_BLOCK_DSPARK) dspark_context(s, b->dspark, rows);
        else if (b->kind == FLYX_BLOCK_DSPINE) block_context(s, b->dspine, rows, slayer);
        else block_context(s, b->dflash2, rows, dlayer);
        break;
      }
      case FLYX_NODE_ACCEPT: accept(s, p->width); break;
      case FLYX_NODE_COMMIT: commit(s); break;
      case FLYX_NODE_GIVEN:
        for (int i = 0; i < n.arg0; ++i) s->drafts[size_t(i)] = forced_draft(s, s->position + 1 + i);
        break;
      case FLYX_NODE_RES_RESET:
        s->res_bank.clear();
        s->prelude_cur.clear();
        s->prelude_blocks.clear();
        s->loop_bank.clear();
        s->loop_bank_out.clear();
        break;
      case FLYX_NODE_LOOP_PRELUDE:
        s->prelude_cur = s->x;
        s->prelude_blocks = s->res_bank;
        break;
      case FLYX_NODE_LOOP_NEXT: {
        const size_t skip = s->prelude_blocks.size() + 1;
        s->loop_bank.clear();
        for (size_t i = skip; i < s->res_bank.size(); ++i) s->loop_bank.push_back(s->res_bank[i]);
        s->loop_bank_out = s->x;
        s->x = s->prelude_cur;
        s->res_bank = s->prelude_blocks;
        break;
      }
      case FLYX_NODE_RES_MIX: {
        const Vec& rq = M->vec(n.arg0);
        Vec mixed;
        mix_bank(s->res_bank, s->x, rq.data(), 1, s->rows, H, &mixed);
        s->x = std::move(mixed);
        break;
      }
      default: throw std::runtime_error("cpu_ref: unknown node kind " + std::to_string(n.kind));
    }
    M->timed(node_label(n, b, p->phase), t0);
  }
}

// ---- API ------------------------------------------------------------------------

int probe(flyx_device_info* out) {
  *out = {};
  std::snprintf(out->name, sizeof(out->name), "cpu (float64 reference)");
  out->fp4_inputs = 1;  // round_nvfp4, in float64
  out->max_prefill_rows = 0;  // unlimited
  out->display = -1;    // no card
  return 0;
}

// Backend options, "K=V,K=V": profile=0|1, vision_room=N
bool read_options(const char* options, RefModel* m) {
  const std::string all = options ? options : "";
  for (size_t at = 0; at < all.size();) {
    size_t end = all.find(',', at);
    if (end == std::string::npos) end = all.size();
    const std::string kv = all.substr(at, end - at);
    at = end + 1;
    if (kv == "profile=1" || kv == "profile=0") {
      m->profile = kv.back() == '1';
    } else if (kv.rfind("vision_room=", 0) == 0) {
      const std::string n = kv.substr(12);
      if (n.empty() || n.size() > 9 || n.find_first_not_of("0123456789") != std::string::npos) {
        fail("cpu_ref: vision_room takes a count of patches, not \"" + n + "\"");
        return false;
      }
      m->vision_room = std::stoi(n);
    } else if (!kv.empty()) {
      fail("cpu_ref: unknown option \"" + kv + "\" (it takes profile=0|1, vision_room=N)");
      return false;
    }
  }
  return true;
}

inline RefModel* as_m(flyx_bmodel* p) { return reinterpret_cast<RefModel*>(p); }
inline const RefModel* as_m(const flyx_bmodel* p) { return reinterpret_cast<const RefModel*>(p); }
inline RefPlan* as_p(flyx_plan* p) { return reinterpret_cast<RefPlan*>(p); }
inline RefSeq* as_s(flyx_seq* p) { return reinterpret_cast<RefSeq*>(p); }
inline const RefSeq* as_s(const flyx_seq* p) { return reinterpret_cast<const RefSeq*>(p); }

int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  auto m = std::make_unique<RefModel>();
  if (!read_options(opts ? opts->options : nullptr, m.get())) return -1;
  if (opts && (opts->kv_format < 0 || opts->kv_format > int32_t(flyx::kv_storage::KvFormat::nvfp4)))
    return fail("cpu_ref: unknown kv_format " + std::to_string(opts->kv_format));
  m->kv_format = static_cast<flyx::kv_storage::KvFormat>(opts ? opts->kv_format : 0);
  m->hidden = desc->hidden;
  m->vocab = desc->vocab;
  m->blocks.assign(desc->blocks, desc->blocks + desc->n_blocks);
  m->states.assign(desc->states, desc->states + desc->n_states);
  try {
    // The rules of HC READ and WRITE and of the gated delta product, before anything else reads the description
    if (const std::string why = ac::hc_read_write_refusal(*desc); !why.empty()) throw std::runtime_error(why);
    if (const std::string why = ac::gated_delta_product_refusal(*desc); !why.empty()) throw std::runtime_error(why);
    // The vision linears (vision_lins), and those quantized at load as vision_quant asks (vision_lin_w): all of them
    // under q8 and nvfp4 but a merge block's that holds its own exact (exact_weights).  The others are held as the
    // CUDA backend's exact path holds them: a float matrix as bf16.
    const int32_t vq = opts ? opts->vision_quant : FLYX_VISION_QUANT_Q8;
    const bool vision_quantized = vq == FLYX_VISION_QUANT_Q8 || vq == FLYX_VISION_QUANT_NVFP4;
    std::unordered_set<int> vision_lins, vision_lin_w;
    {
      auto mark = [&](int idx, bool exact = false) {
        if (idx < 0) return;
        vision_lins.insert(idx);
        if (vision_quantized && !exact) vision_lin_w.insert(idx);
      };
      for (const flyx_block& b : m->blocks) {
        if (b.kind == FLYX_BLOCK_VIT_ATTN) {
          mark(b.vit_attn.qkv);
          mark(b.vit_attn.q);
          mark(b.vit_attn.k);
          mark(b.vit_attn.v);
          mark(b.vit_attn.o);
        } else if (b.kind == FLYX_BLOCK_VIT_MLP) {
          mark(b.vit_mlp.fc1);
          mark(b.vit_mlp.gate);
          mark(b.vit_mlp.fc2);
        } else if (b.kind == FLYX_BLOCK_VISION_MERGE) {
          const bool exact = b.vision_merge.exact_weights != 0;
          mark(b.vision_merge.fc1, exact);
          mark(b.vision_merge.fc2, exact);
          if (b.vision_merge.fc2_out > 0) mark(b.vision_merge.fc3, exact);
        }
      }
    }
    // The CUDA backend's WeightLoader::lin_stack holds a target's stack (backends/common/target_stacks.h) of several
    // formats in the format of most of its weights and quantizes the others into it at load: Q8_0 from their bf16
    // values beside GGML blocks (taking the stack's 8-bit or binary16 inputs), NVFP4 planes of their own rows' scales
    // beside NVFP4 ones (bf16 inputs, NVFP4 in long passes as the model's NVFP4 weights take them), all of it bf16
    // beside floats.  The reference reads those members so.  (MTP's layer and Gemma 4's assistant's are a drafter's:
    // their weights stay exact.)
    enum class Held { kQ8, kNvfp4, kBf16 };
    struct HeldAs {
      Held as;
      bool q8 = false, a4 = false;  // the inputs it takes: the stack's
    };
    std::unordered_map<int, HeldAs> held;
    {
      enum Form { kBlocks, kFp4, kFloat };
      auto form = [&](int w) {
        const int dt = desc->weights[w].t->dtype;
        if (dt == FLYX_DT_NVFP4 || dt == FLYX_DT_GGML_NVFP4) return kFp4;
        return flyx_block_values(dt) != 0 ? kBlocks : kFloat;
      };
      std::unordered_set<int> drafting;
      for (const flyx_block& b : m->blocks)
        if (b.kind == FLYX_BLOCK_MTP) {
          drafting.insert({b.mtp.attn, b.mtp.mlp, ac::mtp_beside_mlp(*desc, b.mtp)});
          if (b.mtp.has_hc) drafting.insert({b.mtp.hc_attn, b.mtp.hc_ffn, b.mtp.hc_head});
        } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {
          for (int j = 0; j < 2 * b.kv_shared_mtp.layers; ++j) drafting.insert(b.kv_shared_mtp.first_layer + j);
        }
      auto stack = [&](std::initializer_list<int> members) {
        std::vector<int> ws;  // the members a block has (Gemma 4's attention, its v k's projection: q|k)
        for (int w : members)
          if (w >= 0) ws.push_back(w);
        size_t weights_of[3] = {};
        for (int w : ws) {
          if (w >= desc->n_weights || !desc->weights[w].t || desc->weights[w].t->ndim != 2) return;
          weights_of[form(w)] += size_t(desc->weights[w].t->shape[0]) * size_t(desc->weights[w].t->shape[1]);
        }
        const Form major = weights_of[kBlocks] >= std::max(weights_of[kFp4], weights_of[kFloat]) ? kBlocks
                           : weights_of[kFp4] >= weights_of[kFloat]                                ? kFp4
                                                                                                   : kFloat;
        bool q8 = false, a4 = false, mixed = false;
        int first = -1;
        for (int w : ws) {
          mixed = mixed || form(w) != major;
          if (form(w) == major && first < 0) first = w;
          a4 = a4 || desc->weights[w].activations == FLYX_ACT_NVFP4_BF16;
        }
        if (!mixed) return;
        q8 = desc->weights[first].activations == FLYX_ACT_Q8;
        for (int w : ws)
          if (major == kFloat || form(w) != major)
            held[w] = {major == kBlocks ? Held::kQ8 : major == kFp4 ? Held::kNvfp4 : Held::kBf16, q8,
                       major == kFp4 && a4};
      };
      for (int i = 0; i < desc->n_blocks; ++i) {
        const flyx_block& b = desc->blocks[i];
        if (!drafting.count(i)) flyx::backends::for_each_target_stack(b, stack);
      }
    }
    // The vision stem's matrices the CUDA backend reads as float32 (patch embedding, position table), not bf16.
    std::unordered_set<int> vision_f32;
    for (const flyx_block& b : m->blocks)
      if (b.kind == FLYX_BLOCK_VISION_STEM)
        vision_f32.insert({b.vision_stem.patch_w, b.vision_stem.patch_w2, b.vision_stem.pos_w});
    std::unordered_set<int> lookup_tables;
    for (const auto& b : m->blocks)
      if (b.kind == FLYX_BLOCK_PLE) lookup_tables.insert(b.ple.table);
    for (int i = 0; i < desc->n_weights; ++i) {
      const flyx_weight& w = desc->weights[i];
      if (!w.t) throw std::runtime_error("weight " + std::to_string(i) + " has no tensor");
      // FLYX_ACT_F32: float32 inputs as they are, which lin gives an F32 or BF16 weight held as it is, of
      // the weights the CUDA backend reads with float32 inputs alone (abi_checks.h act_f32_reader)
      if (const char* why = ac::act_f32_rule(*desc, i)) throw std::runtime_error(ac::weight_refusal(i, why));
      if (lookup_tables.count(i)) {
        flyx::backends::PackedRows::Options ple_opts{};
        ple_opts.io_threads = 0;  // single-threaded reference backend: run page reads inline without worker threads
        m->packed[i] = std::make_unique<flyx::backends::PackedRows>(*w.t, opts ? opts->ple_placement : FLYX_PLE_AUTO,
                                                                    opts ? opts->ple_hot_bytes : 0,
                                                                    opts ? opts->ple_host_room : 0, ple_opts);
        if (w.t->dtype == FLYX_DT_F8E4M3 && w.scale2) m->packed_scale[i] = load(w.scale2, 0);
        m->W.push_back(w.t);  // Decode only the selected rows of the packed table.
        continue;
      }
      const int dt = w.t->dtype;
      // GGML's NVFP4 is a block type in the file and an NVFP4 weight in what it takes.
      const bool ggml_fp4 = dt == FLYX_DT_GGML_NVFP4;
      const bool blocks = flyx_block_values(dt) != 0 && !ggml_fp4, nvfp4 = dt == FLYX_DT_NVFP4 || ggml_fp4;
      // F8_E4M3: a GGUF's FP8 matrices, their ".scale" (scale2) applied below
      const bool floats = dt == FLYX_DT_BF16 || dt == FLYX_DT_F16 || dt == FLYX_DT_F32 || dt == FLYX_DT_F64 ||
                          dt == FLYX_DT_F8E4M3;
      const bool lora_packed = flyx_dtype_is_lora_packed(dt) != 0;
      if (!blocks && !nvfp4 && !floats && !lora_packed) {
        m->W.push_back(w.t);
        continue;
      }
      if (lora_packed) {
        if (w.t->ndim != 2 || w.t->shape[0] <= 0 || w.t->shape[1] <= 0 ||
            w.t->nbytes != uint64_t(w.t->shape[0]) * uint64_t(flyx_lora_packed_row_bytes(dt, w.t->shape[1])))
          throw std::runtime_error(std::string(w.t->name ? w.t->name : "packed lora") +
                                   ": invalid packed LoRA shape or byte size");
        auto data = std::make_unique<std::vector<double>>(flyx::ops::dequant_lora_packed(w.t));
        auto v = std::make_unique<flyx_tensor_view>(*w.t);
        v->dtype = FLYX_DT_F64;
        v->data = data->data();
        v->nbytes = data->size() * sizeof(double);
        m->W.push_back(v.get());
        m->packed_lora.insert(i);
        m->owned.push_back(std::move(data));
        m->owned_views.push_back(std::move(v));
        continue;
      }
      if (nvfp4 && !ggml_fp4 && (!w.scale || !w.scale2))
        throw std::runtime_error(std::string(w.t->name) + ": NVFP4 without its scales");
      auto data = std::make_unique<std::vector<double>>(nvfp4 && !ggml_fp4
                                                            ? flyx::ops::dequant_nvfp4(w.t, w.scale, w.scale2)
                                                            : flyx::ops::to_vec(w.t));
      // Optional per-tensor [1] or per-expert [E] scale tensor (e.g. GGML NVFP4 or requantized 3D MoE experts).
      if ((!nvfp4 || ggml_fp4) && w.scale2) {
        if (w.scale2->shape[0] == 1) {
          const double g = flyx::ops::load(w.scale2, 0);
          for (double& x : *data) x *= g;
        } else if (w.t->ndim == 3 && w.scale2->shape[0] == w.t->shape[0]) {
          const size_t E = size_t(w.t->shape[0]), slice = data->size() / E;
          for (size_t e = 0; e < E; ++e) {
            const double g = flyx::ops::load(w.scale2, e);
            for (size_t j = 0; j < slice; ++j) (*data)[e * slice + j] *= g;
          }
        }
      }
      // An F8_E4M3 matrix is held as bf16 there (each value times its scale, rounded once), but where it is read as
      // float32: a vector, the vision stem's float32 matrices, a vision linear quantized at load from float32 rows.
      // An expert stack keeps its codes exact in bf16, its scale applied after the float32 product (moe.cu).
      if (dt == FLYX_DT_F8E4M3 && w.t->ndim == 2 && !vision_f32.count(i) && !vision_lin_w.count(i))
        for (double& x : *data) x = flyx::ops::round_bf16(x);
      const auto stacked = held.find(i);
      if (stacked != held.end()) {
        const int N = int(w.t->shape[0]), K = int(w.t->shape[1]);
        if ((stacked->second.as == Held::kQ8 && K % 32) || (stacked->second.as == Held::kNvfp4 && K % 64))
          throw std::runtime_error(std::string(w.t->name) + ": a stack member its stack's groups do not divide");
        std::vector<float> row_f(static_cast<size_t>(K));
        for (int r = 0; r < N; ++r) {
          double* row = data->data() + size_t(r) * K;
          for (int k = 0; k < K; ++k) row_f[size_t(k)] = static_cast<float>(flyx::ops::round_bf16(row[k]));
          if (stacked->second.as == Held::kQ8) {
            std::vector<uint8_t> payload(static_cast<size_t>(K));
            std::vector<uint16_t> scales(static_cast<size_t>(K / 32));
            flyx::ops::quantize_row_q8_0(row_f.data(), K, K, payload.data(), scales.data());
            for (int k = 0; k < K; ++k)
              row[k] = flyx::ops::ggml::half(scales[size_t(k / 32)]) * double(static_cast<int8_t>(payload[size_t(k)]));
          } else if (stacked->second.as == Held::kNvfp4) {
            std::vector<uint8_t> q(static_cast<size_t>(K / 2)), sc(static_cast<size_t>(K / 16));
            float rs = 1.f;
            flyx::ops::quantize_row_nvfp4(row_f.data(), K, K, q.data(), sc.data(), &rs);
            for (int k = 0; k < K; ++k) {
              const uint8_t byte = q[size_t(k / 2)];
              row[k] = flyx::ops::e2m1_to_double((k & 1) ? (byte >> 4) : (byte & 0xF)) *
                       flyx::ops::e4m3_to_double(sc[size_t(k / 16)]) * double(rs);
            }
          } else {
            for (int k = 0; k < K; ++k) row[k] = row_f[size_t(k)];
          }
        }
      }
      bool q_q8 = false, q_fp4 = false;
      if (floats && w.t->ndim == 2 && vision_lin_w.count(i)) {
        const int N = int(w.t->shape[0]), K = int(w.t->shape[1]);
        std::vector<float> row_f(static_cast<size_t>(K));
        if (vq == FLYX_VISION_QUANT_Q8) {
          const int K_pad = (K + 31) / 32 * 32;
          std::vector<uint8_t> payload(static_cast<size_t>(K_pad));
          std::vector<uint16_t> scales(static_cast<size_t>(K_pad / 32));
          for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) row_f[size_t(k)] = static_cast<float>((*data)[size_t(r) * K + k]);
            flyx::ops::quantize_row_q8_0(row_f.data(), K, K_pad, payload.data(), scales.data());
            for (int k = 0; k < K; ++k)
              (*data)[size_t(r) * K + k] =
                  flyx::ops::ggml::half(scales[size_t(k / 32)]) * double(static_cast<int8_t>(payload[size_t(k)]));
          }
          q_q8 = true;
        } else if (vq == FLYX_VISION_QUANT_NVFP4) {
          const int K_pad = (K + 63) / 64 * 64;
          std::vector<uint8_t> q(static_cast<size_t>(K_pad / 2));
          std::vector<uint8_t> s(static_cast<size_t>(K_pad / 16));
          for (int r = 0; r < N; ++r) {
            for (int k = 0; k < K; ++k) row_f[size_t(k)] = static_cast<float>((*data)[size_t(r) * K + k]);
            float rs = 1.f;
            flyx::ops::quantize_row_nvfp4(row_f.data(), K, K_pad, q.data(), s.data(), &rs);
            for (int k = 0; k < K; ++k) {
              const uint8_t byte = q[size_t(k / 2)];
              const uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0xF);
              (*data)[size_t(r) * K + k] =
                  flyx::ops::e2m1_to_double(code) * flyx::ops::e4m3_to_double(s[size_t(k / 16)]) * double(rs);
            }
          }
          q_fp4 = true;
        }
      } else if (floats && w.t->ndim == 2 && vision_lins.count(i) && dt != FLYX_DT_BF16) {
        for (double& x : *data) x = flyx::ops::round_bf16(x);  // held exact: bf16 (loader/weights.cpp put_bf16)
      }
      auto v = std::make_unique<flyx_tensor_view>(*w.t);
      v->dtype = FLYX_DT_F64;
      v->data = data->data();
      v->nbytes = data->size() * sizeof(double);
      m->W.push_back(v.get());
      if (stacked != held.end()) {
        const HeldAs& h = stacked->second;
        if (h.as == Held::kQ8) m->a16h.insert(v.get());
        if (h.as == Held::kQ8 && h.q8) m->q8.insert(v.get());
        if (h.as == Held::kNvfp4) m->a16.insert(v.get());
        if (h.as == Held::kNvfp4 && h.a4) m->a4.insert(v.get());
      } else {
        const bool bf16_in = blocks && w.activations == FLYX_ACT_BF16;  // MXFP4 weights asked for bf16 inputs
        const bool mxfp8_in = blocks && w.activations == FLYX_ACT_MXFP8;  // ... or MXFP8 ones
        const bool mxfp8_q8_in = blocks && w.activations == FLYX_ACT_MXFP8_Q8;  // ... in prefill, 8 bits in rounds
        if (blocks && !bf16_in && !mxfp8_in && !mxfp8_q8_in) m->a16h.insert(v.get());
        if (nvfp4 || q_fp4 || bf16_in) m->a16.insert(v.get());
        if (mxfp8_in) m->amxfp8.insert(v.get());
        if (mxfp8_q8_in) m->amxfp8_q8.insert(v.get());
        if ((blocks && w.activations == FLYX_ACT_Q8) || q_q8) m->q8.insert(v.get());
        if (nvfp4 && w.activations == FLYX_ACT_NVFP4_BF16) m->a4.insert(v.get());
      }
      m->owned.push_back(std::move(data));
      m->owned_views.push_back(std::move(v));
    }
    for (int i = 0; i < desc->n_blocks; ++i) {
      const flyx_block& b = desc->blocks[i];
      const int k = b.kind;
      if (k < FLYX_BLOCK_EMBED || k > FLYX_BLOCK_PER_LAYER_INPUT ||
          (k > FLYX_BLOCK_DFLASH2_LAYER && k < FLYX_BLOCK_VISION_STEM))  // 9 and 10: no block kind
        throw std::runtime_error("block kind " + std::to_string(k) + ": not implemented by cpu_ref");
      if (const char* why = k == FLYX_BLOCK_ATTN ? ac::index_mode_rule(b.attn) : nullptr)
        throw std::runtime_error(ac::block_refusal(k, i, why));
      if (k == FLYX_BLOCK_ATTN && b.attn.kv_shared &&
          (b.attn.k >= 0 || b.attn.v >= 0 || b.attn.v_from_k || attn_has_adapter(b.attn)))
        throw std::runtime_error("an attention block reading another's K/V with a k, v or adapter of its own");
      if (k == FLYX_BLOCK_ATTN && b.attn.body_only && b.attn.has_post_norm)
        throw std::runtime_error("an attention body (body_only) with a norm after o");
      if (k == FLYX_BLOCK_ATTN && (b.attn.gate_lora.rank < 0 || b.attn.gate_lora.rank8 < 0))
        throw std::runtime_error("block " + std::to_string(i) + ": an adapter of a negative rank");
      if (k == FLYX_BLOCK_ATTN && (b.attn.gate_lora.rank > 0 || b.attn.gate_lora.rank8 > 0) &&
          b.attn.gate != FLYX_GATE_SEPARATE)
        throw std::runtime_error("block " + std::to_string(i) +
                                 ": an attention block's gate_lora requires FLYX_GATE_SEPARATE");
      // The squared-ReLU MLP and experts, latent experts and bias on the logits, before the rules below
      if (const char* why = k == FLYX_BLOCK_MLP   ? ac::relu2_mlp_rule(b.mlp)
                            : k == FLYX_BLOCK_MOE ? ac::moe_experts_rule(*desc, i)
                                                  : nullptr)
        throw std::runtime_error(ac::block_refusal(k, i, why));
      // an MLP's activation: a flyx_moe_act without parameters but RELU2's limit (an MoE block holds SITU's and
      // SWIGLU_OAI's)
      if (k == FLYX_BLOCK_MLP && b.mlp.act != FLYX_MOE_SWIGLU && b.mlp.act != FLYX_MOE_GELU_TANH &&
          b.mlp.act != FLYX_MOE_RELU2)
        throw std::runtime_error("an MLP block's activation is not SwiGLU, GELU (tanh) or RELU2");
      // a layer scalar and a per-layer stage come with the norm after down (backend_abi.h), as in every Gemma MLP
      if (k == FLYX_BLOCK_MLP && (b.mlp.has_out_scale || b.mlp.has_per_layer) && !b.mlp.has_post_norm)
        throw std::runtime_error("an MLP block's layer scalar or per-layer stage without its norm after down");
      // a body between hyper-connections (body_only) is a plain MLP or a RELU2 one (backend_abi.h): what comes after
      // down adds to the residual, which a body does not write
      if (k == FLYX_BLOCK_MLP && b.mlp.body_only && !mlp_plain(b.mlp) && b.mlp.act != FLYX_MOE_RELU2)
        throw std::runtime_error("an MLP body (body_only) of another activation, a post-norm or an out scale");
      // adapters on a SwiGLU MLP with or without post_norm (never GELU, out_scale, per_layer, body_only, or beside
      // MoE experts below)
      if (k == FLYX_BLOCK_MLP && !mlp_takes_lora(b.mlp) && any_adapter(b.mlp.lora, 3))
        throw std::runtime_error("adapters on an MLP block of another activation, an out scale, a per-layer stage "
                                 "or a body");
      // a weightless router norm (w -1) still normalizes, without an offset (backend_abi.h), as the CUDA bind takes it
      if (k == FLYX_BLOCK_MOE && b.moe.has_router_norm && b.moe.router_norm.w < 0 && b.moe.router_norm.offset != 0.0)
        throw std::runtime_error("an MoE block's weightless router norm with an offset");
      // an MoE block's MLP beside its experts: an MLP block of its width whose output (mlp_out, normed after down) is
      // added to theirs, as the CUDA backend's mlp_body gives it there: never a layer scalar, a per-layer stage or
      // adapters.  Beside latent experts (NemoChonk's shared expert) it may come without its norm after down.
      if (k == FLYX_BLOCK_MOE && b.moe.has_mlp) {
        const int j = b.moe.mlp;
        const bool is_mlp = j >= 0 && j < desc->n_blocks && desc->blocks[j].kind == FLYX_BLOCK_MLP;
        const flyx_mlp_block* f = is_mlp ? &desc->blocks[j].mlp : nullptr;
        if (!f || f->hidden != b.moe.hidden || (!f->has_post_norm && b.moe.latent <= 0) || f->has_out_scale ||
            f->has_per_layer || any_adapter(f->lora, 3))
          throw std::runtime_error("an MoE block's MLP beside its experts: not an MLP block of its width with its "
                                   "norm after down, or one with a layer scalar, a per-layer stage or adapters");
      }
      if (k == FLYX_BLOCK_KV_SHARED_MTP) open_kv_shared_mtp(m.get(), *desc, b.kv_shared_mtp);
      // ops::per_layer_input_row's norm has a weight (a flyx_norm may be none only where a block says so)
      if (k == FLYX_BLOCK_PER_LAYER_INPUT && b.per_layer_input.norm.w < 0)
        throw std::runtime_error("a per-layer input block's norm without its weight");
      // its fc_norm per tap, its taps and its own width the target's (as the CUDA backend's bind checks)
      if (k == FLYX_BLOCK_EAGLE4 && (b.eagle4.n_taps < 1 || b.eagle4.n_taps > FLYX_EAGLE4_MAX_TAPS ||
                                     b.eagle4.target_hidden != desc->hidden || b.eagle4.hidden != desc->hidden))
        throw std::runtime_error("eagle4: " + std::to_string(b.eagle4.n_taps) + " taps of width " +
                                 std::to_string(b.eagle4.target_hidden) + " (1.." +
                                 std::to_string(FLYX_EAGLE4_MAX_TAPS) + " of its own width)");
      if (k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DSPINE || k == FLYX_BLOCK_EAGLE4) {
        if (m->dflash >= 0) throw std::runtime_error("more than one drafter of the target's taps");
        m->dflash = i;
        m->dflash_tap_off = m->total_taps;
        m->total_taps += k == FLYX_BLOCK_DSPINE ? b.dspine.n_taps : k == FLYX_BLOCK_EAGLE4 ? b.eagle4.n_taps
                                                                                            : b.dflash2.n_taps;
      }
      if (k == FLYX_BLOCK_GDN) {
        const flyx_gdn_block& G = b.gdn;
        if (G.rule != FLYX_GDN_RULE_DELTA && G.rule != FLYX_GDN_RULE_SSM)
          throw std::runtime_error("a GDN block's rule out of range");
        if (G.state < 0 || G.state >= desc->n_states || desc->states[G.state].kind != FLYX_STATE_GDN ||
            desc->states[G.state].gdn_rule != G.rule)
          throw std::runtime_error("a GDN block and its state of another rule");
        if (G.rule == FLYX_GDN_RULE_SSM &&
            (G.qkv < 0 || G.z < 0 || G.b < 0 || G.a >= 0 || G.D < 0 || G.out_norm.w < 0 || G.out_norm.offset != 0.0 ||
             G.head_order != FLYX_GDN_HEADS_GROUPED || G.out_gate_act || G.body_only ||
             any_adapter(G.lora, FLYX_GDN_LINS)))
          throw std::runtime_error("a Mamba-2 block with a gated delta net's parts, or without its own");
      }
      if (k == FLYX_BLOCK_DSPARK) {
        m->dspark = i;
        m->dspark_tap_off = m->total_taps;
        m->total_taps += b.dspark.n_taps;
      }
      // A target's own adapters (ABI 43, 50; a relative attention's, a sparse MoE's routed experts' and the head's:
      // ABI 92; an attention block's separate gate_lora and interleaved RoPE alignment: ABI 143).
      if (k == FLYX_BLOCK_ATTN || k == FLYX_BLOCK_MLP || k == FLYX_BLOCK_GDN || k == FLYX_BLOCK_REL_ATTN ||
          k == FLYX_BLOCK_MOE || k == FLYX_BLOCK_HEAD) {
        flyx_lora attn_l[5]{};
        int attn_in[5]{}, attn_out[5]{};
        const int attn_n =
            k == FLYX_BLOCK_ATTN ? flyx::interfaces::adapter_sizing::attn_loras(b.attn, attn_l, attn_in, attn_out) : 0;
        const flyx_lora* l = k == FLYX_BLOCK_ATTN       ? attn_l
                             : k == FLYX_BLOCK_MLP      ? b.mlp.lora
                             : k == FLYX_BLOCK_GDN      ? b.gdn.lora
                             : k == FLYX_BLOCK_REL_ATTN ? b.rel_attn.lora
                             : k == FLYX_BLOCK_MOE      ? b.moe.lora
                                                        : &b.head.lora;
        const int n = k == FLYX_BLOCK_ATTN       ? attn_n
                      : k == FLYX_BLOCK_MLP      ? 3
                      : k == FLYX_BLOCK_GDN      ? FLYX_GDN_LINS
                      : k == FLYX_BLOCK_REL_ATTN ? FLYX_REL_LINS
                      : k == FLYX_BLOCK_MOE      ? 3
                                                 : 1;
        const std::string blk = "block " + std::to_string(i);
        auto data = [&](int w) { return static_cast<double*>(const_cast<void*>(m->W[size_t(w)]->data)); };
        auto numel = [&](int w) { return m->W[size_t(w)]->nbytes / sizeof(double); };
        // An adapter's rows (or columns) in another layout than its weight's: reordered to the weight's, as the CUDA
        // backend uploads them (loader/bind.cpp); src(i) the adapter's row (column) that is the weight's i-th.
        auto rows = [&](int w, const std::function<size_t(size_t)>& src) {
          const size_t R = size_t(m->W[size_t(w)]->shape[0]), K = size_t(m->W[size_t(w)]->shape[1]);
          std::vector<double> old(data(w), data(w) + R * K);
          for (size_t r = 0; r < R; ++r) std::copy_n(&old[src(r) * K], K, data(w) + r * K);
        };
        auto cols = [&](int w, const std::function<size_t(size_t)>& src) {
          const size_t R = size_t(m->W[size_t(w)]->shape[0]), K = size_t(m->W[size_t(w)]->shape[1]);
          std::vector<double> old(data(w), data(w) + R * K);
          for (size_t r = 0; r < R; ++r)
            for (size_t c = 0; c < K; ++c) data(w)[r * K + c] = old[r * K + src(c)];
        };
        int in_dims[6]{}, out_dims[6]{};
        if (k == FLYX_BLOCK_ATTN) {
          for (int j = 0; j < attn_n; ++j) in_dims[j] = attn_in[j], out_dims[j] = attn_out[j];
        } else if (k == FLYX_BLOCK_MLP) {
          in_dims[0] = b.mlp.hidden, in_dims[1] = b.mlp.hidden, in_dims[2] = b.mlp.inter;
          out_dims[0] = b.mlp.inter, out_dims[1] = b.mlp.inter, out_dims[2] = b.mlp.hidden;
        } else if (k == FLYX_BLOCK_GDN) {
          const int v = b.gdn.nv * b.gdn.dv, C = flyx_gdn_channels(&b.gdn);
          in_dims[0] = in_dims[1] = in_dims[2] = in_dims[3] = b.gdn.hidden, in_dims[4] = v;
          out_dims[0] = C, out_dims[1] = v, out_dims[2] = b.gdn.nv, out_dims[3] = b.gdn.nv, out_dims[4] = b.gdn.hidden;
        } else if (k == FLYX_BLOCK_REL_ATTN) {
          const int q = b.rel_attn.n_heads * b.rel_attn.head_dim, kv = b.rel_attn.n_kv * b.rel_attn.head_dim;
          const int H = b.rel_attn.hidden;
          in_dims[FLYX_REL_LIN_Q] = H, out_dims[FLYX_REL_LIN_Q] = q;
          in_dims[FLYX_REL_LIN_K] = H, out_dims[FLYX_REL_LIN_K] = kv;
          in_dims[FLYX_REL_LIN_V] = H, out_dims[FLYX_REL_LIN_V] = kv;
          in_dims[FLYX_REL_LIN_O] = q, out_dims[FLYX_REL_LIN_O] = H;
          in_dims[FLYX_REL_LIN_GATE] = H, out_dims[FLYX_REL_LIN_GATE] = q;
          in_dims[FLYX_REL_LIN_REL] = H, out_dims[FLYX_REL_LIN_REL] = b.rel_attn.n_heads * b.rel_attn.d_rel;
        } else if (k == FLYX_BLOCK_HEAD) {
          in_dims[0] = b.head.hidden, out_dims[0] = b.head.vocab;
        }
        bool any = false, saw_dense = false, saw_packed = false;
        for (int j = 0; j < n; ++j) {
          if (l[j].rank < 0 || l[j].rank8 < 0) throw std::runtime_error(blk + ": an adapter of a negative rank");
          if (l[j].rank == 0 && l[j].rank8 > 0)
            throw std::runtime_error(blk + ": a packed adapter must bind 8-bit-only directions in (a, b, rank)");
          if (!l[j].rank) continue;  // none on this linear
          if (!std::isfinite(l[j].scale)) throw std::runtime_error(blk + ": an adapter's scale is not finite");
          any = true;
          if (l[j].a < 0 || l[j].a >= desc->n_weights || l[j].b < 0 || l[j].b >= desc->n_weights)
            throw std::runtime_error(blk + ": an adapter names a weight out of range");
          const flyx_tensor_view *ta = desc->weights[l[j].a].t, *tb = desc->weights[l[j].b].t;
          if (ta && flyx_dtype_is_lora_packed(ta->dtype)) {
            saw_packed = true;
            if (k == FLYX_BLOCK_MOE)
              throw std::runtime_error(blk + ": routed expert stack adapters do not support packed dtypes");
            if (!tb || tb->dtype != ta->dtype)
              throw std::runtime_error(blk + ": packed adapter a and b must share the same packed dtype");
            if (ta->ndim != 2 || tb->ndim != 2 || ta->shape[0] != l[j].rank || ta->shape[1] != in_dims[j] ||
                tb->shape[0] != l[j].rank || tb->shape[1] != out_dims[j])
              throw std::runtime_error(blk + ": a packed adapter whose shape does not match its linear");
            if (l[j].rank8 > 0) {
              if (ta->dtype != FLYX_DT_LORA_Q4_64)
                throw std::runtime_error(blk + ": rank8 anchor requires 4-bit primary adapter");
              if (l[j].a8 < 0 || l[j].a8 >= desc->n_weights || l[j].b8 < 0 || l[j].b8 >= desc->n_weights)
                throw std::runtime_error(blk + ": an adapter's rank8 anchor names a weight out of range");
              const flyx_tensor_view *ta8 = desc->weights[l[j].a8].t, *tb8 = desc->weights[l[j].b8].t;
              if (!ta8 || !tb8 || ta8->dtype != FLYX_DT_LORA_Q8_64 || tb8->dtype != FLYX_DT_LORA_Q8_64 ||
                  ta8->ndim != 2 || tb8->ndim != 2 || ta8->shape[0] != l[j].rank8 || ta8->shape[1] != in_dims[j] ||
                  tb8->shape[0] != l[j].rank8 || tb8->shape[1] != out_dims[j])
                throw std::runtime_error(blk + ": invalid rank8 anchor adapter dtype or shape");
            }
            continue;  // packed weights keep exact float64 dequant values (no round_bf16)
          }
          saw_dense = true;
          if (l[j].rank8 > 0) throw std::runtime_error(blk + ": rank8 requires packed LoRA dtypes");
          auto floats = [](const flyx_tensor_view* t) {
            return t && (t->dtype == FLYX_DT_BF16 || t->dtype == FLYX_DT_F16 || t->dtype == FLYX_DT_F32);
          };
          if (!floats(ta) || !floats(tb))
            throw std::runtime_error(blk + ": an adapter that is not bf16, f16 or f32");
          if (k == FLYX_BLOCK_ATTN &&
              (ta->ndim != 2 || tb->ndim != 2 || ta->shape[0] != l[j].rank || ta->shape[1] != attn_in[j] ||
               tb->shape[0] != attn_out[j] || tb->shape[1] != l[j].rank))
            throw std::runtime_error(blk + ": an attention adapter whose shape does not match its linear");
          // The CUDA backend uploads an f16 or f32 adapter as bf16 (loader/bind.cpp block_lora): the same rounding.
          for (int w : {l[j].a, l[j].b})
            if (desc->weights[w].t->dtype != FLYX_DT_BF16)
              for (size_t e = 0; e < numel(w); ++e) data(w)[e] = flyx::ops::round_bf16(data(w)[e]);
        }
        if (saw_dense && saw_packed)
          throw std::runtime_error(blk + ": cannot mix dense and packed LoRA adapters in the same block");
        // Packed B is stored transposed as B^T [r, out], so permuting output rows permutes columns of b (and b8).
        auto permute_b = [&](const flyx_lora& lr, const std::function<size_t(size_t)>& src) {
          if (m->packed_lora.count(lr.b)) {
            cols(lr.b, src);
            if (lr.rank8 > 0) cols(lr.b8, src);
          } else {
            rows(lr.b, src);
          }
        };
        auto permute_a_cols = [&](const flyx_lora& lr, const std::function<size_t(size_t)>& src) {
          cols(lr.a, src);
          if (lr.rank8 > 0) cols(lr.a8, src);
        };
        if (k == FLYX_BLOCK_ATTN && (b.attn.gate == FLYX_GATE_AFTER_Q || b.attn.gate == FLYX_GATE_PER_HEAD) &&
            b.attn.lora[FLYX_LIN_Q].rank) {
          const flyx_attn_block& A = b.attn;
          if (A.lora_gate != FLYX_GATE_AFTER_Q && A.lora_gate != FLYX_GATE_PER_HEAD)
            throw std::runtime_error(blk + ": an adapter on a gated attention's q whose gate rows' layout it does "
                                     "not say");
          if (A.lora_gate != A.gate) {  // the weight's row r: head hh's q or gate row e -> the adapter's
            const size_t hd = size_t(A.head_dim), q = size_t(A.n_heads) * hd;
            const bool per_head = A.gate == FLYX_GATE_PER_HEAD;
            permute_b(A.lora[FLYX_LIN_Q], [=](size_t r) {
              const size_t hh = per_head ? r / (2 * hd) : r % q / hd, gate = per_head ? r / hd % 2 : r / q;
              return (per_head ? gate * q + hh * hd : (2 * hh + gate) * hd) + r % hd;
            });
          }
        }
        // Interleaved RoPE (FLYX_ROPE_INTERLEAVED): q and k weights stay in GGUF interleaved order on cpu_ref, while
        // PEFT adapters carry b rows in HF split-half order across perm = rot_dim > 0 ? rot_dim : head_dim; permute
        // lora[Q].b and lora[K].b to match GGUF interleaved order.
        if (k == FLYX_BLOCK_ATTN && b.attn.rope_kind == FLYX_ROPE_INTERLEAVED) {
          const flyx_attn_block& A = b.attn;
          if (A.rot_dim < 0 || A.rot_dim > A.head_dim || A.rot_dim % 2 || A.head_dim <= 0 || A.head_dim % 2)
            throw std::runtime_error(blk + ": interleaved rotary with odd or out-of-range head/rot dim");
          const size_t hd = size_t(A.head_dim);
          const size_t perm = size_t(A.rot_dim > 0 ? A.rot_dim : A.head_dim);
          const size_t half = perm / 2;
          const auto to_interleaved = [=](size_t r) {
            const size_t d = r % hd;
            if (d >= perm) return r;
            return (r / hd) * hd + (d % 2 == 0 ? d / 2 : half + d / 2);
          };
          if (A.lora[FLYX_LIN_Q].rank > 0) {
            if (A.gate == FLYX_GATE_NONE || A.gate == FLYX_GATE_SEPARATE) {
              permute_b(A.lora[FLYX_LIN_Q], to_interleaved);
            } else if (A.gate == FLYX_GATE_AFTER_Q) {
              const size_t q = size_t(A.n_heads) * hd;
              permute_b(A.lora[FLYX_LIN_Q], [=](size_t r) { return r < q ? to_interleaved(r) : r; });
            } else {  // FLYX_GATE_PER_HEAD
              permute_b(A.lora[FLYX_LIN_Q], [=](size_t r) { return (r / hd) % 2 == 0 ? to_interleaved(r) : r; });
            }
          }
          if (A.lora[FLYX_LIN_K].rank > 0) permute_b(A.lora[FLYX_LIN_K], to_interleaved);
        }
        if (k == FLYX_BLOCK_GDN && any) {
          const flyx_gdn_block& G = b.gdn;
          if (G.lora_head_order != FLYX_GDN_HEADS_GROUPED && G.lora_head_order != FLYX_GDN_HEADS_TILED)
            throw std::runtime_error(blk + ": GDN adapters in an unknown head order");
          if (G.lora_head_order != G.head_order) {  // the weights' value head v -> the adapter's
            const size_t nk = size_t(G.nk), rep = size_t(G.nv / G.nk), dv = size_t(G.dv), keys = 2 * nk * size_t(G.dk);
            const bool tiled = G.head_order == FLYX_GDN_HEADS_TILED;
            const std::function<size_t(size_t)> head = [=](size_t v) {
              const size_t kh = tiled ? v % nk : v / rep, i = tiled ? v / nk : v % rep;
              return tiled ? kh * rep + i : i * nk + kh;
            };
            const std::function<size_t(size_t)> vrows = [=](size_t r) { return head(r / dv) * dv + r % dv; };
            if (l[FLYX_GDN_LIN_QKV].rank)
              permute_b(l[FLYX_GDN_LIN_QKV], [=](size_t r) { return r < keys ? r : keys + vrows(r - keys); });
            if (l[FLYX_GDN_LIN_Z].rank) permute_b(l[FLYX_GDN_LIN_Z], vrows);
            if (l[FLYX_GDN_LIN_B].rank) permute_b(l[FLYX_GDN_LIN_B], head);
            if (l[FLYX_GDN_LIN_A].rank) permute_b(l[FLYX_GDN_LIN_A], head);
            if (l[FLYX_GDN_LIN_OUT].rank) permute_a_cols(l[FLYX_GDN_LIN_OUT], vrows);
          }
        }
      }
    }
    for (int i = 0; i < desc->n_blocks; ++i) {  // an MTP layer's draft steps run its blocks without adapters
      if (desc->blocks[i].kind != FLYX_BLOCK_MTP) continue;
      const flyx_mtp_block& t = desc->blocks[i].mtp;
      bool any = attn_has_adapter(desc->blocks[t.attn].attn);
      if (desc->blocks[t.mlp].kind == FLYX_BLOCK_MLP) any = any || any_adapter(desc->blocks[t.mlp].mlp.lora, 3);
      if (desc->blocks[t.mlp].kind == FLYX_BLOCK_MOE) {
        const flyx_moe_block& e = desc->blocks[t.mlp].moe;
        any = any || any_adapter(e.lora, 3);
        if (e.has_mlp)  // the MLP beside its experts (checked above: an MLP block)
          any = any || any_adapter(desc->blocks[e.mlp].mlp.lora, 3);
      }
      if (any)
        throw std::runtime_error("an MTP layer with adapters");
      // Its side rows, side_norm(x0), which its MoE routes from, without hyper-connections; without them, its FFN.
      if (const char* why = ac::mtp_rule(*desc, t)) throw std::runtime_error(ac::block_refusal(FLYX_BLOCK_MTP, i, why));
      if (t.has_hc) {
        if (t.hc_attn < 0 || t.hc_attn >= desc->n_blocks || t.hc_ffn < 0 || t.hc_ffn >= desc->n_blocks ||
            t.hc_head < 0 || t.hc_head >= desc->n_blocks ||
            desc->blocks[t.hc_attn].kind != FLYX_BLOCK_HC || desc->blocks[t.hc_ffn].kind != FLYX_BLOCK_HC ||
            desc->blocks[t.hc_head].kind != FLYX_BLOCK_HC)
          throw std::runtime_error("an HC MTP layer without HC blocks");
        const auto& ha = desc->blocks[t.hc_attn].hc;
        const auto& hf = desc->blocks[t.hc_ffn].hc;
        const auto& hh = desc->blocks[t.hc_head].hc;
        if (ha.phase != FLYX_HC_MIX || hf.phase != FLYX_HC_MIX || hh.phase != FLYX_HC_COLLAPSE ||
            ha.streams < 2 || ha.streams > FLYX_MAX_ROWS || ha.streams != hf.streams || ha.streams != hh.streams ||
            ha.hidden != desc->hidden || hf.hidden != desc->hidden || hh.hidden != desc->hidden)
          throw std::runtime_error("invalid HC blocks on MTP drafter");
        if (t.ring < 0 || t.ring >= desc->n_states || desc->states[t.ring].kind != FLYX_STATE_RING ||
            desc->states[t.ring].width != ha.streams * desc->hidden)
          throw std::runtime_error("HC MTP ring width must equal streams * hidden");
        // Its MLP is a body between hyper-connections (the CUDA backend runs it without a norm), an MoE block's too.
        const flyx_block& f = desc->blocks[t.mlp];
        if ((f.kind == FLYX_BLOCK_MLP && !f.mlp.body_only) || (f.kind == FLYX_BLOCK_MOE && !f.moe.body_only))
          throw std::runtime_error("an HC MTP layer's MLP or MoE block must be body_only");
      }
    }
    {
      // The drafters' layers (the MTP layer's blocks, the assistant's) add to no residual of a pass.
      std::vector<char> drafter(size_t(desc->n_blocks), 0);
      for (int i = 0; i < desc->n_blocks; ++i) {
        const flyx_block& b = desc->blocks[i];
        if (b.kind == FLYX_BLOCK_MTP) {
          drafter[size_t(b.mtp.attn)] = 1;
          drafter[size_t(b.mtp.mlp)] = 1;
          if (const int beside = ac::mtp_beside_mlp(*desc, b.mtp); beside >= 0) drafter[size_t(beside)] = 1;
          if (b.mtp.has_hc) {
            drafter[size_t(b.mtp.hc_attn)] = 1;
            drafter[size_t(b.mtp.hc_ffn)] = 1;
            drafter[size_t(b.mtp.hc_head)] = 1;
          }
        } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {  // its layers' range checked above (open_kv_shared_mtp)
          for (int j = 0; j < 2 * b.kv_shared_mtp.layers; ++j) drafter[size_t(b.kv_shared_mtp.first_layer + j)] = 1;
        }
      }
      bool ok = !m->a4.empty();
      // As the CUDA backend's residual16_model: a block with adapters (ABI 43) adds them in float32 to float32 rows,
      // and so does one whose output is normed before its add (Gemma's), an MLP of another activation, a layer scalar
      // or a per-layer stage, a gated delta product (more than one update, the gate before the norm, a norm
      // per head), and an embedding whose rows are scaled.
      for (int i = 0; i < desc->n_blocks && ok; ++i) {
        if (drafter[size_t(i)]) continue;
        const flyx_block& b = desc->blocks[i];
        if (b.kind == FLYX_BLOCK_EMBED)  // the file's table (W holds float64 copies)
          ok = !b.embed.has_norm && embed_scale(b.embed) == 1.0 && desc->weights[b.embed.table].t &&
               desc->weights[b.embed.table].t->dtype == FLYX_DT_BF16;
        else if (b.kind == FLYX_BLOCK_GDN)
          ok = m->a4.count(m->w(b.gdn.out)) > 0 && !any_adapter(b.gdn.lora, FLYX_GDN_LINS) && b.gdn.updates <= 1 &&
               !b.gdn.gate_first && !b.gdn.out_norm_heads;
        else if (b.kind == FLYX_BLOCK_ATTN)  // a QSA indexer reads the float32 rows (CUDA's attn_layer)
          ok = m->a4.count(m->w(b.attn.o)) > 0 && !attn_has_adapter(b.attn) && !b.attn.has_indexer &&
               !b.attn.has_post_norm;
        else if (b.kind == FLYX_BLOCK_MLP)
          ok = m->a4.count(m->w(b.mlp.down)) > 0 && !any_adapter(b.mlp.lora, 3) && !b.mlp.body_only && mlp_plain(b.mlp);
        else if (b.kind == FLYX_BLOCK_REL_ATTN || b.kind == FLYX_BLOCK_MOE || b.kind == FLYX_BLOCK_HC ||
                 b.kind == FLYX_BLOCK_PLE)  // hyper-connections keep their float32 wide residual
          ok = false;
      }
      m->res16 = ok;
      if (opts && opts->verbose)
        std::fprintf(stderr, "cpu_ref: prefill passes of more than 16 rows keep the residual in %s\n",
                     m->res16 ? "bf16" : "float32");
    }
    int n_rings = 0;
    for (const auto& st : m->states) {
      if (st.kind < FLYX_STATE_KV || st.kind > FLYX_STATE_PLE ||
          (st.kind > FLYX_STATE_RING && st.kind < FLYX_STATE_SHORTCONV))  // 4: no state kind
        throw std::runtime_error("state kind " + std::to_string(st.kind) + ": not implemented by cpu_ref");
      if (st.kind == FLYX_STATE_RING) {
        if (++n_rings > 1) throw std::runtime_error("more than one hidden ring");
        m->ring_width = st.width;
      }
    }
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  *out = reinterpret_cast<flyx_bmodel*>(m.release());
  return 0;
}

void close_model(flyx_bmodel* m) { delete as_m(m); }

int lower(flyx_bmodel* bm, const flyx_program* prog, flyx_plan** out) {
  if (prog->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER || prog->sub_rows != 0)
    return fail("lower: CPU reference runs whole prefill passes");
  if (prog->n_checkpoints > 0) return fail("adaptive rounds: not in this backend");
  // ABI 90 (PR 4): the program names the exact path; cpu_ref computes the same bits on every path, so it
  // accepts any in-range value and never auto-chooses (zero decisions). Out-of-range values are refused.
  if (prog->cold_path < FLYX_PROGRAM_COLD_AUTO || prog->cold_path > FLYX_PROGRAM_COLD_CPU)
    return fail("lower: no such cold_path");
  if (prog->order < FLYX_PROGRAM_ORDER_AUTO || prog->order > FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("lower: no such order");
  RefModel* m = as_m(bm);
  if (prog->phase == FLYX_PHASE_VISION) {
    if (prog->max_rows < 1 || prog->n_nodes < 1 || !prog->nodes) return fail("vision program: empty");
    bool has_class = false;
    for (int i = 0; i < prog->n_nodes; ++i) {
      const flyx_node& n = prog->nodes[i];
      if (n.kind != FLYX_NODE_RUN || n.block < 0 || n.block >= int(m->blocks.size()))
        return fail("vision program: invalid node");
      const auto& block = m->block(n.block);
      const int k = block.kind;
      if (k == FLYX_BLOCK_VISION_STEM) {
        has_class = block.vision_stem.cls_token >= 0;
        if (!flyx::ops::vision_pos_supported(block.vision_stem.pos_mode, has_class))
          return fail("vision program: unsupported stem position mode");
      }
      if (k == FLYX_BLOCK_VIT_ATTN && !flyx::ops::vision_rope_supported(block.vit_attn.rope_mode, has_class))
        return fail("vision program: unsupported attention rotary mode");
      if (k == FLYX_BLOCK_VIT_ATTN && (block.vit_attn.window < 0 || (block.vit_attn.window > 0 && has_class)))
        return fail("vision program: attention windows of no patches or beside class rows");
      if (k == FLYX_BLOCK_VISION_MERGE &&
          (block.vision_merge.fc2_out < 0 ||
           (block.vision_merge.fc2_out > 0 &&
            (block.vision_merge.fc1 < 0 || block.vision_merge.fc2 < 0 || block.vision_merge.fc3 < 0))))
        return fail("vision program: a projector's third linear without its first two");
      if (k == FLYX_BLOCK_VISION_MERGE && !flyx::ops::vision_merge_supported(block.vision_merge.merge_mode))
        return fail("vision program: unsupported merge mode");
      if (k < FLYX_BLOCK_VISION_STEM || k > FLYX_BLOCK_VISION_MERGE)
        return fail("vision program: non-vision block kind " + std::to_string(k));
    }
    if (m->block(prog->nodes[0].block).kind != FLYX_BLOCK_VISION_STEM)
      return fail("vision program: must begin with a vision_stem block");
    auto p = std::make_unique<RefPlan>();
    p->m = m;
    p->phase = FLYX_PHASE_VISION;
    p->width = 0;
    p->max_rows = prog->max_rows;
    p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
    *out = reinterpret_cast<flyx_plan*>(p.release());
    return 0;
  }
  bool given_tree = false;
  int most = 0;  // drafts the round may verify: up to a full round of given ones, else what its drafter proposes
  for (int i = 0; i < prog->n_nodes; ++i) {
    const flyx_node& n = prog->nodes[i];
    const bool none = n.kind == FLYX_NODE_ACCEPT || n.kind == FLYX_NODE_COMMIT || n.kind == FLYX_NODE_GIVEN ||
                      n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE ||
                      n.kind == FLYX_NODE_LOOP_NEXT || n.kind == FLYX_NODE_RES_MIX;
    if (!none && (n.block < 0 || n.block >= int(m->blocks.size()))) return fail("node names block " + std::to_string(n.block));
    if (n.kind == FLYX_NODE_GIVEN) most = FLYX_MAX_ROWS - 1;
    if (n.kind == FLYX_NODE_GIVEN && n.arg1 == FLYX_GIVEN_TREE) given_tree = true;
    if (n.kind == FLYX_NODE_DRAFT && n.arg1 != 0)
      return fail("tree rounds: not in this backend");
    if (n.kind == FLYX_NODE_DRAFT) {
      const flyx_block& b = m->block(n.block);
      most = b.kind == FLYX_BLOCK_DFLASH2  ? std::max(b.dflash2.block, FLYX_MAX_ROWS) - 1
             : b.kind == FLYX_BLOCK_DSPARK ? b.dspark.block - 1
             : b.kind == FLYX_BLOCK_DSPINE ? b.dspine.block - 1  // the rows it was made for: no wider block
             : b.kind == FLYX_BLOCK_MTP || b.kind == FLYX_BLOCK_EAGLE4 || b.kind == FLYX_BLOCK_KV_SHARED_MTP
                 ? FLYX_MAX_ROWS - 1
                                           : 0;
    }
  }
  if (prog->width > most) return fail("round width exceeds what the drafter can propose");
  auto p = std::make_unique<RefPlan>();
  if (given_tree) {
    // The serial path oracle is currently validated for the hyper-connected trunk only.
    if (std::none_of(m->blocks.begin(), m->blocks.end(), [](const auto& b) { return b.kind == FLYX_BLOCK_HC; }))
      return fail("tree rounds: not in this backend");
    for (int i = 0; i < prog->n_nodes; ++i) {
      const int k = prog->nodes[i].kind;
      if (k != FLYX_NODE_RUN && k != FLYX_NODE_ACCEPT && k != FLYX_NODE_COMMIT && k != FLYX_NODE_GIVEN)
        return fail("cpu_ref: given-tree verification with persistent drafter context is unsupported");
    }
  }
  p->given_tree = given_tree;
  p->m = m;
  p->phase = prog->phase;
  p->width = prog->width;
  p->max_rows = prog->max_rows;
  p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
  *out = reinterpret_cast<flyx_plan*>(p.release());
  return 0;
}

void plan_free(flyx_plan* p) { delete as_p(p); }

int seq_new(flyx_bmodel* bm, int32_t max_ctx, flyx_seq** out) {
  RefModel* m = as_m(bm);
  try {
    auto s = std::make_unique<RefSeq>();
    s->m = m;
    s->max_ctx = max_ctx;
    s->K.assign(m->states.size(), {});
    s->V.assign(m->states.size(), {});
    for (size_t i = 0; i < m->states.size(); ++i) {
      const auto& st = m->states[i];
      if (st.kind == FLYX_STATE_INDEXER) s->K[i].assign(1, Vec(size_t(max_ctx) * (st.head_dim + 3)));
      if (st.kind == FLYX_STATE_KV) {
        s->K[i].assign(size_t(st.layers), Vec(size_t(max_ctx) * st.n_kv * st.head_dim, 0.0));
        s->V[i].assign(size_t(st.layers), Vec(size_t(max_ctx) * st.n_kv * st.head_dim, 0.0));
      }
    }
    if (m->ring_width) s->hidden_at.assign((size_t(max_ctx) + FLYX_MAX_ROWS) * m->ring_width, 0.0);
    reset_state(s.get());
    ensure_slot_buffers(s.get());
    *out = reinterpret_cast<flyx_seq*>(s.release());
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

void seq_free(flyx_seq* s) { delete as_s(s); }

bool validate_capture(const RefModel* m, const flyx_activation_capture* cap, std::string* err) {
  if (!cap) return true;
  if (cap->n_hooks < 0 || (cap->n_hooks > 0 && !cap->hooks))
    return *err = "prefill_ex: invalid activation capture hooks", false;
  if (cap->n_positions < 0 || (cap->n_positions > 0 && !cap->positions))
    return *err = "prefill_ex: invalid activation capture positions", false;
  for (int32_t i = 0; i < cap->n_positions; ++i) {
    if (cap->positions[i] < 0 || (i > 0 && cap->positions[i] <= cap->positions[i - 1]))
      return *err = "prefill_ex: capture positions must be non-negative and strictly ascending", false;
  }
  for (int32_t i = 0; i < cap->n_hooks; ++i) {
    const flyx_activation_hook& h = cap->hooks[i];
    if (h.block < 0 || h.block >= int(m->blocks.size()))
      return *err = "prefill_ex: capture hook block out of range", false;
    if ((h.want_in != 0 && h.want_in != 1) || (h.want_out != 0 && h.want_out != 1) || (!h.want_in && !h.want_out))
      return *err = "prefill_ex: capture hook want_in/want_out invalid", false;
    if ((h.want_in && !h.in_dst) || (h.want_out && !h.out_dst))
      return *err = "prefill_ex: capture hook missing destination buffer", false;
    const flyx_block& blk = m->blocks[size_t(h.block)];
    if (blk.kind == FLYX_BLOCK_ATTN) {
      if (h.proj < FLYX_PROJ_ATTN_Q || h.proj > FLYX_PROJ_ATTN_GATE)
        return *err = "prefill_ex: non-attention projection hooked on attention block", false;
      if (h.proj == FLYX_PROJ_ATTN_GATE && blk.attn.gate == FLYX_GATE_NONE)
        return *err = "prefill_ex: attn.gate hooked on ungated attention block", false;
      if (h.proj == FLYX_PROJ_ATTN_K && blk.attn.kv_shared)
        return *err = "prefill_ex: attn.k hooked on kv_shared attention block", false;
      if (h.proj == FLYX_PROJ_ATTN_V && (blk.attn.kv_shared || blk.attn.v_from_k))
        return *err = "prefill_ex: attn.v hooked on kv_shared/v_from_k attention block", false;
    } else if (blk.kind == FLYX_BLOCK_GDN) {
      if (h.proj < FLYX_PROJ_GDN_QKV || h.proj > FLYX_PROJ_GDN_OUT)
        return *err = "prefill_ex: non-GDN projection hooked on GDN block", false;
      if (h.proj == FLYX_PROJ_GDN_A && (blk.gdn.rule == FLYX_GDN_RULE_SSM || blk.gdn.a < 0))
        return *err = "prefill_ex: gdn.a hooked on GDN/SSM block without 'a' projection", false;
    } else if (blk.kind == FLYX_BLOCK_MLP) {
      if (h.proj < FLYX_PROJ_MLP_GATE || h.proj > FLYX_PROJ_MLP_DOWN)
        return *err = "prefill_ex: non-MLP projection hooked on MLP block", false;
      if (h.proj == FLYX_PROJ_MLP_GATE && (blk.mlp.act == FLYX_MOE_RELU2 || blk.mlp.gate < 0))
        return *err = "prefill_ex: mlp.gate hooked on gateless MLP block", false;
    } else {
      return *err = "prefill_ex: activation capture unsupported on block kind " + std::to_string(blk.kind), false;
    }
  }
  return true;
}

int prefill_ex(flyx_plan* bp, flyx_seq* bs, const flyx_prefill_input* in, const flyx_gen_params* sample) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_PREFILL) return fail("not a prefill plan");
  if (!in || !in->tokens) return fail("prefill_ex: null input");
  const int32_t n = in->n;
  if (n <= 0 || n > p->max_rows) return fail("prefill chunk size out of range");
  if (!flyx_room(s->position + n, s->max_ctx)) return fail("context is full");
  if (in->n_embeds < 0 || (in->n_embeds > 0 && (!in->embeds || !in->embed_rows)))
    return fail("prefill_ex: invalid external embeddings");
  std::string cap_err;
  if (!validate_capture(s->m, in->capture, &cap_err)) return fail(cap_err);
  if (in->score) {
    if (!in->score->targets || !in->score->out) return fail("prefill_ex: score requires non-null targets and out");
    if (in->score->top_logprobs < 0 || in->score->top_logprobs > FLYX_MAX_TOP_LOGPROBS)
      return fail("prefill_ex: score top_logprobs out of range");
    int head_vocab = s->m->vocab;
    for (const flyx_node& nd : p->nodes) {
      if (nd.kind == FLYX_NODE_RUN && nd.arg0 && s->m->block(nd.block).kind == FLYX_BLOCK_HEAD) {
        const auto& hb = s->m->block(nd.block).head;
        head_vocab = hb.vocab_out > 0 ? hb.vocab_out : hb.vocab;
        break;
      }
    }
    for (int32_t r = 0; r < n; ++r) {
      const int32_t tid = in->score->targets[r];
      if (tid < -1 || tid >= head_vocab) return fail("prefill_ex: score target token out of range");
    }
  }
  try {
    s->tok.assign(in->tokens, in->tokens + n);
    s->embed_override.clear();
    for (int32_t i = 0; i < in->n_embeds; ++i) {
      const int32_t r = in->embed_rows[i];
      if (r < 0 || r >= n) return fail("prefill_ex: embed_rows index out of range");
      s->embed_override[r] = in->embeds + size_t(i) * size_t(s->m->hidden);
    }
    s->pos_3d = in->pos_3d;
    s->capture = (in->capture && in->capture->n_hooks > 0 && in->capture->n_positions > 0) ? in->capture : nullptr;
    s->score = in->score;
    s->rows = n;
    s->start = s->position;
    s->sample_last = sample != nullptr;
    if (sample) s->gen = *sample;
    s->noop = false;
    // A prefill changes the current state in place: older rounds stay foldable,
    // but the current slot no longer starts a recorded round.
    s->slot[cur_slot(s)].replay_valid = false;
    s->head_pos = -1;
    run_nodes(p, s);
    s->capture = nullptr;
    s->score = nullptr;
    if (in->pos_3d) {
      s->prev_pos3d[0] = in->pos_3d[size_t(n - 1) * 3 + 0];
      s->prev_pos3d[1] = in->pos_3d[size_t(n - 1) * 3 + 1];
      s->prev_pos3d[2] = in->pos_3d[size_t(n - 1) * 3 + 2];
      s->prev_pos3d_at = s->position + n - 1;
    } else {
      s->prev_pos3d_at = -1;
    }
    s->embed_override.clear();
    s->pos_3d = nullptr;
    if (in->set_rope_delta) s->rope_delta = in->rope_delta;
    s->position += n;
    s->stopped = false;
    if (sample) {
      s->anchor = s->choice[n - 1];
      count_token(s, s->anchor);
      flyx_round_result r{};
      r.seq_no = ++s->seq_no;
      r.n_tokens = 1;
      r.tokens[0] = s->anchor;
      r.position = s->position;
      s->ring.push_back(r);
      if (sample->want_logprobs && int(s->row_logprobs.size()) >= n)
        record_ring_logprobs(s, r.seq_no, {s->row_logprobs[size_t(n - 1)]});
    }
  } catch (const std::exception& e) {
    s->head_pos = -1;
    s->embed_override.clear();
    s->pos_3d = nullptr;
    s->capture = nullptr;
    s->score = nullptr;
    return fail(e.what());
  }
  return 0;
}

int prefill(flyx_plan* bp, flyx_seq* bs, const int32_t* tokens, int32_t n, const flyx_gen_params* sample) {
  flyx_prefill_input in{};
  in.tokens = tokens;
  in.n = n;
  return prefill_ex(bp, bs, &in, sample);
}

// ---- Stateless Vision Encoder (ABI 44) --------------------------------------------------

struct VisionState {
  std::vector<int32_t> class_segments;
  int rows = 0;
  int width = 0;
  Vec x;
  const int32_t* grid_thw = nullptr;
  int n_grids = 0;
  const int32_t* cu_seqlens = nullptr;
  int n_segs = 0;
};

void run_vision_stem(const RefModel* M, const flyx_vision_stem_block& B, const flyx_vision_input* in,
                     VisionState* vs) {
  if (in->patch_dim != B.in_dim)
    throw std::runtime_error("vision_stem: patch_dim mismatch (" + std::to_string(in->patch_dim) + " vs " +
                             std::to_string(B.in_dim) + ")");
  const int N = in->n_patches, H = B.hidden;
  Vec inp(size_t(N) * size_t(B.in_dim));
  for (size_t i = 0; i < inp.size(); ++i) inp[i] = double(in->patches[i]);
  vs->rows = N;
  vs->width = H;
  vs->x.assign(size_t(N) * size_t(H), 0.0);
  if (B.patch_w2 >= 0) {
    const int half = B.in_dim / 2;
    Vec p0(size_t(N) * size_t(half)), p1(size_t(N) * size_t(half)), y1(size_t(N) * size_t(H));
    for (int r = 0; r < N; ++r) {
      std::copy_n(&inp[size_t(r) * B.in_dim], half, &p0[size_t(r) * half]);
      std::copy_n(&inp[size_t(r) * B.in_dim + half], half, &p1[size_t(r) * half]);
    }
    lin(M, B.patch_w, p0.data(), N, half, H, vs->x.data(), N);
    lin(M, B.patch_w2, p1.data(), N, half, H, y1.data(), N);
    for (size_t i = 0; i < vs->x.size(); ++i) vs->x[i] += y1[i];
  } else {
    lin(M, B.patch_w, inp.data(), N, B.in_dim, H, vs->x.data(), N);
  }
  if (B.patch_b >= 0) add_bias(vs->x.data(), H, M->vec(B.patch_b).data(), N, H);
  if (B.pos_mode == FLYX_VPOS_ADD_FIXED && B.pos_w >= 0) {
    const Vec& pos = M->vec(B.pos_w);
    const int pos_rows = int(pos.size()) / H;
    if (pos_rows <= 0) throw std::runtime_error("vision_stem: pos_w has fewer than H elements");
    for (int r = 0; r < N; ++r) {
      const size_t idx = size_t(r % pos_rows) * H;
      for (int c = 0; c < H; ++c) vs->x[size_t(r) * H + c] += pos[idx + c];
    }
  } else if ((B.pos_mode == FLYX_VPOS_BILINEAR_2D || B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
              B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) &&
             B.pos_w >= 0) {
    const Vec& pos = M->vec(B.pos_w);
    if (B.pos_grid_h <= 0 || B.pos_grid_w <= 0 ||
        size_t(B.pos_grid_h) * size_t(B.pos_grid_w) * size_t(H) > pos.size())
      throw std::runtime_error("vision_stem: pos_grid_h * pos_grid_w exceeds pos_w rows");
    vision_pos_embed_bilinear_add(vs->x.data(), pos.data(), B.pos_grid_h, B.pos_grid_w, H, vs->grid_thw, vs->n_grids,
                                  B.merge_size, B.pos_mode != FLYX_VPOS_BILINEAR_2D,
                                  B.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO);
  }
  if (B.cls_token >= 0) {
    vs->class_segments = vision_class_segments(*in);
    vs->cu_seqlens = vs->class_segments.data();
    vs->n_segs = in->n_grids;
    vs->rows = vs->class_segments.back();
    Vec cls = M->vec(B.cls_token);
    if (cls.size() != size_t(H)) throw std::runtime_error("invalid vision class vector");
    if (B.cls_position >= 0) {
      const auto& pos = M->vec(B.cls_position);
      if (pos.size() != cls.size()) throw std::runtime_error("invalid vision class position");
      for (int i = 0; i < H; ++i) cls[i] += pos[i];
    }
    Vec expanded(size_t(vs->rows) * H);
    for (int g = 0; g < vs->n_grids; ++g) {
      const int start = vs->cu_seqlens[g];
      auto dst = expanded.begin() + size_t(start) * H;
      std::copy(cls.begin(), cls.end(), dst);
      std::copy_n(vs->x.data() + size_t(start - g) * H, size_t(vs->cu_seqlens[g + 1] - start - 1) * H, dst + H);
    }
    vs->x.swap(expanded);
  }
  if (B.pre_norm.w >= 0 || B.pre_norm.b >= 0) {
    Vec tmp(static_cast<size_t>(H));
    for (int r = 0; r < vs->rows; ++r) {
      vnorm(M, B.pre_norm, &vs->x[size_t(r) * H], H, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &vs->x[size_t(r) * H]);
    }
  }
}

void run_vit_attn(const RefModel* M, const flyx_vit_attn_block& B, VisionState* vs) {
  const int N = vs->rows, H = B.hidden, nh = B.n_heads, hd = B.head_dim;
  const int proj_w = nh * hd;
  Vec h(size_t(N) * H);
  for (int r = 0; r < N; ++r) vnorm(M, B.norm, &vs->x[size_t(r) * H], H, &h[size_t(r) * H]);
  Vec Q(size_t(N) * proj_w), K(size_t(N) * proj_w), V(size_t(N) * proj_w);
  if (B.qkv >= 0) {
    Vec qkv(size_t(N) * 3 * proj_w);
    lin(M, B.qkv, h.data(), N, H, 3 * proj_w, qkv.data(), N);
    if (B.qkv_b >= 0) add_bias(qkv.data(), 3 * proj_w, M->vec(B.qkv_b).data(), N, 3 * proj_w);
    for (int r = 0; r < N; ++r) {
      const double* row = &qkv[size_t(r) * 3 * proj_w];
      std::copy_n(row, proj_w, &Q[size_t(r) * proj_w]);
      std::copy_n(row + proj_w, proj_w, &K[size_t(r) * proj_w]);
      std::copy_n(row + 2 * proj_w, proj_w, &V[size_t(r) * proj_w]);
    }
  } else {
    lin(M, B.q, h.data(), N, H, proj_w, Q.data(), N);
    lin(M, B.k, h.data(), N, H, proj_w, K.data(), N);
    lin(M, B.v, h.data(), N, H, proj_w, V.data(), N);
    if (B.q_b >= 0) add_bias(Q.data(), proj_w, M->vec(B.q_b).data(), N, proj_w);
    if (B.k_b >= 0) add_bias(K.data(), proj_w, M->vec(B.k_b).data(), N, proj_w);
    if (B.v_b >= 0) add_bias(V.data(), proj_w, M->vec(B.v_b).data(), N, proj_w);
  }
  if (B.q_norm.w >= 0 || B.k_norm.w >= 0) {
    Vec tmp(static_cast<size_t>(hd));
    for (int r = 0; r < N; ++r) {
      for (int hh = 0; hh < nh; ++hh) {
        if (B.q_norm.w >= 0) {
          vnorm(M, B.q_norm, &Q[(size_t(r) * nh + hh) * hd], hd, tmp.data());
          std::copy(tmp.begin(), tmp.end(), &Q[(size_t(r) * nh + hh) * hd]);
        }
        if (B.k_norm.w >= 0) {
          vnorm(M, B.k_norm, &K[(size_t(r) * nh + hh) * hd], hd, tmp.data());
          std::copy(tmp.begin(), tmp.end(), &K[(size_t(r) * nh + hh) * hd]);
        }
      }
    }
  }
  if (B.rope_mode != FLYX_VROPE_NONE) {
    std::vector<int32_t> ch, cw;
    vision_spatial_coords(vs->grid_thw, vs->n_grids, B.merge_size, &ch, &cw, !vs->class_segments.empty());
    if (int(ch.size()) != N) throw std::runtime_error("vit_attn: grid_thw patch count mismatch");
    for (int r = 0; r < N; ++r)
      for (int hh = 0; hh < nh; ++hh) {
        rope_2d_axial(&Q[(size_t(r) * nh + hh) * hd], ch[size_t(r)], cw[size_t(r)], B.theta, hd, B.rope_mode);
        rope_2d_axial(&K[(size_t(r) * nh + hh) * hd], ch[size_t(r)], cw[size_t(r)], B.theta, hd, B.rope_mode);
      }
  }
  Vec out(size_t(N) * proj_w, 0.0);
  const double scale = 1.0 / std::sqrt(double(hd));
  const int n_segs = vs->n_segs > 0 ? vs->n_segs : 1;
  const int32_t fallback[2] = {0, N};
  if (vs->n_segs > 0 && !vs->cu_seqlens) throw std::runtime_error("vit_attn: n_segs > 0 with null cu_seqlens");
  const int32_t* cu = vs->n_segs > 0 ? vs->cu_seqlens : fallback;
  for (int i = 0; i <= n_segs; ++i) {
    if (cu[i] < 0 || cu[i] > N || (i > 0 && cu[i] < cu[i - 1]))
      throw std::runtime_error("vit_attn: cu_seqlens out of range or non-monotonic");
  }
  if (B.window > 0) {  // each window's rows gathered, attending among themselves, then put back
    if (!vs->class_segments.empty()) throw std::runtime_error("vit_attn: windows beside class rows");
    std::vector<int32_t> order, bounds;
    vision_window_order(vs->grid_thw, vs->n_grids, B.merge_size, B.window, &order, &bounds);
    if (int(order.size()) != N) throw std::runtime_error("vit_attn: grid_thw patch count mismatch");
    Vec q(size_t(N) * proj_w), k(size_t(N) * proj_w), v(size_t(N) * proj_w), o(size_t(N) * proj_w);
    for (int i = 0; i < N; ++i)
      for (auto [from, to] : {std::pair{&Q, &q}, {&K, &k}, {&V, &v}})
        std::copy_n(&(*from)[size_t(order[size_t(i)]) * proj_w], proj_w, &(*to)[size_t(i) * proj_w]);
    for (size_t w = 0; w + 1 < bounds.size(); ++w)
      for (int r = bounds[w]; r < bounds[w + 1]; ++r)
        for (int hh = 0; hh < nh; ++hh)
          attend_range(&q[(size_t(r) * nh + hh) * hd], k.data(), v.data(), bounds[w], bounds[w + 1], nh, hd, hh, scale,
                       &o[(size_t(r) * nh + hh) * hd]);
    for (int i = 0; i < N; ++i)
      std::copy_n(&o[size_t(i) * proj_w], proj_w, &out[size_t(order[size_t(i)]) * proj_w]);
  } else {
    for (int seg = 0; seg < n_segs; ++seg) {
      const int s0 = cu[seg], s1 = cu[seg + 1];
      for (int r = s0; r < s1; ++r)
        for (int hh = 0; hh < nh; ++hh)
          attend_range(&Q[(size_t(r) * nh + hh) * hd], K.data(), V.data(), s0, s1, nh, hd, hh, scale,
                       &out[(size_t(r) * nh + hh) * hd]);
    }
  }
  Vec y(size_t(N) * H);
  lin(M, B.o, out.data(), N, proj_w, H, y.data(), N);
  if (B.o_b >= 0) add_bias(y.data(), H, M->vec(B.o_b).data(), N, H);
  const double* ls = B.layer_scale >= 0 ? M->vec(B.layer_scale).data() : nullptr;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < H; ++c)
      vs->x[size_t(r) * H + c] += ls ? y[size_t(r) * H + c] * ls[c] : y[size_t(r) * H + c];
}

void run_vit_mlp(const RefModel* M, const flyx_vit_mlp_block& B, VisionState* vs) {
  const int N = vs->rows, H = B.hidden, I = B.inter;
  Vec h(size_t(N) * H);
  for (int r = 0; r < N; ++r) vnorm(M, B.norm, &vs->x[size_t(r) * H], H, &h[size_t(r) * H]);
  Vec mid(size_t(N) * I);
  lin(M, B.fc1, h.data(), N, H, I, mid.data(), N);
  if (B.fc1_b >= 0) add_bias(mid.data(), I, M->vec(B.fc1_b).data(), N, I);
  if (B.gated) {
    Vec g(size_t(N) * I);
    lin(M, B.gate, h.data(), N, H, I, g.data(), N);
    if (B.gate_b >= 0) add_bias(g.data(), I, M->vec(B.gate_b).data(), N, I);
    for (size_t i = 0; i < mid.size(); ++i) mid[i] = vact(g[i], B.act) * mid[i];
  } else {
    for (double& v : mid) v = vact(v, B.act);
  }
  Vec y(size_t(N) * H);
  lin(M, B.fc2, mid.data(), N, I, H, y.data(), N);
  if (B.fc2_b >= 0) add_bias(y.data(), H, M->vec(B.fc2_b).data(), N, H);
  const double* ls = B.layer_scale >= 0 ? M->vec(B.layer_scale).data() : nullptr;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < H; ++c)
      vs->x[size_t(r) * H + c] += ls ? y[size_t(r) * H + c] * ls[c] : y[size_t(r) * H + c];
}

void run_vision_merge(const RefModel* M, const flyx_vision_merge_block& B, VisionState* vs) {
  if (!vs->class_segments.empty()) {
    for (int g = 0; g < vs->n_grids; ++g) {
      const int start = vs->class_segments[g];
      const size_t count = size_t(vs->class_segments[g + 1] - start - 1) * vs->width;
      std::memmove(vs->x.data() + size_t(start - g) * vs->width, vs->x.data() + size_t(start + 1) * vs->width,
                   count * sizeof(double));
    }
    vs->rows -= vs->n_grids;
    vs->x.resize(size_t(vs->rows) * vs->width);
    vs->class_segments.clear();
  }
  const int N = vs->rows, H = B.in_hidden;
  const int m = std::max(1, B.merge_size);
  const int group = m * m;
  if (!B.post_norm && (B.norm.w >= 0 || B.norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(H));
    for (int r = 0; r < N; ++r) {
      vnorm(M, B.norm, &vs->x[size_t(r) * H], H, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &vs->x[size_t(r) * H]);
    }
  }
  int out_rows = N;
  int merged_dim = H;
  Vec cur;
  if (B.merge_mode == FLYX_VMERGE_SPATIAL_CONCAT) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H * group;
    cur = std::move(vs->x);  // already contiguous in spatial-merge order!
  } else if (B.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H * group;
    cur.resize(size_t(out_rows) * merged_dim);
    vision_interleave_blocks(vs->x.data(), out_rows, group, H, cur.data());
  } else if (B.merge_mode == FLYX_VMERGE_AVG_POOL_2D) {
    if (N % group != 0) throw std::runtime_error("vision_merge: patch count not divisible by merge_size^2");
    out_rows = N / group;
    merged_dim = H;
    cur.resize(size_t(out_rows) * merged_dim);
    vision_avg_pool_blocks(vs->x.data(), out_rows, group, H, cur.data());
  } else {
    cur = std::move(vs->x);
  }
  if (B.post_norm && (B.norm.w >= 0 || B.norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(merged_dim));
    for (int r = 0; r < out_rows; ++r) {
      vnorm(M, B.norm, &cur[size_t(r) * merged_dim], merged_dim, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &cur[size_t(r) * merged_dim]);
    }
  }
  const bool has_fc1 = B.fc1 >= 0, has_fc2 = B.fc2 >= 0, third = B.fc2_out > 0;
  if (third && !(has_fc1 && has_fc2 && B.fc3 >= 0))
    throw std::runtime_error("vision_merge: a third linear without its first two");
  Vec proj;
  if (has_fc1 && has_fc2) {
    Vec mid(size_t(out_rows) * B.fc1_out);
    lin(M, B.fc1, cur.data(), out_rows, merged_dim, B.fc1_out, mid.data(), out_rows);
    if (B.fc1_b >= 0) add_bias(mid.data(), B.fc1_out, M->vec(B.fc1_b).data(), out_rows, B.fc1_out);
    for (double& v : mid) v = vact(v, B.act);
    const int fc2_out = third ? B.fc2_out : B.out_hidden;  // a third linear after it: fc2's own width
    proj.resize(size_t(out_rows) * fc2_out);
    lin(M, B.fc2, mid.data(), out_rows, B.fc1_out, fc2_out, proj.data(), out_rows);
    if (B.fc2_b >= 0) add_bias(proj.data(), fc2_out, M->vec(B.fc2_b).data(), out_rows, fc2_out);
    if (third) {  // out = out_norm(fc3(act2(fc2(...))))
      for (double& v : proj) v = vact(v, B.act2);
      Vec out(size_t(out_rows) * B.out_hidden);
      lin(M, B.fc3, proj.data(), out_rows, fc2_out, B.out_hidden, out.data(), out_rows);
      if (B.fc3_b >= 0) add_bias(out.data(), B.out_hidden, M->vec(B.fc3_b).data(), out_rows, B.out_hidden);
      proj = std::move(out);
    }
  } else if (has_fc2) {
    proj.resize(size_t(out_rows) * B.out_hidden);
    lin(M, B.fc2, cur.data(), out_rows, merged_dim, B.out_hidden, proj.data(), out_rows);
    if (B.fc2_b >= 0) add_bias(proj.data(), B.out_hidden, M->vec(B.fc2_b).data(), out_rows, B.out_hidden);
  } else if (has_fc1) {
    proj.resize(size_t(out_rows) * B.out_hidden);
    lin(M, B.fc1, cur.data(), out_rows, merged_dim, B.out_hidden, proj.data(), out_rows);
    if (B.fc1_b >= 0) add_bias(proj.data(), B.out_hidden, M->vec(B.fc1_b).data(), out_rows, B.out_hidden);
  } else {
    proj = std::move(cur);
  }
  if (third && (B.out_norm.w >= 0 || B.out_norm.b >= 0)) {
    Vec tmp(static_cast<size_t>(B.out_hidden));
    for (int r = 0; r < out_rows; ++r) {
      vnorm(M, B.out_norm, &proj[size_t(r) * B.out_hidden], B.out_hidden, tmp.data());
      std::copy(tmp.begin(), tmp.end(), &proj[size_t(r) * B.out_hidden]);
    }
  }
  vs->rows = out_rows;
  vs->width = B.out_hidden;
  vs->x = std::move(proj);
}

// The most patches of one image encode_vision encodes: any number (host memory), or the option vision_room's.
int vision_room(flyx_plan* bp, int32_t* out_patches) {
  RefPlan* p = as_p(bp);
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("vision_room: not a vision plan");
  if (!out_patches) return fail("vision_room: null output");
  *out_patches = p->m->vision_room >= 0 ? p->m->vision_room : INT32_MAX;
  return 0;
}

int encode_vision(flyx_plan* bp, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows) {
  RefPlan* p = as_p(bp);
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("encode_vision: not a vision plan");
  if (!in || !in->patches || in->n_patches <= 0 || in->patch_dim <= 0) return fail("encode_vision: invalid input");
  if (!in->grid_thw || in->n_grids <= 0) return fail("encode_vision: invalid grid_thw");
  if (!out_embeds || out_cap_rows <= 0) return fail("encode_vision: invalid output buffer");
  try {
    int merge_size = 1;
    for (const flyx_node& n : p->nodes) {
      const flyx_block& b = p->m->block(n.block);
      if (b.kind == FLYX_BLOCK_VISION_STEM) merge_size = std::max(merge_size, std::max(1, b.vision_stem.merge_size));
      else if (b.kind == FLYX_BLOCK_VIT_ATTN) merge_size = std::max(merge_size, std::max(1, b.vit_attn.merge_size));
    }
    size_t total_patches = 0;
    for (int g = 0; g < in->n_grids; ++g) {
      const int T = in->grid_thw[g * 3 + 0];
      const int H = in->grid_thw[g * 3 + 1];
      const int W = in->grid_thw[g * 3 + 2];
      if (T <= 0 || H <= 0 || W <= 0 || (H % merge_size) != 0 || (W % merge_size) != 0)
        throw std::runtime_error("encode_vision: grid_thw dimensions invalid or not divisible by merge_size");
      total_patches += size_t(T) * size_t(H) * size_t(W);
    }
    if (total_patches != size_t(in->n_patches))
      throw std::runtime_error("encode_vision: grid_thw total patches != n_patches");
    VisionState vs{};
    vs.grid_thw = in->grid_thw;
    vs.n_grids = in->n_grids;
    vs.cu_seqlens = in->cu_seqlens;
    vs.n_segs = in->n_segs;
    for (const flyx_node& n : p->nodes) {
      const flyx_block& b = p->m->block(n.block);
      switch (b.kind) {
        case FLYX_BLOCK_VISION_STEM: run_vision_stem(p->m, b.vision_stem, in, &vs); break;
        case FLYX_BLOCK_VIT_ATTN: run_vit_attn(p->m, b.vit_attn, &vs); break;
        case FLYX_BLOCK_VIT_MLP: run_vit_mlp(p->m, b.vit_mlp, &vs); break;
        case FLYX_BLOCK_VISION_MERGE: run_vision_merge(p->m, b.vision_merge, &vs); break;
        default: throw std::runtime_error("encode_vision: unsupported block kind " + std::to_string(b.kind));
      }
    }
    if (vs.rows > out_cap_rows) return fail("encode_vision: output buffer too small");
    for (size_t i = 0; i < vs.x.size(); ++i) out_embeds[i] = float(vs.x[i]);
    if (out_rows) *out_rows = vs.rows;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

// Serial oracle for tree verification. Each root-to-node path uses the same committed recurrent slot and
// prefix K/V. Replaying the winner last leaves precisely its K/V and fold inputs available for commit/rewind.
void verify_given_tree(RefPlan* plan, RefSeq* s) {
  const int width = plan->width;
  std::vector<int32_t> parents(width), draft(width), choice(width + 1), tokens(width + 1);
  std::vector<int> taken(width + 1);
  for (int i = 0; i < width; ++i) {
    parents[i] = s->gen.parents && i < s->gen.n_drafts ? s->gen.parents[i] : i - 1;
    if (parents[i] < -1 || parents[i] >= i) throw std::runtime_error("given tree: invalid parent");
    draft[i] = forced_draft(s, s->position + i + 1);
    if (draft[i] < 0 || draft[i] >= s->m->vocab) throw std::runtime_error("given tree: token outside vocabulary");
  }
  RefPlan path = *plan;
  std::erase_if(path.nodes, [](const flyx_node& n) { return n.kind != FLYX_NODE_RUN; });
  auto run_path = [&](int row) {
    s->drafts.clear();
    for (int i = row - 1; i >= 0; i = parents[i]) s->drafts.push_back(draft[i]);
    std::reverse(s->drafts.begin(), s->drafts.end());
    path.width = int(s->drafts.size());
    if (s->position + path.width >= s->max_ctx) return false;
    run_nodes(&path, s);
    return true;
  };
  for (int row = 0; row <= width; ++row)
    if (run_path(row)) choice[row] = s->choice.back();
  const auto& g = s->gen;
  int n = accept_tree(
      width + 1, [&](int r) { return parents[r - 1] + 1; }, draft.data(), choice.data(), false,
      [](int, int) { return false; }, [](int, int) { return 0.f; }, g.stop_ids,
      std::min<int>(g.n_stop_ids, FLYX_MAX_STOP_IDS), taken.data(), tokens.data(), s->max_ctx - s->position);
  if (!run_path(taken[n])) throw std::runtime_error("given tree: selected node outside context");
  accept(s, n);
  commit(s);
  auto& result = s->ring.back();
  result.n_drafts = width;
  std::copy(draft.begin(), draft.end(), result.drafts);
  std::copy(parents.begin(), parents.end(), result.parents);
}

int launch(flyx_plan* bp, flyx_seq* bs, const flyx_gen_params* g) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_ROUND) return fail("not a round plan");
  if (p->width > 0 && (g->accept_min_p > 0.f || g->accept_typical > 0.f))
    return fail("relaxed acceptance: not in this backend");
  s->gen = *g;
  s->noop = false;
  try {
    if (s->stopped) {
      accept(s, p->width);
      return 0;
    }
    s->drafts.assign(p->width, 0);
    if (p->given_tree) verify_given_tree(p, s);
    else run_nodes(p, s);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

int read_result(flyx_seq* bs, flyx_round_result* out) {
  RefSeq* s = as_s(bs);
  if (!s->failed_launch.empty() && (s->ring.empty() || s->ring.front().seq_no > s->failed_launch_after))
    return fail(std::exchange(s->failed_launch, std::string()));
  if (s->ring.empty()) return fail("no round in flight");
  *out = s->ring.front();
  s->ring.pop_front();
  return 0;
}

// Whether the state after any token is all K and V, by position: no gated delta net, ShortConv, PLE or index state a
// later row replaces, and no hidden ring, of which a snapshot holds the row before its position alone.
bool positional(const RefSeq* s) {
  return std::all_of(s->m->states.begin(), s->m->states.end(),
                     [](const flyx_state& st) { return st.kind == FLYX_STATE_KV; });
}

int rewind(flyx_seq* bs, int32_t pos, int32_t anchor) {
  RefSeq* s = as_s(bs);
  if (pos > s->position) return fail("cannot rewind forward");
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  if (pos == 0) {
    reset_state(s);  // a failed snapshot load may have written state before advancing the position
    s->anchor = anchor;
    return 1;
  }
  if (pos == s->position) {
    s->prev_pos3d_at = -1;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  for (int back = 1; back < FLYX_ROUND_SLOTS && s->round - back >= 0; ++back) {
    const int r = s->round - back, sl = flyx_round_slot(r), to = flyx_round_slot(r + 1);
    Slot& a = s->slot[sl];
    if (!a.replay_valid || pos < a.start_pos || pos > a.start_pos + a.rows) continue;
    fold_into(s, sl, to, pos - a.start_pos);
    a.rows = pos - a.start_pos;  // tokens past pos are discarded; later rewinds must not replay stale rows
    for (int k = 1; k <= back; ++k) s->slot[flyx_round_slot(r + k)].replay_valid = false;
    s->rope_delta = a.rope_delta;
    s->prev_pos3d_at = -1;
    if (pos < s->head_pos) s->head_pos = -1;
    s->round = r + 1;
    s->position = pos;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  if (positional(s) && s->rope_delta == 0) {  // before the last rounds
    for (auto& sl : s->slot) sl.replay_valid = false;
    s->prev_pos3d_at = -1;
    if (pos < s->head_pos) s->head_pos = -1;
    s->position = pos;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  reset_state(s);
  s->anchor = anchor;
  return 0;
}

int checkpoint(flyx_seq* bs, int32_t c) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS) return fail("bad checkpoint slot");
  const Slot& sl = s->slot[cur_slot(s)];
  const bool has_head = s->head_pos == s->position && s->position > 0 && int(s->head_h.size()) == s->m->hidden;
  s->ck[c] = {true, s->position, s->rope_delta, sl.S, sl.conv, sl.sc, {}, has_head, has_head ? s->head_h : Vec{}};
  if (!s->hidden_at.empty() && s->position > 0) {
    const size_t W = size_t(s->m->ring_width);
    s->ck[c].ring_h.assign(s->hidden_at.begin() + (s->position - 1) * W, s->hidden_at.begin() + s->position * W);
  }
  return s->position;
}

int restore(flyx_seq* bs, int32_t c, int32_t anchor) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ck[c].valid) return -1;
  for (auto& sl : s->slot) sl.replay_valid = false;
  Slot& sl = s->slot[cur_slot(s)];
  sl.S = s->ck[c].S;
  sl.conv = s->ck[c].conv;
  sl.sc = s->ck[c].sc;
  s->position = s->ck[c].pos;
  s->rope_delta = s->ck[c].rope_delta;
  s->prev_pos3d_at = -1;
  if (s->ck[c].has_head && s->ck[c].pos > 0 && int(s->ck[c].head_h.size()) == s->m->hidden) {
    s->head_h = s->ck[c].head_h;
    s->head_pos = s->ck[c].pos;
  } else {
    s->head_pos = -1;
  }
  if (!s->ck[c].ring_h.empty())
    std::copy(s->ck[c].ring_h.begin(), s->ck[c].ring_h.end(),
              s->hidden_at.begin() + size_t(s->position - 1) * s->m->ring_width);
  s->anchor = anchor;
  s->stopped = false;
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  return s->position;
}

int logits(flyx_seq* bs, int32_t row, float* out) {
  RefSeq* s = as_s(bs);
  const size_t V = size_t(s->m->vocab);
  if (row < 0 || s->head_logits.size() < (size_t(row) + 1) * V) return fail("logits: no such row in the last pass");
  for (size_t i = 0; i < V; ++i) out[i] = float(s->head_logits[size_t(row) * V + i]);
  return 0;
}

int set_oracle(flyx_seq* bs, const int32_t* t, int32_t n) {
  RefSeq* s = as_s(bs);
  s->oracle.assign(t, t + n);
  return 0;
}

const char* last_error() { return g_error.c_str(); }

int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};  // host memory: no device budget to check
  return 0;
}

// Host memory only: a layout places nothing; every position exact, with FLYX_KV_AUTO too (0066).
// A layout this backend reads: every position exact, so FLYX_KV_AUTO's switch is never reached, whatever the layout's
// strata_from asks (ABI 60), though one it does not define is refused as the CUDA backend refuses it.
// ABI 90 per-cache residency: cpu_ref keeps every position the same way, so per-cache arrays are accepted only
// where every entry equals the scalar (the old planner's single boundary); differing per-cache boundaries are
// refused rather than guessed.
bool per_cache_matches_scalar(const int32_t* arr, int32_t n, int32_t scalar) {
  if (n <= 0 || !arr) return true;  // 0/NULL: scalar broadcast (old path)
  for (int32_t i = 0; i < n; ++i)
    if (arr[i] != scalar) return false;
  return true;
}
// ABI 113: a FLYX_PAGED_KV_* it defines.  It keeps no paged slots, so each is the sequence's own memory here, as on a
// CUDA model without a resource plan's slots.
bool paged_kv_known(const flyx_seq_layout* layout) {
  return !layout || layout->paged_kv == FLYX_PAGED_KV_LIVE || layout->paged_kv == FLYX_PAGED_KV_OFF ||
         layout->paged_kv == FLYX_PAGED_KV_OWNER;
}
bool readable(const flyx_seq_layout* layout) {
  if (!layout || !((layout->method == FLYX_KV_READ_ALL || layout->method == FLYX_KV_AUTO) &&
                   layout->strata_from >= FLYX_STRATA_ADVISE))
    return false;
  if (!paged_kv_known(layout)) return false;
  if (!per_cache_matches_scalar(layout->device_positions_per_cache, layout->n_device_positions,
                                layout->device_positions))
    return false;
  if (!per_cache_matches_scalar(layout->copy_host_per_cache, layout->n_copy_host, layout->copy_host)) return false;
  return true;
}

int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  if (!readable(layout)) return fail("seq_new: a K/V layout this backend does not read");
  return seq_new(m, layout->max_ctx, out);
}

// The target's K/V caches (the ABI 90 per-cache order): its KV states but a drafter's.
int32_t target_kv_caches(const RefModel* m) {
  int32_t n = 0;
  if (m)
    for (const flyx_state& st : m->states) n += st.kind == FLYX_STATE_KV && !st.draft;
  return n;
}

int seq_size(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out) {
  *out = {};
  if (layout && layout->strata_from < FLYX_STRATA_ADVISE) return fail("seq_size: no such FLYX_KV_AUTO switch");
  if (layout &&
      (!per_cache_matches_scalar(layout->device_positions_per_cache, layout->n_device_positions,
                                 layout->device_positions) ||
       !per_cache_matches_scalar(layout->copy_host_per_cache, layout->n_copy_host, layout->copy_host)))
    return fail("seq_size: per-cache boundaries this backend does not place");
  if (!paged_kv_known(layout)) return fail("seq_size: no such FLYX_PAGED_KV_* mode");
  // Match the double arrays in seq_new and reset_state. No device or pinned storage is used.
  if (const auto* m = as_m(bm); m && layout && layout->max_ctx > 0) {
    const uint64_t ctx = layout->max_ctx;
    uint64_t elements = (ctx + FLYX_MAX_ROWS) * m->ring_width;
    for (const auto& st : m->states) {
      if (st.kind == FLYX_STATE_KV) elements += 2 * ctx * st.layers * st.n_kv * st.head_dim;
      if (st.kind == FLYX_STATE_INDEXER) elements += ctx * (st.head_dim + 3);
      if (st.kind == FLYX_STATE_GDN)
        elements += uint64_t(FLYX_ROUND_SLOTS) *
                    (uint64_t(st.nv) * st.dv * st.dk + uint64_t(st.conv - 1) * cdim_of(st));
      if (st.kind == FLYX_STATE_PLE || st.kind == FLYX_STATE_SHORTCONV)
        elements += uint64_t(FLYX_ROUND_SLOTS) *
                    (uint64_t(st.conv - 1) * st.channels + (st.kind == FLYX_STATE_PLE ? st.width : 0));
    }
    out->host = elements * sizeof(double);
  }
  out->device_positions = layout ? layout->max_ctx : 0;
  out->strata_from = out->device_positions;
  out->unpaged_device = out->device;
  // ABI 113, its own: every cache holds max_ctx positions (seq_new), no ring bounds a pass, a round takes at most
  // FLYX_MAX_ROWS rows (lower), and nothing is ever bound to paged slots, whatever paged_kv asks.
  out->kv_cap = layout ? layout->max_ctx : 0;
  out->rows_cap = INT32_MAX;
  out->wide_rows = FLYX_MAX_ROWS;
  out->draft_ring_slots = 0;
  out->paged = 0;
  out->n_kv_home = target_kv_caches(as_m(bm));
  out->n_draft_kv_home = 0;  // a drafter's caches are the sequence's own, priced with it: no home of their own
  return 0;
}

// ABI 113: seq_size's answer, and every target cache in the sequence's own memory (FLYX_KV_HOME_ARENA).
int seq_kv_geometry(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n) {
  if (!bm || !layout || !out) return fail("seq_kv_geometry: null argument");
  if (n < 0 || (n > 0 && !homes)) return fail("seq_kv_geometry: homes holds no " + std::to_string(n) + " entries");
  if (const int r = seq_size(bm, layout, out); r != 0) return r;
  for (int32_t i = 0; i < std::min(n, out->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_ARENA;
  return 0;
}

int32_t prefill_align(flyx_bmodel*) { return 1; }  // row by row: any pass start gives the same bits

int device_stats(flyx_device_stats*) { return -1; }  // a CPU: nothing to report

int ready(flyx_seq*) { return 1; }  // every call runs to its end: nothing is ever in flight

int set_reply(flyx_seq* bs, const int32_t* tokens, int32_t n) {
  RefSeq* s = as_s(bs);
  s->counts.assign(size_t(s->m->vocab), 0);
  for (int32_t i = 0; i < n; ++i) {
    if (tokens[i] < 0 || tokens[i] >= s->m->vocab) return fail("set_reply: a token outside the vocabulary");
    ++s->counts[size_t(tokens[i])];
  }
  return 0;
}

// ---- snapshots: a checkpoint in host memory ---------------------------------------------------------
// A header, then in doubles: per K/V state and layer the positions [begin, pos) of K and of V, per state the
// checkpoint's recurrent part (a gated delta net's state and convolution window; nothing for the others), the
// ring's vector before pos, and (when kSnapshotHasHead is set) the post-norm pre-head hidden vector at pos.
// The header names the layout (the state table), which loading checks.
using flyx::backends::HostCursor;
using flyx::backends::kDeltaVersion;
using flyx::backends::kSnapshotHasHead;
using flyx::backends::kSnapshotMagic;
using flyx::backends::kSnapshotVersion;
using flyx::backends::pieces_hold;
using flyx::backends::SnapshotHeader;

uint64_t layout_hash(const RefModel* m) {
  uint64_t h = flyx::backends::kFnv1aOffset;  // FNV-1a over the state table, eight bytes a field
  for (const auto& st : m->states) {
    for (int32_t v : {st.kind, st.layers, st.n_kv, st.head_dim, st.nk, st.nv, st.dk, st.dv, st.conv, st.width,
                      st.window, st.channels})
      flyx::backends::fnv1a64_mix(&h, uint64_t(uint32_t(v)));
    if (st.kind == FLYX_STATE_GDN && st.updates > 1)  // a gated delta product's: its window is wider
      flyx::backends::fnv1a64_mix(&h, uint64_t(uint32_t(st.updates)));
  }
  return h;
}

size_t recurrent_doubles(const flyx_state& st) {
  if (st.kind == FLYX_STATE_GDN) return size_t(st.nv) * st.dv * st.dk + size_t(st.conv - 1) * cdim_of(st);
  if (st.kind == FLYX_STATE_PLE) return size_t(st.conv - 1) * st.channels + st.width;
  if (st.kind == FLYX_STATE_SHORTCONV) return size_t(st.conv - 1) * size_t(st.channels);
  return 0;
}

uint64_t snapshot_size(const RefSeq* s, int begin, int pos, int flags) {
  size_t n = size_t(s->m->ring_width);
  for (const auto& st : s->m->states) {
    if (st.kind == FLYX_STATE_KV) n += 2 * size_t(st.layers) * size_t(pos - begin) * st.n_kv * st.head_dim;
    if (st.kind == FLYX_STATE_INDEXER) n += size_t(pos - begin) * (st.head_dim + 3);
    n += recurrent_doubles(st);
  }
  if (flags & kSnapshotHasHead) n += size_t(s->m->hidden);
  return sizeof(SnapshotHeader) + n * sizeof(double);
}

int snapshot_bytes(flyx_seq* bs, int32_t c, int32_t begin, uint64_t* out) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ck[c].valid) return fail("no checkpoint in that slot");
  if (begin < 0 || begin > s->ck[c].pos) return fail("snapshot starts outside the checkpoint");
  const int flags = s->ck[c].has_head ? kSnapshotHasHead : 0;
  *out = snapshot_size(s, begin, s->ck[c].pos, flags);
  return 0;
}

int snapshot_save(flyx_seq* bs, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  RefSeq* s = as_s(bs);
  uint64_t need = 0;
  if (snapshot_bytes(bs, c, begin, &need) != 0) return -1;
  const Ckpt& ck = s->ck[c];
  if (bytes < need || !pieces_hold(dst, need))
    return fail("a snapshot of this checkpoint takes " + std::to_string(need) + " bytes");
  const int flags = ck.has_head ? kSnapshotHasHead : 0;
  const SnapshotHeader h{kSnapshotMagic, begin ? kDeltaVersion : kSnapshotVersion, layout_hash(s->m),
                         ck.pos, begin, need, ck.rope_delta, flags};
  HostCursor out{dst};
  out.put(&h, sizeof h);
  auto put = [&](const double* v, size_t n) { out.put(v, n * sizeof(double)); };
  const auto& states = s->m->states;
  for (size_t i = 0; i < states.size(); ++i)
    if (states[i].kind == FLYX_STATE_INDEXER) {
      const size_t width = size_t(states[i].head_dim) + 3;
      put(s->K[i][0].data() + begin * width, (ck.pos - begin) * width);
    } else if (states[i].kind == FLYX_STATE_KV)
      for (int l = 0; l < states[i].layers; ++l) {
        const size_t width = size_t(states[i].n_kv) * states[i].head_dim;
        put(s->K[i][size_t(l)].data() + begin * width, (ck.pos - begin) * width);
        put(s->V[i][size_t(l)].data() + begin * width, (ck.pos - begin) * width);
      }
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i].kind == FLYX_STATE_GDN) {
      put(ck.S[i].data(), ck.S[i].size());
      put(ck.conv[i].data(), ck.conv[i].size());
    } else if (states[i].kind == FLYX_STATE_SHORTCONV || states[i].kind == FLYX_STATE_PLE) {
      put(ck.sc[i].data(), ck.sc[i].size());
    }
  }
  const Vec zeros(size_t(s->m->ring_width), 0.0);
  put(ck.ring_h.empty() ? zeros.data() : ck.ring_h.data(), zeros.size());
  if (ck.has_head) put(ck.head_h.data(), size_t(s->m->hidden));
  return ck.pos;
}

int snapshot_load(flyx_seq* bs, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  RefSeq* s = as_s(bs);
  SnapshotHeader h{};
  std::string err;
  if (!flyx::backends::validate_snapshot_header(
          src, bytes, layout_hash(s->m), s->max_ctx, s->position,
          [&](int begin, int pos, int flags) { return snapshot_size(s, begin, pos, flags); }, &h, &err))
    return fail(err);
  HostCursor in{src, sizeof h};
  auto get = [&](double* v, size_t n) { in.get(v, n * sizeof(double)); };
  const auto& states = s->m->states;
  for (size_t i = 0; i < states.size(); ++i)
    if (states[i].kind == FLYX_STATE_INDEXER) {
      const size_t width = size_t(states[i].head_dim) + 3;
      get(s->K[i][0].data() + h.begin * width, (h.pos - h.begin) * width);
    } else if (states[i].kind == FLYX_STATE_KV)
      for (int l = 0; l < states[i].layers; ++l) {
        const size_t width = size_t(states[i].n_kv) * states[i].head_dim;
        get(s->K[i][size_t(l)].data() + h.begin * width, (h.pos - h.begin) * width);
        get(s->V[i][size_t(l)].data() + h.begin * width, (h.pos - h.begin) * width);
      }
  for (auto& sl : s->slot) sl.replay_valid = false;
  Slot& sl = s->slot[cur_slot(s)];
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i].kind == FLYX_STATE_GDN) {
      const size_t n = recurrent_doubles(states[i]);
      sl.S[i].resize(size_t(states[i].nv) * states[i].dv * states[i].dk);
      sl.conv[i].resize(n - sl.S[i].size());
      get(sl.S[i].data(), sl.S[i].size());
      get(sl.conv[i].data(), sl.conv[i].size());
    } else if (states[i].kind == FLYX_STATE_SHORTCONV || states[i].kind == FLYX_STATE_PLE) {
      sl.sc[i].resize(recurrent_doubles(states[i]));
      get(sl.sc[i].data(), sl.sc[i].size());
    }
  }
  // Straight to its place: a load a few pieces at a time (ABI 31) leaves what a skipped piece would set as it is.
  if (s->m->ring_width > 0 && h.pos > 0)
    get(s->hidden_at.data() + size_t(h.pos - 1) * s->m->ring_width, size_t(s->m->ring_width));
  if (h.flags & kSnapshotHasHead) {
    s->head_h.resize(size_t(s->m->hidden));
    get(s->head_h.data(), size_t(s->m->hidden));
    s->head_pos = h.pos > 0 ? h.pos : -1;
  } else {
    s->head_pos = -1;
  }
  s->position = h.pos;
  s->rope_delta = h.rope_delta;
  s->prev_pos3d_at = -1;
  s->anchor = anchor;
  s->stopped = false;
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  return s->position;
}

int replay_head(flyx_plan* bp, flyx_seq* bs, const flyx_gen_params* sample) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (!p || !s) return fail("replay_head: null plan or sequence");
  if (!sample) return s->head_pos > 0 ? s->head_pos : 0;
  if (p->phase != FLYX_PHASE_PREFILL) return fail("replay_head: not a prefill plan");
  if (s->head_pos <= 0 || s->head_pos != s->position || int(s->head_h.size()) != s->m->hidden) return 1;
  if (!flyx_room(s->position, s->max_ctx)) return fail("context is full");
  const flyx_head_block* hb = nullptr;
  for (const flyx_node& n : p->nodes) {
    if (n.kind == FLYX_NODE_RUN && n.arg0 && s->m->block(n.block).kind == FLYX_BLOCK_HEAD) {
      hb = &s->m->block(n.block).head;
      break;
    }
  }
  if (!hb) return 1;
  try {
    s->gen = *sample;
    s->anchor = head_sample_one(s, *hb, s->head_h.data(), 0, int64_t(s->position));
    s->stopped = false;
    count_token(s, s->anchor);
    flyx_round_result r{};
    r.seq_no = ++s->seq_no;
    r.n_tokens = 1;
    r.tokens[0] = s->anchor;
    r.position = s->position;
    s->ring.push_back(r);
    if (sample->want_logprobs && !s->row_logprobs.empty())
      record_ring_logprobs(s, r.seq_no, {s->row_logprobs[0]});
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

int read_logprobs(flyx_seq* bs, uint64_t seq_no, flyx_token_logprob* out, int32_t cap) {
  if (!bs || cap < 0 || (cap > 0 && !out)) return fail("read_logprobs: invalid arguments");
  RefSeq* s = as_s(bs);
  auto it = s->ring_logprobs.find(seq_no);
  if (it == s->ring_logprobs.end()) return 0;
  const int32_t n = std::min<int32_t>(int32_t(it->second.size()), cap);
  if (n > 0) std::copy_n(it->second.data(), size_t(n), out);
  return n;
}

int score_head(flyx_plan* bp, flyx_seq* bs, int32_t target_id, int32_t top_logprobs, flyx_token_logprob* out) {
  if (!bp || !bs || !out) return fail("score_head: null argument");
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_PREFILL) return fail("score_head: not a prefill plan");
  if (top_logprobs < 0 || top_logprobs > FLYX_MAX_TOP_LOGPROBS) return fail("score_head: top_logprobs out of range");
  if (s->head_pos <= 0 || s->head_pos != s->position || int(s->head_h.size()) != s->m->hidden) return 1;
  const flyx_head_block* hb = nullptr;
  for (const flyx_node& n : p->nodes) {
    if (n.kind == FLYX_NODE_RUN && n.arg0 && s->m->block(n.block).kind == FLYX_BLOCK_HEAD) {
      hb = &s->m->block(n.block).head;
      break;
    }
  }
  if (!hb) return 1;
  const int H = hb->hidden, V = hb->vocab_out > 0 ? hb->vocab_out : hb->vocab;
  if (target_id < 0 || target_id >= V) return fail("score_head: target_id out of range");
  try {
    Vec logits(static_cast<size_t>(V));
    lin(s->m, hb->w, s->head_h.data(), 1, H, V, logits.data(), 1);
    lora(s->m, hb->lora, s->head_h.data(), 1, H, V, logits.data());
    scale_and_cap(*hb, logits.data(), V);
    logprobs_ref(logits.data(), V, target_id, top_logprobs, out);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

// A round of several sequences holds FLYX_MAX_ROWS rows in all, whatever the model.
int32_t batch_rows(flyx_bmodel*) { return FLYX_MAX_ROWS; }

// The float64 reference runs each sequence's round in turn: what each gets alone, by definition.
int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n) {
  int rows = 0;
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j < i; ++j)
      if (seqs[j] == seqs[i]) return fail("launch_batch: a sequence twice");
    rows += as_p(plans[i])->width + 1;
  }
  if (n < 1 || rows > FLYX_MAX_ROWS) return fail("launch_batch: 1 to FLYX_MAX_ROWS rows");
  // A refused batch is launched again member by member (core/exec/scheduler.cpp): it fails only before any member
  // ran.  A member that fails after one ran fails alone, its error read from it in its round's place.
  for (int32_t i = 0; i < n; ++i)
    if (launch(plans[i], seqs[i], gens[i]) != 0) {
      if (i == 0) return -1;
      RefSeq* s = as_s(seqs[i]);
      s->failed_launch = g_error;
      s->failed_launch_after = s->seq_no;
    }
  return 0;
}

// The host is the device: no memory of its own to give (the snapshot store uses its own).
void* host_alloc(uint64_t) { return nullptr; }
void host_free(void*) {}

// ABI 90 (PR 4) read-only observation hook: cpu_ref tracks no router hits, so router_hits reports unknown (never
// guessed).
int router_hits(flyx_bmodel*, int32_t, uint64_t*, uint64_t*, uint64_t*, int32_t) { return -1; }

int check_cpu_ref_objects(const flyx_res_object* objects, uint32_t n_objects, const char* op) {
  if (n_objects > 0 && !objects) return fail(std::string(op) + ": null objects array");
  // cold_layer_caps reports no layer whose experts split between devices, so no plan may hand experts to the CPU.
  for (uint32_t i = 0; i < n_objects; ++i) {
    if (objects[i].compute_target == FLYX_RES_COMPUTE_CPU) {
      const char* name = objects[i].name ? objects[i].name : "?";
      return fail(std::string(op) + ": object " + name +
                  " asks for CPU cold experts, which the CPU reference reports for no layer");
    }
  }
  return 0;
}

void fill_cpu_ref_outputs(flyx_res_vmm_cost* out_vmm_cost, uint32_t* out_active_classes_mask) {
  if (out_vmm_cost) {
    out_vmm_cost->granule_bytes = 2ull << 20;
    out_vmm_cost->map_ms_per_granule = 0.0;
    out_vmm_cost->unmap_ms_per_granule = 0.0;
    out_vmm_cost->access_ms_per_granule = 0.0;
  }
  if (out_active_classes_mask) {
    *out_active_classes_mask = 0xFFFu;
  }
}

int apply_layout(flyx_bmodel* bm, const flyx_res_layout* layout, uint32_t phase, const char* op) {
  auto* m = reinterpret_cast<RefModel*>(bm);
  if (!m) return fail(std::string(op) + ": null model");
  if (!layout) return fail(std::string(op) + ": null layout");
  if (layout->struct_size < sizeof(flyx_res_layout)) return fail(std::string(op) + ": struct_size mismatch");
  if (check_cpu_ref_objects(layout->objects, layout->n_objects, op) != 0) return -1;
  m->resource_plan_active = true;
  m->resource_plan_phase = phase;
  m->resource_plan_objects = layout->n_objects;
  m->resource_plan_steps = 0;
  fill_cpu_ref_outputs(layout->out_vmm_cost, layout->out_active_classes_mask);
  return 0;
}

int reserve_resources(flyx_bmodel* bm, const flyx_res_layout* layout) {
  return apply_layout(bm, layout, 3u, "reserve_resources");
}

int place_weights(flyx_bmodel* bm, const flyx_res_layout* layout) {
  return apply_layout(bm, layout, 2u, "place_weights");
}

int apply_pass(flyx_bmodel* bm, const flyx_res_pass_plan* plan, uint32_t phase, const char* op) {
  auto* m = reinterpret_cast<RefModel*>(bm);
  if (!m) return fail(std::string(op) + ": null model");
  if (!plan) return fail(std::string(op) + ": null pass plan");
  if (plan->struct_size < sizeof(flyx_res_pass_plan)) return fail(std::string(op) + ": struct_size mismatch");
  if (check_cpu_ref_objects(plan->objects, plan->n_objects, op) != 0) return -1;
  if (plan->n_steps > 0 && !plan->steps) return fail(std::string(op) + ": null steps array");
  if (plan->n_pieces > 0 && !plan->pieces) return fail(std::string(op) + ": null pieces array");
  auto check_piece = [&](const flyx_res_piece& pc, const char* where) -> bool {
    if (pc.object < 0 || uint32_t(pc.object) >= plan->n_objects) {
      fail(std::string(op) + ": " + where + " references out-of-range object " + std::to_string(pc.object));
      return false;
    }
    const flyx_res_object& obj = plan->objects[pc.object];
    if (pc.bytes > 0 && (pc.offset > obj.bytes || pc.bytes > obj.bytes - pc.offset)) {
      fail(std::string(op) + ": " + where + " piece exceeds object bytes");
      return false;
    }
    return true;
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    if (!plan->pull_before_first) return fail(std::string(op) + ": null pull_before_first");
    if (!check_piece(plan->pull_before_first[i], "pull_before_first")) return -1;
  }
  for (uint32_t i = 0; i < plan->n_stage_before_first; ++i) {
    if (!plan->stage_before_first) return fail(std::string(op) + ": null stage_before_first");
    if (!check_piece(plan->stage_before_first[i], "stage_before_first")) return -1;
  }
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const flyx_res_step& st = plan->steps[i];
    if (st.workspace_bytes > plan->max_workspace_bytes) {
      return fail(std::string(op) + ": step workspace_bytes exceeds max_workspace_bytes");
    }
    auto check_range = [&](uint32_t off, uint32_t cnt, const char* label) -> bool {
      if (cnt == 0) return true;
      if (off > plan->n_pieces || cnt > plan->n_pieces - off) {
        fail(std::string(op) + ": " + label + " slice out of range");
        return false;
      }
      for (uint32_t k = 0; k < cnt; ++k) {
        if (!check_piece(plan->pieces[off + k], label)) return false;
      }
      return true;
    };
    if (!check_range(st.pull_offset, st.pull_count, "pull") ||
        !check_range(st.alloc_offset, st.alloc_count, "alloc") ||
        !check_range(st.write_back_offset, st.write_back_count, "write_back") ||
        !check_range(st.release_offset, st.release_count, "release") ||
        !check_range(st.host_release_offset, st.host_release_count, "host_release") ||
        !check_range(st.stage_offset, st.stage_count, "stage")) {
      return -1;
    }
  }
  m->resource_plan_active = true;
  m->resource_plan_phase = phase;
  m->resource_plan_objects = plan->n_objects;
  m->resource_plan_steps = plan->n_steps;
  fill_cpu_ref_outputs(plan->out_vmm_cost, plan->out_active_classes_mask);
  return 0;
}

int enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  return apply_pass(bm, plan, 0u, "enter_prefill");
}

int enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  return apply_pass(bm, plan, 1u, "enter_decode");
}

// It lowers no adaptive plan (lower refuses n_checkpoints), so nothing it runs stops on a device.
int seq_stops_on_device(const flyx_seq*, const flyx_plan*) { return 0; }

// Every layer computes on the one CPU device: none splits its routed experts between devices, so none has cold
// experts another path could take.
int cold_layer_caps(flyx_bmodel* bm, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers) {
  if (!bm || !out_n_layers || (capacity > 0 && !out_caps)) return fail("cold_layer_caps: null argument");
  for (uint32_t i = 0; i < capacity; ++i) out_caps[i] = 0;
  *out_n_layers = 0;
  return 0;
}

const flyx_backend_api kApi = {
    FLYX_BACKEND_ABI_VERSION, sizeof(flyx_backend_api), "cpu_ref",
    probe, open_model, close_model, lower, plan_free, seq_new, seq_free,
    prefill, launch, read_result, rewind, checkpoint, restore, set_oracle, last_error, memory,
    prefill_align, device_stats, ready, set_reply, snapshot_bytes, snapshot_save, snapshot_load, launch_batch,
    host_alloc, host_free, logits, seq_new_in, seq_size,
    nullptr,  // graph_stats: no graphs
    nullptr,  // prefill_snapshot: prefill_align 1, a pass crosses no boundary it keeps
    encode_vision,
    prefill_ex,
    nullptr,  // qsa_host_bytes_per_position: no host store
    nullptr,  // draft_weights: CPU reference keeps exact float64 weights
    replay_head,
    nullptr,  // request_boundary
    nullptr,  // link_rate: CPU reference has no host-to-device bus
    nullptr,  // plan_facts: no offloaded experts
    nullptr,  // seq_limits: a pass is bounded by its plan's rows only
    vision_room,
    nullptr,  // host_pinned: it pins no memory for a device
    router_hits,
    nullptr,  // prefill_workspace: CPU reference does not quote a GPU workspace
    nullptr,  // startup_measure_event_overhead
    nullptr,  // startup_measure_pcie
    nullptr,  // backend_abilities
    reserve_resources,
    place_weights,
    enter_prefill,
    enter_decode,
    nullptr,  // prefill_carried_workspace
    nullptr,  // last_pass_telemetry
    cold_layer_caps,
    seq_kv_geometry,
    nullptr,  // prefill_workspace_minimum: the reference carves no device workspace, so no step needs a floor
    nullptr,  // expert_prior_scores: the reference keeps no decode expert profile
    nullptr,  // kv_pool_usage: no paged K/V pool
    seq_stops_on_device,
    nullptr,  // prefetch_inputs: cpu_ref keeps every table and weight in host memory it reads in place
    nullptr,  // seq_commit: a sequence's memory is its own from seq_new on
    nullptr,  // checkpoint_drop: a checkpoint is a copy made at once
    nullptr,  // expert_cache_moves: no expert leaves its place
    nullptr,  // expert_cache_stats
    nullptr,  // expert_cache_layers
    read_logprobs,
    score_head,
    batch_rows,
};

}  // namespace

#ifdef FLYX_STATIC_BACKEND
extern "C" const flyx_backend_api* flyx_backend_get_api_cpu_ref(void) {
  return &kApi;
}
#else
extern "C" FLYX_BACKEND_EXPORT const flyx_backend_api* flyx_backend_get_api(void) {
  return &kApi;
}
#endif
