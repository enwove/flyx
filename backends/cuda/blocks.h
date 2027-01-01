// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The model as the CUDA backend runs it: typed blocks with
// their dimensions, device weights and the state they keep, and the table of
// the state a sequence allocates for them.  loader/bind.cpp builds both from the
// description's tables (backend_abi.h), one block here per block there, with
// the weights laid out as the kernels want them (q|k|v and gate|up stacked);
// the regions, row buffers, sequence state, commit, rollback and checkpoints
// read only these.  supported() (regions/supported.cpp) says which blocks the kernels take.
#pragma once

#include <memory>

#include <algorithm>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "backends/common/packed_rows.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

// A linear layer's weight [N, K]: bf16 (w), NVFP4 (q, s, rs; see kernels/launchers/gemm.cuh),
// or GGML blocks kept packed (blk: the tensors stacked in it, in row order;
// neighbouring tensors of one block type are one matrix, a GEMM each).
struct Lin {
  bf16* w = nullptr;
  uint8_t *q = nullptr, *s = nullptr;
  float* rs = nullptr;
  // Control projections use these exact values with float32 inputs in rounds. Larger prefill passes use w.
  RoundWeight round{};
  // FLYX_ACT_F32 (an F32 or BF16 weight) and a DSA indexer's float head weights (dsa_head_weights): round's values in
  // passes of every length too, never w's bf16 GEMM (gemm: past 16 rows router_f32_pass, each float32 input as two bf16
  // parts, or linear_f32_pass, the float32 inputs as they are).
  bool f32_inputs = false;
  std::vector<BlockMat> blk{};
  bool packed() const { return !blk.empty(); }
  // Block weights whose inputs are 8 bits in every pass (FLYX_ACT_Q8): a fused producer writes them so.
  bool q8_inputs() const { return packed() && blk[0].q8; }
};

// RMSNorm: y = x / rms(x) * (offset + w).
struct Norm {
  float* w = nullptr;
  float offset = 0.f, eps = 0.f;
};

// LayerNorm: y = (x - mean) / sqrt(var + eps) * w + b (a DSA indexer's).
struct LayerNormW {
  float *w = nullptr, *b = nullptr;
  float eps = 0.f;
};

// Split-plane device pointers for a packed 4-bit (+ optional 8-bit anchor) LoRA tensor (ABI 146).
struct PackedPlane {
  const uint8_t* q4 = nullptr;
  const uint16_t* s4 = nullptr;
  const int8_t* q8 = nullptr;
  const uint16_t* s8 = nullptr;
};

// A block's own low-rank adapters (backend_abi.h flyx_lora, ABI 43 / ABI 146 packed: a V-LoRA, PEFT --lora, or
// patch-packed-1 4-bit/8-bit), y = W x + scale_i b_i (a_i x) on each adapted linear:
// - Dense BF16 (packed == false): each active linear's rank padded individually to a multiple of 8 (rank[i] == 0:
//   omitted); active a's of the n_in input-side linears stacked in a_in (column offset u_off[i]), output-side in
//   a_out, each active b in b[i].
// - Packed (packed == true): exact unpadded rank[i] = rank4[i] + rank8[i]; active input-side 4-bit rows stacked in
//   a_in_p.{q4,s4} (offset u_off4[i], total in_rank4) and 8-bit rows in a_in_p.{q8,s8} (offset u_off8[i], total
//   in_rank8); output-side in a_out_p; each linear's transposed B^T [r, out] in b_p[i].
// max_rank == 0: none.
struct Adapters {
  int n_in = 0;               // input-side linears stacked in a_in (0 for head, 2 mlp/moe, 3/4 attn, 4 gdn, 5 rel_attn)
  int rank[6] = {};           // per-linear active rank (BF16: multiple of 8; packed: exact rank4 + rank8; 0: none)
  float scale[6] = {};        // per-linear float32 scale
  int u_off[6] = {};          // BF16: column offset in a_in / u for input-side linears (0 for output-side)
  int in_rank = 0;            // sum of rank[0 .. n_in - 1]
  int out_rank = 0;           // rank[n_in] (output-side linear, or linear 0 for head)
  int max_rank = 0;           // max(rank[0 .. n_in])
  bf16 *a_in = nullptr, *a_out = nullptr;
  bf16* b[6] = {};            // BF16: each linear's b (nullptr when rank[i] == 0)
  bool packed = false;
  int rank4[6] = {};
  int rank8[6] = {};
  int u_off4[6] = {};
  int u_off8[6] = {};
  int in_rank4 = 0, in_rank8 = 0;
  int out_rank4 = 0, out_rank8 = 0;
  PackedPlane a_in_p{};
  PackedPlane a_out_p{};
  PackedPlane b_p[6]{};

  LoraDownMat down_in() const {
    if (packed) return LoraDownMat{nullptr, a_in_p.q4, a_in_p.s4, a_in_p.q8, a_in_p.s8, in_rank4, in_rank8, true};
    return LoraDownMat{a_in};
  }
  LoraDownMat down_out() const {
    if (packed)
      return LoraDownMat{nullptr, a_out_p.q4, a_out_p.s4, a_out_p.q8, a_out_p.s8, out_rank4, out_rank8, true};
    return LoraDownMat{a_out};
  }
  LoraDownMat down_in_slice(int first, int count, int K) const {
    if (!packed) return LoraDownMat{a_in ? a_in + size_t(u_off[first]) * size_t(K) : nullptr};
    int n4 = 0, n8 = 0;
    for (int i = 0; i < count; ++i) n4 += rank4[first + i], n8 += rank8[first + i];
    const size_t cb4 = size_t(flyx_lora_packed_code_bytes(FLYX_DT_LORA_Q4_64, K));
    const size_t cb8 = size_t(flyx_lora_packed_code_bytes(FLYX_DT_LORA_Q8_64, K));
    const size_t nb = size_t(flyx_lora_packed_scale_blocks(K));
    LoraDownMat m;
    m.packed = true;
    m.n4 = n4;
    m.n8 = n8;
    if (n4 > 0 && a_in_p.q4) {
      m.q4 = a_in_p.q4 + size_t(u_off4[first]) * cb4;
      m.s4 = a_in_p.s4 + size_t(u_off4[first]) * nb;
    }
    if (n8 > 0 && a_in_p.q8) {
      m.q8 = a_in_p.q8 + size_t(u_off8[first]) * cb8;
      m.s8 = a_in_p.s8 + size_t(u_off8[first]) * nb;
    }
    return m;
  }
  LoraDownMat down_in_at(int lin, int K) const { return down_in_slice(lin, 1, K); }
  explicit operator bool() const { return max_rank > 0; }
};

// ---- state: what a sequence keeps ---------------------------------------------------------
// A K/V cache: positions x nkv x hd, `layers` caches stacked (a drafter's
// layers, written by one kernel).  Positional: rollback only moves the position.
struct KvSpec {
  int layers = 1, nkv = 0, hd = 0;
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;  // binary16, FP8, or NVFP4
  bool draft = false;  // only drafting reads it (the MTP layer's): on the device, never in tiers
  int window = 0;      // >0: sliding-window ring cache kept on device (never tiered)
  bool sparse = false;
  // A drafter cache the model tree declares planes for (core/interfaces/drafter_kv.h drafter_kv_declared): its drafter
  // ordinal, the owner index of those planes; -1 otherwise.
  int drafter = -1;
  bool fp8() const { return fmt == kv_storage::KvFormat::fp8; }
  bool nvfp4() const { return fmt == kv_storage::KvFormat::nvfp4; }
  bool scaled() const { return fmt != kv_storage::KvFormat::binary16; }
};
// Recurrent state of a depthwise ShortConv layer (Inkling-2): (conv - 1) x channels window
// in FLYX_ROUND_SLOTS slots, round replay inputs, and checkpoint copies.
struct ShortConvSpec {
  int conv = 0, channels = 0;
};
// Recurrent state of a gated delta net (GdnDims): state and conv window in
// FLYX_ROUND_SLOTS slots, the round's per-row inputs kept for the commit
// fold and rewinds, and a copy per checkpoint.
// Hidden ring: vectors of `ring_width` floats for the last kHring positions;
// a checkpoint keeps the one before its position.
struct IndexSpec {
  int dim = 0, group = 0;
  int prec = -1;  // the cache's IndexPrec where its indexer fixes it (DSA: by its keys' bits), -1: option index_prec
};
struct StateTable {
  std::vector<KvSpec> kv;
  std::vector<IndexSpec> index;
  std::vector<GdnDims> gdn;
  std::vector<ShortConvSpec> sconv;
  int ring_width = 0;  // 0: none
};

// ---- blocks ---------------------------------------------------------------------------------
// Token rows -> residual stream rows of width `hidden`.
struct HcBlock {
  int phase = 0, hidden = 0, streams = 0, rank = 0;
  Norm norm;
  Lin down, up, inject;
  Lin down_inject;  // optional stacked [down; inject] for FLYX_HC_MIX (bound in place of separate down and inject)
  // The static phases (NemoChonk's wide residual): a READ's weights [streams] (w_read; norm: its norm, null w
  // where it has none) and, with has_side, its side read's (w_side, side_norm); a WRITE's weights [streams] (w_write)
  // and its retention's diagonal [streams] (r_diag, the only entries a WRITE reads).
  float *w_read = nullptr, *r_diag = nullptr, *w_side = nullptr, *w_write = nullptr;
  Norm side_norm;
  bool has_side = false;
  // A mixer's WRITE whose next block is its layer's FFN READ: that READ's block index, which takes the WRITE in its
  // own launch where both run fused (hc_layer's pending_hc_write: hc_write_read); -1 for any other block.
  int write_read = -1;
};

struct PleBlock {
  flyx_ple_block dims{};  // multipliers, offsets and moduli in device memory once bound
  // The same three on the host (bind), for a prefill's rows hashed before its pass (PlePrefetcher::begin_prefill).
  std::vector<uint64_t> host_multipliers, host_offsets, host_moduli;
  int state = -1, dtype = 0;
  float scale = 1.f;
  size_t stride = 0;
  const uint8_t* table = nullptr;
  std::shared_ptr<backends::PackedRows> store;
  Lin key, value;
  Norm nk, nq, nc;
  float* conv = nullptr;
  int heads() const { return (dims.ngram - 1) * dims.heads_per_order; }
};

struct EmbedBlock {
  int hidden = 0, vocab = 0;
  bf16* table = nullptr;  // [vocab, hidden]; null when packed
  BlockMat blk;           // the table as packed GGML blocks (data null: bf16)
  bool has_norm = false;
  Norm norm{};            // optional post-embedding RMSNorm (Inkling-2)
  float scale = 1.f;      // each row times it (Gemma's sqrt(hidden), ABI 91)
  bool host = false;      // the table was allocated as mapped host memory
};

// norm -> q (| output gate) | k | v -> q/k norms, rotary on the first `rot`
// dims -> attention over its cache -> (* sigmoid(gate)) -> output projection,
// added to the residual.
struct AttnBlock {
  int hidden = 0, nh = 0, nkv = 0, hd = 0, rot = 0;
  double theta = 0;
  int mrope_section[3] = {0, 0, 0};
  int mrope_interleaved = 0;
  RopeYaRN yarn{};
  bool body_only = false;
  bool gate = false;           // has an output gate (fused [q | gate | k | v], or separate [q | k | v | gate])
  bool separate_gate = false;  // gate came from gate_w (FLYX_GATE_SEPARATE); w_in stacks q | k | v | gate
  Norm norm, q_norm, k_norm;   // q_norm and k_norm share offset and eps; w null: none (Llama's heads as projected)
  Lin w_in, w_out;             // w_in: the projections stacked as above
  Adapters lora;               // its own adapters on q, k, v, [gate if separate_gate] and o
  int kv = -1;                 // its cache (StateTable::kv)
  int index_state = -1, index_heads = 0, index_dim = 0, group = 0, budget = 0;
  Lin index_in;
  Norm index_q_norm, index_k_norm;
  // DSA (index_mode FLYX_INDEX_DSA): index_in is index_q's alone, on index_q_in's LayerNorm (iq_norm) of the
  // block's normed input; index_k's rows are w_in's last dsa_key (index_dim, its key LayerNorm ik_norm); index_w the
  // head weights, exact (round) on float32 inputs where it is a float matrix, else a GEMM's; keys of key_bits bits.
  int index_mode = FLYX_INDEX_QSA, key_bits = 16, dsa_key = 0;
  Lin index_w;
  LayerNormW iq_norm, ik_norm;
  // gpt-oss (ABI 86): q|k|v's biases stacked as w_in's rows ([n_in()]) and o's ([hidden]), null: none; sinks [nh] (a
  // logit per head in its softmax's denominator), null: none; window (0: every position).
  float *qkv_b = nullptr, *o_b = nullptr, *sinks = nullptr;
  int window = 0;
  // Gemma 4 (ABI 91): its rotary's factors where they are not rope_table's for theta, rot and yarn (proportional
  // rotary's, which its bind makes: the whole head's pairs [hd / 2], 0 for those that do not turn, rot then hd; null:
  // rope_table's), and the softmax's scale (the block's, else 1 / sqrt(hd)); v is k's projection (w_in q|k only),
  // v_eps > 0: each head's v RMS-normed without a weight at that eps before it is cached; post_norm (w null: none):
  // o's output normed before the residual add.
  const double* rope = nullptr;
  float scale = 0.f;
  bool v_from_k = false;
  bool kv_shared = false;      // its K/V another block's, which writes it: w_in is q's alone (ABI 91)
  float v_eps = 0.f;
  Norm post_norm;
  bool dsa() const { return index_state >= 0 && index_mode == FLYX_INDEX_DSA; }
  int q_width() const { return (gate ? 2 : 1) * nh * hd; }
  int kv_width() const { return kv_shared ? 0 : (v_from_k ? 1 : 2) * nkv * hd; }
  int out_lora_index() const { return separate_gate ? 4 : int(FLYX_LIN_O); }
  int n_in() const { return q_width() + kv_width() + dsa_key; }
  // Column offsets in w_in's output: fused gate keeps [q | gate | k | v]; separate gate packs [q | k | v | gate]
  // so shared-quant q/k/v merge into one contiguous BlockMat run.
  int k_off() const { return (gate && !separate_gate ? 2 : 1) * nh * hd; }
  int v_off() const { return k_off() + (v_from_k ? 0 : nkv * hd); }  // v's rows in w_in's output (k's: v_from_k)
  int gate_off() const { return separate_gate ? nh * hd + kv_width() : nh * hd; }
  MRoPE mrope(const int32_t* pos_3d = nullptr) const {
    return MRoPE{{mrope_section[0], mrope_section[1], mrope_section[2]}, mrope_interleaved, pos_3d, yarn};
  }
};

// norm -> [mixed (q|k|v) | z | b | a] -> causal conv, gated delta rule over
// its state -> gated norm (w, eps; offset 0) -> output projection, added to the residual.
// At gd.updates u (the gated delta product): mixed is q | u keys | u values, b has u nv columns.
struct GdnBlock {
  bool body_only = false;
  int hidden = 0;
  GdnDims gd{};
  Norm norm, gated;
  Lin w_in, w_out;
  float *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr;
  float *conv_b = nullptr, *D = nullptr;  // Mamba-2's (gd.ssm): the conv's bias (null: none), the skip weights
  int state = -1;              // StateTable::gdn
  Adapters lora;               // its own adapters on qkv, z, b, a and out (ABI 50)
  int v_width() const { return gd.nv * gd.dv; }
  // qkv | z | b | a: b's u = gd.updates columns a value head (Mamba-2: one, and no a)
  int n_in() const { return gd.C() + v_width() + (gd.ssm ? 1 : gd.updates + 1) * gd.nv; }
  GdnBufs round_bufs(const GdnBufs& replay) const {  // a sequence's replay buffers with the block's own weights
    GdnBufs b = replay;
    b.conv_b = conv_b;
    b.D = D;
    return b;
  }
};

// norm -> gate | up -> act(gate) * up -> down (-> post_norm), added to the residual (then times out_scale); a body
// (ABI 61): no norm, written, not added.
struct MlpBlock {
  int hidden = 0, inter = 0;
  Norm norm;                   // none for a body
  Lin w_gu, w_down;
  Adapters lora;               // its own adapters on gate, up and down
  bool body_only = false;      // a hyper-connection's body: its input mixed already, its projection the block's output
  // Gemma 4 (ABI 91): the activation (a flyx_moe_act: FLYX_MOE_SWIGLU or FLYX_MOE_GELU_TANH), post_norm (w null:
  // none) on down's output before the add, and out_scale ([1] on the device, null: none) multiplying the residual
  // after it.
  int act = FLYX_MOE_SWIGLU;
  // NemoChonk's: act FLYX_MOE_RELU2, gateless (as MoeBlock::gateless): w_gu holds up alone (inter rows) and
  // the block is down(relu2(up(norm(x)))), act_limit relu2's limit (0: the plain square).
  float act_limit = 0.f;
  bool gateless() const { return act == FLYX_MOE_RELU2; }
  Norm post_norm;
  const float* out_scale = nullptr;
  // Gemma 4's E2B / E4B (ABI 91): after the residual add, x += pl_norm(w_pl_proj(act(w_pl_gate(x)) * pli)), pli
  // slice per_layer (per_layer_dim wide) of the pass's per-layer inputs (RowBufs::pli; per_layer < 0: none)
  int per_layer = -1, per_layer_dim = 0;
  Lin w_pl_gate, w_pl_proj;
  Norm pl_norm;
  // The active paged decode plan computes this Q4_K SwiGLU MLP on the CPU (dense_cpu_mlp_runtime.h).
  bool paged_cpu_mlp = false;
  int paged_cpu_mlp_layer = -1;
  bool plain() const {  // SwiGLU with none of Gemma 4's stages: added as it is, or a body's (which has none of them)
    return act == FLYX_MOE_SWIGLU && !post_norm.w && !out_scale && per_layer < 0;
  }
  bool takes_lora() const {  // SwiGLU with or without post_norm (never body_only, out_scale, or per_layer)
    return act == FLYX_MOE_SWIGLU && !body_only && !out_scale && per_layer < 0;
  }
};

// Every layer's input of its own (ABI 91, Gemma 4's E2B / E4B), into RowBufs::pli: its table's rows (as an
// embedding's table: bf16 or packed GGML blocks, on the GPU or in host memory), the projection of the embedded rows,
// each layer's slice normed alone.
struct PerLayerInputBlock {
  int layers = 0, dim = 0;
  EmbedBlock table;  // [vocab, layers * dim]
  Lin w_proj;        // [layers * dim, hidden]
  Norm norm;         // [dim]
  float table_scale = 1.f, proj_scale = 1.f, mix = 1.f;
  int width() const { return layers * dim; }
};

// Final norm -> logits -> the token choice per row.
struct HeadBlock {
  int hidden = 0, vocab = 0;   // vocab is vocab_out (unpadded) when vocab_out > 0
  int lora_vocab = 0;          // padded vocab width of head.lora's B^T rows (flyx_head_block::vocab)
  float softcap = 0.f;         // >0: z = softcap * tanh(z / softcap)
  float logit_scale = 1.f;     // every logit times this before the softcap (flyx_head_block::logit_scale)
  Norm norm;
  bf16* w = nullptr;           // [vocab, hidden]; the embedding table when tied; null when packed
  BlockMat wb;                 // the head as packed GGML blocks (data null: bf16); no copies below then
  // wb held as planes (BlockMat::planes) with every scale finite: a round computes the logits its request can choose
  // alone (head_screen_logits)
  bool screen = false;
  Lin wn;                      // the head as the file's NVFP4 planes (q null: none; w null then; bind native_fp4_head)
  Lin draft;                   // NVFP4 rows draft logits read (wn's own where the head is NVFP4); empty: w
  SignHead coarse;             // drafts' 1-bit copy (draft_pick); bits null: none
  Adapters lora;               // its own adapter (ABI 92): a_out [rank, hidden], b[0] [vocab rows, rank]
};

// Multi-token prediction: from (target hidden, next token) pairs one decoder
// layer predicts the token after.  Gather: [norm_emb(embed[token]) |
// norm_hidden(hidden)] with (1 + w) norms -> fc -> the attention and MLP
// blocks -> norm -> the head's draft logits.  Its context keeps the target's
// final-normed hidden in the ring.  has_side (without
// hyper-connections): its MoE routes from side_norm of the layer's input (fc's
// rows, before the attention), which a draft step writes to its rows' side.
struct MtpBlock {
  int embed = -1, head = -1, attn = -1, mlp = -1;  // blocks it runs or reads
  bool has_hc = false;
  int hc_attn = -1, hc_ffn = -1, hc_head = -1;
  Norm norm_emb, norm_hidden, norm;
  Lin fc;                                          // [hidden, 2 * hidden]
  bool has_side = false;
  Norm side_norm;
};

// EAGLE-4 (flyx_eagle4_block): MTP's step loop (regions/drafters.cpp eagle4_draft) over its own layer.  A step's input
// [in_norm(embed[token]) | hidden_norm(h)] (mtp_gather's pair) goes through attn's q|k|v [n_in, 2 hidden] with no
// norm of attn's own and no q/k norms, h is the residual, mlp's norm is its post_norm; norm's output the next step's h
// and the candidate head's input: the n_cands best of cand_up (cand_down g), scored exactly by head.  Its context
// keeps h = fc([fc_norm_i(tap_i)]) of every position in the ring and writes the K/V of (h, the next token) pairs.
struct Eagle4Block {
  int hidden = 0, n_taps = 0, target_hidden = 0, window = 0, vocab = 0, cand_rank = 0, n_cands = 0;
  int feats_offset = 0;                            // float offset within RowBufs::feats row
  int embed = -1;                                  // the target's embedding (EmbedBlock)
  AttnBlock attn;                                  // attn.w_in reads 2 hidden; attn.norm unused
  MlpBlock mlp;                                    // mlp.norm: its post_norm
  Norm fc_norm[FLYX_EAGLE4_MAX_TAPS], in_norm, hidden_norm, norm;
  Lin fc, cand_down, cand_up;                      // [hidden, n_taps target_hidden], [rank, hidden], [rows, rank]
  const bf16* head = nullptr;                      // [rows, hidden], bf16
};

// MTP on the target's K/V (flyx_kv_shared_mtp_block, Gemma 4's assistant; regions/drafters.cpp kv_shared_mtp_draft):
// its layers (blocks first_layer + 2 i: an AttnBlock reading the target's K/V, kv_shared; + 2 i + 1: an MlpBlock) a
// step a draft at the anchor's position, from [embed(t) | h] through pre_proj; its own head (a HeadBlock of its
// width), whose norm's output post_proj takes to the next step's h.  Its ring (MTP's) keeps the target's
// final-normed hidden.
struct KvSharedMtpBlock {
  int hidden = 0, target_hidden = 0, vocab = 0;
  int embed = -1, head = -1, target_head = -1;  // blocks: the target's embedding, its own head, the target's head
  int first_layer = -1, layers = 0;
  Lin pre_proj, post_proj;                      // [hidden, 2 target_hidden], [target_hidden, hidden]
  // its clustered head (E2B / E4B; n_centroids 0: every token scored): the centroids' logits, then the tokens of the
  // top_k best clusters (token_order: vocab / n_centroids a cluster, int32 on the device) scored by its head
  Lin centroids;
  int* token_order = nullptr;
  int n_centroids = 0, top_k = 0;
};

// DFlash2: a block of `block` rows (the anchor, then mask tokens) through its
// layers attending to the context K/V, then unary top-k from the head and the
// selector walk.  Its layers wrap attention and MLP in grouped dynamic convs.
// DSpine (flyx_dspine_block, regions/drafters.cpp dspine_block) is the same block with causal attention, no convs, the
// code bridge's write after every layer (read and write) and its walk in place of the selector's (DSpineBridge).
struct DFlashLayer {
  Norm norm, post_norm, q_norm, k_norm;
  Lin w_qkv, w_o, w_gu, w_down;
  Lin attn_proj, mlp_proj;                    // the convs' coefficient deltas (none: conv_taps 0)
  float *attn_base = nullptr, *mlp_base = nullptr;  // and bases, [2][taps][hidden]
  Lin read, write;                            // DSpine's bridge: read [code, hidden], write [hidden, rank] (bf16)
};
// DSpine's code bridge: its codebook, its gate's three projections of a code stacked (gate | pred | prev [3 rank,
// code]; pv: the pred | prev rows, which the walk takes of a sender's code), the gate's bias, and the last layer's
// write transposed ([rank, hidden]: a candidate's head row through it, the walk's).  All bf16: the walk's scores are
// differences of the rows' messages, which coarser copies would move.  code 0: not DSpine.
struct DSpineBridge {
  int code = 0, rank = 0;  // its walk's candidates: the block's sel_topk
  float eps = 0.f;
  const bf16* codebook = nullptr;             // [vocab, code]
  Lin packed, pv;
  float* gate_bias = nullptr;                 // [rank]
  Lin write_t;
  explicit operator bool() const { return code > 0; }
};
struct DFlashBlock {
  int hidden = 0, nh = 0, nkv = 0, hd = 0, inter = 0;
  double theta = 0;
  int block = 0, mask_token = 0;
  int window = 0;                             // sliding window of every layer (0: none)
  bool causal = false;                        // its rows attend to the block's rows up to their own only (DSpine's)
  bool embed_raw = false;                     // its rows the embed block's table rows without its norm (ABI 133)
  float softcap = 0.f;                        // selector logit softcap (0: none)
  int softcap_mode = FLYX_DFLASH2_SOFTCAP_BEFORE;  // flyx_dflash2_softcap_mode
  int n_taps = 0, target_hidden = 0;          // context features: n_taps target hidden rows
  int feats_offset = 0;                       // float offset within RowBufs::feats row
  int conv_taps = 0, conv_group = 0, sel_rank = 0, sel_topk = 0;
  int embed = -1, head = -1;
  int first_layer = -1, n_layers = 0;         // blocks (DFlashLayer)
  Lin fc, ctx, sel_hid;                       // ctx: every layer's context k | v stacked
  bf16 *sel_pred = nullptr, *sel_succ = nullptr;
  bool sel_host = false;                      // sel_pred and sel_succ in host memory, read in place (a plan's
                                              // host_read; bind_paged_weights says)
  Norm hidden_norm, norm, k_norms;            // k_norms: every layer's, stacked
  int kv = -1;                                // context K/V, one cache per layer
  // ABI 49: the block's first row that drafts (1, or 0: the anchor's too); without a selector gate (sel_hid none),
  // unit_hid (FLYX_MAX_ROWS rows of ones) in its place.
  int draft_from = 1;
  float* unit_hid = nullptr;
  DSpineBridge dspine;                        // a DSpine drafter's (sel_topk: its topk; no convs, no selector)
  int layers() const { return n_layers; }
  int ctx_width() const { return layers() * 2 * nkv * hd; }
  bool conv() const { return conv_taps > 0; }
  bool selector() const { return sel_rank > 0; }  // ABI 52: none, the head's candidates walked by their logits
  // A grouped conv's coefficient columns (its taps a group of channels); 0: no convs.
  int conv_cols() const { return conv() ? conv_taps * (hidden / conv_group) : 0; }
  const char* name() const { return dspine ? "dspine" : "dflash2"; }  // the plan's node names
  // Its chains drafted with other sequences' in one pass (BatchDFlash, batch.cpp): convolutions, rows from 1, a
  // selector with its gate, two blocks within a pass's rows; the batch's grouped buffers exist only for such a block.
  bool groups() const {
    return conv() && draft_from == 1 && selector() && !unit_hid && block > 0 && block * 2 <= FLYX_MAX_ROWS;
  }
};

// Float32 vision vector/table (patch_w, pos_w, norms, biases, layer_scale), on GPU, pinned host RAM, or disk.
struct VisionVec {
  float* ptr = nullptr;
  size_t count = 0;
  bool on_host = false;
  bool on_disk = false;
  uint64_t disk_off = 0;
  bool present() const { return count > 0 && (ptr != nullptr || on_disk); }
  bool offloaded() const { return on_host || on_disk; }
  size_t bytes() const { return count * sizeof(float); }
};

// Generalized vision norm (LayerNorm with optional w/b, or RMSNorm).
struct VNorm {
  int kind = FLYX_NORM_LAYER;
  VisionVec w, b;
  float offset = 0.f, eps = 1e-6f;
  bool present() const { return w.present() || b.present(); }
};

// The encoder's buffers and its weights' planes start at multiples of 256 bytes, on the device and on the disk.
constexpr size_t vision_align(size_t bytes) { return (bytes + 255) / 256 * 256; }

// A linear's weight [N, K] of the vision encoder: on the GPU, in pinned host memory (on_host: 0 VRAM), or in a file
// deleted with the model (on_disk: 0 VRAM, no locked memory).
struct VisionLin {
  enum class Form { none, bf16, nvfp4, blocks };
  Form form = Form::none;
  // Its planes, in device or host memory; null on the disk, where blk still says which runs of rows there are.
  Lin w;
  int N = 0, K = 0;
  int K_pad = 0;  // K in whole groups of the form's values: each row ends in zeros
  bool on_host = false, on_disk = false;
  bool quantized = false;  // at load, from the file's floating-point values (vision_quant)
  bool a4 = false;  // pre-quantized NVFP4 weight calibrated for W4A4 prefill activations (FLYX_ACT_NVFP4_BF16)
  uint64_t disk_off = 0;
  bool present() const { return form != Form::none; }
  bool offloaded() const { return on_host || on_disk; }
  bool q8_inputs() const { return w.q8_inputs(); }

  // Its planes in the order the disk and a slot on the device hold them: fn(the plane's pointer, its bytes).
  template <class Fn>
  void each_plane(Fn&& fn) {
    planes(*this, fn);
  }
  template <class T>
  static void point(T*& plane, void* at) {
    plane = static_cast<T*>(at);
  }
  size_t bytes() const {
    size_t sum = 0;
    planes(*this, [&](const auto&, size_t bytes) { sum += bytes; });
    return sum;
  }
  // The planes one after another, each from a multiple of 256 bytes on.
  size_t stored_bytes() const {
    size_t sum = 0;
    planes(*this, [&](const auto&, size_t bytes) { sum += vision_align(bytes); });
    return sum;
  }

 private:
  template <class Self, class Fn>
  static void planes(Self& l, Fn&& fn) {
    const size_t rows = size_t(l.N), cols = size_t(l.K_pad);
    switch (l.form) {
      case Form::none: break;
      case Form::bf16: fn(l.w.w, rows * cols * sizeof(bf16)); break;
      case Form::nvfp4:
        fn(l.w.q, rows * cols / 2);
        fn(l.w.s, rows * cols / 16);
        fn(l.w.rs, rows * sizeof(float));
        break;
      case Form::blocks:
        for (auto& run : l.w.blk) {
          const BlockLayout lo = blocks_layout(run.dtype);
          const size_t blocks = size_t(run.rows) * (cols / size_t(lo.values));
          fn(run.data, blocks * size_t(lo.stride));
          if (lo.scales) fn(run.scales, blocks * size_t(lo.scales) * sizeof(uint16_t));
        }
        break;
    }
  }
};

// Vision encoder stem: patch projection (float32, arbitrary in_dim) + optional bias, pos_embed, pre_norm.
struct VisionStemBlock {
  int in_dim = 0, hidden = 0;
  VisionVec patch_w;             // [hidden, in_dim] float32 (concatenated [W0 | W1] if patch_w2 >= 0)
  VisionVec patch_b;             // [hidden] float32 (optional)
  int pos_mode = FLYX_VPOS_NONE;
  VisionVec pos_w;               // [pos_rows, hidden] float32 (optional)
  int pos_rows = 0, pos_grid_h = 0, pos_grid_w = 0, merge_size = 1;
  VisionVec cls_position;        // optional additive class position
  VisionVec cls_token;           // [hidden] float32 (optional)
  VNorm pre_norm;
};

// Bidirectional ViT self-attention (arbitrary head_dim <= 256, optional Q/K norm, 2D axial RoPE, LayerScale).
struct VitAttnBlock {
  int hidden = 0, nh = 0, hd = 0;
  int rope_mode = FLYX_VROPE_NONE;
  double theta = 0;
  int merge_size = 1;
  VNorm norm, q_norm, k_norm;
  VisionLin w_qkv, w_o;          // w_qkv: [3 * nh * hd, hidden]
  VisionVec qkv_b;               // [3 * nh * hd] (optional)
  VisionVec o_b;                 // [hidden] (optional)
  VisionVec layer_scale;         // [hidden] (optional)
  int window = 0;                // > 0: attention within window x window tiles of patches (flyx_vit_attn_block)
};

// ViT MLP (plain or gated, optional biases and LayerScale).
struct VitMlpBlock {
  int hidden = 0, inter = 0;
  int act = FLYX_VACT_GELU_TANH;
  bool gated = false;
  VNorm norm;
  VisionLin w_fc1, w_gate, w_fc2;
  VisionVec fc1_b, gate_b, fc2_b;
  VisionVec layer_scale;
};

// Spatial token merger + multimodal projector (spatial concat or interleave / avg pool / none + 1, 2 or 3 linear
// layers, an optional norm of the output).
struct VisionMergeBlock {
  int in_hidden = 0, merge_hidden = 0, out_hidden = 0;
  int merge_mode = FLYX_VMERGE_NONE;
  int merge_size = 1;
  int act = FLYX_VACT_GELU;
  bool post_norm = false;
  VNorm norm;
  VisionLin w_fc1, w_fc2;
  VisionVec fc1_b, fc2_b;
  // fc2_out > 0, a third linear: out = out_norm(fc3(act2(fc2(...)))), fc2 fc2_out wide
  int fc2_out = 0, act2 = FLYX_VACT_NONE;
  VisionLin w_fc3;
  VisionVec fc3_b;
  VNorm out_norm;
};

// down [rank][2 hidden], gain and forget [hidden][rank]. Rounds read each linear's round weight.
// Large prefill passes use the three linears or one down linear and a stacked gain/forget linear.
struct LoopWeights {
  Lin down, gain, forget, gain_forget;
  bool stacked = false;
};

// Inkling-2 relative-position-bias attention (SWA or Global) with AttnRes, optional cross-pass loop control,
// Q/K/R L2 clipping, no-gamma V RMSNorm, per-query sink, and depthwise ShortConv on K/V/output.
struct RelAttnBlock {
  int hidden = 0, nh = 0, nkv = 0, hd = 0;
  int d_rel = 0, rel_extent = 0, window = 0, conv = 0, log_scale_floor = 0;
  float qk_clip = 0.f, rel_clip = 0.f, log_scale_alpha = 0.f, eps = 0.f;
  Norm q_norm_in, k_norm_in, v_norm_in;
  Lin w_qgr, w_q, w_gate, w_rel;  // stacked {q, gate, rel} when compatible, else separate
  bool stacked_qgr = false;
  Lin w_k, w_v, w_o, w_sink, w_k_conv_proj, w_v_conv_proj;
  // The input projections (q|gate|rel, sink, k, v and a global block's taps) each one run of packed blocks with 8-bit
  // inputs, all of one type that one round launch takes together (gemm_blocks_round_group): a round stages each of
  // the block's inputs once and runs them in that launch.
  bool in_group = false;
  float *rel_bias = nullptr, *q_clip_w = nullptr, *rel_clip_w = nullptr;
  float *k_conv = nullptr, *v_conv = nullptr, *post_conv = nullptr;
  float *res_query = nullptr, *loop_msg_query = nullptr;
  int res_push = 0, loop_rank = 0;
  constexpr int res_queries() const { return window > 0 ? 1 : 3; }
  constexpr size_t res_query_bytes() const { return size_t(res_queries()) * size_t(hidden) * sizeof(float); }
  LoopWeights loop_ctrl[3];
  int kv = -1, sconv = -1;
  // Its own adapters (ABI 92): a_in stacks the active a's of q, gate and rel (which read the q input), then k's and
  // v's (each its own input) [in_rank, hidden] with offsets u_off[i]; a_out o's [out_rank, nh hd]; b q, gate, rel, k,
  // v, o (kRelLora's order, nullptr where rank[i] == 0).  Its projections run unfused, its sublayer boundaries fused
  // (rel_attn_layer).
  Adapters lora;
};
// RelAttnBlock::lora's linears in the order its a's and b's are uploaded.
enum RelLora { kRelLoraQ = 0, kRelLoraGate, kRelLoraRel, kRelLoraK, kRelLoraV, kRelLoraO, kRelLoras };

// Sparse MoE block (Inkling-2's with AttnRes, optional cross-pass loop control, SiTU activation and post ShortConv;
// gpt-oss's with biases and its own activation).
struct PagedExpertLayer;
// One paged expert_group object (Class 4) bound to a MoeBlock: fixed-VA device views (or host_read pointers)
// for a contiguous slice of physical expert slots [first_expert, first_expert + count).
struct PagedExpertGroup {
  // gate_up: the stacked gate|up, or the gate where the layer stores its up apart (MoeBlock::separate_gate_up: up
  // then holds the group's up, bound to planes of its own in the group's object).
  ExpertMat gate_up, down, up;
  int first_expert = 0;
  int count = 0;
  bool resident = false;
  bool host_read = false;
};
// A separate gate or up whose rounds require the packed 8-bit table kernels (moe_grouped_blocks_takes).
inline bool paged_separate_table_type(const ExpertMat& w) {
  return w.packed() && w.blk.q8 && !w.blk.mxfp8 && !w.blk.mxfp8_q8 && !w.blk.bf16 &&
         w.blk.dtype != FLYX_DT_GGML_MXFP4;
}
// gateless(): experts of up and down alone (FLYX_MOE_RELU2), gate_up their up [E][I] and shared_gu the shared one's.
struct MoeBlock {
  bool gateless() const { return act.kind == FLYX_MOE_RELU2; }
  bool body_only = false, separate_gate_up = false;
  int shared_inter = 0;
  ExpertMat up;
  Lin shared_gu, shared_down;
  float* shared_router = nullptr;  // null: the shared expert added as it is
  // Between migration and the first binding, the matrices have metadata but no group addresses.
  std::shared_ptr<const PagedExpertLayer> described_experts;
  uint32_t* route_histogram = nullptr;
  int hidden = 0, inter = 0, n_experts = 0, top_k = 0, conv = 0;
  bool gating_sigmoid = true, norm_weights = true;
  float route_scale = 1.f, norm_eps = 1e-20f;
  MoeAct act;  // its bias: an expert's gate then up biases [E, 2 I] (either zeros where the block has none)
  // The experts' input width, latent (> 0) where they read the latent rows, else hidden (expert_in); act.b is
  // gateless experts' relu2 limit (launchers/moe.cuh moe_relu2_limit).
  int latent = 0;
  int expert_in() const { return latent > 0 ? latent : hidden; }
  // Latent experts (latent > 0): latent_down [latent, hidden] takes the rows the router reads into the experts' input
  // (RowBufs::latent_in); their weighted sum, latent wide (RowBufs::latent_out), is normed (latent_norm) and projected
  // back (latent_up [hidden, latent]).  from_side (routed_from_side): the router and latent_down read the pass's side
  // rows (RowBufs::side) in place of the block's normed rows.
  Lin latent_down, latent_up;
  Norm latent_norm;
  bool from_side = false;
  float* down_b = nullptr;     // [E, H]
  float* router_logit_b = nullptr;  // [E], added to the router's logits
  Norm norm;
  Lin router;
  float* router_bias = nullptr;
  // NemoChonk's Flash: router_bias added to the logits for the selection, not to the gated scores; the
  // weights from the gated scores alone (moe_route's bias_on_logits).  Never beside router_logit_b (open's rule).
  bool router_bias_on_logits = false;
  ExpertMat gate_up, down;
  float *post_conv = nullptr, *res_query = nullptr;
  int loop_rank = 0;
  LoopWeights loop_ctrl;
  int sconv = -1, sconv_offset = 0;
  // Gemma 4's (ABI 91): the router's own input rmsnorm(x) * router_in (router_in: its scale times router_mul times
  // the norm's weight, null: the router reads the experts' normed rows); the routed weights times expert_scale [E];
  // the MLP block `mlp` beside the experts (-1: none); the experts' output normed (post_norm), the sum normed
  // (out_norm) before the residual add, x then times out_scale.
  float* router_in = nullptr;
  float router_eps = 0.f;
  float* expert_scale = nullptr;
  int mlp = -1;
  Norm post_norm, out_norm;
  const float* out_scale = nullptr;
  // Its routed experts' adapters (ABI 92): a_in stacks active gate's and up's a's, which every expert shares
  // [in_rank, hidden]; a_out down's, an expert's own [E, out_rank, inter]; b gate's and up's an expert's own
  // [E, inter, rank[i]], down's shared [hidden, out_rank] (nullptr where rank[i] == 0); experts in their logical order
  // (RowBufs::lora_ids, never a mapped layer's slots).  Its experts run unfused (its sublayer boundaries fused:
  // moe_layer) and on the GPU (resident or read from their mapped pages), never on the CPU.
  Adapters lora;
  // Paged Class 4 (expert_group) state, populated by paged::bind_paged_weights:
  // When non-empty, moe_layer executes exclusively through paged_groups.
  std::vector<PagedExpertGroup> paged_groups;
  const uint8_t* const* paged_group_bases_dev = nullptr;  // device [n_groups] base ptrs (dev or host_read)
  const uint8_t* const* paged_group_hosts_dev = nullptr;  // device [n_groups] GPU-mapped host ptrs (for gather)
  const uint8_t* paged_resident_dev = nullptr;            // device [n_experts] 0/1 resident flags (for gather)
  // Each projection's planes in every group's object; paged_up separate_gate_up's (paged_has_rs covers all three).
  PagedProjectionPlanes paged_gu, paged_up, paged_dn;
  int paged_group_experts = 0;
  bool paged_has_rs = false;
  bool paged_gather_r1 = false;
  bool paged_gather_multi = false;
  bool paged_all_resident = false;
  // The experts off the device: what a prompt pass gathers (regions/paged_pass_gather.h).  A group the prompt layout
  // streams is on the device while the layer runs, and counts as the device's.
  int paged_cold_experts = 0;
  // Whether a prompt pass on the decode layout reads every expert off the device through the group table: pinned
  // pages, or pageable groups the pass stages first, the routed ones (MoeRun::paged_experts), none on the CPU.
  bool paged_cold_pass_readable = false;
  // The paged experts the CPU can read and the decode plan's split.
  const uint8_t* paged_cpu_ok_dev = nullptr;       // device [n_experts] 0/1: off-GPU & pinned host_ptr readable by CPU
  flyx_cold_split paged_split{};
  bool paged_hybrid_down = false;
  bool paged_hybrid_ready = false;
  bool paged_any_cpu_compute = false;     // true iff >= 1 off-GPU expert_group declares FLYX_RES_COMPUTE_CPU
  // Set while the decode plan's rounds run the layer's expert cache (paged/expert_cache.h): the tables a round plans
  // with once it has routed, ahead of the GEMMs that read them.
  const ExpertCacheTables* paged_cache = nullptr;
  // Beside it, where those rounds may leave some of the experts they miss to the CPU (ExpertCacheSplit::handed).
  uint8_t* paged_cache_handed = nullptr;
  bool paged_any_pageable_cold = false;   // true iff >= 1 off-GPU expert_group stays in PageablePool during decode
};

// DSpark companion drafter (Inkling-2): 3-layer DFlash with block-uniform SWA/Full + Markov RNN head.
struct DSparkLayer {
  int window = 0;
  int kv = -1;  // per-layer StateTable::kv (layers == 1)
  Norm norm, post_norm, q_norm, k_norm, k_ctx_norm, ctx_norm;
  Lin w_qkv, w_q, w_k, w_v, w_o;
  bool stacked_qkv = false;
  Lin w_ctx_kv, w_k_ctx, w_v_ctx;
  bool stacked_ctx_kv = false;
  Lin w_gu, w_gate, w_up, w_down;
  bool stacked_gu = false;
  float* ctx_mix = nullptr;  // [n_taps]
};
struct DSparkBlock {
  int hidden = 0, nh = 0, nkv = 0, hd = 0, inter = 0;
  int block = 0, n_taps = 0, markov_rank = 0, vocab_out = 0;
  int feats_offset = 0;  // float offset within RowBufs::feats row
  double theta = 0;
  float softcap = 0.f;
  int embed = -1, head = -1, first_layer = -1, n_layers = 0;
  Norm tok_norm, norm, markov_ctx_norm;
  float* mask_embd = nullptr;       // [block - 1, hidden]
  float* markov_ctx_mix = nullptr;  // [n_taps]
  bf16* markov_w1 = nullptr;        // [vocab_out, markov_rank] (null when packed)
  BlockMat markov_w1_blk{};         // packed GGML blocks for markov_w1 (data null: bf16)
  Lin markov_w2;                    // [vocab_out, markov_rank]
  SignHead markov_coarse;           // its 1-bit copy, read beside the head's (HeadBlock::coarse); bits null: none
  float* markov_w2_b = nullptr;     // [vocab_out] (nullable)
  Lin joint_proj;                   // [3 * markov_rank, 2 * hidden + 2 * markov_rank]
  float* joint_proj_b = nullptr;    // [3 * markov_rank]
  int layers() const { return n_layers; }
};

using Block = std::variant<EmbedBlock, AttnBlock, GdnBlock, MlpBlock, HeadBlock, MtpBlock, DFlashBlock, DFlashLayer,
                           VisionStemBlock, VitAttnBlock, VitMlpBlock, VisionMergeBlock, RelAttnBlock, MoeBlock,
                           DSparkBlock, DSparkLayer, Eagle4Block, HcBlock, PleBlock, KvSharedMtpBlock,
                           PerLayerInputBlock>;

// Whether b is a block of one of these kinds; none (null) is of no kind.
template <class... Kinds>
bool is_a(const Block* b) {
  return b && (std::holds_alternative<Kinds>(*b) || ...);
}

// The K/V cache the attention b reads and writes; -1: b is no attention of a target's layer.
inline int attention_kv(const Block* b) {
  if (const auto* a = std::get_if<AttnBlock>(b)) return a->kv;
  if (const auto* r = std::get_if<RelAttnBlock>(b)) return r->kv;
  return -1;
}

// ---- a sequence's state, as the table declares it -------------------------------------------
struct KvBuf {
  void *k = nullptr, *v = nullptr;  // [layers][cap][nkv][hd]: binary16 (kv16), FP8 (e4m3), or NVFP4 (packed row)
  float *ks = nullptr, *vs = nullptr;
  size_t layer_slots = 0;           // positions per stacked cache (cap, or ring when ring > 0)
  int layers = 1;                   // stacked caches (a drafter's layers): KvSpec::layers
  // Rows past a round's own that its drafter's block writes (draft_ref; runner.cpp round_end): the positions a round's
  // planes must hold past its rows.  0 for a cache only the target's rows write.
  int lead_rows = 0;
  // Bytes (data) and floats/bytes (scales) between stacked caches in k/v and ks/vs.
  size_t layer_bytes() const { return layer_slots * row; }
  size_t scale_layer_stride() const { return layer_slots * size_t(nkv); }
  size_t scale_layer_bytes() const { return scale_layer_stride() * sizeof(float); }
  // In tiers: positions [device_positions, cap) of k and v are page-locked host memory. vk and vv
  // are views of them, the same device memory before device_positions and past it a device staging the sequence's
  // caches share; stage() copies the host part there for the attention that reads the views next (null: one tier).
  void *vk = nullptr, *vv = nullptr;
  int device_positions = 0, cap = 0;
  size_t row = 0;  // bytes a position of k (and of v)
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  int slot = -1;   // the staging k's view maps (flyx_seq::staging; v's is its own of the same parity)
  // The positions past device_positions the staging holds (fewer than the host part's with strata
  // attention); and the stagings of each parity a prefill's windows of keys take (k's index, k's and v's memory).
  int stage_rows = INT32_MAX;
  int wslot[2] = {-1, -1};
  uint8_t *wk[2] = {nullptr, nullptr}, *wv[2] = {nullptr, nullptr};
  // FP8 scales where the positions are: ks and vs those of [0, device_positions) on the device;
  // ks_host and vs_host every position's, the ones in host memory kept there; vks and vvs the views' stagings of them
  // (from device_positions on), wks and wvs the windows' (from the window's first position).  nkv: scales a position.
  float *ks_host = nullptr, *vs_host = nullptr, *vks = nullptr, *vvs = nullptr;
  float *wks[2] = {nullptr, nullptr}, *wvs[2] = {nullptr, nullptr};
  float* hot_scale = nullptr;  // the scales of the pairs kept on the device (KvRef::hot_scale)
  int nkv = 0;
  // A staging of scales addressed by position: position `first` at its start.
  float* scales_from(float* staging, int first) const {
    return reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(staging) - size_t(first) * nkv * sizeof(float));
  }
  // The low-bit copy strata attention reads (KvRef::kq); null: none. On the device; or, for caches
  // in tiers with a staging, at one of two homes: kq_dev and vq_dev in the device pool the stagings
  // share (while the rounds read only the copy), kq_host and vq_host in page-locked host memory (while passes read
  // the caches through the stagings).  copy_off: the pool's bytes before kq_dev; q_group: bytes of 16 positions of kq
  // (all heads: StrataLayout's unit); q_bytes: of kq (and of vq), the pool keeping vq at copy_off + q_span().
  uint32_t *kq = nullptr, *vq = nullptr;
  uint32_t *kq_dev = nullptr, *vq_dev = nullptr, *kq_host = nullptr, *vq_host = nullptr;
  size_t copy_off = 0, q_group = 0, q_bytes = 0;
  size_t q_span() const { return (q_bytes + 255) / 256 * 256; }
  // A copy in host memory (flyx_seq_layout::copy_host): kq and vq, and its grids kqs and vqs, are always its home
  // there, where the passes write it; a round that reads only the copy scans it a chunk of splits at a time through
  // the session's copy ring (flyx_seq::copy_chunks) and refines its pairs from the home.  False: on the device.
  bool copy_hosted = false;
  size_t grid_span() const { return (size_t(cap) * nkv * sizeof(__half2) + 255) / 256 * 256; }
  __half2 *kqs = nullptr, *vqs = nullptr;
  int bits = 0, words = 0;
  // The pairs in host memory strata attention re-read lately, on the device (KvRef::hot); null: none.
  int32_t *hot_tag = nullptr, *hot_claim = nullptr;
  uint8_t* hot = nullptr;
  int hot_bits = 0;
  size_t hot_tags = 0;  // slots, all heads
  // Sliding-window caches kept as a ring of `ring` physical slots holding positions via KvRef::slot_of (0: a slot a
  // position): a sliding-window DFlash2 drafter's context (s->dring says what it still holds), and, with `swa_ring`
  // (its sink and the window before the position copied to host with every checkpoint, window_ring_keep; rewinds
  // bounded by flyx_seq::rewind_floor), the SWA target layers and DSpark's (KvSpec::window > 0, or DSpark's Full layer
  // at long contexts) and the MTP layer's at long contexts (its draft steps attend to its first `sink` positions and
  // its last `window`).
  int ring = 0, sink = 0, window = 0;
  bool swa_ring = false;
  // Its entries a position behind the sequence's (the MTP layer's: a draft step at p writes entry p - 1, inside the
  // window before p).
  bool lags = false;
  void* ckp_k[FLYX_CHECKPOINTS]{};
  void* ckp_v[FLYX_CHECKPOINTS]{};
  float* ckp_ks[FLYX_CHECKPOINTS]{};
  float* ckp_vs[FLYX_CHECKPOINTS]{};
  // Pageable host K/V backing (Windows WDDM overflow): full [0, cap) cold K/V in pageable RAM while GPU k/v holds
  // [0, device_positions) plus a rolling tail ring (`page_ring` total slots, `page_safe` guaranteed valid in ring).
  // `ring` stays 0 so snapshots/layout hashes match pinned host-KV sessions bit-for-bit.
  bool pageable = false;
  uint8_t *k_page = nullptr, *v_page = nullptr;
  float *ks_page = nullptr, *vs_page = nullptr;
  int page_ring_base = 0, page_ring = 0, page_safe = 0;
  PageGatherCtx* page_ctx = nullptr;
  // A QSA layer's K/V in host memory (QsaCache; qsa.host_k null: on the device whole): every position there, and k, v
  // (ks, vs) the device cells its passes write and its attention reads: positions [0, qsa.sink) in place, then the
  // cache's slots, then the ring (ref(): KvRef::ring).  `ring` stays 0: a snapshot holds its positions in order.
  QsaCache qsa;
  bool qsa_host() const { return qsa.host_k != nullptr; }
  int qsa_cells() const { return qsa.sink + qsa.slots * qsa.group + qsa.tail; }
  int qsa_ckp_rows() const { return qsa_host() && qsa.packed_host() ? qsa.exact_window : 0; }
  KvRef ref() const {  // where a pass writes
    KvRef r{k, v, ks, vs, kq, vq, kqs, vqs, bits, words, hot_tag, hot_claim, hot, hot_bits,
            (vk || pageable) ? device_positions : INT32_MAX, pageable ? page_ring : ring,
            pageable ? device_positions : sink};
    r.fmt = fmt;
    if (ks_host) r.ks_far = ks_host, r.vs_far = vs_host, r.scale_split = device_positions;
    r.hot_scale = hot_scale;
    if (pageable) r.page_ctx = page_ctx, r.ring_safe = page_safe, r.ring_pad = page_ring_base - device_positions;
    if (qsa_host()) r.ring = qsa_cells(), r.sink = qsa.sink, r.ring_pad = qsa.slots * qsa.group;
    r.host_writes = vk != nullptr || (kq_host != nullptr && kq == kq_host) || (paged_kv_host_read && !pageable) ||
                    paged_draft_host_read;
    return r;
  }
  // What an attention reads: the caches, or after stage() their views.
  KvRef staged() const {
    if (!vk) return ref();
    KvRef r{vk, vv, ks, vs};
    r.fmt = fmt;
    if (ks_host || ks_page) {
      r.ks_far = scales_from(vks, device_positions), r.vs_far = scales_from(vvs, device_positions);
      r.scale_split = device_positions;
    }
    return r;
  }
  // Copies (a part of) the positions an attention of rows [P->position + pos_add, + span) reads from host memory to
  // the views (nothing for one tier; kv_stage).  flyx_seq::stage_before decides which.
  void stage(const DevParams* P, int pos_add, int span, KvStagePart part, int blocks, cudaStream_t st) const {
    if (!vk) return;
    KvStageScales sc;
    if (ks_host) sc = {ks_host, vs_host, scales_from(vks, device_positions), scales_from(vvs, device_positions), nkv};
    kv_stage(k, vk, v, vv, row, device_positions, staged_cap(), P, pos_add, span, part, blocks, st, 1, sc);
  }
  // The positions the view holds: past them its staging ends.
  int staged_cap() const { return int(std::min<long long>(cap, (long long)device_positions + stage_rows)); }
  // The same for a copy in host memory: positions [from, min(end, ...)) of its codes (whole 16s: StrataLayout's
  // unit, q_group bytes) and grids to the views `to` of a chunk of the copy ring, addressed by position as the home is.
  void copy_stage(const StrataChunks::View& to, int from, int end, const DevParams* P, int span, KvStagePart part,
                  int blocks, cudaStream_t st) const {
    const KvStageScales grids{reinterpret_cast<const float*>(kqs), reinterpret_cast<const float*>(vqs),
                              reinterpret_cast<float*>(to.kqs), reinterpret_cast<float*>(to.vqs), nkv};
    kv_stage(kq, to.kq, vq, to.vq, q_group, from, end, P, 0, span, part, blocks, st, 16, grids);
  }
  void* k_layer(int layer = 0) const {
    return k ? static_cast<uint8_t*>(k) + size_t(layer) * layer_bytes() : nullptr;
  }
  void* v_layer(int layer = 0) const {
    return v ? static_cast<uint8_t*>(v) + size_t(layer) * layer_bytes() : nullptr;
  }
  float* ks_layer(int layer = 0) const { return ks ? ks + size_t(layer) * scale_layer_stride() : nullptr; }
  float* vs_layer(int layer = 0) const { return vs ? vs + size_t(layer) * scale_layer_stride() : nullptr; }
  kv16* k16(int layer = 0) const { return static_cast<kv16*>(k_layer(layer)); }
  kv16* v16(int layer = 0) const { return static_cast<kv16*>(v_layer(layer)); }
  DraftCtxCache draft_ctx_cache() const {
    DraftCtxCache c;
    c.k = k;
    c.v = v;
    c.ks = ks;
    c.vs = vs;
    c.layer_bytes = layer_bytes();
    c.scale_layer_stride = scale_layer_stride();
    c.ring = ring;
    c.fmt = fmt;
    c.host_writes = paged_kv_host_read;
    return c;
  }
  // Class 2 (paged K/V & KV draft indexer): table ids, byte offsets, host-read flags, and lazy materialization
  // watermark for step-level pointer rebinding into the streaming arena / shared pool / pinned host backing.
  int paged_visit = -1;
  // The visits whose attention reads these planes and holds none (kv_shared blocks): their steps rebind them too.
  std::vector<int> paged_read_visits;
  // A drafter cache bound to its drafter's planes (FLYX_RES_OWNER_DRAFTER): its drafter ordinal, whose steps rebind
  // them (rebind_step_drafter_kv_pointers); -1 for a visit's planes and a cache in the sequence's own memory.
  int paged_drafter = -1;
  int paged_k_id = -1;
  int paged_v_id = -1;
  size_t paged_k_scale_off = 0;
  size_t paged_v_scale_off = 0;
  int paged_draft_id = -1;
  // OFF sessions have no slot for the paged draft, but share the same exact-only snapshot format.
  bool rebuild_private_draft = false;
  size_t paged_draft_vq_off = 0;
  size_t paged_draft_kqs_off = 0;
  size_t paged_draft_vqs_off = 0;
  int paged_draft_valid_pos = 0;
  uint64_t paged_draft_epoch = 0;
  int paged_kv_hd = 0;
  bool paged_kv_host_read = false;
  bool paged_draft_host_read = false;

  KvRef draft_ref(int layer) const {
    KvRef r;
    r.fmt = fmt;
    r.saturate = fmt == kv_storage::KvFormat::binary16;  // binary16 block drafter caches saturate at +-65504
    r.k = k_layer(layer);
    r.v = v_layer(layer);
    r.ks = ks_layer(layer);
    r.vs = vs_layer(layer);
    r.ring = ring;
    r.sink = sink;
    r.host_writes = paged_kv_host_read;
    return r;
  }
};
struct GdnBuf {
  float *S = nullptr, *win = nullptr;  // FLYX_ROUND_SLOTS slots each
  size_t s_stride = 0, w_stride = 0;   // floats per slot
  GdnBufs replay{};                    // the round's rows, a slot each
  float* ckp_S[FLYX_CHECKPOINTS]{};  // the checkpoints' state and window, in host memory
  float* ckp_win[FLYX_CHECKPOINTS]{};
};
struct ShortConvBuf {
  int conv = 0, channels = 0;
  float *win = nullptr, *replay = nullptr;  // FLYX_ROUND_SLOTS and kGdnReplaySlots slots each
  size_t w_stride = 0, r_stride = 0;        // floats per slot
  float* ckp_win[FLYX_CHECKPOINTS]{};       // host checkpoints
  bool paged = false;  // win is the visit's paged recurrent_state object (class 2), not sequence arena memory
  int paged_visit = -1;
  int paged_obj_id = -1;
};
// Pre-cached materialized QSA group keys + bounded raw-key ring for incomplete tail groups and speculative trees.
struct IndexBuf {
  void* groups = nullptr;               // [max_groups, dim] in prec (float / kv16 / uint8_t)
  float* group_scales = nullptr;        // [max_groups] for kIndexFp8; null otherwise
  float* raw = nullptr;                 // [raw_ring, dim + 3] raw unpooled keys + 3 MRoPE coords
  int raw_ring = 0;                     // multiple of group
  int max_groups = 0;
  int dim = 0, group = 0;
  int prec = kIndexFp32;
  float* ckp_tail[FLYX_CHECKPOINTS]{};  // host checkpoint copy of incomplete tail group [group, dim + 3]
  IndexCache ref() const { return {groups, group_scales, raw, raw_ring, max_groups, prec}; }
  size_t group_bytes() const {
    return prec == kIndexFp8 ? size_t(dim) : size_t(dim) * (prec == kIndexFp16 ? sizeof(kv16) : sizeof(float));
  }
};

}  // namespace flyx::cuda
