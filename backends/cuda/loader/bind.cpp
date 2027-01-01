// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The binder: the description's tables (backend_abi.h) -> blocks and the state table (blocks.h), one block for each of
// the description's, with the weights uploaded as the kernels want them: projections that share an input stacked
// (q|k|v, gate|up, the GDN in-projection, every DFlash2 layer's context k|v), norms as float.  Knows block kinds, not
// models.
#include "backends/common/abi_checks.h"
#include "backends/cuda/block_weights.h"
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "core/interfaces/drafter_kv.h"
#include "ops/sampling/sampling.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace flyx::cuda {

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
  const auto keep16 = [&](int kv) {
    if (kv >= 0 && kv < d.n_states) keep_kv16[size_t(kv)] = true;
  };
  const auto stacked = [&](const auto& x) {
    if (!dflash_kv_scaled_supported(m->opt.kernels, x.n_heads, x.n_kv, x.head_dim, x.window, m->kv_format))
      keep16(x.kv);
    else if (x.kv >= 0 && x.kv < d.n_states)
      allow_stacked_scaled[size_t(x.kv)] = true;
  };
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if (blk.kind == FLYX_BLOCK_DFLASH2) {
      stacked(blk.dflash2);
    } else if (blk.kind == FLYX_BLOCK_DSPINE) {
      stacked(blk.dspine);
    } else if (blk.kind == FLYX_BLOCK_EAGLE4) {  // its draft steps attend over a window on the per-head binary16 kernel
      keep16(blk.eagle4.kv);
    } else if (blk.kind == FLYX_BLOCK_DSPARK_LAYER) {  // its block attention kernel reads binary16
      keep16(blk.dspark_layer.kv);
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
  const bool host = !movable && !L.measuring() && token_table_on_host(d, table, L.model()->opt.embed);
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
                        const DraftQuants& dq, DraftQuant hc_dq,
                        const std::shared_ptr<const PagedExpertLayer>& deferred,
                        const EmbedBlock* tied_embed_src, int tied_embed_weight,
                        const PleBlock* existing_ple, bool skip_selector_codebooks) {
  flyx_bmodel* m = L.model();
  const flyx_block& b = d.blocks[block_index];
  const bool is_draft = m->of_drafter(size_t(block_index));
  AdapterCarve none;
  AdapterCarve& carve = m->skeleton && m->skeleton->adapter_carve ? *m->skeleton->adapter_carve : none;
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
      h.norm = optional_norm(L, b.head.norm);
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
        // nothing else, is held as planes: a round's choice screens its high plane (head_screen_logits), where every
        // scale is finite.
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
      h.lora = block_lora(L, linears(b.head), carve);
      return Block{std::move(h)};
    }
    case FLYX_BLOCK_PER_LAYER_INPUT: {
      const auto& q = b.per_layer_input;
      PerLayerInputBlock p;
      p.layers = q.layers;
      p.dim = q.dim;
      p.table.hidden = q.layers * q.dim;
      p.table.vocab = q.vocab;
      place_token_table(L, d, q.table, p.table, "the per-layer input table");
      p.w_proj = L.lin(q.proj);
      p.norm = norm(L, q.norm);
      p.table_scale = q.table_scale;
      p.proj_scale = q.proj_scale;
      p.mix = q.mix;
      return Block{std::move(p)};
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
      auto a = bind_attention(L, b.attn, sm, carve, is_draft ? dq.mtp : DraftQuant::kNone);
      if (!is_draft) m->states.kv.at(size_t(a.kv)).sparse = a.index_state >= 0;
      return Block{std::move(a)};
    }
    case FLYX_BLOCK_GDN:
      return Block{bind_gdn(L, b.gdn, sm, carve)};
    case FLYX_BLOCK_MLP:
      return Block{bind_mlp(L, d, b.mlp, carve, is_draft ? dq.mtp : DraftQuant::kNone)};
    case FLYX_BLOCK_REL_ATTN:
      return Block{bind_rel_attn(L, b.rel_attn, sm, carve)};
    case FLYX_BLOCK_MOE:
      return Block{bind_moe(L, d, b.moe, sm, carve, deferred)};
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
        if (!L.measuring()) {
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
    case FLYX_BLOCK_VISION_STEM:
      return Block{vision_stem(L, b.vision_stem)};
    case FLYX_BLOCK_VIT_ATTN:
      return Block{vit_attn(L, b.vit_attn)};
    case FLYX_BLOCK_VIT_MLP:
      return Block{vit_mlp(L, b.vit_mlp)};
    case FLYX_BLOCK_VISION_MERGE:
      return Block{vision_merge(L, b.vision_merge)};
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
      // in the order bind_attention stacks them; interleaved q and k rows are read from the mapping in their upload's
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
  for_each_weight_address(blk, track);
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
  // Adapters are a load's (bind's moe_lora): their layer's GEMMs run without the tables (MoeRun).
  if (!m || !f.described_experts || f.lora || !m->opt.kernels.moe_tables) return false;
  const KernelOptions& o = m->opt.kernels;
  const bool biased = f.act.bias || f.down_b;
  // moe_grouped_kernel's choices past the dp4a rounds' (sep_table's where gate and up lie apart).
  const auto reads = [&](const ExpertMat& w, int K) {
    if (w.bf16_rows()) return true;
    if (!w.packed()) return w.q && !biased && K % 64 == 0;
    if (!moe_pass_mmq_weights(w, o)) return false;
    if (w.blk.dtype != FLYX_DT_GGML_MXFP4 || f.gateless()) return !biased;
    return m->need.moe_mxfp4_q8_passes && !f.separate_gate_up && K % 32 == 0;
  };
  return reads(f.gate_up, f.expert_in()) && reads(f.down, f.inter) &&
         (!f.separate_gate_up || reads(f.up, f.expert_in()));
}

bool paged_pass_gather_layer(const flyx_bmodel* m, const MoeBlock& f) {
  if (!m || !m->opt.pass_gather || !paged::has_paged_weights(m) || !paged_pass_reads_tables(m, f)) return false;
  if (f.n_experts <= 0 || f.n_experts > kPassGatherExperts) return false;
  // One gate|up matrix without biases, and not gpt-oss's passes (GroupedMoe::mxfp4), which no gather takes.
  if (f.separate_gate_up || f.act.bias || f.down_b || m->need.moe_mxfp4) return false;
  // GEMMs that take a bank of copies with the bits of all the experts (a bank of bf16 rows runs other kernels).
  if (!moe_pass_mmq_weights(f.gate_up, m->opt.kernels) || !moe_pass_mmq_weights(f.down, m->opt.kernels)) return false;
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
  return !f.paged_groups.empty() && f.paged_group_experts > 0 && f.paged_cold_pass_readable && f.paged_cold_experts > 0;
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
  // The caches bind_attention keeps binary16 under --kv fp8: an attention block's window's (its per-head kernel's).
  std::vector<char> window16(size_t(std::max(0, desc->n_states)), 0);
  for (int i = 0; i < desc->n_blocks; ++i) {
    const flyx_block& b = desc->blocks[i];
    if (b.kind != FLYX_BLOCK_ATTN || b.attn.kv < 0 || b.attn.kv >= desc->n_states) continue;
    // (a DSA layer's K/V stays on the device: kv_cache_rules.cpp's qsa_shape)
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
