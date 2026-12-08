// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/layer_ring.h"

#include "backends/cuda/loader/layout.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/load_layout.h"

namespace flyx::cuda {
std::vector<WeightLayer> weight_layers(const flyx_model_desc& desc, std::span<const char> draft) {
  std::vector<WeightLayer> layers{{FLYX_WEIGHT_EMBED, {}}};
  std::vector<int> heads;
  std::vector<bool> beside(size_t(desc.n_blocks));
  for (int i = 0; i < desc.n_blocks; ++i) {
    const auto& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) beside.at(size_t(b.moe.mlp)) = true;
  }
  bool awaiting_ffn = false;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (draft[size_t(i)] || beside[size_t(i)]) continue;
    const auto& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_EMBED) {
      layers.front().blocks.push_back(i);
    } else if (b.kind == FLYX_BLOCK_HEAD) {
      heads.push_back(i);
    } else {
      const bool mixer = b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN;
      if (!mixer && b.kind != FLYX_BLOCK_MLP && b.kind != FLYX_BLOCK_MOE) continue;
      if (mixer || !awaiting_ffn) layers.push_back({FLYX_WEIGHT_DENSE_LAYER, {}});
      if (i > 0 && !draft[size_t(i - 1)] && desc.blocks[i - 1].kind == FLYX_BLOCK_HC &&
          desc.blocks[i - 1].hc.phase == FLYX_HC_MIX)
        layers.back().blocks.push_back(i - 1);
      layers.back().blocks.push_back(i);
      if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) layers.back().blocks.push_back(b.moe.mlp);
      awaiting_ffn = mixer;
    }
  }
  layers.push_back({FLYX_WEIGHT_HEAD, std::move(heads)});
  return layers;
}

std::vector<char> streamed_blocks(const flyx_model_desc& d, const std::vector<char>& draft, int resident) {
  // None where layer streaming does not take the description (stream_refusal: blocks the sizes below and
  // LayerRing::archive were not written for), whatever the cap: every reader of the stream then sees none.
  if (resident == INT_MAX || stream_refusal(d)) return {};
  std::vector<char> result(size_t(d.n_blocks), 0);
  int layer = -1;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (draft[size_t(i)]) continue;
    const auto kind = d.blocks[i].kind;
    if (kind == FLYX_BLOCK_ATTN || kind == FLYX_BLOCK_GDN)
      ++layer;
    else if (kind != FLYX_BLOCK_MLP && kind != FLYX_BLOCK_MOE)
      continue;
    if (layer < resident) continue;
    // A mixer or FFN may be preceded by its own HC mix. In particular, the
    // attention mix is before the block that advances the layer number.
    if (kind != FLYX_BLOCK_MOE) result[size_t(i)] = 1;
    if (i > 0 && !draft[size_t(i - 1)]) {
      const auto& prev = d.blocks[i - 1];
      if (prev.kind == FLYX_BLOCK_HC && prev.hc.phase == FLYX_HC_MIX) result[size_t(i - 1)] = 1;
    }
  }
  // DV's CONTEXT nodes execute the target projections directly.
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_DV_LAYER) continue;
    for (int base : {b.dv_layer.attn, b.dv_layer.mlp}) result.at(size_t(base)) = 0;
  }
  if (std::none_of(result.begin(), result.end(), [](char streamed) { return streamed; })) result.clear();
  return result;
}

// Size the planes WeightLoader::lin_stack holds a stack in: the form of most of its weights (packed blocks, then
// NVFP4, on a tie, then bf16), its members of that form as stored (runs of one block type) and the others quantized
// into it (a Q8_0 run between packed runs, NVFP4 planes), or the whole stack in bf16.
StreamEstimate estimate_stream(const flyx_model_desc& d, const std::vector<char>& draft,
                               const BackendOptions& options) {
  StreamEstimate out;
  const auto& stream = out.blocks = streamed_blocks(d, draft, options.gpu_layers);
  if (stream.empty()) return out;
  out.host_weight.resize(size_t(d.n_weights));
  std::vector<char> resident(size_t(d.n_weights), 0);
  const DraftQuant hc_quant = resolve_hc_quant(d, draft, options);
  auto weight = [&](int w) -> const flyx_weight& {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) throw std::runtime_error("invalid streamed linear weight");
    return d.weights[w];
  };
  size_t next = 0, slot[2]{};
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    size_t image = 0;
    auto plane = [&](size_t bytes) {
      if (bytes) image = size_add(checkpoint_align(image), bytes);
    };
    auto stack = [&](std::initializer_list<int> weights, size_t expected_rows, size_t expected_cols,
                     DraftQuant quant = DraftQuant::kNone) {
      size_t nrows = 0, cols = 0;
      for (int w : weights) {
        const auto& source = weight(w);
        check_linear_payload(source);
        const auto& t = *source.t;
        if (t.ndim != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 || (cols && cols != size_t(t.shape[1])))
          throw std::runtime_error("invalid streamed linear dimensions");
        (stream[size_t(i)] ? out.host_weight : resident)[size_t(w)] = 1;
        cols = size_t(t.shape[1]);
        nrows = size_add(nrows, size_t(t.shape[0]));
        if (nrows > INT_MAX) throw std::runtime_error("streamed stack exceeds row limit");
      }
      if (nrows != expected_rows || cols != expected_cols || expected_rows > INT_MAX || expected_cols > INT_MAX)
        throw std::runtime_error("streamed projection does not match block");
      if (!stream[size_t(i)]) return;
      enum Form { kBlocks, kFp4, kDense };
      auto form = [&](int w) {
        const int type = d.weights[w].t->dtype;
        return options.packed_blocks && blocks_supported(type, int(cols))      ? kBlocks
               : type == FLYX_DT_NVFP4 || type == FLYX_DT_GGML_NVFP4 ? kFp4
                                                                              : kDense;
      };
      size_t weights_of[3] = {};
      for (int w : weights)
        weights_of[form(w)] = size_add(weights_of[form(w)], size_mul(size_t(d.weights[w].t->shape[0]), cols));
      const size_t values = size_mul(nrows, cols);
      // lin_stack_quant keeps packed or NVFP4 weights and converts an eligible floating-point HC stack to Q8_0.
      if (quant == DraftQuant::kQ8 && cols % 32 == 0 && weights_of[kDense] == values) {
        plane(values);
        plane(size_mul(values / 32, sizeof(uint16_t)));
        return;
      }
      const StackForm held = stack_majority(weights_of[kBlocks], weights_of[kFp4], weights_of[kDense]);
      const Form major = held == StackForm::blocks ? kBlocks : held == StackForm::fp4 ? kFp4 : kDense;
      if (major == kFp4) {
        plane(values / 2);
        plane(values / 16);
        plane(nrows * sizeof(float));
        return;
      }
      if (major == kDense) {
        plane(size_mul(values, sizeof(bf16)));
        return;
      }
      for (auto it = weights.begin(); it != weights.end();) {
        const bool kept = form(*it) == kBlocks;
        const int dtype = kept ? d.weights[*it].t->dtype : FLYX_DT_GGML_Q8_0;
        const auto fmt = blocks_layout(dtype);
        size_t rows = 0;
        do {
          rows = size_add(rows, size_t(d.weights[*it++].t->shape[0]));
        } while (it != weights.end() && (kept ? d.weights[*it].t->dtype == dtype : form(*it) != kBlocks));
        const size_t blocks = size_mul(rows, cols / size_t(fmt.values));
        plane(size_mul(blocks, fmt.stride));
        plane(size_mul(blocks, fmt.scales * sizeof(uint16_t)));
      }
    };
    if (b.kind == FLYX_BLOCK_ATTN) {
      const auto& a = b.attn;
      const size_t q = size_mul(size_t(a.n_heads), size_t(a.head_dim));
      const size_t kv = size_mul(size_t(a.n_kv), size_t(a.head_dim));
      stack({a.q, a.k, a.v}, size_add(size_mul(a.gate == FLYX_GATE_NONE ? 1 : 2, q), size_mul(2, kv)), a.hidden);
      stack({a.o}, a.hidden, q);
      if (a.has_indexer)
        stack({a.index_q, a.index_k}, size_mul(size_add(size_t(a.index_heads), 1), size_t(a.index_dim)), a.hidden);
    } else if (b.kind == FLYX_BLOCK_GDN) {
      const auto& g = b.gdn;
      const size_t k = size_mul(size_t(g.nk), size_t(g.dk)), v = size_mul(size_t(g.nv), size_t(g.dv));
      stack({g.qkv, g.z, g.b, g.a}, size_mul(2, size_add(k, size_add(v, size_t(g.nv)))), g.hidden);
      stack({g.out}, g.hidden, v);
    } else if (b.kind == FLYX_BLOCK_MLP) {
      stack({b.mlp.gate, b.mlp.up}, size_mul(2, size_t(b.mlp.inter)), b.mlp.hidden);
      stack({b.mlp.down}, b.mlp.hidden, b.mlp.inter);
    } else if (b.kind == FLYX_BLOCK_HC && (b.hc.phase == FLYX_HC_MIX || b.hc.phase == FLYX_HC_COLLAPSE)) {
      const auto& hc = b.hc;
      const size_t wide = size_mul(size_t(hc.hidden), size_t(hc.streams));
      if (hc.phase == FLYX_HC_MIX && linear_stack_compatible(weight(hc.down), weight(hc.inject), options.packed_blocks)) {
        stack({hc.down, hc.inject}, size_add(size_t(hc.rank), size_t(hc.streams)), wide, hc_quant);
      } else {
        stack({hc.down}, hc.rank, wide, hc_quant);
        if (hc.phase == FLYX_HC_MIX) stack({hc.inject}, hc.streams, wide, hc_quant);
      }
      stack({hc.up}, wide, hc.rank, hc_quant);
    } else if (b.kind == FLYX_BLOCK_EMBED)
      resident.at(size_t(b.embed.table)) = 1;
    else if (b.kind == FLYX_BLOCK_HEAD)
      resident.at(size_t(b.head.w)) = 1;
    if (image) {
      auto& peak = slot[next++ % 2];
      peak = std::max(peak, image);
      out.host_bytes = size_add(out.host_bytes, image);
    }
  }
  for (size_t w = 0; w < resident.size(); ++w)
    if (resident[w]) out.host_weight[w] = 0;
  out.ring_bytes = size_add(slot[0], slot[1]);
  return out;
}

void LayerRing::finish_samples() {
  if (ring_ && cudaStreamSynchronize(ring_->stream()) != cudaSuccess) return;
  for (auto& image : images) collect(image);
}

void LayerRing::describe(flyx_bmodel* m, int index, bool whole) {
  auto& image = images.at(size_t(index));
  auto plane = [&](auto& ptr, size_t bytes = 0) {
    if (!ptr) return;
    void* address = const_cast<void*>(static_cast<const void*>(ptr));
    auto it = m->allocs.find(address);
    size_t within = 0;
    if (whole && it == m->allocs.end()) {
      // Some control weights are slices of a stack. Copy the allocation once
      // and retain each field's offset into it.
      const uintptr_t field = reinterpret_cast<uintptr_t>(address);
      it = std::find_if(m->allocs.begin(), m->allocs.end(), [&](const auto& alloc) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(alloc.first);
        return field >= base && field - base < alloc.second;
      });
      if (it != m->allocs.end()) within = field - reinterpret_cast<uintptr_t>(it->first);
    }
    if (it == m->allocs.end() || (bytes != 0 && it->second != bytes))
      throw std::runtime_error("streamed layer plane differs from its allocation");
    bytes = it->second;
    size_t offset = 0;
    const auto same = std::find_if(image.planes.begin(), image.planes.end(),
                                   [&](const Plane& p) { return p.loaded == it->first; });
    if (same == image.planes.end()) {
      offset = checkpoint_align(image.bytes);
      image.bytes = size_add(offset, bytes);
      image.planes.push_back({it->first, offset, bytes});
    } else {
      if (bytes != same->bytes) throw std::runtime_error("inconsistent shared layer plane size");
      offset = same->offset;
    }
    image.fixups.emplace_back([field = &ptr, offset = offset + within](uint8_t* base) {
      using Pointer = std::remove_reference_t<decltype(*field)>;
      *field = reinterpret_cast<Pointer>(base + offset);
    });
  };
  auto packed = [&](BlockMat& b) { plane(b.data); plane(b.scales); plane(b.e8); };
  auto round = [&](RoundWeight& w) { plane(w.b16); plane(w.f32); };
  auto exact_linear = [&](Lin& l) {
    plane(l.w);
    plane(l.q);
    plane(l.s);
    plane(l.rs);
    for (auto& b : l.blk) packed(b);
    round(l.round);
  };
  auto loop = [&](LoopWeights& w) {
    for (Lin* l : {&w.down, &w.gain, &w.forget, &w.gain_forget}) exact_linear(*l);
  };
  auto linear = [&](Lin& l, int rows, int cols) {
    if (whole) return exact_linear(l);
    const size_t n = size_mul(size_t(rows), size_t(cols));
    plane(l.w, size_mul(n, sizeof(bf16)));
    plane(l.q, n / 2);
    plane(l.s, n / 16);
    plane(l.rs, size_t(rows) * sizeof(float));
    for (auto& b : l.blk) {
      const auto fmt = blocks_layout(b.dtype);
      const size_t blocks = size_mul(size_t(b.rows), size_t(cols / fmt.values));
      plane(b.data, size_mul(blocks, fmt.stride));
      plane(b.scales, size_mul(blocks, fmt.scales * sizeof(uint16_t)));
    }
  };
  Block& block = m->blocks.at(size_t(index));
  if (auto a = std::get_if<AttnBlock>(&block)) {
    linear(a->w_in, a->n_in(), a->hidden);
    linear(a->w_out, a->hidden, a->nh * a->hd);
    if (a->index_state >= 0) linear(a->index_in, (a->index_heads + 1) * a->index_dim, a->hidden);
    if (whole) {
      for (Norm* n : {&a->norm, &a->q_norm, &a->k_norm, &a->index_q_norm, &a->index_k_norm, &a->post_norm})
        plane(n->w);
      plane(a->qkv_b);
      plane(a->o_b);
      plane(a->sinks);
      plane(a->rope);
    }
  } else if (auto g = std::get_if<GdnBlock>(&block)) {
    linear(g->w_in, g->n_in(), g->hidden);
    linear(g->w_out, g->hidden, g->v_width());
    if (whole) {
      plane(g->norm.w);
      plane(g->gated.w);
      plane(g->conv_w);
      plane(g->A_log);
      plane(g->dt_bias);
    }
  } else if (auto hc = std::get_if<HcBlock>(&block)) {
    const int wide = hc->hidden * hc->streams;
    linear(hc->down_inject, hc->rank + hc->streams, wide);
    linear(hc->down, hc->rank, wide);
    linear(hc->inject, hc->streams, wide);
    linear(hc->up, wide, hc->rank);
    if (whole) plane(hc->norm.w);
  } else if (auto* f = std::get_if<MlpBlock>(&block)) {
    linear(f->w_gu, 2 * f->inter, f->hidden);
    linear(f->w_down, f->hidden, f->inter);
    if (whole) {
      exact_linear(f->w_pl_gate);
      exact_linear(f->w_pl_proj);
      plane(f->norm.w);
      plane(f->post_norm.w);
      plane(f->pl_norm.w);
      plane(f->out_scale);
    }
  } else if (auto* a = std::get_if<RelAttnBlock>(&block); whole && a) {
    for (Lin* l : {&a->w_qgr, &a->w_q, &a->w_gate, &a->w_rel, &a->w_k, &a->w_v, &a->w_o,
                   &a->w_sink, &a->w_k_conv_proj, &a->w_v_conv_proj})
      exact_linear(*l);
    for (Norm* n : {&a->q_norm_in, &a->k_norm_in, &a->v_norm_in}) plane(n->w);
    for (auto& w : a->loop_ctrl) loop(w);
    for (float** p : {&a->rel_bias, &a->q_clip_w, &a->rel_clip_w, &a->k_conv, &a->v_conv, &a->post_conv,
                      &a->res_query, &a->loop_msg_query})
      plane(*p);
  } else if (auto* f = std::get_if<MoeBlock>(&block); whole && f) {
    for (Lin* l : {&f->shared_gu, &f->shared_down, &f->router}) exact_linear(*l);
    for (Norm* n : {&f->norm, &f->post_norm, &f->out_norm}) plane(n->w);
    loop(f->loop_ctrl);
    for (float** p : {&f->shared_router, &f->router_logit_b, &f->router_bias, &f->post_conv, &f->res_query,
                      &f->router_in, &f->expert_scale})
      plane(*p);
    plane(f->out_scale);
  } else if (auto* e = std::get_if<EmbedBlock>(&block); whole && e) {
    plane(e->table);
    packed(e->blk);
    plane(e->norm.w);
  } else if (auto* h = std::get_if<HeadBlock>(&block); whole && h) {
    plane(h->w);
    packed(h->wb);
    plane(h->norm.w);
  } else {
    throw std::logic_error("missing streamed block layout");
  }
}

void LayerRing::archive(flyx_bmodel* m, int index) {
  describe(m, index, false);
  auto& image = images.at(size_t(index));
  image.slot = int(next++ % 2);
  if (bounce_) {
    image.pageable.resize(image.bytes);
    image.host = image.pageable.data();
    m->host_bytes = size_add(m->host_bytes, image.bytes);
  } else {
    image.host = m->host_pinned<uint8_t>(image.bytes);
  }
  for (const auto& p : image.planes) {
    CK(cudaMemcpy(image.host + p.offset, p.loaded, p.bytes, cudaMemcpyDeviceToHost));
    m->release(p.loaded, p.bytes);
  }
  image.planes.clear();
  capacities[image.slot] = std::max(capacities[image.slot], image.bytes);
  total = size_add(total, image.bytes);
}

static uint64_t pinned_room(const flyx_bmodel* m) {
  uint64_t room = query_pinned_budget(m->opt);
  if (m->opt.pinned_host_mb >= 0) room -= std::min<uint64_t>(room, m->pinned_bytes);
  return room;
}

static LayerRing::HostBuffer allocate_image(size_t bytes, uint8_t** device_alias = nullptr) {
  void* buffer = nullptr;
  const cudaError_t rc = cudaHostAlloc(&buffer, bytes, device_alias ? cudaHostAllocMapped : cudaHostAllocDefault);
  if (rc == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    throw OutOfHostMemory("page-locked backing for streamed weights");
  }
  CK(rc);
  LayerRing::HostBuffer image(static_cast<uint8_t*>(buffer));
  if (device_alias) {
    void* mapped = nullptr;
    CK(cudaHostGetDevicePointer(&mapped, image.get(), 0));
    *device_alias = static_cast<uint8_t*>(mapped);
  }
  return image;
}

void LayerRing::bind_host_embed(flyx_bmodel* m, int index, WeightLoader& loader, int weight, int activations) {
  auto& image = images.at(size_t(index));
  auto& embed = std::get<EmbedBlock>(m->blocks.at(size_t(index)));
  describe(m, index, true);  // The norm has already been bound. The table is laid out directly on the host.
  auto append = [&](auto& field, size_t bytes) {
    const size_t offset = checkpoint_align(image.bytes);
    if (bytes) {
      image.planes.push_back({nullptr, offset, bytes});
      image.bytes = size_add(offset, bytes);
      image.fixups.emplace_back([field = &field, offset](uint8_t* base) {
        using Pointer = std::remove_reference_t<decltype(*field)>;
        *field = reinterpret_cast<Pointer>(base + offset);
      });
    }
    return offset;
  };
  const bool packed = loader.packable(weight);
  const auto* tensor = loader.t(weight);
  size_t data = 0, scales = 0;
  if (packed) {
    const auto layout = blocks_layout(tensor->dtype);
    const size_t rows = size_t(tensor->shape[0]);
    const size_t blocks = size_mul(rows, size_t(tensor->shape[1]) / size_t(layout.values));
    blocks_init();
    embed.blk = block_mat(nullptr, nullptr, tensor->dtype, int(rows), activations);
    data = append(embed.blk.data, size_mul(blocks, size_t(layout.stride)));
    scales = append(embed.blk.scales, size_mul(blocks, size_t(layout.scales) * sizeof(uint16_t)));
  } else {
    data = append(embed.table, size_mul(WeightLoader::numel(tensor), sizeof(bf16)));
  }
  if (image.bytes > pinned_room(m) || !ensure_commit_headroom(image.bytes))
    throw OutOfHostMemory("page-locked backing for the embedding exceeds the available host memory");
  uint8_t* alias = nullptr;
  image.pinned = allocate_image(image.bytes, &alias);
  image.host = image.pinned.get();
  for (auto& plane : image.planes) {
    if (!plane.loaded) continue;
    CK(cudaMemcpy(image.host + plane.offset, plane.loaded, plane.bytes, cudaMemcpyDeviceToHost));
    m->release(plane.loaded, plane.bytes);
    plane.loaded = nullptr;
  }
  if (packed)
    loader.pack_rows(weight, {}, image.host + data, reinterpret_cast<uint16_t*>(image.host + scales), true);
  else
    loader.put_bf16(reinterpret_cast<bf16*>(image.host + data), weight, {}, true);
  for (auto& fix : image.fixups) fix(alias);
  image.movable = image.host_read = true;
  m->host_bytes = size_add(m->host_bytes, image.bytes);
  m->pinned_bytes += image.bytes;
}

void LayerRing::bind_movable(flyx_bmodel* m, int index, bool resident) {
  auto& image = images.at(size_t(index));
  describe(m, index, true);
  image.movable = true;
  // An embedding gathers only the requested rows. Kernels can read its
  // mapped host image directly without a lease for the full table.
  image.host_read = std::holds_alternative<EmbedBlock>(m->blocks[size_t(index)]);
  if (m->verbose && !image.host_read) {
    image.sample_start.create(cudaEventDefault);
    image.sample_end.create(cudaEventDefault);
  }
  if (resident) {
    for (const auto& plane : image.planes) ++loaded_users_[plane.loaded];
    return;
  }
  if (image.bytes > pinned_room(m) || !ensure_commit_headroom(image.bytes))
    throw OutOfHostMemory("page-locked backing for streamed weights exceeds the available host memory");
  uint8_t* alias = nullptr;
  image.pinned = allocate_image(image.bytes, image.host_read ? &alias : nullptr);
  image.host = image.pinned.get();
  for (auto& p : image.planes) {
    CK(cudaMemcpy(image.host + p.offset, p.loaded, p.bytes, cudaMemcpyDeviceToHost));
    m->release(p.loaded, p.bytes);
    p.loaded = nullptr;
  }
  m->host_bytes = size_add(m->host_bytes, image.bytes);
  m->pinned_bytes += image.bytes;
  if (image.host_read) {
    for (auto& fix : image.fixups) fix(alias);
    return;
  }
  image.slot = int(next++ % 2);
  capacities[image.slot] = std::max(capacities[image.slot], image.bytes);
  total = size_add(total, image.bytes);
}

LayerRing::Move LayerRing::prepare_move(flyx_bmodel* m, std::span<const WeightLayer> layers,
                                        std::span<const flyx_layer_residency> target) {
  Move move;
  move.slots.resize(images.size(), -1);
  size_t next_slot = 0, host_bytes = 0;
  for (size_t i = 0; i < layers.size(); ++i) {
    const bool to_host = !target[i].dense_on_device;
    for (const int block : layers[i].blocks) {
      const auto& image = images[size_t(block)];
      if (to_host) {
        if (!image.movable) throw std::invalid_argument("layer has weights used outside a staging lease");
        if (!image.host_read) {
          const int slot = int(next_slot++ % move.capacities.size());
          move.slots[size_t(block)] = slot;
          move.capacities[slot] = std::max(move.capacities[slot], image.bytes);
        }
      }
      if (to_host != bool(image.host)) {
        move.changes.push_back({block, layers[i].kind, {}, {}});
        if (to_host) host_bytes = size_add(host_bytes, image.bytes);
      }
    }
  }
  if (move.changes.empty()) return move;
  move.host_bytes = host_bytes;
  // Keep every source allocation live until all destinations and the new
  // staging slots are allocated. Peak memory is current plus destinations.
  if (host_bytes > pinned_room(m) || (host_bytes && !ensure_commit_headroom(host_bytes)))
    throw OutOfHostMemory("the requested layer moves exceed the available page-locked host memory");
  for (auto& change : move.changes) {
    const auto& image = images[size_t(change.block)];
    if (image.host)
      change.device.reset(static_cast<uint8_t*>(device_malloc(image.bytes)));
    else
      change.host = allocate_image(image.bytes, image.host_read ? &change.host_alias : nullptr);
  }
  if (move.capacities != capacities && next_slot) {
    move.ring = std::make_unique<StagingRing<2>>();
    for (size_t slot = 0; slot < move.capacities.size(); ++slot)
      if (move.capacities[slot]) move.buffers[slot].reset(static_cast<uint8_t*>(device_malloc(move.capacities[slot])));
    move.ring->allocate(m, move.capacities, false, nullptr, {move.buffers[0].get(), move.buffers[1].get()});
  }
  return move;
}

void LayerRing::copy_move(Move& move, flyx_layer_residency_cost& cost) {
  for (auto& change : move.changes) {
    const auto& image = images[size_t(change.block)];
    const auto start = std::chrono::steady_clock::now();
    auto& direction = change.host ? cost.to_host[change.kind] : cost.to_device[change.kind];
    for (const auto& p : image.planes) {
      if (change.host) {
        const void* src = image.device ? image.device.get() + p.offset : p.loaded;
        CK(cudaMemcpy(change.host.get() + p.offset, src, p.bytes, cudaMemcpyDeviceToHost));
      } else {
        CK(cudaMemcpy(change.device.get() + p.offset, image.host + p.offset, p.bytes, cudaMemcpyHostToDevice));
      }
      direction.bytes += p.bytes;
    }
    direction.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
}

void LayerRing::publish_move(flyx_bmodel* m, Move& move) noexcept {
  if (move.changes.empty()) return;
  finish_samples();
  if (move.capacities != capacities) {
    ring_.swap(move.ring);
    buffers_.swap(move.buffers);
    m->bytes = m->bytes - capacities[0] - capacities[1] + move.capacities[0] + move.capacities[1];
    capacities = move.capacities;
  }
  for (auto& change : move.changes) {
    auto& image = images[size_t(change.block)];
    if (change.host) {
      if (image.device) {
        m->bytes -= image.bytes;
        change.device = std::move(image.device);
      } else {
        for (auto& p : image.planes) {
          auto owner = loaded_users_.find(p.loaded);
          if (--owner->second == 0) {
            cudaFree(p.loaded);
            m->allocs.erase(p.loaded);
            m->bytes -= p.bytes;
            loaded_users_.erase(owner);
          }
          p.loaded = nullptr;
        }
      }
      image.pinned = std::move(change.host);
      image.host = image.pinned.get();
      m->pinned_bytes += image.bytes;
      m->host_bytes += image.bytes;
      if (image.host_read)
        for (auto& fix : image.fixups) fix(change.host_alias);
    } else {
      image.device = std::move(change.device);
      change.host = std::move(image.pinned);
      image.host = nullptr;
      m->pinned_bytes -= image.bytes;
      m->host_bytes -= image.bytes;
      m->bytes += image.bytes;
      for (auto& fix : image.fixups) fix(image.device.get());
    }
  }
  for (size_t i = 0; i < images.size(); ++i) {
    auto& image = images[i];
    if (!image.host || image.host_read) continue;
    image.slot = move.slots[i];
    for (auto& fix : image.fixups) fix(ring_->device(size_t(image.slot)));
  }
}

void LayerRing::measure_move(flyx_bmodel* m, const WeightLayer& layer, flyx_layer_residency_cost& cost) const {
  size_t capacity = 0;
  for (const int block : layer.blocks) capacity = std::max(capacity, images[size_t(block)].bytes);
  if (capacity > pinned_room(m) || !ensure_commit_headroom(capacity))
    throw OutOfHostMemory("the layer move sample needs one pinned image");
  const auto host = allocate_image(capacity);
  const DeviceBuffer device(static_cast<uint8_t*>(device_malloc(capacity)));
  for (const int block : layer.blocks) {
    const auto& image = images[size_t(block)];
    auto copy = [&](bool to_device) {
      const auto start = std::chrono::steady_clock::now();
      auto& direction = (to_device ? cost.to_device : cost.to_host)[layer.kind];
      for (const auto& p : image.planes) {
        const uint8_t* saved = image.device ? image.device.get() + p.offset : static_cast<const uint8_t*>(p.loaded);
        if (to_device) {
          const auto* src = (image.host ? image.host : host.get()) + p.offset;
          CK(cudaMemcpy(device.get() + p.offset, src, p.bytes, cudaMemcpyHostToDevice));
        } else {
          const auto* src = image.host ? device.get() + p.offset : saved;
          CK(cudaMemcpy(host.get() + p.offset, src, p.bytes, cudaMemcpyDeviceToHost));
        }
        direction.bytes += p.bytes;
      }
      direction.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };
    copy(image.host != nullptr);
    copy(image.host == nullptr);
  }
}

void LayerRing::allocate(flyx_bmodel* m) {
  if (!capacities[0] && !capacities[1]) return;
  ring_ = std::make_unique<StagingRing<2>>();
  if (!weight_layers_.empty()) {
    for (size_t i = 0; i < capacities.size(); ++i)
      if (capacities[i]) buffers_[i].reset(static_cast<uint8_t*>(device_malloc(capacities[i])));
    m->bytes = size_add(m->bytes, size_add(capacities[0], capacities[1]));
  }
  ring_->allocate(m, capacities, bounce_, nullptr, {buffers_[0].get(), buffers_[1].get()});
  const size_t ring_bytes = size_add(capacities[0], capacities[1]);
  for (auto& image : images) {
    if (!image.host || image.host_read) continue;
    for (auto& fix : image.fixups) fix(ring_->device(image.slot));
    if (!image.movable) image.fixups.clear();
    if (image.host && m->verbose && !image.movable) {
      image.sample_start.create(cudaEventDefault);
      image.sample_end.create(cudaEventDefault);
    }
  }
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: layer streaming: %zu host bytes per full pass, %zu device slot bytes\n", total,
                 ring_bytes);
}

// Time only completed samples. Overlapping submissions may skip a sample without making the host wait.
bool LayerRing::collect(Image& image) {
  if (!image.sample_pending) return true;
  float elapsed = 0;
  if (cudaEventElapsedTime(&elapsed, image.sample_start, image.sample_end) != cudaSuccess) return false;
  auto& phase = stats_.copies[image.sample_round];
  phase.milliseconds += elapsed;
  phase.bytes += image.bytes;
  ++phase.samples;
  image.sample_pending = false;
  return true;
}

StagingRing<2>::Lease LayerRing::lease_node(int block, bool round, cudaStream_t compute) {
  std::lock_guard lock(stats_mutex_);
  auto& image = images.at(size_t(block));
  const bool sample = image.sample_start && collect(image);
  if (sample) {
    image.sample_round = round;
    image.sample_pending = true;
  }
  return {*ring_,
          size_t(image.slot),
          image.host,
          image.bytes,
          compute,
          sample ? cudaEvent_t(image.sample_start) : nullptr,
          sample ? cudaEvent_t(image.sample_end) : nullptr};
}
}  // namespace flyx::cuda
