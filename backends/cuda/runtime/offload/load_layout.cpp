// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/load_layout.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <tuple>

#include "backends/cuda/loader/layout.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/offload/exact_expert_split.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

namespace flyx::cuda {

std::vector<char> streamed_blocks(const flyx_model_desc& d, const std::vector<char>& draft, int resident) {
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
    if (kind != FLYX_BLOCK_MOE) result[size_t(i)] = 1;
    if (i > 0 && !draft[size_t(i - 1)]) {
      const auto& prev = d.blocks[i - 1];
      if (prev.kind == FLYX_BLOCK_HC && prev.hc.phase == FLYX_HC_MIX) result[size_t(i - 1)] = 1;
    }
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_DV_LAYER) continue;
    for (int base : {b.dv_layer.attn, b.dv_layer.mlp}) result.at(size_t(base)) = 0;
  }
  if (std::none_of(result.begin(), result.end(), [](char streamed) { return streamed; })) result.clear();
  return result;
}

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
        return options.packed_blocks && blocks_supported(type, int(cols)) ? kBlocks
               : type == FLYX_DT_NVFP4 || type == FLYX_DT_GGML_NVFP4      ? kFp4
                                                                           : kDense;
      };
      size_t weights_of[3] = {};
      for (int w : weights)
        weights_of[form(w)] = size_add(weights_of[form(w)], size_mul(size_t(d.weights[w].t->shape[0]), cols));
      const size_t values = size_mul(nrows, cols);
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

void LoadLayout::bounce_stream() {
  if (!stream.host_bytes || bounce_layers) return;
  pinned_bytes = size_add(pinned_bytes - stream.host_bytes, stream.ring_bytes);
  pageable_bytes = size_add(pageable_bytes, stream.host_bytes);
  bounce_layers = true;
}

void LoadLayout::fit_pinned(uint64_t budget) {
  if (pinned_bytes <= budget) return;
  bounce_stream();
  if (pinned_bytes <= budget) return;
  const size_t bounce_bytes = size_mul(2, cold.bank_bytes);
  if (cold.archive_bytes > bounce_bytes && !cold.bounce) {
    pinned_bytes = size_add(pinned_bytes - cold.archive_bytes, bounce_bytes);
    pageable_bytes = size_add(pageable_bytes, cold.archive_bytes);
    const size_t staged = cold.staging_bytes();
    cold.bounce = true;
    const size_t released = staged - cold.staging_bytes();
    workspace_bytes -= released;
    post_bind_workspace_bytes -= released;
  }
  if (pinned_bytes > budget) throw std::runtime_error("offload staging exceeds pinned host budget");
}

// expert_cpu_profile on the CPU path: the routes the local decode profile holds for the offloaded layers.  The file
// and its fingerprint are the mapped path's (ExpertAddressSpace::attach: each offloaded layer's router, router bias,
// gate|up and down, in block order, a layer once), so a profile the mapped path recorded at this split is read.  Where
// an offloaded layer's router has a shipped default profile (default_expert_scores, by the router and its bias),
// its scores join that layer's local routes (kPriorWeight pseudo-routes a trained one), and stand alone where there is
// no local profile.  A layer without either keeps its untrained split.  With
// 2, the layers' resident counts follow it too: the budget of the uniform split, in bytes, goes to the experts with
// the most routes a byte across all layers (as the mapped path's warm placement ranks them), so a layer a program
// visits three times keeps more.
constexpr uint64_t kPriorWeight = 2;  // ExpertAddressSpace's (mapped_experts.cpp)

namespace {

constexpr size_t kProfileCacheEntries = 8;
constexpr size_t kFingerprintMemos = 8;
constexpr size_t kFingerprintLayerViews = 5;

struct ProfileCacheKey {
  std::filesystem::path file;
  uint64_t print = 0;
  uint64_t generation = 0;
  uint64_t file_size = 0;
  std::filesystem::file_time_type::rep mtime = 0;
  std::vector<std::tuple<int, int, size_t>> shape;
  bool operator==(const ProfileCacheKey&) const = default;
};

struct ProfileCacheEntry {
  ProfileCacheKey key;
  bool local = false;
  std::vector<std::vector<uint64_t>> scores;
};

std::mutex& cpu_profile_cache_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<ProfileCacheEntry>& profile_file_cache() {
  static std::vector<ProfileCacheEntry> cache;
  return cache;
}

// The views a fingerprint hashes, a layer's five in order (its router and router bias whole, then its gate or gate|up,
// down and separate up by their edges); absent ones null.
std::vector<const flyx_tensor_view*> fingerprint_views(const flyx_model_desc& d,
                                                       const std::vector<const flyx_moe_block*>& ordered) {
  std::vector<const flyx_tensor_view*> views;
  views.reserve(ordered.size() * kFingerprintLayerViews);
  for (const flyx_moe_block* f : ordered) {
    views.push_back(d.weights[f->router].t);
    views.push_back(f->router_bias >= 0 ? d.weights[f->router_bias].t : nullptr);
    views.push_back(d.weights[f->gate_up < 0 ? f->gate : f->gate_up].t);
    views.push_back(d.weights[f->down].t);
    views.push_back(f->gate_up < 0 ? d.weights[f->up].t : nullptr);
  }
  return views;
}

// A model's fingerprint, read once while it lives: what the hash read, each view's place and shape, under the
// instance whose bytes the description says do not change (flyx_model_desc::instance, ABI 79).
struct FingerprintMemo {
  uint64_t instance = 0;
  std::vector<uint64_t> views;
  uint64_t print = 0;
};

std::vector<FingerprintMemo>& fingerprint_memos() {
  static std::vector<FingerprintMemo> memos;
  return memos;
}

std::vector<uint64_t> memo_views(const std::vector<const flyx_tensor_view*>& views) {
  std::vector<uint64_t> key;
  key.reserve(views.size() * 7);
  for (const flyx_tensor_view* v : views) {
    if (!v) {
      key.push_back(0);
      continue;
    }
    key.insert(key.end(), {uint64_t(reinterpret_cast<uintptr_t>(v->data)), uint64_t(int64_t(v->dtype)),
                           uint64_t(int64_t(v->ndim)), uint64_t(v->shape[0]), uint64_t(v->shape[1]),
                           uint64_t(v->shape[2]), v->nbytes});
  }
  return key;
}

// The canonical bytes, not the views' addresses, name a model's profile: another load can map other weights at the
// same address.  They are read again only for a model whose description does not say they stay as they are: a load's
// estimates plan its offload again and again (each estimate_load at least once; the context trade's fit tries every
// split, about 9,000 estimates for Qwen4-35B-A3B UD-Q5_K_XL on a 16 GB card), and hashing its 41 routers (86 MB) in
// each took 140 s of one CPU thread a load.
uint64_t offload_fingerprint(const flyx_model_desc& d, const std::vector<const flyx_moe_block*>& ordered) {
  const std::vector<const flyx_tensor_view*> views = fingerprint_views(d, ordered);
  const uint64_t instance = d.instance;
  std::vector<uint64_t> key;
  if (instance) {
    key = memo_views(views);
    std::lock_guard lock(cpu_profile_cache_mutex());
    auto& memos = fingerprint_memos();
    for (auto it = memos.begin(); it != memos.end(); ++it)
      if (it->instance == instance && it->views == key) {
        const uint64_t print = it->print;
        std::rotate(memos.begin(), it, it + 1);
        return print;
      }
  }
  uint64_t print = kFingerprintSeed;
  for (size_t i = 0; i < views.size(); ++i) print = fingerprint_tensor(print, views[i], i % kFingerprintLayerViews < 2);
  if (instance) {
    std::lock_guard lock(cpu_profile_cache_mutex());
    auto& memos = fingerprint_memos();
    memos.insert(memos.begin(), {instance, std::move(key), print});
    if (memos.size() > kFingerprintMemos) memos.pop_back();
  }
  return print;
}

bool cached_load_expert_profile(const std::filesystem::path& file, uint64_t print, std::vector<ProfileLayer>* profile) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const auto status = fs::status(file, ec);
  if (ec || !fs::is_regular_file(status)) return false;
  const uint64_t fsize = fs::file_size(file, ec);
  if (ec) return false;
  const auto mtime = fs::last_write_time(file, ec);
  if (ec) return false;

  ProfileCacheKey key;
  key.file = file;
  key.print = print;
  key.generation = expert_profile_generation();
  key.file_size = fsize;
  key.mtime = mtime.time_since_epoch().count();
  key.shape.reserve(profile->size());
  for (const auto& layer : *profile)
    key.shape.emplace_back(layer.weights.first, layer.weights.second, layer.scores.size());

  {
    std::lock_guard lock(cpu_profile_cache_mutex());
    auto& cache = profile_file_cache();
    for (auto it = cache.begin(); it != cache.end(); ++it) {
      if (it->key == key) {
        const bool local = it->local;
        if (local) {
          for (size_t i = 0; i < profile->size(); ++i) (*profile)[i].scores = it->scores[i];
        }
        if (it != cache.begin()) std::rotate(cache.begin(), it, it + 1);
        return local;
      }
    }
  }

  const bool local = load_expert_profile(file, print, profile) &&
                     std::any_of(profile->begin(), profile->end(), [](const ProfileLayer& l) {
                       return std::any_of(l.scores.begin(), l.scores.end(), [](uint64_t n) { return n != 0; });
                     });
  std::vector<std::vector<uint64_t>> scores;
  if (local) {
    scores.reserve(profile->size());
    for (const auto& layer : *profile) scores.push_back(layer.scores);
  }
  {
    std::lock_guard lock(cpu_profile_cache_mutex());
    auto& cache = profile_file_cache();
    auto it = std::find_if(cache.begin(), cache.end(), [&](const ProfileCacheEntry& e) { return e.key == key; });
    if (it != cache.end()) {
      it->local = local;
      it->scores = std::move(scores);
      if (it != cache.begin()) std::rotate(cache.begin(), it, it + 1);
    } else {
      cache.insert(cache.begin(), {std::move(key), local, std::move(scores)});
      if (cache.size() > kProfileCacheEntries) cache.pop_back();
    }
  }
  return local;
}

}  // namespace

static void read_cpu_profile(const flyx_model_desc& d, const BackendOptions& o,
                             std::map<int, int>& partner, LoadLayout& plan) {
  if (o.expert_profile == "0") return;
  const auto folder = expert_profile_folder(o.expert_profile);
  auto projections = [](const flyx_moe_block& f) {
    return f.gate_up < 0 ? std::vector<int>{f.gate, f.up, f.down} : std::vector<int>{f.gate_up, f.down};
  };
  auto first = [](const flyx_moe_block& f) { return f.gate_up < 0 ? f.gate : f.gate_up; };
  auto own = [&](const flyx_moe_block& f) {
    const auto ws = projections(f);
    return std::all_of(ws.begin(), ws.end() - 1, [&](int w) { return w != f.down && partner[w] == f.down; }) &&
           partner[f.down] == first(f);
  };
  std::map<std::pair<int, int>, const flyx_moe_block*> layers;
  std::vector<const flyx_moe_block*> ordered;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    const int g = first(f);
    if (!own(f) || plan.hot[g] >= f.n_experts || !layers.try_emplace({g, f.down}, &f).second)
      continue;
    ordered.push_back(&f);
  }
  if (layers.empty()) return;
  const uint64_t print = offload_fingerprint(d, ordered);
  std::vector<ProfileLayer> profile;
  std::vector<std::span<const uint16_t>> priors;
  for (const auto& [weights, f] : layers) {
    profile.push_back({weights, std::vector<uint64_t>(size_t(f->n_experts))});
    const bool ok_prior =
        f->expert_prior && std::any_of(f->expert_prior, f->expert_prior + f->n_experts, [](uint16_t v) { return v != 0; });
    priors.push_back(ok_prior ? std::span<const uint16_t>(f->expert_prior, size_t(f->n_experts))
                              : std::span<const uint16_t>{});
  }
  const bool local = !folder.empty() && cached_load_expert_profile(expert_profile_file(folder, print), print, &profile);
  std::vector<ProfileLayer> trained;
  for (size_t l = 0; l < profile.size(); ++l) {
    if (!local && priors[l].empty()) continue;
    for (size_t e = 0; e < profile[l].scores.size(); ++e) {
      uint64_t& n = profile[l].scores[e];
      if (!local) n = 0;
      if (!priors[l].empty()) n += std::min<uint64_t>(UINT64_MAX - n, uint64_t(priors[l][e]) * kPriorWeight);
    }
    if (std::none_of(profile[l].scores.begin(), profile[l].scores.end(), [](uint64_t n) { return n != 0; })) continue;
    plan.cpu_profile[profile[l].weights] = profile[l].scores;
    trained.push_back(std::move(profile[l]));
  }
  if (o.expert_cpu_profile < 2 || trained.empty()) return;
  std::vector<size_t> bytes;
  size_t budget = 0;
  for (const auto& layer : trained) {
    const auto* f = layers.at(layer.weights);
    size_t sum = 0;
    for (int w : projections(*f)) sum = size_add(sum, expert_layout(d.weights[w], o.packed_blocks).bytes());
    bytes.push_back(sum / size_t(f->n_experts));
    budget = size_add(budget, size_mul(size_t(plan.hot[layer.weights.first]), bytes.back()));
  }
  // 2: most routes a byte first (the most routes served on the GPU, as the mapped path ranks); 3: most routes first,
  // whatever an expert's size: a cold route costs its expert's bytes, so a resident byte saves the CPU its expert's
  // routes, and the CPU's time is the bytes it reads (on the trained Inkling profile at 71/128, 5.9% fewer cold bytes
  // than 2, and a third of them in the Q8_0 layers' four visits instead of half).  Ties to the earlier layer, then the
  // lower expert ID.
  const bool by_routes = o.expert_cpu_profile >= 3;
  std::vector<std::tuple<double, size_t, int>> order;
  for (size_t l = 0; l < trained.size(); ++l)
    for (size_t e = 0; e < trained[l].scores.size(); ++e)
      order.emplace_back(-double(trained[l].scores[e]) / (by_routes ? 1.0 : double(bytes[l])), l, int(e));
  std::sort(order.begin(), order.end());
  std::vector<int> keep(trained.size(), 0);
  size_t used = 0;
  for (const auto& [_, l, e] : order) {
    if (bytes[l] > budget - used) continue;
    used += bytes[l];
    ++keep[l];
  }
  for (size_t l = 0; l < trained.size(); ++l)
    for (int w : projections(*layers.at(trained[l].weights))) plan.hot[w] = keep[l];
}

std::string cpu_refusal(const flyx_model_desc& d, const flyx_moe_block& f) {
  // The inputs the GPU's kernels give the experts' resident part and staged banks: their format's or 8 bits (bf16 and
  // MXFP8 inputs take planes the CPU path's banks do not hold)
  auto inputs = [&](int w) {
    const int a = w >= 0 && w < d.n_weights ? d.weights[w].activations : FLYX_ACT_FORMAT;
    return a == FLYX_ACT_FORMAT || a == FLYX_ACT_Q8;
  };
  std::string why = cold_refusal(f);  // what no cold path takes, the CPU's among them (GELU is named there)
  auto add = [&](const char* what) { why += (why.empty() ? "" : ", ") + std::string(what); };
  if (f.gate_up < 0 && !f.separate_gate_up) add("gate and up stacked at load");
  if (f.act != FLYX_MOE_SITU && f.act != FLYX_MOE_SWIGLU && f.act != FLYX_MOE_GELU_TANH) add("the clamped SwiGLU");
  if (f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0) add("expert biases");
  if (f.lora[0].rank > 0 || f.lora[1].rank > 0 || f.lora[2].rank > 0) add("adapters");
  if (!inputs(f.gate_up < 0 ? f.gate : f.gate_up) || (f.gate_up < 0 && !inputs(f.up)) || !inputs(f.down))
    add("bf16 or MXFP8 inputs");
  return why;
}

bool cpu_computes_experts(const flyx_model_desc& d, const flyx_moe_block& f) { return cpu_refusal(d, f).empty(); }

std::vector<BoundExperts> bound_experts(const flyx_model_desc& d, const flyx_moe_block& f, bool packed) {
  auto layout = [&](int w) {
    if (w < 0 || w >= d.n_weights) throw std::runtime_error("missing MoE weight");
    return expert_layout(d.weights[w], packed);
  };
  if (f.gate_up >= 0) return {{{f.gate_up}, 0, layout(f.gate_up)}, {{f.down}, 2, layout(f.down)}};
  if (f.separate_gate_up)
    return {{{f.gate}, 0, layout(f.gate)}, {{f.up}, 1, layout(f.up)}, {{f.down}, 2, layout(f.down)}};
  ExpertLayout stack = layout(f.gate);
  stack.rows = size_add(stack.rows, layout(f.up).rows);
  return {{{f.gate, f.up}, 0, stack}, {{f.down}, 2, layout(f.down)}};
}

// Mapped experts run the GPU's own kernels wherever they live, so a layer's cold experts cost only the reads of the
// ones a token picks; a layer's least-picked experts are picked least, so the misses are fewest spread over as many
// layers as can still stage their host experts for a prompt pass (expects_cold_route: one expected host route a
// visit; below it every row block of a pass reads them in place).  Consolidating further makes the few cold layers
// give up experts they pick often (Inkling-2 Q2_K_XL at 120 of 128: 93.9% hits against 98.8% spread, 99.9 against
// 145 tok/s).  From one expected cold route a visit every layer keeps the same number.
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts) {
  const int cold = std::clamp(experts - gpu_experts, 0, experts);
  std::vector<int> split(layers, cold);
  if (!cold || !layers || expects_cold_route(experts, cold, routed)) return split;
  // As many layers as hold rows_per_expert_route each (none past every expert), the misses spread evenly among them.
  const size_t total = size_mul(layers, size_t(cold));
  const size_t spread = std::clamp(total / size_t(rows_per_expert_route(experts, routed)),
                                   (total + size_t(experts) - 1) / size_t(experts), layers);
  for (size_t i = 0; i < layers; ++i)
    split[i] = i < spread ? int(total / spread + (i < total % spread ? 1 : 0)) : 0;
  return split;
}

// The planner and the bound model share the topology check.
const char* layer_major_refusal(const flyx_model_desc& d) {
  auto adapted = [](const auto& linears) {
    return std::any_of(std::begin(linears), std::end(linears), [](const flyx_lora& lora) { return lora.rank > 0; });
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if ((b.kind == FLYX_BLOCK_MTP && !b.mtp.has_hc) || b.kind == FLYX_BLOCK_KV_SHARED_MTP ||
        b.kind == FLYX_BLOCK_EAGLE4 || b.kind == FLYX_BLOCK_DV)
      return "an MTP, EAGLE-4 or DV drafter";
    // A pass's per-layer inputs are written once and read by every later layer's MLP: no pass has run them a sub-pass
    // at a time.
    if (b.kind == FLYX_BLOCK_PER_LAYER_INPUT) return "per-layer inputs";
    if ((b.kind == FLYX_BLOCK_ATTN && adapted(b.attn.lora)) || (b.kind == FLYX_BLOCK_MLP && adapted(b.mlp.lora)) ||
        (b.kind == FLYX_BLOCK_REL_ATTN && adapted(b.rel_attn.lora)) || (b.kind == FLYX_BLOCK_MOE && adapted(b.moe.lora)))
      return "adapters";
  }
  return nullptr;
}

const char* stream_refusal(const flyx_model_desc& d) {
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN && (b.attn.kv_shared || b.attn.v_from_k || b.attn.k < 0 || b.attn.v < 0))
      return "attention without a k or v projection of its own (v from k, or another block's K/V)";
    if (b.kind == FLYX_BLOCK_PER_LAYER_INPUT || (b.kind == FLYX_BLOCK_MLP && b.mlp.has_per_layer))
      return "per-layer inputs";
    if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) return "an MLP beside a layer's experts";
  }
  return nullptr;
}

static LoadLayout make_plan(const flyx_model_desc& d, const BackendOptions& o) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights))
    throw std::runtime_error("invalid offload model tables");
  LoadLayout plan;
  plan.layer_major_refusal = layer_major_refusal(d);
  const bool hold_prefill = o.prefill_layer_major != 0 && !plan.layer_major_refusal;
  plan.experts.resize(size_t(d.n_weights));
  std::vector<char> draft(size_t(d.n_blocks), 0);
  std::map<int, int> partner;
  auto link = [&](int a, int b) {
    auto [it, inserted] = partner.emplace(a, b);
    if (!inserted && it->second != b) it->second = -1;
  };
  auto weight = [&](int i) -> const flyx_weight& {
    if (i < 0 || i >= d.n_weights || !d.weights[i].t) throw std::runtime_error("missing MoE weight");
    return d.weights[i];
  };
  auto dimensions = [&](int w, std::initializer_list<int> shape) {
    const auto& t = *weight(w).t;
    if (!t.data || t.ndim != int(shape.size()) || !std::equal(shape.begin(), shape.end(), t.shape))
      throw std::runtime_error("MoE projection dimensions do not match block");
  };
  // A layer's expert projections: stacked gate|up and down, or gate, up and down stored apart (run apart, or stacked at
  // load: gate_up -1).  The first names the layer (LoadLayout::groups, the histograms, placement).
  auto projections = [](const flyx_moe_block& f) {
    return f.gate_up < 0 ? std::vector<int>{f.gate, f.up, f.down} : std::vector<int>{f.gate_up, f.down};
  };
  auto first = [](const flyx_moe_block& f) { return f.gate_up < 0 ? f.gate : f.gate_up; };
  // No other layer shares any of the layer's weights (a looped program revisits all of them together).
  auto own = [&](const flyx_moe_block& f) {
    const auto ws = projections(f);
    return std::all_of(ws.begin(), ws.end() - 1, [&](int w) { return w != f.down && partner[w] == f.down; }) &&
           partner[f.down] == first(f);
  };
  // The driver's host pages are probed only where a layer has cold experts: a model that keeps every expert on the
  // device (a dense one too, and one whose layers no cold path takes: cold_refusal) never maps one, and a refused
  // probe must not fail its load.
  const bool exact = !o.layer_gpu_experts.empty();
  const auto requested = exact ? exact_expert_hot(d, o.layer_gpu_experts) : std::vector<int>{};
  const auto requested_hot = [&](const flyx_moe_block& f) {
    const int w = first(f);
    if (!exact || w < 0 || w >= d.n_weights) return o.gpu_experts;
    return requested[size_t(w)] >= 0 ? requested[size_t(w)] : f.n_experts;
  };
  const bool any_cold = std::any_of(d.blocks, d.blocks + d.n_blocks, [&](const flyx_block& b) {
    return b.kind == FLYX_BLOCK_MOE && requested_hot(b.moe) < b.moe.n_experts && cold_refusal(b.moe).empty();
  });
  const bool movable = !o.layer_residency.empty();
  const bool has_experts = std::any_of(d.blocks, d.blocks + d.n_blocks, [](const flyx_block& b) {
    return b.kind == FLYX_BLOCK_MOE;
  });
  const bool exact_loan = o.expert_adapt && std::any_of(requested.begin(), requested.end(), [](int count) { return count >= 0; });
  const bool mapped = (any_cold || ((movable || exact_loan) && has_experts)) && o.expert_direct && expert_pages_supported();
  if (exact && any_cold && o.expert_direct && !mapped)
    throw std::runtime_error("exact expert split requires mapped expert pages");
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (o.gpu_layers != INT_MAX && b.kind == FLYX_BLOCK_MTP) {
      draft.at(size_t(b.mtp.attn)) = draft.at(size_t(b.mtp.mlp)) = 1;
      if (b.mtp.has_hc)
        for (int hc : {b.mtp.hc_attn, b.mtp.hc_ffn, b.mtp.hc_head}) draft.at(size_t(hc)) = 1;
    }
    // A kv-shared MTP drafter's layers (an attention and an MLP block each) are its own as MTP's are, never the
    // target's dense layers.
    if (o.gpu_layers != INT_MAX && b.kind == FLYX_BLOCK_KV_SHARED_MTP)
      for (int64_t j = 0; j < 2 * int64_t(b.kv_shared_mtp.layers); ++j)
        draft.at(size_t(b.kv_shared_mtp.first_layer + j)) = 1;
    if (b.kind != FLYX_BLOCK_MOE) continue;
    const auto& f = b.moe;
    if (f.top_k > kMoeRouteMaxTopK || f.n_experts > kMoeRouteMaxExperts)
      throw std::runtime_error("MoE block " + std::to_string(i) + ": " + std::to_string(f.top_k) + " of " +
                               std::to_string(f.n_experts) +
                               " experts a row, where the CUDA kernels route to up to " +
                               std::to_string(kMoeRouteMaxTopK) + " of up to " + std::to_string(kMoeRouteMaxExperts));
    if (f.hidden < 1 || f.inter < 1 || f.inter > INT_MAX / 2 || f.n_experts < 1 || f.top_k < 1 || f.top_k > f.n_experts)
      throw std::runtime_error("invalid MoE dimensions");
    dimensions(f.router, {f.n_experts, f.hidden});
    check_linear_payload(weight(f.router));
    if (f.gate_up < 0) {
      dimensions(f.gate, {f.n_experts, f.inter, f.hidden});
      dimensions(f.up, {f.n_experts, f.inter, f.hidden});
    } else {
      dimensions(f.gate_up, {f.n_experts, 2 * f.inter, f.hidden});
    }
    dimensions(f.down, {f.n_experts, f.hidden, f.inter});
    if (f.router_bias >= 0) {
      dimensions(f.router_bias, {f.n_experts});
      check_linear_payload(weight(f.router_bias));
    }
    if ((d.hidden && f.hidden != d.hidden) || int64_t(2) * f.inter * f.top_k > INT_MAX ||
        int64_t(f.hidden) * f.top_k > INT_MAX)
      throw std::runtime_error("MoE routed row exceeds CUDA row dimensions");

    for (int w : projections(f))
      if (w != f.down) link(w, f.down);
    link(f.down, first(f));
  }
  plan.hot.assign(size_t(d.n_weights), o.gpu_experts);
  plan.movable_experts.assign(size_t(d.n_weights), 0);
  std::set<int> seen;
  std::map<std::pair<int, int>, std::vector<const flyx_moe_block*>> groups;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    plan.can_place_experts = plan.can_place_experts ||
                             (own(f) && (mapped || cpu_computes_experts(d, f)));
    if (exact) {
      const int hot = requested_hot(f);
      // (a layer no cold path takes, cold_refusal, keeps every expert: a split of it is refused with the reason)
      if (hot < f.n_experts && !cold_refusal(f).empty())
        throw std::runtime_error("exact expert split is unavailable for this layer: " + cold_refusal(f));
      if (hot < f.n_experts && (!own(f) || (!mapped && !cpu_computes_experts(d, f))))
        throw std::runtime_error("exact expert split is unavailable for this layer");
      for (int w : projections(f)) {
        plan.hot[w] = hot;
        plan.movable_experts[w] = movable && mapped && requested[w] >= 0 && own(f) && cold_refusal(f).empty();
      }
      continue;
    }
    // Every expert stays on the device: on every path where none takes the layer (cold_refusal: mapped pages
    // neither), off the mapped path where the CPU path does not compute it.
    const std::string resident_only = cold_refusal(f);
    if (const std::string refusal = !resident_only.empty() ? resident_only
                                    : mapped               ? std::string()
                                                           : cpu_refusal(d, f);
        !refusal.empty()) {
      if (o.gpu_experts < f.n_experts && seen.insert(first(f)).second) {
        if (!resident_only.empty()) {
          ++plan.resident_only_why[refusal];
        } else {
          ++plan.kept_whole;
          ++plan.kept_whole_why[refusal];
        }
      }
      for (int w : projections(f)) plan.hot[w] = f.n_experts;
      continue;
    }
    if (own(f) && seen.insert(first(f)).second && o.gpu_experts < f.n_experts)
      groups[{f.n_experts, f.top_k}].push_back(&f);
  }
  // Mapped experts: mapped_cold_split.  The CPU path pays a hand-off for every visit with a cold expert: below one
  // expected cold selection a visit it consolidates them into as few layers as that allows, and keeps every layer's
  // full opportunity for local promotion as the expected number reaches one.
  for (auto& [shape, group] : groups) {
    const auto [experts, routed] = shape;
    const int cold = experts - o.gpu_experts;
    // Evict the larger projections first so the redistribution never adds resident weight bytes.
    auto bytes = [&](const flyx_moe_block* f) {
      size_t sum = 0;
      for (int w : projections(*f)) sum = size_add(sum, expert_layout(weight(w), o.packed_blocks).bytes());
      return sum;
    };
    std::stable_sort(group.begin(), group.end(), [&](auto* a, auto* b) { return bytes(a) > bytes(b); });
    if (mapped) {
      auto& kept = plan.groups.emplace_back();
      kept.experts = experts;
      kept.routed = routed;
      for (const auto* f : group) kept.layers.emplace_back(first(*f), f->down);
      const auto split = mapped_cold_split(experts, routed, group.size(), o.gpu_experts);
      for (size_t i = 0; i < group.size(); ++i)
        for (int w : projections(*group[i])) plan.hot[w] = experts - split[i];
      continue;
    }
    if (expects_cold_route(experts, cold, routed)) continue;
    const int per_layer = experts - (routed - 1) * cold;
    size_t remaining = size_mul(group.size(), size_t(cold));
    for (const auto* f : group) {
      const int n = int(std::min(remaining, size_t(per_layer)));
      for (int w : projections(*f)) plan.hot[w] = experts - n;
      remaining -= n;
    }
  }
  if (!exact && any_cold && !mapped && o.expert_cpu_profile > 0 && o.keep_expert_archive && o.expert_adapt)
    read_cpu_profile(d, o, partner, plan);
  plan.layer_max_stride.assign(size_t(d.n_weights), 0);
  plan.mapped_experts.assign(size_t(d.n_weights), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    // The layer's expert matrices as the load binds them (gate and up stacked at load: one matrix of both parts' rows,
    // its planes the gate's), the widest of their planes' strides as attach takes it over the layer's planes
    const auto bounds = bound_experts(d, f, o.packed_blocks);
    const size_t e = size_t(f.n_experts);
    size_t max_stride = 0;
    for (const auto& bound : bounds)
      for (size_t bytes : {bound.layout.payload_bytes(), bound.layout.scale_bytes(), bound.layout.e8_bytes(),
                           bound.layout.expert_scales * sizeof(float)})
        max_stride = std::max(max_stride, bytes / e);
    for (const auto& bound : bounds)
      for (const int w : bound.weights)
        plan.layer_max_stride[size_t(w)] = std::max(plan.layer_max_stride[size_t(w)], max_stride);
    const bool has_cold = plan.hot[first(f)] < f.n_experts;
    const bool can_lend_full = exact && mapped && (movable || o.expert_adapt) &&
        requested[size_t(first(f))] >= 0 && own(f) &&
        std::any_of(bounds.begin(), bounds.end(), [](const auto& b) {
          return b.layout.payload_bytes() >= vmm_granularity();
        });
    const bool map_layer = mapped && (has_cold || can_lend_full);
    if (!map_layer && plan.movable_experts[first(f)]) {
      for (int w : projections(f)) plan.movable_experts[w] = 0;
    }
    const bool can_move = plan.movable_experts[first(f)];
    if (map_layer) {
      if (exact && !plan.movable_experts[first(f)] && !exact_mapped_expert_count(e, size_t(plan.hot[first(f)]), max_stride, vmm_granularity()))
        throw std::runtime_error("exact expert split is not aligned to the mapped page granularity");
      for (int w : projections(f)) plan.mapped_experts[size_t(w)] = 1;
      plan.direct = true;
    } else if (has_cold) {
      plan.cold.include(f.hidden, f.inter, f.top_k);
    }
    if (can_move) {
      plan.direct = true;
      const size_t page = vmm_granularity();
      const size_t requested = size_t(plan.hot[first(f)]);
      size_t complete = e;
      for (const auto& bound : bounds)
        for (const size_t bytes : {bound.layout.payload_bytes(), bound.layout.scale_bytes(), bound.layout.e8_bytes(),
                                   bound.layout.expert_scales * sizeof(float)}) {
          const size_t stride = bytes / e;
          if (!stride || (bytes < page && max_stride >= (page + e - 1) / e)) continue;
          const size_t pages = mapped_plane_device_pages((bytes + page - 1) / page, stride, e, requested, page);
          complete = std::min(complete, size_mul(pages, page) / stride);
        }
      // Each prefix needs all pages intersecting it. If every plane's
      // minimum such prefix also covers the next slot, that slot cannot be
      // kept cold at the driver's allocation granularity.
      if (complete != requested)
        throw std::runtime_error("exact expert count cannot be represented by mapped pages");
    }
    for (const auto& bound : bounds) {
      const int w = bound.weights.front();
      if (map_layer && o.keep_expert_archive &&
          (can_move || can_lend_full || expects_cold_route(f.n_experts, f.n_experts - plan.hot[w], f.top_k))) {
        const auto& projection = bound.layout;
        auto& slot = plan.prefill_slots[size_t(prompt_slot(f.separate_gate_up, bound.projection, hold_prefill))];
        // Each plane starts on a VMM granule so its resident pages can appear in the prompt view.
        const size_t gran = vmm_granularity();
        auto rounded = [gran](size_t n) { return size_add(n, gran - 1) / gran * gran; };
        slot = std::max(slot, size_add(size_add(rounded(projection.payload_bytes()), rounded(projection.scale_bytes())),
                                       rounded(projection.e8_bytes())));
      }
      if (plan.experts[w]) continue;
      for (int v : bound.weights) plan.experts[v] = 1;
      const auto& src = weight(w);
      const auto& layout = bound.layout;
      const size_t hot = std::min(e, size_t(plan.hot[w]));
      if (map_layer) {
        const size_t granule = vmm_granularity();
        plan.largest_plane = std::max(plan.largest_plane, layout.payload_bytes());
        const size_t slots = can_move ? hot : mapped_layer_resident_slots(plan.layer_max_stride[size_t(w)], e, hot, granule);
        for (size_t bytes : {layout.payload_bytes(), layout.scale_bytes(), layout.e8_bytes(),
                             layout.expert_scales * sizeof(float)}) {
          if (bytes < granule &&
              (plan.movable_experts[w] ? max_stride >= (granule + e - 1) / e : hot != 0)) {
            plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, bytes);
            continue;
          }
          const size_t total = size_add(bytes, granule - 1) / granule * granule;
          const size_t device = mapped_plane_device_pages(total / granule, bytes / e, e, slots, granule) * granule;
          plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, device);
          plan.mapped_expert_bytes = size_add(plan.mapped_expert_bytes, device);
          plan.pinned_bytes = size_add(plan.pinned_bytes, total - device);
          plan.pageable_bytes =
              size_add(plan.pageable_bytes, size_mul(total / granule, sizeof(uint8_t) + sizeof(unsigned long long)));
        }
        continue;
      }
      plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, size_mul(hot, layout.bytes() / e));
      if (hot == e) continue;
      if (o.keep_expert_archive) {
        const auto bank = ExpertBankLayout::from(layout, e, e - hot, size_t(o.expert_bank_experts));
        plan.cold.bank_bytes = std::max(plan.cold.bank_bytes, bank.bytes(bank.count));
        if (hold_prefill) {
          size_t& layer = plan.cold.layer_bytes[w == f.down ? 1 : bound.projection == 0 ? 0 : 2];
          layer = std::max(layer, bank.bytes(e - hot));
        }
        plan.cold.archive_bytes = size_add(plan.cold.archive_bytes, bank.archive_bytes(e - hot));
      }
      // The CPU path always keeps its own copy of the cold experts (the bank-plane fast path was removed with the
      // GPU-bits reproduction kernels in Gate 4: expert_cpu_planes is a deprecated no-op).
      {
        const size_t raw = layout.format == ExpertLayout::bf16_rows ? layout.payload_bytes() : src.t->nbytes;
        plan.pageable_bytes =
            size_add(plan.pageable_bytes, size_mul(e - hot, raw / e + (src.scale2 ? sizeof(float) : 0)));
      }
    }
  }
  if (plan.direct) {
    for (const size_t bytes : plan.prefill_slots) {
      plan.workspace_bytes = size_add(plan.workspace_bytes, bytes);
      plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, bytes);
    }
    std::set<std::pair<int, int>> pairs;
    if (o.expert_adapt) plan.workspace_bytes = size_add(plan.workspace_bytes, vmm_granularity());
    HybridScratchShape hybrid_scratch;
    const int rounds = nvfp4_rounds_of(o.kernels);
    const size_t granule = vmm_granularity();
    auto bound_hybrid_dtype = [&](const BoundExperts& bound, size_t hot) -> int {
      if (!bound.layout.payload_bytes() || !bound.layout.scale_bytes()) return 0;
      if (bound.layout.payload_bytes() < granule && hot) return 0;
      const auto& src = weight(bound.weights.front());
      if (bound.layout.format == ExpertLayout::ggml_blocks)
        return (src.activations == FLYX_ACT_Q8 || src.activations == FLYX_ACT_MXFP8_Q8) ? src.t->dtype : 0;
      if (bound.layout.format == ExpertLayout::nvfp4)
        return rounds == kNvfp4RoundsQ8 ? FLYX_DT_GGML_NVFP4 : rounds == kNvfp4RoundsVec ? FLYX_DT_NVFP4 : 0;
      return 0;
    };
    for (int i = 0; i < d.n_blocks; ++i) {
      if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
      const auto& f = d.blocks[i].moe;
      const size_t hot = std::min(size_t(f.n_experts), size_t(plan.hot[first(f)]));
      if (plan.mapped_experts[size_t(first(f))]) {
        if (pairs.emplace(first(f), f.down).second) {
          const size_t n = f.n_experts;
          plan.workspace_bytes = size_add(plan.workspace_bytes, n * (2 * sizeof(uint32_t) + sizeof(int) + sizeof(uint8_t)));
          plan.pageable_bytes =
              size_add(plan.pageable_bytes, n * (3 * sizeof(uint32_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t)));
        }
        // Hybrid input, per-worker row, and whole-expert scratch matching start_hybrid / HybridPool::reserve_scratch
        // over the bound expert matrices (bound_experts: stacked gate|up has projection 0 and combined payload bytes).
        const auto bounds = bound_experts(d, f, o.packed_blocks);
        const BoundExperts* gate_bound = nullptr;
        const BoundExperts* up_bound = nullptr;
        const BoundExperts* down_bound = nullptr;
        for (const auto& b : bounds) {
          if (b.projection == 0) gate_bound = &b;
          else if (b.projection == 1) up_bound = &b;
          else if (b.projection == 2) down_bound = &b;
        }
        const bool separate = f.separate_gate_up != 0;
        const bool base_act = f.act == FLYX_MOE_SITU || f.act == FLYX_MOE_SWIGLU;
        const bool biased = f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0;
        const int dtype = gate_bound ? bound_hybrid_dtype(*gate_bound, hot) : 0;
        const int up_dtype = separate ? (up_bound ? bound_hybrid_dtype(*up_bound, hot) : 0) : dtype;
        const int align = cold_split_block_align(dtype);
        const int up_align = cold_split_block_align(up_dtype);
        if (o.expert_hybrid >= 1 && base_act && !biased && cold_split_dot_type(dtype) && align > 0 &&
            f.hidden > 0 && f.hidden % align == 0 && f.hidden <= kColdSplitMaxK &&
            (!separate || (cold_split_dot_type(up_dtype) && up_align > 0 && f.hidden % up_align == 0 &&
                           cold_split_f32_input(up_dtype) == cold_split_f32_input(dtype)))) {
          auto track_gu = [&](int dt) {
            if (cold_split_f32_input(dt)) {
              hybrid_scratch.need_f32 = true;
            } else {
              hybrid_scratch.need_q8 = true;
              if (dt == FLYX_DT_GGML_Q4_K) hybrid_scratch.need_f32 = true;
            }
            if (dt != FLYX_DT_GGML_Q8_0 && dt != FLYX_DT_GGML_NVFP4)
              hybrid_scratch.worker_K = std::max(hybrid_scratch.worker_K, f.hidden);
          };
          hybrid_scratch.max_K = std::max(hybrid_scratch.max_K, f.hidden);
          track_gu(dtype);
          if (separate) track_gu(up_dtype);
          if (!cold_split_f32_input(dtype) && (!separate || up_dtype == dtype)) {
            const int down_dtype = down_bound ? bound_hybrid_dtype(*down_bound, hot) : 0;
            const int down_align = cold_split_block_align(down_dtype);
            if (cold_hybrid_down_type(down_dtype) && f.inter > 0 && down_align > 0 && f.inter % down_align == 0 &&
                f.inter <= kColdSplitMaxK) {
              hybrid_scratch.max_down_I = std::max(hybrid_scratch.max_down_I, f.inter);
              if (down_dtype != FLYX_DT_GGML_Q8_0 && down_dtype != FLYX_DT_GGML_NVFP4)
                hybrid_scratch.worker_K = std::max(hybrid_scratch.worker_K, f.inter);
            }
          }
        }
      }
    }
    if (hybrid_scratch.max_K > 0) {
      const int hybrid_threads =
          o.expert_hybrid_threads > 0 ? std::min(o.expert_hybrid_threads, 64) : hybrid_pool_threads(o);
      plan.pageable_bytes =
          size_add(plan.pageable_bytes, hybrid_scratch_bytes(hybrid_scratch, hybrid_threads));
    }
  }
  std::set<int> placed;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    const int g = first(f);
    if (plan.direct || !o.keep_expert_archive || !o.expert_adapt || !plan.hot[g] || plan.hot[g] >= f.n_experts ||
        !own(f) || !placed.insert(g).second)
      continue;
    plan.placement_blocks.push_back(i);
    plan.placement_weights.emplace_back(g, f.down);
    int visits = 0;
    for (int j = i; j < d.n_blocks; ++j)
      visits += d.blocks[j].kind == FLYX_BLOCK_MOE && first(d.blocks[j].moe) == g && d.blocks[j].moe.down == f.down;
    plan.placement_visits.push_back(visits);
    const size_t n = f.n_experts;
    const size_t place_bytes = n * (sizeof(int) + sizeof(uint32_t));
    plan.workspace_bytes = size_add(plan.workspace_bytes, place_bytes);
    plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, place_bytes);
    plan.pageable_bytes = size_add(plan.pageable_bytes, n * (2 * sizeof(int) + sizeof(uint64_t) + sizeof(uint32_t)));
  }
  // Where layer streaming does not take the description (stream_refusal) streamed_blocks names no block and every
  // layer stays on the device; a cap below the target's layers is told why at load.
  if (!movable) plan.stream = estimate_stream(d, draft, o);
  if (const char* why = o.gpu_layers != INT_MAX ? stream_refusal(d) : nullptr) {
    int layers = 0;
    for (int i = 0; i < d.n_blocks; ++i)
      layers += !draft[size_t(i)] && (d.blocks[i].kind == FLYX_BLOCK_ATTN || d.blocks[i].kind == FLYX_BLOCK_GDN);
    if (o.gpu_layers < layers) plan.stream_refusal = why;
  }
  plan.workspace_bytes = size_add(plan.workspace_bytes, size_add(plan.stream.ring_bytes, plan.cold.device_bytes()));
  plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, plan.cold.device_bytes());
  plan.pageable_bytes = size_add(plan.pageable_bytes, plan.cold.pageable_bytes());
  plan.pinned_bytes = size_add(plan.pinned_bytes, size_add(plan.cold.pinned_bytes(), plan.stream.host_bytes));
  // expert_cpu_handoff's word, beside the ticket (init_experts: on every device that maps host memory)
  if (plan.cold.pairs && o.expert_cpu_handoff && o.expert_ticket && o.expert_mapped_output)
    plan.pinned_bytes = size_add(plan.pinned_bytes, sizeof(uint32_t));
  return plan;
}
LoadLayout plan_offload(const flyx_model_desc& desc, const BackendOptions& options, uint64_t held_pinned,
                        uint64_t device_vram, std::optional<uint64_t> free_pinned_ram_bytes) {
  auto plan = make_plan(desc, options);
  // Cold experts on the CPU, or layers the CPU path does not compute kept whole: expert_path=cpu (or auto's choice
  // from the machine's rates) or expert_direct=0 asks for it, else what keeps them off mapped pages (said at load).
  auto said = [&](LoadLayout& p, std::string why) {
    if (p.cold.pairs || p.kept_whole) p.cpu_why = std::move(why);
  };
  bool fell_back_to_cpu = false;
  // The refusal is asked only where it is said: asking it probes the driver, which a plan with no cold expert must not
  // (make_plan's rule).
  if (!options.expert_direct)
    said(plan, options.expert_path == 3      ? "expert_path=cpu asks for it"
               : options.expert_path_chosen ? "expert_path=auto chose it from this machine's measured rates"
                                            : "expert_direct=0 asks for it");
  else if (!plan.direct && (plan.cold.pairs || plan.kept_whole)) {
    said(plan, expert_pages_refusal());
    fell_back_to_cpu = plan.cold.pairs != 0;
  }
  // A budget the options fix (pinned_host_mb) is this model's alone: the pins other models hold neither take from it
  // nor come back to it when they close.  The live one is what is left of the process's, so theirs return to it.
  const bool bound = free_pinned_ram_bytes.has_value() && options.pinned_host_mb < 0;
  const uint64_t live = bound ? *free_pinned_ram_bytes : query_pinned_budget(options);
  // An admitted observation already accounts for other models that remain open.
  const uint64_t budget = bound || options.pinned_host_mb >= 0 || live == UINT64_MAX
                              ? live
                              : live + std::min(held_pinned, UINT64_MAX - live);
  // No expert resident (gpu_experts=0) stays mapped: every page in host memory, read by the GPU's kernels, the same
  // tokens as any split.  The CPU path's arithmetic makes the tokens depend on the split, so only a mapping that cannot
  // be made takes it: host pages past the pinned budget, or planes under the driver's mapping granularity.  The dense
  // layers the GPU streams give up their pinned copy first (fit_pinned's first step: pageable, through a pinned ring),
  // so only expert pages that do not fit beside the ring leave the mapped path.
  if (plan.direct && plan.pinned_bytes > budget) plan.bounce_stream();
  if (plan.direct && (plan.pinned_bytes > budget || plan.largest_plane < vmm_granularity())) {
    char why[192];
    if (plan.pinned_bytes > budget)
      std::snprintf(why, sizeof why, "the experts' host pages (%.2f GiB) exceed the pinned host memory budget (%.2f GiB)",
                    double(plan.pinned_bytes) / (1 << 30), double(budget) / (1 << 30));
    else
      std::snprintf(why, sizeof why,
                    "the experts' planes (the largest %.2f MiB) are smaller than the driver's %.0f MiB mapping granularity",
                    double(plan.largest_plane) / (1 << 20), double(vmm_granularity()) / (1 << 20));
    if (!options.layer_gpu_experts.empty())
      throw std::runtime_error(std::string("cannot bind exact mapped expert split: ") + why);
    auto cpu = options;
    cpu.expert_direct = false;
    plan = make_plan(desc, cpu);
    said(plan, why);
    fell_back_to_cpu = plan.cold.pairs != 0;
  }
  const bool auto_cpu = options.expert_path_chosen && !options.expert_direct;
  if (!plan.direct && !plan.pinned_bytes && !fell_back_to_cpu && !auto_cpu) return plan;
  if (plan.direct || plan.pinned_bytes) plan.fit_pinned(budget);
  // Enforce the host-room / Windows-commit guard on every implicit mapped -> CPU fallback (regardless of weight
  // format) and every automatic CPU placement so no automatic/fallback path can exceed the guard; explicit
  // expert_path=cpu / expert_direct=0 remains exempt.
  if ((fell_back_to_cpu || auto_cpu) && plan.cold.pairs) {
    const uint64_t cpu_host_bytes = uint64_t(plan.pinned_bytes) + uint64_t(plan.pageable_bytes);
    std::string guard_why;
    if (fell_back_to_cpu && options.expert_cpu_refused) {
      guard_why = options.expert_cpu_refusal.empty() ? "the host/commit guard refused the CPU path"
                                                     : options.expert_cpu_refusal;
    } else if (!check_cpu_path_host_commit(options, cpu_host_bytes, device_vram, &guard_why)) {
      if (guard_why.empty()) guard_why = "the host/commit guard refused the CPU path";
    }
    if (!guard_why.empty()) {
      if (fell_back_to_cpu) {
        throw std::runtime_error("cannot fall back from mapped experts to the CPU path (" + plan.cpu_why + "): " +
                                 guard_why);
      }
      throw std::runtime_error("cannot place cold experts on the CPU path (expert_path=auto): " + guard_why);
    }
  }
  return plan;
}

int mapped_profile_routes(const flyx_model_desc& d, const BackendOptions& options, int rows, double* out, int n_out) {
  if (!options.expert_adapt || options.expert_profile == "0") return 0;
  const auto folder = expert_profile_folder(options.expert_profile);
  std::error_code ec;
  if (folder.empty() || !std::filesystem::is_directory(folder, ec)) return 0;
  auto cold = options;
  cold.gpu_experts = 0;  // derive the split geometry for all layers, without requiring all their pages to fit in RAM
  const LoadLayout plan = make_plan(d, cold);
  if (!plan.direct) return 0;
  struct Layer {
    int visits = 0, top_k = 0;
    std::vector<double> tail;
  };
  std::map<std::pair<int, int>, Layer> layers;
  int most = 0;
  for (const auto& g : plan.groups) {
    most = std::max(most, g.experts);
    for (const auto& pair : g.layers) layers.try_emplace(pair);
  }
  std::vector<const flyx_moe_block*> ordered;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    const auto it = layers.find({f.gate_up < 0 ? f.gate : f.gate_up, f.down});
    if (it == layers.end()) continue;
    if (!it->second.visits++) {
      it->second.top_k = f.top_k;
      ordered.push_back(&f);
    }
  }
  if (ordered.empty()) return 0;
  const auto print = offload_fingerprint(d, ordered);
  std::map<std::pair<int, int>, const uint16_t*> priors;
  bool has_prior = true;
  std::vector<ProfileLayer> profile;
  for (const auto* f : ordered) {
    const auto pair = std::pair{f->gate_up < 0 ? f->gate : f->gate_up, f->down};
    const auto* prior = f->expert_prior;
    has_prior &= prior && std::any_of(prior, prior + f->n_experts, [](uint16_t count) { return count != 0; });
    priors.emplace(pair, prior);
    profile.push_back({pair, std::vector<uint64_t>(size_t(f->n_experts))});
  }
  std::sort(profile.begin(), profile.end(), [](const auto& a, const auto& b) { return a.weights < b.weights; });
  if (!cached_load_expert_profile(expert_profile_file(folder, print), print, &profile)) return 0;
  for (auto& l : profile) {
    if (has_prior)
      for (size_t i = 0; i < l.scores.size(); ++i)
        l.scores[i] += std::min(UINT64_MAX - l.scores[i], uint64_t(priors.at(l.weights)[i]) * kPriorWeight);
    auto& layer = layers.at(l.weights);
    layer.tail = route_tail(std::move(l.scores), layer.top_k, rows);
  }
  const int n = std::min(n_out, most + 1);
  std::fill(out, out + n, 0.0);
  for (const auto& g : plan.groups)
    for (int experts = 0; experts < n; ++experts) {
      const auto split = mapped_cold_split(g.experts, g.routed, g.layers.size(), experts);
      for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = layers.at(g.layers[i]);
        out[experts] += l.visits * l.tail[size_t(g.experts - split[i])];
      }
    }
  return n;
}

}  // namespace flyx::cuda
