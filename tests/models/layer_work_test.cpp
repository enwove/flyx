// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer layer_work tests (CPU-only): GQA vs QSA attention pair counts,
// tiled VRAM reads, sliding windows, disjoint GPU/CPU splits, single KV
// write-back, dense FFN + MoE rows_per_expert, combined stage order, and
// placement sensitivity (same r/p, different placement -> different work).
// The formulas live in models/llama (GQA) and models/qwen4exp (QSA + MoE);
// L3 only schedules the stages they emit.
#include <cmath>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "models/llama/llama.h"
#include "models/qwen4exp/qwen4exp.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

models::llama::LlamaLayerDims llama_dims() {
  models::llama::LlamaLayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.sliding_window = 0;
  return d;
}

interfaces::LayerWorkInput llama_input(int rows, int pos) {
  interfaces::LayerWorkInput in;
  in.layer_index = 0;
  in.shape.rows = rows;
  in.shape.context_pos = pos;
  in.shape.rows_per_pass = rows;
  in.shape.attention_q_tile_rows = 64;
  in.shape.cpu_threads = 8;
  in.placement.gpu_kv_positions = 1 << 20;
  return in;
}

const interfaces::WorkStage* find_stage(const interfaces::LayerWork& w, const std::string& id) {
  for (const auto& s : w.stages) {
    if (s.stage_id == id) return &s;
  }
  return nullptr;
}

int stage_index(const interfaces::LayerWork& w, const std::string& id) {
  for (size_t i = 0; i < w.stages.size(); ++i) {
    if (w.stages[i].stage_id == id) return int(i);
  }
  return -1;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // 8a. Exact full-causal pairs for FLOPs: r*p + r*(r+1)/2.
    const auto w = models::llama::llama_layer_work(llama_input(256, 4096), llama_dims());
    const double exact = 256.0 * 4096.0 + 256.0 * 257.0 / 2.0;
    check(near(w.gpu_attention_pairs, exact), "GQA counts exact full-causal pairs r*p + r*(r+1)/2");
    check(w.cpu_attention_pairs == 0, "no CPU segment: all pairs on GPU");
  }

  {  // 8b. Tiled VRAM reads stay strictly under pairs * kv_row_bytes.
    const auto w = models::llama::llama_layer_work(llama_input(256, 4096), llama_dims());
    const double kv_row = 2.0 * 2.0 * 64.0 * 2.0;  // 2 KV heads * head_dim * bf16, K and V
    const double logical = (256.0 * 4096.0 + 256.0 * 257.0 / 2.0) * kv_row;
    const interfaces::WorkStage* gpu = find_stage(w, "attn_gpu");
    check(gpu, "GPU attention stage exists");
    if (gpu) check(gpu->bytes < logical, "tiled VRAM reads stay strictly under pairs * kv_row_bytes");
  }

  {  // 8c. Sliding-window attention counts only pairs inside the window.
    auto dims = llama_dims();
    dims.sliding_window = 128;
    const auto w = models::llama::llama_layer_work(llama_input(256, 4096), dims);
    check(near(w.gpu_attention_pairs + w.cpu_attention_pairs, 256.0 * 128.0),
          "sliding window counts only pairs inside the window");
  }

  {  // 8d. GPU/CPU split: disjoint shares summing to the exact total.
    auto in = llama_input(256, 4096);
    in.placement.cpu_kv_begin = 4096;
    in.placement.cpu_kv_end = 4224;
    const auto w = models::llama::llama_layer_work(in, llama_dims());
    const double exact = 256.0 * 4096.0 + 256.0 * 257.0 / 2.0;
    check(near(w.gpu_attention_pairs + w.cpu_attention_pairs, exact),
          "gpu_attention_pairs + cpu_attention_pairs == exact total");
    check(w.cpu_attention_pairs > 0 && w.gpu_attention_pairs > 0, "both segments serve rows");
    check(w.cpu_attention_pairs < exact && w.gpu_attention_pairs < exact, "the shares are strictly disjoint");
    const interfaces::WorkStage* cpu = find_stage(w, "attn_cpu");
    check(cpu && cpu->cpu_items.empty(), "CPU attention stage holds CPU compute, no transfers");
    check(find_stage(w, "attn_d2h") && find_stage(w, "attn_h2d") && find_stage(w, "attn_merge"),
          "query delivery, partial return, and merge are separate dependent stages");
    if (cpu) {
      bool merge_dep = false;
      const interfaces::WorkStage* merge = find_stage(w, "attn_merge");
      if (merge) {
        for (int d : merge->depends_on) {
          if (w.stages[size_t(d)].stage_id == "attn_h2d") merge_dep = true;
        }
      }
      check(merge_dep, "merge depends on the H2D partial result, not on CPU internals");
    }
  }

  {  // 8e. QSA counts only the sparse range actually read.
    models::qwen4exp::Qwen4ExpLayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.qsa_sink = 64;
    d.qsa_keep = 4;
    d.qsa_group = 16;  // sparse cap 128
    interfaces::LayerWorkInput in;
    in.layer_index = 0;
    in.shape.rows = 256;
    in.shape.context_pos = 100000;
    in.shape.rows_per_pass = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.gpu_kv_positions = 1 << 20;
    const auto qsa = models::qwen4exp::qwen4exp_layer_work(in, d);
    const auto gqa = models::llama::llama_layer_work(llama_input(256, 100000), llama_dims());
    check(near(qsa.gpu_attention_pairs + qsa.cpu_attention_pairs, 256.0 * 128.0),
          "QSA counts only the sparse range actually read");
    check(qsa.gpu_attention_pairs + qsa.cpu_attention_pairs < (gqa.gpu_attention_pairs) / 100.0,
          "sparse QSA range is far below GQA at large context");
  }

  {  // 8f. KV write-back counted ONCE; FFN weight + row GEMMs exact by precision.
    const auto w = models::llama::llama_layer_work(llama_input(256, 4096), llama_dims());
    int writebacks = 0;
    for (const auto& s : w.stages) {
      if (s.stage_id == "kv_writeback") ++writebacks;
    }
    check(writebacks == 1, "newly produced KV write-back is emitted ONCE");
    check(near(w.kv_writeback_bytes, 256.0 * 2.0 * 2.0 * 64.0 * 2.0), "write-back bytes match r * kv_row");
    const interfaces::WorkStage* ffn = find_stage(w, "ffn");
    check(ffn, "dense FFN stage exists");
    if (ffn) {
      check(near(ffn->bytes, 3.0 * 512.0 * 1024.0 * 2.0 + 2.0 * 256.0 * 512.0 * 2.0 + 256.0 * 1024.0 * 2.0),
            "FFN bytes: weights plus r-row activations by precision");
      check(near(ffn->flops, 6.0 * 256.0 * 512.0 * 1024.0), "FFN flops: 6 * r * hidden * inter");
    }
  }

  {  // 8g. MoE rows_per_expert: uniform prior, explicit routing, CPU items.
    models::qwen4exp::Qwen4ExpLayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    interfaces::ExpertRowCounts uniform = interfaces::ExpertRowCounts::uniform_estimate(2, 8, 256.0, 2);
    interfaces::LayerWorkInput in;
    in.layer_index = 1;
    in.shape.rows = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdPath::cpu;
    in.placement.gpu_experts = {0, 1, 2, 3};
    in.placement.cold_expert_indices = {4, 5, 6, 7};
    in.expert_rows = &uniform;
    const auto w = models::qwen4exp::qwen4exp_layer_work(in, d);
    check(w.rows_per_expert.size() == 8, "rows_per_expert carried for inspection");
    double sum = 0;
    for (double r : w.rows_per_expert) {
      sum += r;
      check(near(r, 64.0), "uniform routing splits r*top_k evenly");
    }
    check(near(sum, 512.0), "rows sum to r * top_k");
    const interfaces::WorkStage* cpu = find_stage(w, "moe_cpu");
    check(cpu && cpu->cpu_items.size() == 4, "one CPU item per cold expert, CPU compute only");
    if (cpu) {
      for (const auto& item : cpu->cpu_items) {
        check(near(item.bytes, 3.0 * 512.0 * 256.0 * 2.0), "cold expert bytes are its weights in host RAM");
        check(item.flops > 0, "cold expert flops from its actual rows");
      }
      check(find_stage(w, "moe_d2h") && find_stage(w, "moe_h2d") && find_stage(w, "moe_merge"),
            "activations down, results up, and merge are separate stages around moe_cpu");
    }
    // Explicit routing: expert 0 serves every routed row.
    interfaces::ExpertRowCounts routed;
    routed.rows_per_expert = {{512.0, 0, 0, 0, 0, 0, 0, 0}, {64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0}};
    in.layer_index = 0;
    in.expert_rows = &routed;
    const auto w2 = models::qwen4exp::qwen4exp_layer_work(in, d);
    check(near(w2.rows_per_expert[0], 512.0), "explicit routing overrides the uniform prior");
  }

  {  // 8h. Combined attention + MoE stage order: attention through attn_merge
    // first, router after, experts after the router.
    models::qwen4exp::Qwen4ExpLayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    interfaces::LayerWorkInput in;
    in.shape.rows = 64;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdPath::cpu;
    const auto w = models::qwen4exp::qwen4exp_layer_work(in, d);
    const int merge = stage_index(w, "attn_merge");
    const int router = stage_index(w, "moe_router");
    const int cpu = stage_index(w, "moe_cpu");
    const int gpu = stage_index(w, "moe_gpu");
    const int attn_o = stage_index(w, "attn_o");
    check(merge < 0, "no CPU attention segment: no attn_merge stage");
    check(router >= 0 && cpu >= 0 && gpu >= 0, "router and both expert paths emitted");
    check(attn_o >= 0, "combined layer emits attn_o after the GPU segment");
    if (router >= 0) {
      bool after_attn = false;
      for (int dep : w.stages[size_t(router)].depends_on) {
        const std::string& id = w.stages[size_t(dep)].stage_id;
        if (id == "attn_gpu" || id == "attn_merge" || id == "attn_o" || id == "kv_writeback")
          after_attn = true;
      }
      check(after_attn, "moe_router depends on attention completion");
      check(router < cpu && router < gpu, "experts run after the router");
    }
    const int ffn = stage_index(w, "ffn");
    check(ffn < 0, "MoE layer emits no dense FFN stage");
  }

  {  // 10. Same r/p, different placements -> different LayerWork.
    const auto base = llama_input(256, 4096);
    const auto resident = models::llama::llama_layer_work(base, llama_dims());
    auto moved = base;
    moved.placement.stream_weights = true;
    moved.placement.weight_on_disk = true;
    moved.placement.cpu_kv_begin = 4096;
    moved.placement.cpu_kv_end = 4224;
    moved.placement.write_kv_to_host = true;
    const auto streamed = models::llama::llama_layer_work(moved, llama_dims());
    check(streamed.stages.size() != resident.stages.size(), "different placements list different stages");
    check(find_stage(streamed, "weight_upload") && find_stage(streamed, "weight_disk") &&
              find_stage(streamed, "attn_cpu") && !find_stage(resident, "weight_upload") &&
              !find_stage(resident, "attn_cpu"),
          "streamed + disk + CPU-split layers carry the extra hops");
    check(near(streamed.gpu_attention_pairs + streamed.cpu_attention_pairs,
               resident.gpu_attention_pairs + resident.cpu_attention_pairs),
          "pair totals agree across placements");
    check(streamed.kv_writeback_bytes == resident.kv_writeback_bytes, "write-back volume agrees across placements");
    double resident_bytes = 0, streamed_bytes = 0;
    for (const auto& s : resident.stages) resident_bytes += s.bytes;
    for (const auto& s : streamed.stages) streamed_bytes += s.bytes;
    check(streamed_bytes != resident_bytes, "byte totals differ across placements");
  }

  {  // 100% CPU attention still emits attn_o after attn_merge.
    auto in = llama_input(64, 4096);
    in.placement.cpu_kv_begin = 0;
    in.placement.cpu_kv_end = 1 << 20;  // every pair on the CPU
    const auto w = models::llama::llama_layer_work(in, llama_dims());
    check(w.gpu_attention_pairs == 0 && w.cpu_attention_pairs > 0, "100% CPU attention serves no GPU pairs");
    check(!find_stage(w, "attn_gpu"), "no GPU segment emits no attn_gpu stage");
    const interfaces::WorkStage* o = find_stage(w, "attn_o");
    check(o, "100% CPU attention still emits attn_o after attn_merge");
    if (o) {
      bool after_merge = false;
      for (int dep : o->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "attn_merge") after_merge = true;
      }
      check(after_merge, "attn_o is the GPU follow-up the merge feeds");
    }
  }

  {  // Mapped cold experts (gpu_reads_ram): PCIe H2D transfer plus cold
    // FLOPs in moe_gpu, zero-row experts unread.
    models::qwen4exp::Qwen4ExpLayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    interfaces::ExpertRowCounts routed;
    // Expert 7 serves zero rows: never read.
    routed.rows_per_expert = {{64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 0.0}};
    interfaces::LayerWorkInput in;
    in.layer_index = 0;
    in.shape.rows = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdPath::gpu_reads_ram;
    in.placement.gpu_experts = {0, 1, 2, 3};
    in.placement.cold_expert_indices = {4, 5, 6, 7};
    in.expert_rows = &routed;
    const auto w = models::qwen4exp::qwen4exp_layer_work(in, d);
    const interfaces::WorkStage* h2d = find_stage(w, "moe_cold_h2d");
    check(h2d && h2d->device == interfaces::WorkStage::Device::pcie_h2d,
          "mapped cold experts emit moe_cold_h2d over PCIe H2D");
    if (h2d) {
      // Active cold experts 4-6 only: 3 experts' weights.
      check(near(h2d->bytes, 3.0 * 3.0 * 512.0 * 256.0 * 2.0), "zero-row cold experts are not read");
      check(h2d->pinned_host && h2d->needs_copy_start, "cold transfer is pinned with a copy start");
      bool after_router = false;
      for (int dep : h2d->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "moe_router") after_router = true;
      }
      check(after_router, "moe_cold_h2d follows the router");
    }
    const interfaces::WorkStage* mgpu = find_stage(w, "moe_gpu");
    check(mgpu, "moe_gpu computes hot and mapped-cold experts");
    if (mgpu) {
      // Hot 0-3 (64 rows each) + mapped-cold 4-6 (64 rows each): 7 experts.
      const double expert_flops = 6.0 * 64.0 * 512.0 * 256.0;
      check(near(mgpu->flops, 7.0 * expert_flops), "moe_gpu includes cold FLOPs without VRAM double count");
      bool after_cold = false;
      for (int dep : mgpu->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "moe_cold_h2d") after_cold = true;
      }
      check(after_cold, "moe_gpu waits for the cold transfer");
    }
  }

  {  // Quantized GGML dtypes bill sub-2-byte weights (block geometry, not 2.0).
    auto in = llama_input(64, 1024);
    const auto bf16 = models::llama::llama_layer_work(in, llama_dims());
    in.shape.weight_dtype = FLYX_DT_GGML_Q4_K;
    const auto q4k = models::llama::llama_layer_work(in, llama_dims());
    const interfaces::WorkStage* f16 = find_stage(bf16, "ffn");
    const interfaces::WorkStage* f4 = find_stage(q4k, "ffn");
    check(f16 && f4, "FFN stages exist under both dtypes");
    if (f16 && f4) {
      // Weights bill block bytes, activations stay dense: exact by dtype.
      const double acts = 2.0 * 64.0 * 512.0 * 2.0 + 64.0 * 1024.0 * 2.0;
      check(near(f4->bytes, 3.0 * 512.0 * 1024.0 * 0.5625 + acts, 1e-6),
            "GGML Q4_K weights bill block bytes (0.5625/B), not a flat 2.0");
      check(near(f4->flops, f16->flops, 1e-9), "quantized weights change bytes, never FLOPs");
    }
  }

  return flyx::test::finish("layer_work_test");
}
