// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The matrices and vectors of a model as its blocks hold them: which form each is kept in, several stacked as one, each
// uploaded once.  The copies themselves are row_upload.cpp's.
#include <algorithm>
#include <atomic>
#include <cstring>
#include <span>

#include "backends/cuda/loader/exact_bf16.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/row_pool.h"

namespace flyx::cuda {

uint16_t float_to_bf16(float f) { return ops::bf16_bits(f); }

BlockMat block_mat(const uint8_t* data, const uint16_t* scales, int dtype, int rows, int activations) {
  BlockMat b{data, scales, dtype, rows};
  b.q8 = activations == FLYX_ACT_Q8 || activations == FLYX_ACT_MXFP8_Q8;  // the latter's rounds
  b.bf16 = activations == FLYX_ACT_BF16;
  b.mxfp8 = activations == FLYX_ACT_MXFP8;
  b.mxfp8_q8 = activations == FLYX_ACT_MXFP8_Q8;
  return b;
}

namespace {

// The orders of stack members from .. to - 1.
std::vector<RowOrder> orders_of(const std::vector<RowOrder>& orders, size_t from, size_t to) {
  std::vector<RowOrder> some(to - from);
  for (size_t i = from; i < std::min(to, orders.size()); ++i) some[i - from] = orders[i];
  return some;
}

bool any_order(const std::vector<RowOrder>& orders) {
  return std::any_of(orders.begin(), orders.end(), [](const RowOrder& o) { return bool(o); });
}

}  // namespace

WeightLoader::WeightLoader(flyx_bmodel* model, const flyx_model_desc& desc)
    : m_(model),
      desc_(desc),
      asked_(size_t(std::max(desc.n_weights, 0))),
      noted_(size_t(std::max(desc.n_weights, 0))) {
  reads_.reset(model->file_reads);
}

WeightLoader::~WeightLoader() = default;

void WeightLoader::finish() {
  reads_.clear();  // reads queued ahead and never taken
  if (!mixed_.empty() && m_->verbose)
    std::fprintf(stderr, "flyx-cuda: %zu stacks of several weight formats held in their largest members' (the first, "
                 "%s)\n", mixed_.size(), mixed_.begin()->second.c_str());
  mixed_.clear();
  pool_.reset();  // while the last copies to the device go on
  sync_staging();
  staging_.reset();
  trim_read();
  trimmer_.finish();
  const auto trims = trimmer_.totals();
  if (trims.ranges && m_->verbose)
    std::fprintf(stderr, "flyx-cuda: file pages out of the working set as each block was copied: %.2f GB of mapped "
                 "ranges, %.2f s on their own thread, %.2f s waited at the end\n",
                 double(trims.bytes) / 1e9, trims.busy_s, trims.waited_s);
}

void WeightLoader::trim_read() {
  for (const int w : read_) {
    noted_[size_t(w)] = false;
    const flyx_weight& fw = desc_.weights[w];
    for (const flyx_tensor_view* v : {fw.t, fw.scale, fw.scale2})
      if (v && v->data) trimmer_.trim(v->data, size_t(v->nbytes));
  }
  read_.clear();
}

const flyx_tensor_view* WeightLoader::t(int w) const {
  const flyx_tensor_view& v = view(w);
  asked_[size_t(w)] = true;
  if (audit::on()) audit::weight(v.name);  // the allocations that follow are this weight's
  if (!noted_[size_t(w)]) {
    noted_[size_t(w)] = true;
    read_.push_back(w);
  }
  return &v;
}

size_t WeightLoader::numel(const flyx_tensor_view* v) {
  size_t n = 1;
  for (int i = 0; i < v->ndim; ++i) n *= size_t(v->shape[i]);
  return n;
}

bool WeightLoader::numbers(const flyx_tensor_view* v) {
  return v->dtype == FLYX_DT_BF16 || v->dtype == FLYX_DT_F16 || v->dtype == FLYX_DT_F32 ||
         v->dtype == FLYX_DT_F64 || v->dtype == FLYX_DT_F8E4M3 || flyx_block_values(v->dtype) != 0;
}

double WeightLoader::scale_of(int w) const {
  const flyx_weight& fw = desc_.weights[w];
  const auto* s2 = fw.scale2;
  if (!s2 || fw.t->dtype == FLYX_DT_NVFP4 || fw.t->ndim != 2 || numel(s2) != 1) return 1;
  return flyx::ops::load(s2, 0);
}

void WeightLoader::sync_staging() {
  if (staging_) staging_->settle();
}

// ---- bf16 matrices -------------------------------------------------------------------------
void WeightLoader::put_bf16(bf16* dst, int w, const RowOrder& order) {
  lay_weight(w, StackForm::dense, order, {{reinterpret_cast<uint8_t*>(dst)}}, to_host());
}

bf16* WeightLoader::mat(int w) {
  if (const auto it = dense_.mats.find(w); it != dense_.mats.end()) return it->second;
  bf16* p = m_->alloc<bf16>(numel(t(w)));
  put_bf16(p, w);
  return dense_.mats[w] = p;
}

bf16* WeightLoader::mat_host(int w) {
  bf16* p = m_->host_alloc<bf16>(numel(t(w)));
  lay_weight(w, StackForm::dense, {}, {{reinterpret_cast<uint8_t*>(p)}}, /*host=*/true);
  return p;
}

bf16* WeightLoader::stack(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders) {
  size_t total = 0;
  int rows = 0;
  for (int w : ws) {
    total += numel(t(w));
    rows += int(t(w)->shape[0]);
  }
  if (rows_out) *rows_out = rows;
  bf16* const p = m_->alloc<bf16>(total);
  size_t off = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    put_bf16(p + off, ws[i], i < orders.size() ? orders[i] : RowOrder{});
    off += numel(t(ws[i]));
  }
  return p;
}

// ---- GGML block weights, packed ------------------------------------------------------------
bool WeightLoader::packable(int w) const {
  const flyx_tensor_view& v = view(w);
  return m_->opt.packed_blocks && v.ndim == 2 && blocks_supported(v.dtype, int(v.shape[1]));
}

BlockMat WeightLoader::pack(int w, const RowOrder& order) {
  if (dense_.planes.count(w))
    throw std::logic_error(std::string(t(w)->name) + ": a head held as planes, packed again by another reader");
  if (!order)
    if (auto it = dense_.packs.find(w); it != dense_.packs.end()) return it->second;
  const BlockMat b = pack_run({w}, {order});
  if (!order) dense_.packs[w] = b;
  return b;
}

BlockMat WeightLoader::pack_planes(int w, bool* finite) {
  if (auto it = dense_.packs.find(w); it != dense_.packs.end()) {
    const auto p = dense_.planes.find(w);
    *finite = p != dense_.planes.end() && p->second;
    return it->second;
  }
  bool ok = false;
  const BlockMat b = pack_run({w}, {}, false, &ok);
  dense_.packs[w] = b;
  dense_.planes[w] = ok;
  *finite = ok;
  return b;
}

BlockMat WeightLoader::pack_run(const std::vector<int>& ws, const std::vector<RowOrder>& orders, bool host,
                                bool* planes_finite) {
  blocks_init();  // the decoders' tables, before any round is captured
  const auto* first = t(ws[0]);
  const size_t K = size_t(first->shape[1]);
  if (planes_finite && !head_planes_fit(first->dtype, int(K)))
    throw std::runtime_error(std::string(first->name) + ": planes of a weight that is no Q8_0 head of whole runs");
  size_t rows = 0;
  for (int w : ws) {
    if (t(w)->dtype != first->dtype || t(w)->shape[1] != first->shape[1])
      throw std::runtime_error(std::string(t(w)->name) + ": a run of packed tensors differs in block type or width");
    if (desc_.weights[w].activations != desc_.weights[ws[0]].activations)
      throw std::runtime_error(std::string(t(w)->name) + ": a run of packed tensors differs in how it rounds inputs");
    rows += size_t(t(w)->shape[0]);
  }
  std::atomic<bool> finite{true};
  const RowFormat format =
      planes_finite ? head_plane_rows(first->dtype, K, &finite) : block_rows(first->dtype, K);
  const bool apart = host && !m_->slab_sink;  // host memory of its own, which the device reads in place
  RowPlanes at;
  for (size_t p = 0; p < kRowPlanes; ++p) {
    const size_t bytes = rows * format.row[p];
    if (bytes) at.at[p] = apart ? m_->host_alloc<uint8_t>(bytes) : m_->alloc<uint8_t>(bytes);
  }
  BlockMat b = block_mat(at.at[0], reinterpret_cast<uint16_t*>(at.at[1]), first->dtype, int(rows),
                         desc_.weights[ws[0]].activations);
  b.planes = planes_finite != nullptr;
  for (size_t i = 0; i < ws.size(); ++i) {
    const size_t n = size_t(t(ws[i])->shape[0]);
    lay_rows(RowSource::of(t(ws[i])->data, n, i < orders.size() ? orders[i] : RowOrder{}), format, at,
             host || to_host());
    at = at.past(format.row, n);
  }
  if (planes_finite) *planes_finite = finite;
  return b;
}

// ---- linears -------------------------------------------------------------------------------
bool WeightLoader::can_stack(const std::vector<int>& ws) const {
  if (ws.empty()) return false;
  const int w0 = ws[0];
  t(w0);
  for (int w : ws) {
    t(w);
    if (!linear_stack_compatible(desc_.weights[w0], desc_.weights[w], m_->opt.packed_blocks)) return false;
  }
  return true;
}

Lin WeightLoader::lin_stack(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders) {
  if (ws.empty()) throw std::runtime_error("a stacked linear without weights");
  size_t rows = 0;
  for (int w : ws) rows += size_t(t(w)->shape[0]);
  if (rows_out) *rows_out = int(rows);
  if (any_order(orders)) return make_stack(ws, orders, rows);
  if (const auto it = dense_.lins.find(ws); it != dense_.lins.end()) return it->second;
  return dense_.lins[ws] = make_stack(ws, {}, rows);
}

// A stack of several forms (llama.cpp's quantizers keep a gated delta net's two small gate projections apart: BF16 or
// NVFP4 beside Q5_K, BF16 beside NVFP4) takes that of most of its weights, the others quantized into it as they are
// uploaded: Q8_0 blocks beside GGML blocks, NVFP4 planes beside NVFP4 ones (a bf16 copy of the whole would hold the
// large ones at 2 bytes a weight).
Lin WeightLoader::make_stack(const std::vector<int>& ws, const std::vector<RowOrder>& orders, size_t rows) {
  const flyx_tensor_view& first = *t(ws[0]);
  const int64_t K = first.shape[1];
  const auto form = [&](int w) { return form_of(w, K); };
  const StackForm held = flyx::backends::stack_form(desc_.weights, desc_.n_weights, ws, form);
  bool mixed = false;
  for (int w : ws) {
    if (form(w) == held) continue;
    mixed = true;
    if (held == StackForm::dense) continue;
    if (t(w)->ndim != 2 || t(w)->shape[1] != K || !numbers(t(w)))
      throw std::runtime_error(std::string(t(w)->name) + ": a stack member of another width or format");
    quant_row_bytes(size_t(K), t(w)->name);  // a row within the staging slots, before anything is allocated
  }
  if (mixed)
    mixed_.emplace(ws, std::string(first.name) + (held == StackForm::blocks ? ": the others quantized to Q8_0"
                                                  : held == StackForm::fp4  ? ": the others quantized to NVFP4"
                                                                            : ": all of it decoded to bf16"));
  if (held == StackForm::blocks) return stack_blocks(ws, orders);
  if (held == StackForm::fp4) return stack_nvfp4(ws, orders, rows);
  if (K <= 0 || K % 8 != 0)
    throw std::runtime_error(std::string(first.name) + ": CUDA GEMM requires K (" + std::to_string(K) +
                             ") to be a positive multiple of 8");
  Lin L;
  L.w = ws.size() == 1 && orders.empty() ? mat(ws[0]) : stack(ws, nullptr, orders);
  return L;
}

Lin WeightLoader::stack_blocks(const std::vector<int>& ws, const std::vector<RowOrder>& orders) {
  const int64_t K = t(ws[0])->shape[1];
  const auto kept = [&](size_t i) { return form_of(ws[i], K) == StackForm::blocks; };
  int first = -1;  // the first member kept as stored: how the stack's inputs round
  for (size_t i = 0; i < ws.size(); ++i) {
    if (!kept(i)) continue;
    if (first < 0) first = ws[i];
    if (desc_.weights[ws[i]].activations != desc_.weights[first].activations)
      throw std::runtime_error(std::string(t(ws[i])->name) + ": a stack of tensors that round their inputs apart");
  }
  Lin L;
  for (size_t i = 0, end; i < ws.size(); i = end) {
    end = stack_run_end(i, ws.size(), kept, [&](size_t j) { return t(ws[j])->dtype; });
    const std::vector<int> run(ws.begin() + i, ws.begin() + end);
    const std::vector<RowOrder> run_orders = orders_of(orders, i, end);
    if (kept(i)) {
      L.blk.push_back(run.size() == 1 ? pack(run[0], run_orders[0]) : pack_run(run, run_orders));
      continue;
    }
    if (K % 32) throw std::runtime_error(std::string(t(run[0])->name) + ": not whole Q8_0 blocks to stack");
    L.blk.push_back(quantized(run, run_orders, DraftQuant::kQ8).blk[0]);
    L.blk.back().q8 = desc_.weights[first].activations == FLYX_ACT_Q8;
  }
  return L;
}

Lin WeightLoader::stack_nvfp4(const std::vector<int>& ws, const std::vector<RowOrder>& orders, size_t rows) {
  const size_t K = size_t(t(ws[0])->shape[1]);
  const auto fp4 = [&](int w) { return flyx::backends::weight_form(desc_.weights[w]) == StackForm::fp4; };
  for (int w : ws) {
    if (size_t(t(w)->shape[1]) != K || K % 32)
      throw std::runtime_error(std::string(t(w)->name) + ": NVFP4 K must match and be a multiple of 32");
    if (!fp4(w) && K % 64)
      throw std::runtime_error(std::string(t(w)->name) + ": NVFP4 planes to stack need K a multiple of 64");
  }
  RowPlanes at;
  const Lin L = quant_lin(DraftQuant::kNvfp4, rows, K, &at);
  for (size_t i = 0; i < ws.size(); ++i) {
    const RowOrder order = i < orders.size() ? orders[i] : RowOrder{};
    if (fp4(ws[i])) lay_weight(ws[i], StackForm::fp4, order, at, to_host());
    else quantize_rows({ws[i]}, {order}, DraftQuant::kNvfp4, at);
    at = at.past(quant_row_planes(DraftQuant::kNvfp4, K), size_t(t(ws[i])->shape[0]));
  }
  return L;
}

// ---- drafters' linears, quantized ----------------------------------------------------------
// Drafts never reach the output (the target verifies each one), so what only drafting reads may be held smaller than
// its file has it: an MTP layer's projections and fc, which run for drafts and their context alone, and a block
// drafter's (DFlash2's, DSpine's), to the target's precision where the GPU has the room and to NVFP4 where it is tight.
// Option draft_weights=auto|nvfp4|q8|exact selects the policy.
Lin WeightLoader::quant_lin(DraftQuant q, size_t rows, size_t K, RowPlanes* planes) {
  const RowBytes row = quant_row_planes(q, K);
  for (size_t p = 0; p < kRowPlanes; ++p)
    if (row[p]) planes->at[p] = m_->alloc<uint8_t>(rows * row[p]);
  Lin L;
  const auto& at = planes->at;
  if (q == DraftQuant::kNvfp4) {
    L.q = at[0];
    L.s = at[1];
    L.rs = reinterpret_cast<float*>(at[2]);
  } else {
    L.blk = {BlockMat{at[0], reinterpret_cast<uint16_t*>(at[1]), FLYX_DT_GGML_Q8_0, int(rows), true}};
  }
  return L;
}

Lin WeightLoader::quantized(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q) {
  if (q == DraftQuant::kQ8) blocks_init();
  size_t rows = 0;
  for (int w : ws) rows += size_t(t(w)->shape[0]);
  RowPlanes at;
  const Lin L = quant_lin(q, rows, size_t(t(ws[0])->shape[1]), &at);
  quantize_rows(ws, orders, q, at);
  return L;
}

bool WeightLoader::quantizes(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q) const {
  const int64_t K = t(ws[0])->shape[1];
  size_t rows = 0;
  bool blocks = true, fp4 = false;
  for (int w : ws) {
    rows += size_t(t(w)->shape[0]);
    blocks = blocks && packable(w) && t(w)->shape[1] == K;
    fp4 = fp4 || flyx::backends::weight_form(desc_.weights[w]) == StackForm::fp4;
  }
  if (blocks) {  // as they are, unless NVFP4 was asked for and is smaller than what keeping them adds by a tenth
    const bool asked = m_->opt.draft_weights == interfaces::DraftWeightsMode::kNvfp4;
    if (q != DraftQuant::kNvfp4 || !asked || K % 64) return false;
    size_t kept = 0;
    for (size_t i = 0; i < ws.size(); ++i) {
      const auto alike = [&](size_t j) { return j < ws.size() && t(ws[j])->dtype == t(ws[i])->dtype; };
      const bool alone = !(i && alike(i - 1)) && !alike(i + 1) && !(i < orders.size() && orders[i]);
      if (alone && dense_.packs.contains(ws[i])) continue;  // held already, as it would be here
      kept += size_t(t(ws[i])->shape[0]) * total(block_rows(t(ws[i])->dtype, size_t(K)).row);
    }
    return kept * 10 >= rows * total(quant_row_planes(q, size_t(K))) * 11;
  }
  if (fp4) return false;  // lin_stack's planes, the others beside them in their form
  for (int w : ws) {
    const auto* v = t(w);
    if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": a bf16 matrix from this dtype");
    if (v->ndim != 2 || v->shape[1] != K)
      throw std::runtime_error(std::string(v->name) + ": stacked linear width mismatch");
  }
  quant_row_bytes(size_t(K), t(ws[0])->name);  // refused before anything is allocated
  return K % (q == DraftQuant::kNvfp4 ? 64 : 32) == 0;
}

Lin WeightLoader::lin_stack_quant(const std::vector<int>& ws, DraftQuant q, int* rows_out,
                                  const std::vector<RowOrder>& orders) {
  if (ws.empty() || q == DraftQuant::kNone || !quantizes(ws, orders, q)) return lin_stack(ws, rows_out, orders);
  const Lin L = quantized(ws, orders, q);
  if (rows_out) {
    *rows_out = 0;
    for (int w : ws) *rows_out += int(t(w)->shape[0]);
  }
  return L;
}

// ---- float32 -------------------------------------------------------------------------------
std::vector<float> WeightLoader::host_f32(int w) const {
  const auto* v = t(w);
  if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": unsupported dtype");
  std::vector<float> out(numel(v));
  const double g = scale_of(w);
  if (v->dtype == FLYX_DT_F32 && g == 1) {  // as they are
    std::memcpy(out.data(), v->data, out.size() * sizeof(float));
    return out;
  }
  for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(flyx::ops::load(v, i) * g);
  return out;
}

RoundWeight WeightLoader::round_weight(int w, const bf16* prefill) {
  if (auto it = dense_.round_weights.find(w); it != dense_.round_weights.end()) return it->second;
  const auto* v = t(w);
  if (v->ndim != 2) throw std::runtime_error(std::string(v->name) + ": not a matrix");
  const size_t n = numel(v);
  if (measuring()) {
    // Upper bound without reading tensor data (round_weight stores float32 unless all values are exact bf16).
    RoundWeight weight;
    weight.f32 = m_->alloc<float>(n);
    return dense_.round_weights[w] = weight;
  }
  std::vector<float> decoded;
  const void* values = v->data;
  if (v->dtype != FLYX_DT_F32) {
    decoded = host_f32(w);
    values = decoded.data();
  }
  RoundWeight weight;
  bool has_nan = false;
  if (!all_exact_bf16(values, n, &has_nan)) {
    float* p = m_->alloc<float>(n);
    upload(p, values, n * sizeof(float));
    weight.f32 = p;
  } else if (prefill && !has_nan) {
    weight.b16 = prefill;
  } else {
    // Packed prefill has no bf16 slice. For NaNs, its normal conversion can change the payload or quiet bit.
    std::vector<uint16_t> high(n);
    for (size_t i = 0; i < n; ++i) high[i] = uint16_t(f32_word(values, i) >> 16);
    bf16* p = m_->alloc<bf16>(n);
    upload(p, high.data(), n * sizeof(bf16));
    weight.b16 = p;
  }
  return dense_.round_weights[w] = weight;
}

Lin WeightLoader::lin_f32(int w) {
  Lin l = lin(w);
  const auto* v = t(w);
  // FLYX_ACT_F32 (open refuses it on other dtypes): the file's values in passes of every length (Lin::f32_inputs)
  const bool act_f32 = desc_.weights[w].activations == FLYX_ACT_F32;
  if (v->ndim == 2 && (act_f32 || v->dtype == FLYX_DT_F32 || v->dtype == FLYX_DT_F16 || v->dtype == FLYX_DT_F64)) {
    l.round = round_weight(w, l.w);
    l.f32_inputs = act_f32;
  }
  return l;
}

float* WeightLoader::vec(int w) {
  if (auto it = dense_.vecs.find(w); it != dense_.vecs.end()) return it->second;
  if (measuring()) return dense_.vecs[w] = m_->alloc<float>(numel(t(w)));
  return dense_.vecs[w] = put(host_f32(w));
}

float* WeightLoader::vecs(const std::vector<int>& ws) {
  if (measuring()) {
    size_t total = 0;
    for (int w : ws) total += numel(t(w));
    return m_->alloc<float>(total);
  }
  std::vector<float> all;
  for (int w : ws) {
    auto h = host_f32(w);
    all.insert(all.end(), h.begin(), h.end());
  }
  return put(all);
}

float* WeightLoader::put(const std::vector<float>& values) {
  float* p = m_->alloc<float>(values.size());
  upload(p, values.data(), values.size() * 4);
  return p;
}

}  // namespace flyx::cuda
