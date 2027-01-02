// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The weights of a layer's experts: matrices [experts, rows, K], or two of them stacked expert by expert (gpt-oss's
// gate and up, stored apart, as the gate|up matrix the kernels read).
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_group_layout.h"

namespace flyx::cuda {

WeightLoader::ExpertStack WeightLoader::expert_stack(const std::vector<int>& ws) const {
  const flyx_tensor_view& first = view(ws.front());  // not noted as asked for: reading ahead comes long before the copy
  ExpertStack s{expert_layout(desc_.weights[ws.front()], m_->opt.packed_blocks), {}, {}, 0};
  s.format = expert_rows(first, s.layout);
  for (const int w : ws) {
    const flyx_tensor_view& v = view(w);
    s.source.parts.push_back({static_cast<const uint8_t*>(v.data), size_t(v.shape[1])});
    s.rows += size_t(v.shape[1]);
  }
  s.layout.rows = s.source.rows = size_t(first.shape[0]) * s.rows;
  if (ws.size() == 1) s.source.parts[0].rows = s.source.rows;  // one weight's rows all lie end to end
  return s;
}

// Parts of one type, expert count and width; with scales an expert of their own only under first_scales.
void WeightLoader::check_expert_stack(const std::vector<int>& ws, bool first_scales) const {
  const flyx_tensor_view& first = *t(ws.front());
  const bool scaled = desc_.weights[ws.front()].scale2 != nullptr;
  for (const int w : ws) {
    const flyx_tensor_view& v = *t(w);
    if (v.ndim != 3 || v.dtype != first.dtype || v.shape[0] != first.shape[0] || v.shape[2] != first.shape[2] ||
        (desc_.weights[w].scale2 != nullptr) != scaled || (ws.size() > 1 && scaled && !first_scales))
      throw std::runtime_error(std::string(v.name) + ": experts stacked with another dtype, shape or scale");
  }
}

void WeightLoader::expert_ahead(const std::vector<int>& ws) {
  if (!reads_.active() || ws.empty() || experts_.count(ws)) return;
  for (const int w : ws)
    if (w < 0 || w >= desc_.n_weights || !desc_.weights[w].t) return;
  const ExpertStack s = expert_stack(ws);
  s.source.read_ahead(reads_, s.format);
}

std::vector<float> WeightLoader::expert_scales(int w) const {
  const size_t E = size_t(t(w)->shape[0]);
  std::vector<float> s(E, 1.f);
  if (const auto* s2 = desc_.weights[w].scale2) {
    const size_t n = numel(s2);
    if (n != E && n != 1) throw std::runtime_error(std::string(t(w)->name) + ": unexpected per-expert scale length");
    for (size_t e = 0; e < E; ++e) s[e] = static_cast<float>(flyx::ops::load(s2, n == 1 ? 0 : e));
  }
  return s;
}

ExpertMat WeightLoader::expert_mat(const std::vector<int>& ws, bool first_scales) {
  if (const auto it = experts_.find(ws); it != experts_.end()) return it->second;
  const int w = ws.front();
  const auto* v = t(w);
  const ExpertStack s = expert_stack(ws);
  check_expert_stack(ws, first_scales);
  if (s.layout.format == ExpertLayout::ggml_blocks && !measuring()) blocks_init();
  RowPlanes at;
  for (size_t p = 0; p < kRowPlanes; ++p)
    if (s.format.row[p]) at.at[p] = m_->alloc<uint8_t>(size_mul(s.layout.rows, s.format.row[p]));
  lay_rows(s.source, s.format, at, to_host());
  float* const gains = s.layout.expert_scales ? put(expert_scales(w)) : nullptr;
  const ExpertMat em = expert_mat_at(s.layout, v->dtype, desc_.weights[w].activations, int(v->shape[0]), int(s.rows),
                                     {at.at[0], at.at[1], at.at[2], gains});
  if (!measuring()) experts_[ws] = em;
  return em;
}

void WeightLoader::expert_into(const std::vector<int>& ws, const ExpertDestination& dest, bool first_scales) {
  if (ws.empty()) throw std::invalid_argument("expert_into: no expert weights");
  const auto* v = t(ws.front());
  const auto refuse = [v](const char* why) {
    throw std::runtime_error(std::string(v->name) + ": experts laid in group objects " + why);
  };
  if (experts_.count(ws)) refuse("after planes of their own were uploaded (expert_mat)");
  const ExpertStack s = expert_stack(ws);
  if (s.layout.e8_row) refuse("cannot carry E8M0 exponent planes (MXFP4 with MXFP8 inputs)");
  check_expert_stack(ws, first_scales);
  const RowBytes row = s.format.row;
  check_expert_destination(dest, size_t(v->shape[0]), size_mul(s.rows, row[0]), size_mul(s.rows, row[1]),
                           s.layout.expert_scales != 0, v->name);
  if (s.layout.format == ExpertLayout::ggml_blocks) blocks_init();

  lay_rows(s.source, s.format, [&](size_t first, size_t rows, std::vector<RowRun>& runs) {
    for_each_group_run(dest, s.rows, first, rows, [&](const ExpertGroupTarget& g, size_t at, size_t from, size_t n) {
      const RowPlanes group{{g.base + g.at.data, row[1] ? g.base + g.at.scales : nullptr}};
      runs.push_back({from, n, g.device, group.past(row, at)});
    });
  });
  if (!s.layout.expert_scales) return;
  const std::vector<float> gains = expert_scales(ws.front());
  for (const ExpertGroupTarget& g : dest.groups)
    upload(g.base + g.at.rs, gains.data() + g.first_expert, size_t(g.count) * sizeof(float), !g.device);
}

}  // namespace flyx::cuda
