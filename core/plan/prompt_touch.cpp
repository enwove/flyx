// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/prompt_touch.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>

#include "core/interfaces/op_sizing.h"

namespace flyx::plan {
namespace {

int size_class(int rows) { return int(std::bit_width(unsigned(rows))) - 1; }

double mean_of(const std::vector<double>& v) {
  return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}

}  // namespace

void PromptTouchTable::observe(int phys_layer, int rows, std::span<const uint64_t> counts) {
  if (phys_layer < 0 || rows <= 0 || counts.empty()) return;
  if (std::all_of(counts.begin(), counts.end(), [](uint64_t c) { return c == 0; })) return;
  Bucket& b = buckets_[{phys_layer, size_class(rows)}];
  if (b.touched.size() != counts.size()) b = Bucket{std::vector<double>(counts.size(), 0.0), {}, 0.0, 0};
  b.prompts += 1;
  const double w = 1.0 / double(std::min(b.prompts, kWindow));
  for (size_t e = 0; e < counts.size(); ++e) b.touched[e] += ((counts[e] > 0 ? 1.0 : 0.0) - b.touched[e]) * w;
  const double mean = mean_of(b.touched);
  if (b.prompts == 1 || std::abs(mean - b.priced_mean) > kRepriceDrift || b.prompts % kWindow == 0) {
    b.priced = b.touched;
    b.priced_mean = mean;
    ++version_;
  }
}

std::optional<double> PromptTouchTable::share(int phys_layer, int rows, int first, int count) const {
  if (rows <= 0 || count <= 0 || first < 0) return std::nullopt;
  const auto it = buckets_.find({phys_layer, size_class(rows)});
  if (it == buckets_.end() || it->second.priced.empty()) return std::nullopt;
  const std::vector<double>& p = it->second.priced;
  if (size_t(first) + size_t(count) > p.size()) return std::nullopt;
  double sum = 0.0;
  for (int e = first; e < first + count; ++e) sum += p[size_t(e)];
  return sum / double(count);
}

void PromptTouchTable::clear() {
  buckets_.clear();
  ++version_;
}

void price_measured_expert_touch(interfaces::ResourceManifest* manifest, const PromptTouchTable& touch) {
  if (!manifest || touch.empty()) return;
  for (auto& st : manifest->steps) {
    if (st.kind != interfaces::StepKind::layer || st.rows <= 0 ||
        st.rows > interfaces::op_sizing::kMoePrefillSliceRows)
      continue;
    for (auto& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= manifest->objects.size() || u.bytes == 0) continue;
      const interfaces::ResourceObject& o = manifest->objects[size_t(u.object)];
      if (o.kind != interfaces::ObjectKind::expert_group || o.owner.kind != interfaces::OwnerKind::layer) continue;
      const int count = o.expert_count > 0 ? int(o.expert_count) : 1;
      const std::optional<double> s = touch.share(o.owner.index, st.rows, int(o.expert_first), count);
      if (!s) continue;
      // 0 in read_in_place_bytes means the whole use: an expert no prompt of the size touched reads one byte.
      u.read_in_place_bytes = std::max<uint64_t>(1, uint64_t(std::ceil(double(u.bytes) * *s)));
    }
  }
}

}  // namespace flyx::plan
