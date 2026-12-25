// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PromptTouchTable (core/plan/prompt_touch.h), the measured share of experts a prompt pass touches:
//   * a size no prompt was measured at has no answer (a fresh table, another power of two of rows, another layer, a
//     range past the layer's experts), so its passes keep the model's share;
//   * prompts are kept per power of two of their rows: 1000 and 600 rows share one, 1024 starts the next;
//   * a range's share is its experts' mean of the size's prompts that touched them, the last kWindow weighing alike;
//   * the version moves at a size's first prompt, at a mean drift past kRepriceDrift and every kWindow prompts, and
//     not otherwise: what was priced with the table holds until it moves;
//   * price_measured_expert_touch bills a measured prompt step's expert uses at bytes x share (an untouched expert a
//     byte), leaves other kinds, unmeasured sizes and steps past one MoE slice as they were.
// CPU only, synthetic counts.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/prompt_touch.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;

namespace {

constexpr int kExperts = 16;

std::vector<uint64_t> touching(const std::vector<int>& experts) {
  std::vector<uint64_t> c(kExperts, 0);
  for (int e : experts) c[size_t(e)] = 5;
  return c;
}

bool about(std::optional<double> v, double want) { return v && *v > want - 1e-12 && *v < want + 1e-12; }

void test_fresh_and_buckets() {
  PromptTouchTable t;
  check(t.empty() && t.version() == 0 && !t.share(0, 1000, 0, 4), "fresh: no share, version 0");
  t.observe(0, 1000, std::vector<uint64_t>(kExperts, 0));
  check(t.empty() && t.version() == 0, "a prompt that routed nothing on the layer is no observation");
  t.observe(0, 1000, touching({0, 1, 2, 3}));
  check(!t.empty() && t.version() == 1, "a size's first prompt moves the version");
  check(about(t.share(0, 1000, 0, 4), 1.0) && about(t.share(0, 1000, 4, 4), 0.0) && about(t.share(0, 1000, 2, 4), 0.5),
        "a range's share is its experts' mean");
  check(about(t.share(0, 600, 0, 8), 0.5) && about(t.share(0, 512, 0, 8), 0.5),
        "600 and 512 rows: the same power of two as 1000");
  check(!t.share(0, 1024, 0, 4) && !t.share(0, 511, 0, 4) && !t.share(1, 1000, 0, 4),
        "1024 rows, 511 rows and another layer: not measured");
  check(!t.share(0, 1000, 14, 4) && !t.share(0, 1000, -1, 2) && !t.share(0, 0, 0, 4) && !t.share(0, 1000, 0, 0),
        "a range past the layer's experts, a negative first, no rows or no experts: no answer");
  t.clear();
  check(t.empty() && t.version() == 2 && !t.share(0, 1000, 0, 4), "clear: nothing measured, a new version");
}

void test_running_mean_and_version() {
  PromptTouchTable t;
  // Expert 0 always touched, expert 1 every other prompt, expert 2 never: the mean of 16 experts stays near
  // (1 + 0.5) / 16 after the first prompts, so the version moves only at the first prompt and every kWindow.
  std::vector<uint64_t> versions;
  for (int p = 1; p <= 2 * PromptTouchTable::kWindow; ++p) {
    t.observe(3, 300, touching(p % 2 ? std::vector<int>{0, 1} : std::vector<int>{0}));
    versions.push_back(t.version());
  }
  // Prompt 1: mean 2/16; prompt 2: expert 1 at 0.5, mean 1.5/16 (drift 0.03 > 0.02): moves; after that expert 1's
  // running mean moves by at most 1/(16 * min(p, 8)) a prompt.
  check(versions[0] == 1 && versions[1] == 2, "the first prompt and a drift past kRepriceDrift move the version");
  bool held = true;
  for (int p = 3; p <= 2 * PromptTouchTable::kWindow; ++p) {
    const uint64_t before = versions[size_t(p - 2)], now = versions[size_t(p - 1)];
    const bool window = p % PromptTouchTable::kWindow == 0;
    held &= window ? now == before + 1 : now == before;
  }
  check(held, "otherwise the version moves every kWindow prompts only");
  check(about(t.share(3, 300, 0, 1), 1.0) && about(t.share(3, 300, 2, 1), 0.0),
        "always touched: share 1; never: 0");
  const std::optional<double> half = t.share(3, 300, 1, 1);
  check(half && *half > 0.4 && *half < 0.6, "every other prompt: about a half (" +
                                                std::to_string(half ? *half : -1.0) + ")");
  // The last kWindow prompts weigh alike: kWindow prompts that never touch expert 1 take it to a share of at most
  // (1 - 1/kWindow)^kWindow of where it was.
  for (int p = 0; p < PromptTouchTable::kWindow; ++p) t.observe(3, 300, touching({0}));
  const std::optional<double> faded = t.share(3, 300, 1, 1);
  check(faded && *faded < 0.25, "kWindow prompts without it fade an expert's share (" +
                                    std::to_string(faded ? *faded : -1.0) + ")");
}

void test_pricing() {
  using namespace flyx::interfaces;
  PromptTouchTable t;
  t.observe(0, 200, touching({0, 1, 2, 3, 4, 5}));  // 6 of experts 0..7
  ResourceManifest m;
  auto add_object = [&](ObjectKind kind, int first, int count, uint64_t bytes) {
    ResourceObject o;
    o.id = int(m.objects.size());
    o.kind = kind;
    o.owner = {OwnerKind::layer, 0};
    o.expert_first = uint32_t(first);
    o.expert_count = uint32_t(count);
    o.bytes = bytes;
    m.objects.push_back(o);
    return o.id;
  };
  const int g0 = add_object(ObjectKind::expert_group, 0, 4, 4000);   // all touched
  const int g1 = add_object(ObjectKind::expert_group, 4, 4, 4000);   // half
  const int g2 = add_object(ObjectKind::expert_group, 8, 4, 4000);   // none
  const int dense = add_object(ObjectKind::dense_weights, 0, 0, 999);
  auto add_step = [&](int rows) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.rows = rows;
    st.physical_layer = 0;
    for (int id : {g0, g1, g2, dense}) {
      StepUse u;
      u.object = id;
      u.bytes = m.objects[size_t(id)].bytes;
      u.read_in_place_bytes = id == dense ? 0 : 3999;  // the model's share
      st.uses.push_back(u);
    }
    m.steps.push_back(st);
  };
  add_step(200);                                              // measured
  add_step(2000);                                             // another size
  add_step(interfaces::op_sizing::kMoePrefillSliceRows + 1);  // past one slice
  price_measured_expert_touch(&m, t);
  const auto& a = m.steps[0].uses;
  check(a[0].read_in_place_bytes == 4000 && a[1].read_in_place_bytes == 2000 && a[2].read_in_place_bytes == 1 &&
            a[3].read_in_place_bytes == 0,
        "a measured step bills bytes x share, an untouched group a byte, a dense use as it was");
  bool kept = true;
  for (size_t s = 1; s < m.steps.size(); ++s)
    for (size_t i = 0; i < 3; ++i) kept &= m.steps[s].uses[i].read_in_place_bytes == 3999;
  check(kept, "another size and a step past one MoE slice keep the model's share");
  ResourceManifest same = m;
  price_measured_expert_touch(&same, PromptTouchTable{});
  check(same.steps[1].uses[0].read_in_place_bytes == 3999, "an empty table changes nothing");
}

}  // namespace

int main() {
  test_fresh_and_buckets();
  test_running_mean_and_version();
  test_pricing();
  return flyx::test::finish("prompt_touch_test");
}
