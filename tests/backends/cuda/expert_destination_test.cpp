// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// expert_destination: where WeightLoader::expert_into lays a projection's packed experts.  A destination's groups take
// paged_group_offsets' planes of their own counts (a short last group's too); the runs of any staging chunk tile the
// chunk, each inside one group; laying a layer's rows a chunk at a time through them gives each group the bytes
// copy_group_to_host copies out of a whole-layer plane in logical order (gate|up, a separate gate, up and down, block
// scales, a float32 scale an expert); and a destination that does not take the packed layout is refused.
#include "backends/cuda/loader/expert_destination.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tests/common/check.h"

namespace {

using flyx::cuda::check_expert_destination;
using flyx::cuda::ExpertDestination;
using flyx::cuda::expert_group_destination;
using flyx::cuda::ExpertGroupBase;
using flyx::cuda::ExpertGroupTarget;
using flyx::cuda::for_each_group_run;
using flyx::cuda::GroupProjection;
using flyx::cuda::paged_group_offsets;
using flyx::cuda::PagedGroupOffsets;
using flyx::cuda::PagedProjectionBytes;
using flyx::test::check;

template <class F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// One projection as the loader packs it: N rows an expert, row bytes of payload and of scales, and the whole-layer
// planes expert_mat would upload (rows in logical order) with a float32 scale an expert.
struct Projection {
  size_t N, q_row, s_row;
  bool rs;
  std::vector<uint8_t> payload, scales;
  std::vector<float> gains;
  PagedProjectionBytes bytes() const { return {N * q_row, N * s_row, rs}; }
};

Projection make_projection(size_t E, size_t N, size_t q_row, size_t s_row, bool rs, std::mt19937& rng) {
  Projection p{N, q_row, s_row, rs, std::vector<uint8_t>(E * N * q_row), std::vector<uint8_t>(E * N * s_row), {}};
  for (uint8_t& b : p.payload) b = uint8_t(rng());
  for (uint8_t& b : p.scales) b = uint8_t(rng());
  for (size_t e = 0; e < E; ++e) p.gains.push_back(rs ? 0.5f + float(rng() % 1000) / 7.f : 1.f);
  return p;
}

// What copy_group_to_host copies into a group object of `count` experts from `first` (identity order) for one
// projection: its payload, scales and scales an expert at the projection's offsets.
void reference_group(const Projection& p, int first, int count, size_t data_off, size_t scales_off, size_t rs_off,
                     bool has_rs, std::vector<uint8_t>& obj) {
  const size_t ds = p.N * p.q_row, ss = p.N * p.s_row;
  std::memcpy(obj.data() + data_off, p.payload.data() + size_t(first) * ds, size_t(count) * ds);
  if (ss) std::memcpy(obj.data() + scales_off, p.scales.data() + size_t(first) * ss, size_t(count) * ss);
  if (has_rs && p.rs)
    std::memcpy(obj.data() + rs_off, p.gains.data() + first, size_t(count) * sizeof(float));
}

// expert_into's delivery, without the GPU: the layer's rows a chunk of `chunk` rows at a time (the staging slot's
// payloads then scales), each chunk's runs into its groups, then the scales an expert.
void deliver(const Projection& p, const ExpertDestination& d, size_t chunk) {
  const size_t rows = p.payload.size() / p.q_row;
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    const size_t nr = std::min(chunk, rows - r0);
    std::vector<uint8_t> slot_q(p.payload.begin() + r0 * p.q_row, p.payload.begin() + (r0 + nr) * p.q_row);
    std::vector<uint8_t> slot_s(p.scales.begin() + r0 * p.s_row, p.scales.begin() + (r0 + nr) * p.s_row);
    for_each_group_run(d, p.N, r0, nr, [&](const ExpertGroupTarget& g, size_t at, size_t from, size_t n) {
      std::memcpy(g.base + g.data_off + at * p.q_row, slot_q.data() + from * p.q_row, n * p.q_row);
      if (p.s_row) std::memcpy(g.base + g.scales_off + at * p.s_row, slot_s.data() + from * p.s_row, n * p.s_row);
    });
  }
  if (d.rs)
    for (const ExpertGroupTarget& g : d.groups)
      std::memcpy(g.base + g.rs_off, p.gains.data() + g.first_expert, size_t(g.count) * sizeof(float));
}

void offsets_per_group() {
  // Q4_K-like gate|up (no scale an expert) and NVFP4-like down (a scale an expert); 10 experts in groups of 4.
  const PagedProjectionBytes gu{2 * 12 * 144, 2 * 12 * 16, false}, dn{12 * 128, 12 * 16, true};
  std::vector<ExpertGroupBase> bases(3);
  std::vector<uint8_t> storage(3);
  for (size_t g = 0; g < 3; ++g) bases[g] = {storage.data() + g, g == 1};
  for (const GroupProjection which : {GroupProjection::gate_up, GroupProjection::down}) {
    const ExpertDestination d = expert_group_destination(10, 4, bases, gu, nullptr, dn, which);
    const PagedProjectionBytes& p = which == GroupProjection::gate_up ? gu : dn;
    check(d.groups.size() == 3 && d.data_stride == p.data && d.scales_stride == p.scales && d.rs == p.rs,
          "a destination of 10 experts in groups of 4: three groups, the projection's strides");
    bool same = true;
    for (size_t g = 0; g < 3; ++g) {
      const ExpertGroupTarget& t = d.groups[g];
      const int count = g < 2 ? 4 : 2;
      const PagedGroupOffsets o = paged_group_offsets(count, gu, nullptr, dn);
      const bool gu_side = which == GroupProjection::gate_up;
      same = same && t.first_expert == int(g) * 4 && t.count == count && t.base == bases[g].base &&
             t.device == bases[g].device && t.data_off == (gu_side ? o.gu_data : o.dn_data) &&
             t.scales_off == (gu_side ? o.gu_scales : o.dn_scales) && t.rs_off == (gu_side ? o.gu_rs : o.dn_rs);
    }
    check(same, "each group's offsets paged_group_offsets' of its own count (the last group short: 2 experts)");
  }
  // A separately stored up: gate, up and down each name their own planes of one object.
  const PagedProjectionBytes gate{7 * 136, 7 * 16, true}, up{7 * 136, 7 * 16, true}, down{5 * 136, 5 * 16, true};
  const std::vector<ExpertGroupBase> one{{storage.data(), false}};
  const PagedGroupOffsets o = paged_group_offsets(3, gate, &up, down);
  const auto g = expert_group_destination(3, 8, one, gate, &up, down, GroupProjection::gate_up).groups[0];
  const auto u = expert_group_destination(3, 8, one, gate, &up, down, GroupProjection::up).groups[0];
  const auto n = expert_group_destination(3, 8, one, gate, &up, down, GroupProjection::down).groups[0];
  check(g.count == 3 && g.data_off == o.gu_data && g.scales_off == o.gu_scales && g.rs_off == o.gu_rs &&
            u.data_off == o.up_data && u.scales_off == o.up_scales && u.rs_off == o.up_rs &&
            n.data_off == o.dn_data && n.scales_off == o.dn_scales && n.rs_off == o.dn_rs,
        "a separate layer: gate's, up's and down's planes of one group (one group larger than the layer)");
  check(throws([&] { expert_group_destination(3, 8, one, gate, nullptr, down, GroupProjection::up); }),
        "an up destination of a layer without a separately stored up is refused");
  check(throws([&] { expert_group_destination(10, 4, one, gu, nullptr, dn, GroupProjection::down); }),
        "fewer bases than groups is refused");
  check(throws([&] { expert_group_destination(0, 4, one, gu, nullptr, dn, GroupProjection::down); }) &&
            throws([&] { expert_group_destination(4, 0, one, gu, nullptr, dn, GroupProjection::down); }),
        "no experts or an empty group is refused");
}

void runs_tile_chunks() {
  std::vector<uint8_t> storage(1);
  ExpertDestination d;
  d.data_stride = 5;
  for (int g = 0, first = 0; first < 13; ++g) {
    const int count = std::min(g % 3 + 1, 13 - first);  // groups of 1, 2, 3, 1, 2, 3, 1
    d.groups.push_back({storage.data(), false, first, count, 0, 0, 0});
    first += count;
  }
  const size_t N = 5, rows = 13 * N;
  bool tiled = true, inside = true;
  for (size_t chunk : {size_t(1), size_t(3), size_t(7), size_t(11), size_t(64), size_t(1000)}) {
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
      const size_t nr = std::min(chunk, rows - r0);
      size_t next = 0;
      for_each_group_run(d, N, r0, nr, [&](const ExpertGroupTarget& g, size_t at, size_t from, size_t n) {
        tiled = tiled && from == next && n > 0;
        next = from + n;
        inside = inside && at + n <= size_t(g.count) * N && size_t(g.first_expert) * N + at == r0 + from;
      });
      tiled = tiled && next == nr;
    }
  }
  check(tiled, "each chunk's runs tile it in order (chunks of 1 to 1000 rows, experts of 5 rows)");
  check(inside, "each run lies inside its group, at the group's rows of the chunk's");
}

// Whole layers laid a chunk at a time give every group the bytes copy_group_to_host's identity copy would.
void groups_match_copy_out() {
  std::mt19937 rng(20261212);
  struct Case {
    const char* what;
    size_t E, G, chunk;
    bool separate;
  };
  const Case cases[] = {
      {"gate|up Q4_K-like, down NVFP4-like, 10 experts in groups of 4", 10, 4, 7, false},
      {"gate|up, groups of 3 of 9 experts (no short group), a chunk of 1 row", 9, 3, 1, false},
      {"separate gate, up and down, 11 experts in groups of 4, chunks across groups", 11, 4, 29, true},
      {"one group of every expert, one chunk", 6, 6, 1u << 20, true},
  };
  for (const Case& c : cases) {
    // gate|up: N 2x6 rows of 144 payload bytes and 16 scale bytes, no scale an expert; separate projections: NVFP4
    // planes (scales an expert); down: 5 rows.
    const Projection gu = c.separate ? make_projection(c.E, 6, 32, 4, true, rng)
                                     : make_projection(c.E, 12, 144, 16, false, rng);
    const Projection up = make_projection(c.E, 6, 32, 4, true, rng);
    const Projection dn = make_projection(c.E, 5, 128, 16, true, rng);
    const size_t n_groups = (c.E + c.G - 1) / c.G;
    std::vector<std::vector<uint8_t>> objects(n_groups), expected(n_groups);
    std::vector<ExpertGroupBase> bases;
    const PagedProjectionBytes gub = gu.bytes(), upb = up.bytes(), dnb = dn.bytes();
    const PagedProjectionBytes* upp = c.separate ? &upb : nullptr;
    for (size_t g = 0; g < n_groups; ++g) {
      const int count = int(std::min(c.G, c.E - g * c.G));
      const PagedGroupOffsets o = paged_group_offsets(count, gub, upp, dnb);
      objects[g].assign(o.bytes, 0xA5);
      expected[g].assign(o.bytes, 0xA5);
      const int first = int(g * c.G);
      reference_group(gu, first, count, o.gu_data, o.gu_scales, o.gu_rs, o.has_rs, expected[g]);
      if (c.separate) reference_group(up, first, count, o.up_data, o.up_scales, o.up_rs, o.has_rs, expected[g]);
      reference_group(dn, first, count, o.dn_data, o.dn_scales, o.dn_rs, o.has_rs, expected[g]);
      bases.push_back({objects[g].data(), false});
    }
    deliver(gu, expert_group_destination(int(c.E), int(c.G), bases, gub, upp, dnb, GroupProjection::gate_up),
            c.chunk);
    if (c.separate)
      deliver(up, expert_group_destination(int(c.E), int(c.G), bases, gub, upp, dnb, GroupProjection::up), c.chunk);
    deliver(dn, expert_group_destination(int(c.E), int(c.G), bases, gub, upp, dnb, GroupProjection::down), c.chunk);
    check(objects == expected, c.what);
  }
}

void refusals() {
  std::vector<uint8_t> storage(1);
  ExpertDestination d;
  d.data_stride = 100;
  d.scales_stride = 10;
  d.rs = true;
  d.groups = {{storage.data(), false, 0, 4, 0, 0, 0}, {storage.data(), true, 4, 2, 0, 0, 0}};
  check(!throws([&] { check_expert_destination(d, 6, 100, 10, true, "w"); }), "a destination of the layout is taken");
  check(throws([&] { check_expert_destination(d, 6, 96, 10, true, "w"); }) &&
            throws([&] { check_expert_destination(d, 6, 100, 12, true, "w"); }),
        "strides other than the packed layout's are refused");
  check(throws([&] { check_expert_destination(d, 6, 100, 10, false, "w"); }), "scales an expert the experts lack");
  check(throws([&] { check_expert_destination(d, 7, 100, 10, true, "w"); }), "a destination short of experts");
  auto broken = [&](auto&& edit) {
    ExpertDestination b = d;
    edit(b);
    return throws([&] { check_expert_destination(b, 6, 100, 10, true, "w"); });
  };
  check(broken([](ExpertDestination& b) { b.groups[1].first_expert = 5; }), "a gap between groups is refused");
  check(broken([](ExpertDestination& b) { b.groups[1].first_expert = 3, b.groups[1].count = 3; }),
        "overlapping groups are refused");
  check(broken([](ExpertDestination& b) { std::swap(b.groups[0], b.groups[1]); }), "groups out of order");
  check(broken([](ExpertDestination& b) { b.groups[0].base = nullptr; }), "a group without an object");
  check(broken([](ExpertDestination& b) { b.groups[1].count = 0; }), "an empty group");
  check(broken([](ExpertDestination& b) { b.groups.clear(); }), "no groups");
}

}  // namespace

int main() {
  offsets_per_group();
  runs_tile_chunks();
  groups_match_copy_out();
  refusals();
  return flyx::test::finish("expert_destination_test");
}
