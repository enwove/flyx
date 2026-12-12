// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// paged_group_offsets: where a paged expert_group object's planes start.  A gate|up layer's offsets stay those of the
// layout before separately stored ups had planes of their own (the formula it replaced, written out below), and a
// separate layer's gate, up and down planes are disjoint, in order, 16-byte aligned, inside a 256-byte object.
#include "backends/cuda/runtime/offload/paged_group_offsets.h"

#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "tests/common/check.h"

namespace {

using flyx::cuda::paged_group_offsets;
using flyx::cuda::PagedGroupOffsets;
using flyx::cuda::PagedProjectionBytes;
using flyx::test::check;

// describe_paged_group's gate|up formula before separate ups (mapped_experts.cpp), kept as the regression reference.
PagedGroupOffsets packed_reference(int G, const PagedProjectionBytes& gu, const PagedProjectionBytes& dn) {
  auto align_up = [](size_t v, size_t a) -> size_t { return (v + (a - 1)) & ~(a - 1); };
  PagedGroupOffsets lo;
  size_t off = 0;
  lo.gu_data = off;
  off += size_t(G) * gu.data;
  if (gu.scales) off = align_up(off, 16);
  lo.gu_scales = off;
  off += size_t(G) * gu.scales;
  if (dn.data) off = align_up(off, 16);
  lo.dn_data = off;
  off += size_t(G) * dn.data;
  if (dn.scales) off = align_up(off, 16);
  lo.dn_scales = off;
  off += size_t(G) * dn.scales;
  lo.has_rs = gu.rs || dn.rs;
  if (lo.has_rs) {
    off = align_up(off, 16);
    lo.gu_rs = off;
    if (gu.rs) off += size_t(G) * sizeof(float);
    lo.dn_rs = off;
    if (dn.rs) off += size_t(G) * sizeof(float);
  }
  lo.bytes = align_up(off, 256);
  return lo;
}

bool same(const PagedGroupOffsets& a, const PagedGroupOffsets& b) {
  return a.gu_data == b.gu_data && a.gu_scales == b.gu_scales && a.gu_rs == b.gu_rs && a.up_data == b.up_data &&
         a.up_scales == b.up_scales && a.up_rs == b.up_rs && a.dn_data == b.dn_data && a.dn_scales == b.dn_scales &&
         a.dn_rs == b.dn_rs && a.bytes == b.bytes && a.has_rs == b.has_rs;
}

struct Range {
  size_t off, bytes;
  size_t align = 16;  // the payloads' and scales' vector loads; a float an expert's scales: 4
};

// Planes of no bytes take no room; the others in order, disjoint, aligned, inside the object.
bool ordered(const std::vector<Range>& planes, size_t object) {
  size_t end = 0;
  for (const Range& r : planes) {
    if (!r.bytes) continue;
    if (r.off % r.align || r.off < end) return false;
    end = r.off + r.bytes;
  }
  return end <= object && object % 256 == 0;
}

}  // namespace

int main() {
  // Gate|up layers: the offsets the packed path published before (random strides, odd ones too, with and without
  // per-expert scales on either projection, which share one has_rs).
  std::mt19937_64 rng(20261211);
  bool packed_same = true;
  for (int i = 0; i < 4000; ++i) {
    const int G = 1 + int(rng() % 64);
    auto stride = [&](bool may_zero) -> size_t { return may_zero && rng() % 4 == 0 ? 0 : 1 + rng() % 70000; };
    const PagedProjectionBytes gu{stride(false), stride(true), rng() % 3 == 0};
    const PagedProjectionBytes dn{stride(false), stride(true), rng() % 3 == 0};
    packed_same = packed_same && same(paged_group_offsets(G, gu, nullptr, dn), packed_reference(G, gu, dn));
  }
  check(packed_same, "a gate|up layer's planes keep the offsets of the packed formula");

  // Qwen4-35B-A3B UD-IQ4_XS: gate and up IQ4_XS [256, 512, 2048] (128 payload bytes and 4 binary16 scales a block of
  // 256), down Q4_K [256, 2048, 512] (144 and 2): 1,720,320 bytes an expert, a group of G experts G times that.
  const PagedProjectionBytes gate{512 * 8 * 128, 512 * 8 * 8, false};
  const PagedProjectionBytes up = gate;
  const PagedProjectionBytes down{2048 * 2 * 144, 2048 * 2 * 4, false};
  for (int G : {1, 2, 8, 32, 256}) {
    const PagedGroupOffsets o = paged_group_offsets(G, gate, &up, down);
    check(o.bytes == size_t(G) * 1720320, "Qwen4-35B-A3B's experts take 1,720,320 bytes each in a group");
    check(o.gu_data == 0 && o.gu_scales == size_t(G) * gate.data &&
              o.up_data == size_t(G) * (gate.data + gate.scales) &&
              o.up_scales == o.up_data + size_t(G) * up.data && o.dn_data == o.up_scales + size_t(G) * up.scales &&
              o.dn_scales == o.dn_data + size_t(G) * down.data && !o.has_rs,
          "a separate layer's group holds gate's planes, then up's, then down's");
    check(ordered({{o.gu_data, G * gate.data},
                   {o.gu_scales, G * gate.scales},
                   {o.up_data, G * up.data},
                   {o.up_scales, G * up.scales},
                   {o.dn_data, G * down.data},
                   {o.dn_scales, G * down.scales}},
                  o.bytes),
          "Qwen4-35B-A3B's planes are disjoint, aligned and inside the object");
  }
  check(paged_group_offsets(256, gate, &up, down).bytes == 440401920ull,
        "one Qwen4-35B-A3B layer of 256 experts is 420 MiB");
  // The up's planes never alias gate's: an up of the gate's strides lands one whole gate plane set later.
  {
    const PagedGroupOffsets o = paged_group_offsets(4, gate, &up, down);
    check(o.up_data >= o.gu_scales + 4 * gate.scales, "the up's payload starts after the gate's scales");
  }

  // Separate layers of odd strides and per-expert scales: every plane aligned and disjoint, the scales after the
  // planes, the object a multiple of 256 bytes.
  bool separate_ordered = true;
  for (int i = 0; i < 4000; ++i) {
    const int G = 1 + int(rng() % 64);
    const bool rs = rng() % 2 == 0;
    auto stride = [&](bool may_zero) -> size_t { return may_zero && rng() % 4 == 0 ? 0 : 1 + rng() % 70000; };
    const PagedProjectionBytes g{stride(false), stride(true), rs}, u{stride(false), stride(true), rs},
        dn{stride(false), stride(true), rs};
    const PagedGroupOffsets o = paged_group_offsets(G, g, &u, dn);
    const size_t gains = rs ? G * sizeof(float) : 0;
    separate_ordered = separate_ordered && o.has_rs == rs &&
                       ordered({{o.gu_data, G * g.data},
                                {o.gu_scales, G * g.scales},
                                {o.up_data, G * u.data},
                                {o.up_scales, G * u.scales},
                                {o.dn_data, G * dn.data},
                                {o.dn_scales, G * dn.scales},
                                {o.gu_rs, gains},
                                {o.up_rs, gains, 4},
                                {o.dn_rs, gains, 4}},
                               o.bytes);
  }
  check(separate_ordered, "a separate layer's nine planes are disjoint, aligned and inside a 256-byte object");

  bool refused = false;
  try {
    (void)paged_group_offsets(0, gate, &up, down);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "a group of no experts is refused");
  return flyx::test::finish("paged_group_offsets_test");
}
