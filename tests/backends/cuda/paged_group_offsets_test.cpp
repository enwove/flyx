// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// paged_group_offsets: where a paged expert_group object's planes start.  A gate|up layer's offsets stay those of the
// layout before separately stored ups had planes of their own (the formula it replaced, written out below), and a
// separate layer's gate, up and down planes are disjoint, in order, 16-byte aligned, inside a 256-byte object.
// paged_group_geometry: describe_paged_group's strides, offsets and refusals before they were shared (written out
// below) on every shape; paged_expert_layer: the same geometry from a model description alone, for NVFP4, GGML blocks,
// bf16 rows, stacks and separate ups, per-expert scales and a layer's partial last group (the CUDA paged test compares
// it with an opened layer's describe_paged_group).
#include "backends/cuda/runtime/offload/paged_group_offsets.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/paged_expert_layout.h"
#include "tests/common/check.h"

namespace flyx::cuda {
// The kernels' block traits (gemm_blocks_types.cuh: values, file bytes, payload stride, binary16 scales a block) of the
// block types this test lays out; the CUDA backend defines the function for every type it takes, and this test links
// none of it.
BlockLayout blocks_layout(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_Q4_K: return {256, 144, 144, 2};
    case FLYX_DT_GGML_IQ4_XS: return {256, 136, 128, 4};
    case FLYX_DT_GGML_MXFP4: return {32, 17, 16, 1};
    case FLYX_DT_GGML_Q8_0: return {32, 34, 32, 1};
    default: return {0, 0, 0, 0};
  }
}
}  // namespace flyx::cuda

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

using flyx::cuda::paged_expert_layer;
using flyx::cuda::paged_group_geometry;
using flyx::cuda::PagedExpertLayer;
using flyx::cuda::PagedGroupGeometry;
using flyx::cuda::PagedProjectionShape;

// What a call threw ("" where it returned), with the exception's kind.
std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return std::string("invalid_argument: ") + e.what();
  } catch (const std::logic_error& e) {
    return std::string("logic_error: ") + e.what();
  } catch (const std::runtime_error& e) {
    return std::string("runtime_error: ") + e.what();
  }
  return "";
}

// describe_paged_group's strides, offsets and refusals before paged_group_geometry (mapped_experts.cpp), written over
// the shapes it read off the opened layer: kept as the regression reference of the supported and refused layers.
struct ReferenceGroup {
  PagedProjectionBytes gu, up, dn;
  PagedGroupOffsets o;
};
ReferenceGroup reference_group(int group_experts, const PagedProjectionShape& gate, bool separate, bool up_mapped,
                               const PagedProjectionShape& up, const PagedProjectionShape& down, bool biased) {
  if (group_experts <= 0) throw std::invalid_argument("paged expert_group: invalid group_experts");
  const int E = gate.experts;
  if (E <= 0) throw std::logic_error("paged expert_group: a mapped layer without experts");
  const size_t n_exp = size_t(E);
  if (separate) {
    auto whole = [n_exp](const PagedProjectionShape& p) {
      return p.data && p.payload && p.payload % n_exp == 0 && (!p.scale_plane || (p.scales && p.scales % n_exp == 0));
    };
    const char* why = nullptr;
    if (!up_mapped) why = "an up whose weight the layer does not map";
    else if (up.experts != E || down.experts != E) why = "projections of different expert counts";
    else if (up.rows != gate.rows) why = "a gate and an up of different widths";
    else if (!whole(gate) || !whole(up) || !whole(down)) why = "a projection whose planes are not all mapped";
    else if (gate.e8 || up.e8 || down.e8) why = "E8M0 exponent planes (MXFP8 inputs)";
    else if (gate.rs != up.rs || gate.rs != down.rs) why = "per-expert scales on some of its projections alone";
    else if (biased) why = "expert biases";
    if (why)
      throw std::runtime_error(std::string("paged expert_group: a separately stored gate and up with ") + why +
                               " is not supported");
  }
  ReferenceGroup r;
  r.gu = {gate.payload / n_exp, gate.scales / n_exp, gate.rs};
  r.dn = {down.payload / n_exp, down.scales / n_exp, down.rs};
  if (separate) r.up = {up.payload / n_exp, up.scales / n_exp, up.rs};
  r.o = paged_group_offsets(group_experts, r.gu, separate ? &r.up : nullptr, r.dn);
  return r;
}

bool same_bytes(const PagedProjectionBytes& a, const PagedProjectionBytes& b) {
  return a.data == b.data && a.scales == b.scales && a.rs == b.rs;
}

// A model's tensors and weights, their payloads zero (the layout reads shapes, dtypes and extents alone).
struct Model {
  std::vector<std::vector<uint8_t>> bytes;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  Model() {
    views.reserve(32);
    weights.reserve(32);
  }
  int tensor(const char* name, int dtype, std::vector<int64_t> shape, size_t nbytes) {
    bytes.emplace_back(std::max<size_t>(nbytes, 1));
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = dtype;
    v.ndim = int(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) v.shape[i] = shape[i];
    v.data = bytes.back().data();
    v.nbytes = nbytes;
    views.push_back(v);
    return int(views.size()) - 1;
  }
  // An expert matrix [E, N, K] of a GGML block type or of bf16 rows, with a per-expert (or per-tensor) float32 scale.
  int experts(const char* name, int dtype, int64_t E, int64_t N, int64_t K, int64_t scales = 0, int act = 0) {
    const int span = flyx_block_values(dtype);
    const size_t row = span ? size_t(K / span) * size_t(flyx_block_bytes(dtype)) : size_t(K) * 2;
    const int t = tensor(name, dtype, {E, N, K}, size_t(E * N) * row);
    flyx_weight w{};
    w.t = &views[size_t(t)];
    if (scales) w.scale2 = &views[size_t(tensor("scale", FLYX_DT_F32, {scales}, size_t(scales) * 4))];
    w.activations = act;
    weights.push_back(w);
    return int(weights.size()) - 1;
  }
};

flyx_moe_block moe_block(int experts) {
  flyx_moe_block f{};
  f.n_experts = experts;
  f.gate_up = f.gate = f.up = f.down = -1;
  f.gate_b = f.up_b = f.down_b = -1;
  return f;
}

bool geometry_is(const PagedGroupGeometry& g, const ReferenceGroup& r) {
  return same_bytes(g.gu, r.gu) && same_bytes(g.up, r.up) && same_bytes(g.dn, r.dn) && same(g.offsets, r.o);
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

  // paged_group_geometry against describe_paged_group's computation before it was shared: the same strides and offsets
  // wherever it described a group, the same refusal (kind and words) wherever it refused one.
  {
    bool geometry_same = true, refusals_same = true;
    int refusals = 0, described = 0;
    for (int i = 0; i < 20000; ++i) {
        const int G = int(rng() % 10) - 1;
      auto shape = [&](const PagedProjectionShape* gate) {
        PagedProjectionShape p;
        p.experts = gate && rng() % 8 ? gate->experts : int(rng() % 9) - 1;
        p.rows = gate && rng() % 8 ? gate->rows : 1 + int(rng() % 4);
        const size_t n = p.experts > 0 ? size_t(p.experts) : 1;
        p.payload = rng() % 10 == 0 ? 0 : n * (1 + rng() % 5000) + (rng() % 10 == 0 ? 1 + rng() % 3 : 0);
        p.scale_plane = rng() % 3 != 0;
        p.scales = !p.scale_plane ? 0 : rng() % 10 == 0 ? 0 : n * (1 + rng() % 300) + (rng() % 10 == 0 ? 1 : 0);
        p.data = rng() % 12 != 0;
        p.e8 = rng() % 10 == 0;
        p.rs = gate && rng() % 6 ? gate->rs : rng() % 2 == 0;
        return p;
      };
      PagedProjectionShape sg = shape(nullptr);  // -1 and 0 experts too: a layer without
      if (rng() % 4) sg.experts = 1 + int(rng() % 8);
      const PagedProjectionShape su = shape(&sg), sd = shape(&sg);
      const bool separate = rng() % 2 == 0, up_mapped = rng() % 10 != 0, biased = rng() % 8 == 0;
      ReferenceGroup want;
      PagedGroupGeometry got;
      const std::string a =
          refusal([&] { want = reference_group(G, sg, separate, up_mapped, su, sd, biased); });
      const std::string b = refusal(
          [&] { got = paged_group_geometry(G, sg, separate, separate && up_mapped ? &su : nullptr, sd, biased); });
      refusals_same = refusals_same && a == b;
      if (!a.empty()) {
        ++refusals;
        continue;
      }
      ++described;
      geometry_same = geometry_same && b.empty() && got.separate == separate && geometry_is(got, want);
    }
    check(refusals_same, "paged_group_geometry refuses exactly what describe_paged_group refused, in its words");
    check(geometry_same, "paged_group_geometry describes the groups describe_paged_group described, field by field");
    check(refusals > 1000 && described > 1000, "the shapes cover both supported and refused layers");
  }

  // paged_expert_layer: a layer's groups from the model description alone.  Each projection's bytes an expert by its
  // format, then the group (and the layer's partial last group) at those strides.
  {
    // GGML NVFP4 gate|up [6, 128, 128] and down [6, 128, 64] with a float32 scale an expert: an expert's gate|up is
    // 128 x 128 / 2 payload bytes and 128 x 128 / 16 e4m3 scales, down's 128 x 64 / 2 and / 16; NVFP4 always reads a
    // per-expert scale (1 where the file has none).
    Model m;
    const int gu = m.experts("gu", FLYX_DT_GGML_NVFP4, 6, 128, 128, 6);
    const int dn = m.experts("dn", FLYX_DT_GGML_NVFP4, 6, 128, 64);
    flyx_moe_block f = moe_block(6);
    f.gate_up = gu;
    f.down = dn;
    const PagedExpertLayer l = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true);
    check(!l.separate && !l.stacked && !l.biased && l.gate_up.rows == 128 && l.down.rows == 128 &&
              l.gate_up.layout.format == flyx::cuda::ExpertLayout::nvfp4 && l.gate_up.shape.rs && l.down.shape.rs,
          "an NVFP4 gate|up layer's projections");
    for (int G : {4, 2}) {  // 6 experts in groups of 4: the last of 2
      const PagedGroupGeometry g = l.group(G);
      const size_t g0 = 0, g1 = size_t(G) * 8192, d0 = g1 + size_t(G) * 1024, d1 = d0 + size_t(G) * 4096;
      const size_t rs = (d1 + size_t(G) * 512 + 15) / 16 * 16;
      check(same_bytes(g.gu, {8192, 1024, true}) && same_bytes(g.dn, {4096, 512, true}) && g.offsets.gu_data == g0 &&
                g.offsets.gu_scales == g1 && g.offsets.dn_data == d0 && g.offsets.dn_scales == d1 &&
                g.offsets.has_rs && g.offsets.gu_rs == rs && g.offsets.dn_rs == rs + size_t(G) * 4 &&
                g.offsets.bytes == (rs + size_t(G) * 8 + 255) / 256 * 256,
            "an NVFP4 group's planes, its per-expert scales after them");
    }
  }
  {
    // Qwen4-35B-A3B UD-IQ4_XS's layer, gate and up run apart (8 of its 256 experts): 1,720,320 bytes an expert in
    // every group, the partial last one too.
    Model m;
    const int g = m.experts("gate", FLYX_DT_GGML_IQ4_XS, 8, 512, 2048);
    const int u = m.experts("up", FLYX_DT_GGML_IQ4_XS, 8, 512, 2048);
    const int d = m.experts("down", FLYX_DT_GGML_Q4_K, 8, 2048, 512);
    flyx_moe_block f = moe_block(8);
    f.gate = g;
    f.up = u;
    f.down = d;
    f.separate_gate_up = 1;
    const PagedExpertLayer l = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true);
    check(l.separate && !l.stacked && l.gate_up.weights == std::vector<int>{g} && l.up.weights == std::vector<int>{u},
          "a separate layer names its gate and its up");
    for (int G : {3, 2}) {
      const PagedGroupGeometry geo = l.group(G);
      check(same_bytes(geo.gu, {512 * 8 * 128, 512 * 8 * 8, false}) && same_bytes(geo.up, geo.gu) &&
                same_bytes(geo.dn, {2048 * 2 * 144, 2048 * 2 * 4, false}) &&
                geo.offsets.bytes == size_t(G) * 1720320 && geo.offsets.up_data == size_t(G) * (4096 * 128 + 4096 * 8),
            "Qwen4-35B-A3B's separate group from its description");
    }
    // Unpacked (packed_blocks off): every projection in bf16 rows, no scales.
    const PagedGroupGeometry rows = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, false).group(3);
    check(same_bytes(rows.gu, {512 * 2048 * 2, 0, false}) && same_bytes(rows.dn, {2048 * 512 * 2, 0, false}),
          "experts not kept as blocks take bf16 rows");
  }
  {
    // Q4_K gate|up [5, 64, 256] with a float32 scale an expert, Q8_0 down [5, 256, 32] without: the shared has_rs.
    Model m;
    const int gu = m.experts("gu", FLYX_DT_GGML_Q4_K, 5, 64, 256, 5);
    const int dn = m.experts("dn", FLYX_DT_GGML_Q8_0, 5, 256, 32);
    flyx_moe_block f = moe_block(5);
    f.gate_up = gu;
    f.down = dn;
    const PagedExpertLayer l = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true);
    const PagedGroupGeometry g = l.group(2);
    check(same_bytes(g.gu, {64 * 144, 64 * 4, true}) && same_bytes(g.dn, {256 * 32, 256 * 2, false}) &&
              g.offsets.has_rs && g.offsets.dn_rs == g.offsets.gu_rs + 8,
          "a Q4_K gate|up with per-expert scales over a Q8_0 down without");
    check(same(l.group(1).offsets, paged_group_offsets(1, g.gu, nullptr, g.dn)), "the last group of one expert");
  }
  {
    // Gate and up stored apart and stacked at load (gpt-oss's), with biases and MXFP4 blocks that take MXFP8 inputs:
    // one gate|up of every part's rows, its scales in E8M0 exponents alone (the group carries no exponent plane, as
    // describe_paged_group's never did on a stacked layer).
    Model m;
    const int g = m.experts("gate", FLYX_DT_GGML_MXFP4, 4, 32, 64, 0, FLYX_ACT_MXFP8);
    const int u = m.experts("up", FLYX_DT_GGML_MXFP4, 4, 32, 64, 0, FLYX_ACT_MXFP8);
    const int d = m.experts("down", FLYX_DT_GGML_MXFP4, 4, 64, 32, 0, FLYX_ACT_MXFP8);
    flyx_moe_block f = moe_block(4);
    f.gate = g;
    f.up = u;
    f.down = d;
    f.gate_b = f.up_b = f.down_b = 0;
    const PagedExpertLayer l = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true);
    check(l.stacked && !l.separate && l.biased && l.gate_up.rows == 64 && l.gate_up.weights == std::vector<int>{g, u} &&
              l.gate_up.shape.e8 && !l.gate_up.shape.scale_plane,
          "a stack at load: both parts' rows, exponents in place of scales");
    const PagedGroupGeometry geo = l.group(3);
    check(same_bytes(geo.gu, {64 * 2 * 16, 0, false}) && same_bytes(geo.dn, {64 * 1 * 16, 0, false}), "its strides");
    // The same projections run apart are refused: their exponent planes have no place in a separate group.
    f.separate_gate_up = 1;
    f.gate_b = f.up_b = f.down_b = -1;
    const PagedExpertLayer apart = paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true);
    check(refusal([&] { (void)apart.group(2); }) ==
              "runtime_error: paged expert_group: a separately stored gate and up with E8M0 exponent planes (MXFP8 "
              "inputs) is not supported",
          "a separate layer of MXFP8 inputs is refused");
  }
  {
    // A separate layer's refusals from its description, and what the description itself refuses.
    Model m;
    const int g = m.experts("gate", FLYX_DT_GGML_Q4_K, 4, 32, 256, 4);
    const int u = m.experts("up", FLYX_DT_GGML_Q4_K, 4, 32, 256);
    const int d = m.experts("down", FLYX_DT_GGML_Q4_K, 4, 256, 256, 4);
    const int wide = m.experts("wide", FLYX_DT_GGML_Q4_K, 4, 64, 256, 4);
    const int u4 = m.experts("up4", FLYX_DT_GGML_Q4_K, 4, 32, 256, 4);
    const int odd = m.experts("odd", FLYX_DT_I32, 4, 32, 256);
    const int q8 = m.experts("q8", FLYX_DT_GGML_Q8_0, 4, 32, 256, 4);
    const int five = m.experts("five", FLYX_DT_GGML_Q4_K, 5, 32, 256, 5);
    auto layer = [&](int gate, int up, int down, bool separate, int down_b) {
      flyx_moe_block f = moe_block(4);
      f.gate = gate;
      f.up = up;
      f.down = down;
      f.separate_gate_up = separate;
      f.down_b = down_b;
      return refusal([&] { (void)paged_expert_layer(m.weights.data(), int(m.weights.size()), f, true).group(2); });
    };
    const std::string apart = "runtime_error: paged expert_group: a separately stored gate and up with ";
    check(layer(g, u, d, true, -1) == apart + "per-expert scales on some of its projections alone is not supported",
          "per-expert scales on gate and down but not up are refused");
    check(layer(g, wide, d, true, -1) == apart + "a gate and an up of different widths is not supported",
          "a gate and an up of different widths are refused");
    check(layer(g, u4, d, true, 0) == apart + "expert biases is not supported", "a separate layer with biases");
    check(layer(g, u4, d, true, -1).empty() && layer(g, u4, d, false, -1).empty(),
          "the same projections run apart, or stacked at load, are described");
    check(layer(g, odd, d, false, -1) == "runtime_error: odd: experts stacked with another dtype, shape or scale" &&
              layer(g, q8, d, false, -1) == "runtime_error: q8: experts stacked with another dtype, shape or scale",
          "a stack of parts of different dtypes is refused as expert_mat refuses it");
    check(layer(odd, odd, d, true, -1) == "runtime_error: invalid expert row format or payload extent",
          "an expert dtype no layout takes is refused");
    check(layer(g, u4, five, true, -1) == "runtime_error: an MoE block's expert count differs from its weights'",
          "a weight of another expert count than the block's is refused");
    flyx_moe_block both = moe_block(4);
    both.gate_up = g;
    both.gate = g;
    both.up = u;
    both.down = d;
    check(refusal([&] { (void)paged_expert_layer(m.weights.data(), int(m.weights.size()), both, true); }) ==
              "runtime_error: an MoE block names its gate and up fused or apart, one way",
          "a block naming its gate and up both ways is refused");
    m.weights[size_t(u4)].scale = m.weights[size_t(u4)].t;
    check(layer(g, u4, d, true, -1) == "runtime_error: unsupported external expert block scale",
          "an external block scale is refused");
    flyx_moe_block ok = moe_block(4);
    ok.gate_up = g;
    ok.down = d;
    const PagedExpertLayer l = paged_expert_layer(m.weights.data(), int(m.weights.size()), ok, true);
    check(refusal([&] { (void)l.group(0); }) == "invalid_argument: paged expert_group: invalid group_experts",
          "a group of no experts is refused from a description too");
  }
  return flyx::test::finish("paged_group_offsets_test");
}
