// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's wide residual (HC READ and WRITE) against ops/hc/ref.h: hc_read with and without its side read,
// hc_write, and hc_write_read against the two.
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

void check_that(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  g_fail += !ok;
}

// The bytes of n values at p on the device.
template <class T>
std::vector<unsigned char> bytes_of(const T* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<unsigned char> b(n * sizeof(T));
  CK(cuda_copy(b.data(), p, b.size(), cudaMemcpyDeviceToHost));
  return b;
}

// What a producer staged for the next GEMM of `rows` rows of K values, where split_out puts them: the 8-bit rows (a
// round's with its sums), or the bf16 parts (three planes up to 16 rows, the high parts beyond).
std::vector<unsigned char> staged_bytes(int rows, int K, bool q8) {
  const Out o = split_out(TL, rows, K, q8);
  const size_t n = size_t(rows) * K;
  std::vector<unsigned char> all;
  auto add = [&](const auto* p, size_t count) {
    if (!p) return;
    const auto b = bytes_of(p, count);
    all.insert(all.end(), b.begin(), b.end());
  };
  if (q8) {
    add(o.q8, n);
    add(o.q8_d, n / 32);
    add(o.q8_sums, n / 16);
  } else {
    add(o.hi, n);
    add(o.mid, n);
    add(o.lo, n);
    add(o.f32, n);
  }
  return all;
}

void poison(float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  CK(cudaMemset(p, 0x5a, n * sizeof(float)));
}

void copy_on_device(float* dst, const float* src, size_t n) {
  CK(cuda_copy(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice));
}

// Every value as the device holds it (float32), so the reference reads the kernels' inputs.
void as_float(Vec& v) {
  for (double& e : v) e = double(float(e));
}

std::string at(const char* what, int D, int rows, int S = 3) {
  return std::string(what) + " (D " + std::to_string(D) + ", " + std::to_string(rows) + " rows" +
         (S == 3 ? "" : ", " + std::to_string(S) + " streams") + ")";
}

// S streams of D values a row, `rows` rows.
void hc_read_write_case(int D, int rows, int S) {
  if (S == 3) seed("hc_read_write", D, rows);
  else seed("hc_read_write", D, rows, S);
  const size_t W = size_t(S) * D, n_wide = size_t(rows) * W, n_x = size_t(rows) * D;
  Vec X = randv(n_wide), x = randv(n_x), w_read = randv(S, 0.7), w_side = randv(S, 0.7), w_write = randv(S, 0.7),
      retain = randv(S, 0.6), norm_w = randv(D, 0.2), side_norm_w = randv(D, 0.2);
  for (double& e : side_norm_w) e += 1.0;  // the side norm's weights whole (offset 0), the read's zero-centred
  for (Vec* v : {&X, &x, &w_read, &w_side, &w_write, &retain, &norm_w, &side_norm_w}) as_float(*v);
  const double eps = 1e-5;

  // float64: the read (normed, zero-centred), the same without a norm, the side read, the write, then the read
  Vec want_read(n_x), want_raw(n_x), want_side(n_x), wide_written = X, want_write_read(n_x);
  for (int r = 0; r < rows; ++r) {
    const double* Xr = &X[size_t(r) * W];
    ops::hc_read_row(Xr, w_read.data(), S, D, norm_w.data(), 1.0, eps, &want_read[size_t(r) * D]);
    ops::hc_read_row(Xr, w_read.data(), S, D, nullptr, 0.0, 0.0, &want_raw[size_t(r) * D]);
    ops::hc_read_row(Xr, w_side.data(), S, D, side_norm_w.data(), 0.0, eps, &want_side[size_t(r) * D]);
    ops::hc_write_row(&wide_written[size_t(r) * W], retain.data(), w_write.data(), &x[size_t(r) * D], S, D);
    ops::hc_read_row(&wide_written[size_t(r) * W], w_read.data(), S, D, norm_w.data(), 1.0, eps,
                     &want_write_read[size_t(r) * D]);
  }

  float *dX = up(X), *dx = up(x), *dwr = up(w_read), *dws = up(w_side), *dww = up(w_write), *drt = up(retain),
        *dnw = up(norm_w), *dsnw = up(side_norm_w);
  float *wide = dev<float>(n_wide), *wide2 = dev<float>(n_wide), *y = dev<float>(n_x), *y2 = dev<float>(n_x),
        *side = dev<float>(n_x), *side2 = dev<float>(n_x), *xo = dev<float>(n_x);
  const float off = 1.f, e = float(eps);
  const HcRead read{dwr, dnw, off, e, y, D};
  const HcRead side_read{dws, dsnw, 0.f, e, side, D};

  // the reads and the write against float64
  hc_read(dX, rows, S, D, read, nullptr, TL);
  const Vec got_read = down(y, n_x);
  expect(at("hc_read", D, rows, S), got_read, want_read, 1e-5);
  const auto read_bits = bytes_of(y, n_x);
  hc_read(dX, rows, S, D, HcRead{dwr, nullptr, 0.f, 0.f, y2, D}, nullptr, TL);
  expect(at("hc_read without a norm", D, rows, S), down(y2, n_x), want_raw, 1e-6);
  hc_read(dX, rows, S, D, HcRead{dws, dsnw, 0.f, e, side2, D}, nullptr, TL);
  const auto side_bits = bytes_of(side2, n_x);
  expect(at("hc_read (the side read's weights)", D, rows, S), down(side2, n_x), want_side, 1e-5);
  copy_on_device(wide, dX, n_wide);
  hc_write(wide, dx, D, dww, drt, rows, S, D, 0);
  expect(at("hc_write", D, rows, S), down(wide, n_wide), wide_written, 1e-6);
  const auto written_bits = bytes_of(wide, n_wide);

  // a read with its side read: the bits of the two reads
  poison(y, n_x);
  poison(side, n_x);
  hc_read(dX, rows, S, D, read, &side_read, TL);
  check_that(bytes_of(y, n_x) == read_bits && bytes_of(side, n_x) == side_bits,
             at("hc_read with side: the bits of two reads", D, rows, S));

  // hc_write_read: the bits of hc_write, then hc_read (with and without the side read)
  for (const bool with_side : {false, true}) {
    copy_on_device(wide, dX, n_wide);
    poison(y2, n_x);
    poison(side2, n_x);
    hc_write(wide, dx, D, dww, drt, rows, S, D, 0);
    const HcRead side2_read{dws, dsnw, 0.f, e, side2, D};
    hc_read(wide, rows, S, D, HcRead{dwr, dnw, off, e, y2, D}, with_side ? &side2_read : nullptr, TL);
    copy_on_device(wide2, dX, n_wide);
    poison(y, n_x);
    poison(side, n_x);
    hc_write_read(wide2, dx, D, dww, drt, rows, S, D, read, with_side ? &side_read : nullptr, TL);
    const auto fused_wide = bytes_of(wide2, n_wide);
    const bool same = fused_wide == bytes_of(wide, n_wide) && fused_wide == written_bits &&
                      bytes_of(y, n_x) == bytes_of(y2, n_x) &&
                      (!with_side || bytes_of(side, n_x) == bytes_of(side2, n_x));
    check_that(same, at(with_side ? "hc_write_read with side: hc_write + hc_read's bits"
                                  : "hc_write_read: hc_write + hc_read's bits",
                        D, rows));
  }
  expect(at("hc_write_read", D, rows, S), down(y, n_x), want_write_read, 1e-5);
  const auto write_read_bits = bytes_of(y, n_x);
  {  // x and the read's rows the same (a layer's b.x): the same bits
    copy_on_device(wide2, dX, n_wide);
    copy_on_device(xo, dx, n_x);
    hc_write_read(wide2, xo, D, dww, drt, rows, S, D, HcRead{dwr, dnw, off, e, xo, D}, nullptr, TL);
    check_that(bytes_of(xo, n_x) == write_read_bits && bytes_of(wide2, n_wide) == written_bits,
               at("hc_write_read, x its own rows: the same bits", D, rows, S));
  }

  // a row's bits whatever the rows: the last row alone
  if (rows > 1) {
    const size_t last_w = size_t(rows - 1) * W, last_x = size_t(rows - 1) * D;
    poison(y2, n_x);
    poison(side2, n_x);
    const HcRead side_alone{dws, dsnw, 0.f, e, side2, D};
    hc_read(dX + last_w, 1, S, D, HcRead{dwr, dnw, off, e, y2, D}, &side_alone, TL);
    hc_read(dX, rows, S, D, read, &side_read, TL);
    const auto full_y = bytes_of(y, n_x), full_side = bytes_of(side, n_x), one_y = bytes_of(y2, size_t(D)),
               one_side = bytes_of(side2, size_t(D));
    const bool read_same = std::equal(one_y.begin(), one_y.end(), full_y.begin() + last_x * sizeof(float)) &&
                           std::equal(one_side.begin(), one_side.end(), full_side.begin() + last_x * sizeof(float));
    copy_on_device(wide2, dX, n_wide);
    hc_write_read(wide2 + last_w, dx + last_x, D, dww, drt, 1, S, D, HcRead{dwr, dnw, off, e, y2, D}, nullptr, TL);
    const auto one_wr = bytes_of(y2, size_t(D)), one_wide = bytes_of(wide2 + last_w, W);
    const bool write_read_same =
        std::equal(one_wr.begin(), one_wr.end(), write_read_bits.begin() + last_x * sizeof(float)) &&
        std::equal(one_wide.begin(), one_wide.end(), written_bits.begin() + last_w * sizeof(float));
    check_that(read_same && write_read_same, at("the last row alone: its bits among the rows", D, rows, S));
  }

  // staged for the next GEMM (8 bits, or the bf16 parts): the read's rows staged, its out rows the same
  std::vector<unsigned char> staged_read[2];
  for (const bool q8 : {false, true}) {
    if (q8 && D % 32) continue;
    // the staging of the rows y alone: a read of one stream of weight 1 without a norm
    float* one = up(Vec{1.0});
    poison_staged(rows, D, q8);
    hc_read(dX, rows, S, D, HcRead{dwr, dnw, off, e, y, D, true, q8}, nullptr, TL);
    const auto staged = staged_bytes(rows, D, q8);
    staged_read[q8] = staged;
    const bool out_same = bytes_of(y, n_x) == read_bits;
    poison_staged(rows, D, q8);
    hc_read(y, rows, 1, D, HcRead{one, nullptr, 0.f, 0.f, y2, D, true, q8}, nullptr, TL);
    const bool staged_same = staged_bytes(rows, D, q8) == staged && bytes_of(y2, n_x) == read_bits;
    // hc_write_read's staging: hc_write + hc_read's
    copy_on_device(wide, dX, n_wide);
    hc_write(wide, dx, D, dww, drt, rows, S, D, 0);
    poison_staged(rows, D, q8);
    hc_read(wide, rows, S, D, HcRead{dwr, dnw, off, e, y2, D, true, q8}, &side_read, TL);
    const auto staged_wr = staged_bytes(rows, D, q8);
    copy_on_device(wide2, dX, n_wide);
    poison_staged(rows, D, q8);
    hc_write_read(wide2, dx, D, dww, drt, rows, S, D, HcRead{dwr, dnw, off, e, y, D, true, q8}, &side_read, TL);
    const bool staged_wr_same = staged_bytes(rows, D, q8) == staged_wr && bytes_of(y, n_x) == bytes_of(y2, n_x);
    check_that(out_same && staged_same && staged_wr_same,
               at(q8 ? "staged in 8 bits: the rows' own staging, hc_write_read's the two's"
                     : "staged as bf16 parts: the rows' own staging, hc_write_read's the two's",
                  D, rows));
    CK(cudaFree(one));
  }

  // in per-row INT8 (i8_row): i8_row_quant_f32's bytes of the float32 rows, a row of zeros among them, with the float32
  // rows written or not, beside a side read, and hc_write_read's
  const Scratch& sc = *TL.scratch;
  if (D % 4 == 0 && sc.row_scale && gemm_i8_row_tma_supported()) {
    auto i8_bytes = [&] {
      auto b = bytes_of(sc.q8, n_x);
      const auto s = bytes_of(sc.row_scale, size_t(rows));
      b.insert(b.end(), s.begin(), s.end());
      return b;
    };
    auto poison_i8 = [&] {
      CK(cudaDeviceSynchronize());
      CK(cudaMemset(sc.q8, 0x5a, n_x));
      CK(cudaMemset(sc.row_scale, 0x5a, size_t(rows) * sizeof(float)));
    };
    float* zeroed = dev<float>(n_wide);
    copy_on_device(zeroed, dX, n_wide);
    CK(cudaMemset(zeroed + size_t(rows / 2) * W, 0, W * sizeof(float)));
    auto row_read = [&](float* out) {
      HcRead h{dwr, dnw, off, e, out, D};
      h.i8_row = true;
      return h;
    };
    bool same = true;
    for (const bool write : {false, true}) {
      copy_on_device(wide, zeroed, n_wide);
      if (write) hc_write(wide, dx, D, dww, drt, rows, S, D, 0);
      const HcRead side2_read{dws, dsnw, 0.f, e, side2, D};
      hc_read(wide, rows, S, D, HcRead{dwr, dnw, off, e, y2, D}, &side2_read, TL);
      const auto rows_f32 = bytes_of(y2, n_x);
      const auto side_f32 = bytes_of(side2, n_x);
      const auto wide_f32 = bytes_of(wide, n_wide);
      poison_i8();
      same = same && i8_row_quant_f32(y2, rows, D, sc.q8, sc.row_scale, 0);
      const auto want = i8_bytes();
      for (const bool with_out : {true, false})
        for (const bool with_side : {false, true}) {
          const HcRead h = row_read(with_out ? y : nullptr);
          const HcRead* s = with_side ? &side_read : nullptr;
          // As in a layer-major pass, the main output may overwrite the WRITE's input.
          if (write) copy_on_device(y, dx, n_x);
          else poison(y, n_x);
          poison(side, n_x);
          same = same && hc_read_i8_row_takes(wide2, write ? y : nullptr, D, D, h, s, TL);
          copy_on_device(wide2, zeroed, n_wide);
          poison_i8();
          if (write) hc_write_read(wide2, y, D, dww, drt, rows, S, D, h, s, TL);
          else hc_read(wide2, rows, S, D, h, s, TL);
          same = same && i8_bytes() == want && (!with_out || bytes_of(y, n_x) == rows_f32) &&
                 (!with_side || bytes_of(side, n_x) == side_f32) && bytes_of(wide2, n_wide) == wide_f32;
        }
    }
    check_that(same, at("in per-row INT8: i8_row_quant_f32's codes and scales", D, rows, S));
    CK(cudaFree(zeroed));
  }

  // one stream of weight 1: rmsnorm's bits, and rmsnorm_split's staged rows
  {
    float* one = up(Vec{1.0});
    rmsnorm(dx, D, dnw, off, e, y2, D, rows, D, 0);
    hc_read(dx, rows, 1, D, HcRead{one, dnw, off, e, y, D}, nullptr, TL);
    bool same = bytes_of(y, n_x) == bytes_of(y2, n_x);
    for (const bool q8 : {false, true}) {
      if (q8 && D % 32) continue;
      poison_staged(rows, D, q8);
      rmsnorm_split(dx, D, dnw, off, e, rows, D, TL, q8);
      const auto split = staged_bytes(rows, D, q8);
      poison_staged(rows, D, q8);
      hc_read(dx, rows, 1, D, HcRead{one, dnw, off, e, y, D, true, q8}, nullptr, TL);
      same = same && staged_bytes(rows, D, q8) == split;
    }
    check_that(same, at("one stream of weight 1: rmsnorm's and rmsnorm_split's bits", D, rows, S));
    CK(cudaFree(one));
  }

  // programmatic dependent launches (a chain of reads and writes on the streams and x): the same bits
  {
    KernelOptions pdl_opt = *TL.opt;
    pdl_opt.pdl = true;
    Launch PL = TL;
    PL.opt = &pdl_opt;
    auto chain = [&](const Launch& L) {
      copy_on_device(wide, dX, n_wide);
      hc_read(wide, rows, S, D, HcRead{dwr, dnw, off, e, xo, D}, nullptr, L);
      hc_write(wide, xo, D, dww, drt, rows, S, D, L.st, &L);
      hc_read(wide, rows, S, D, HcRead{dws, nullptr, 0.f, 0.f, xo, D}, nullptr, L);
      hc_write_read(wide, xo, D, dww, drt, rows, S, D, HcRead{dwr, dnw, off, e, xo, D}, &side_read, L);
      hc_write_read(wide, xo, D, dww, drt, rows, S, D, HcRead{dwr, nullptr, 0.f, 0.f, xo, D}, nullptr, L);
      auto out = bytes_of(xo, n_x);
      const auto w = bytes_of(wide, n_wide), s = bytes_of(side, n_x);
      out.insert(out.end(), w.begin(), w.end());
      out.insert(out.end(), s.begin(), s.end());
      return out;
    };
    check_that(chain(PL) == chain(TL), at("a chain launched as dependents: the same bits", D, rows, S));
  }

  // a staged read beside a side read (a mixer's READ and its layer's side rows)
  for (const bool q8 : {false, true}) {
    if (q8 && D % 32) continue;
    poison(y, n_x);
    poison(side, n_x);
    poison_staged(rows, D, q8);
    hc_read(dX, rows, S, D, HcRead{dwr, dnw, off, e, y, D, true, q8}, &side_read, TL);
    check_that(staged_bytes(rows, D, q8) == staged_read[q8] && bytes_of(y, n_x) == read_bits &&
                   bytes_of(side, n_x) == side_bits,
               at(q8 ? "staged in 8 bits beside a side read: the same bits"
                     : "staged beside a side read: the same bits",
                  D, rows, S));
  }

  for (float* p : {dX, dx, dwr, dws, dww, drt, dnw, dsnw, wide, wide2, y, y2, side, side2, xo}) CK(cudaFree(p));
}

// The widths and rows the kernels of fours do not take are refused.
void hc_read_write_refusals() {
  constexpr int D = 9216;
  float* rows = dev<float>(size_t(3) * D + 1);
  auto refused = [](auto launch) {
    try {
      launch();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  auto read = [&](float* wide, float* out, int n) {
    hc_read(wide, 1, 1, n, HcRead{rows, rows, 1.f, 1e-5f, out, n}, nullptr, TL);
  };
  check_that(refused([&] { read(rows, rows, D); }), "hc_read refuses a row of more than 8192 values");
  check_that(refused([&] { read(rows, rows, 777); }), "hc_read refuses hidden % 4");
  check_that(refused([&] { read(rows + 1, rows, 64); }), "hc_read refuses streams off 16 bytes");
  check_that(refused([&] { read(rows, rows + 1, 64); }), "hc_read refuses out off 16 bytes");
  check_that(refused([&] { hc_write(rows, rows, 777, rows, rows, 1, 1, 777, 0); }), "hc_write refuses hidden % 4");
  check_that(refused([&] { hc_write(rows, rows + 1, 64, rows, rows, 1, 1, 64, 0); }),
             "hc_write refuses x off 16 bytes");
  const HcRead plain{rows, nullptr, 0.f, 0.f, rows, 64};
  check_that(refused([&] { hc_write_read(rows, rows + 1, 64, rows, rows, 1, 1, 64, plain, nullptr, TL); }),
             "hc_write_read refuses x off 16 bytes");
  CK(cudaFree(rows));
}

}  // namespace

void test_hc_read_write() {
  std::printf("hc_read_write\n");
  for (const int D : {3072, 5632})
    for (const int rows : {1, 4, 16, 37, 300}) hc_read_write_case(D, rows, 3);
  // other numbers of streams, and the widths at which a thread holds more values or its last ones lie past the row's
  // end
  for (const auto [D, S] : {std::pair{3072, 1}, {3072, 8}, {4096, 4}, {6144, 2}, {8192, 5}, {1036, 7}})
    for (const int rows : {1, 5}) hc_read_write_case(D, rows, S);
  hc_read_write_refusals();
}

}  // namespace flyx::optest
