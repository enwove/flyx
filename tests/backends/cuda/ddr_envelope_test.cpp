// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How many CPU threads a staging copy may take beside the GPU's DMA (backends/cuda/runtime/offload/ddr_envelope.h).
#include "backends/cuda/runtime/offload/ddr_envelope.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

using flyx::cuda::DdrEnvelope;
using flyx::cuda::DdrPoint;
using flyx::cuda::threads_beside_gpu_reads;

DdrEnvelope envelope(std::initializer_list<DdrPoint> points) {
  DdrEnvelope e;
  e.points = points;
  return e;
}

DdrPoint point(int threads, double gpu_gbps) {
  DdrPoint p;
  p.cpu_threads = threads;
  p.gpu_read = gpu_gbps * 1e9;
  return p;
}

// A server's memory channels: the GPU reads at its rate beside every count measured (an RTX PRO 6000 host, 27 threads
// of its quota), so the copies take them all.
void test_server_keeps_rate() {
  const DdrEnvelope e = envelope({point(0, 52.228), point(1, 52.233), point(2, 52.213), point(14, 52.083),
                                  point(26, 52.189), point(27, 52.184)});
  check(threads_beside_gpu_reads(e) == 27, "a GPU keeping its rate beside 27 threads lets the copies take 27");
}

// A desktop's two channels: the GPU's reads fall below 95% of their rate alone at 4 threads, so the copies take the
// counts before it, and none past it even where a later point recovers.
void test_desktop_contention() {
  const DdrEnvelope e = envelope({point(0, 26.0), point(1, 25.8), point(2, 25.0), point(4, 18.0), point(8, 25.5)});
  check(threads_beside_gpu_reads(e) == 2, "the counts before the first that slows the GPU");
  check(threads_beside_gpu_reads(e, 0.99) == 1, "a stricter keep stops earlier");
}

// No envelope, the GPU alone only, or no rate alone: nothing said, the copies keep their own rule.
void test_unknown() {
  check(threads_beside_gpu_reads(DdrEnvelope{}) == 0, "no points");
  check(threads_beside_gpu_reads(envelope({point(0, 52.0)})) == 0, "the GPU alone only");
  check(threads_beside_gpu_reads(envelope({point(0, 0.0), point(4, 50.0)})) == 0, "no rate alone");
  check(threads_beside_gpu_reads(envelope({point(0, 52.0), point(2, 30.0)})) == 0, "the first count already slows it");
}

}  // namespace

int main() {
  test_server_keeps_rate();
  test_desktop_contention();
  test_unknown();
  const auto e = envelope({point(0, 26.0), point(1, 27.0)});
  check(e.best_mapped_read(21e9) == 26e9, "only an isolated read can improve the link probe");
  check(e.best_mapped_read(28e9) == 28e9, "keep a faster link probe");
  check(DdrEnvelope{}.best_mapped_read(21e9) == 21e9, "no envelope leaves the link probe alone");
  std::printf("ddr_envelope_test: ok\n");
  return 0;
}
