// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: a drafter's launches on the sequences' own state, several sequences a launch (draft.cu), each against
// its launch a sequence.
#include <numeric>
#include <stdexcept>
#include <utility>

#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

namespace {

template <class F>
bool refused(F&& call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void seqs_line(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  g_fail += !ok;
}

struct GatherCase {
  const char* what;
  std::vector<int> rows;  // a sequence's rows (0: it has no part in the launch)
  int H;
  bool by_start;  // a context's rows: from the round's start, a round that did nothing skipped; else from the position
  bool h0;        // the hidden before each sequence's first row given (a draft step past the first), else its ring's
  bool table;     // the embeddings a bf16 table's by the rows' tokens, else float32 rows (a packed table's)
  int gap = 0;    // rows of no sequence after each sequence's
};

// mtp_gather_seqs and pair_hidden_seqs against mtp_gather and pair_hidden a sequence, byte for byte: every row of cat
// and of the paired hidden, among them the rows of no sequence and of a skipped one (as they were), from the same
// inputs; which rows either wrote; a launch of each kernel.  The sequences stand where the row before their first is
// the ring's last cell (bases 0 and kHring), its first (kHring + 1) and elsewhere.
void gather_seqs_case(const GatherCase& c, cudaStream_t cap) {
  constexpr int kVocab = 97;
  const int n = int(c.rows.size()), H = c.H, ldh = H + 3;
  seed("draft_step_seqs gather", n, H, c.by_start, c.h0, c.table, c.gap, c.rows[0]);
  std::vector<int> first(static_cast<size_t>(n));
  int R = 0;
  for (int i = 0; i < n; ++i) {
    first[size_t(i)] = R;
    R += c.rows[size_t(i)] + c.gap;
  }
  float *d_hn = up(randv(size_t(R) * ldh)), *d_h0 = up(randv(size_t(R) * ldh)), *d_emb = up(randv(size_t(R) * H));
  float *d_we = up(randv(size_t(H), 0.3)), *d_wh = up(randv(size_t(H), 0.3));
  bf16* d_E = up_bf16(randv(size_t(kVocab) * H));
  const std::vector<float> cat0 = as_f32(randv(size_t(R) * 2 * H)), out0 = as_f32(randv(size_t(R) * H));
  float* d_cat[2] = {up_plane(cat0), up_plane(cat0)};  // a launch a sequence, one launch
  float* d_out[2] = {up_plane(out0), up_plane(out0)};
  std::vector<DevParams*> P(static_cast<size_t>(n));
  std::vector<float*> ring(static_cast<size_t>(n));
  std::vector<int*> tok(static_cast<size_t>(n));
  std::vector<GatherSeq> seqs(static_cast<size_t>(n));
  std::vector<uint8_t> skipped(static_cast<size_t>(n));
  const int pos_sel = c.by_start ? kPosStart : kPosPosition;
  for (int i = 0; i < n; ++i) {
    const int base = i == 0 ? 0 : i == 1 ? kHring : i == 2 ? kHring + 1 : 9 + 37 * i;
    DevParams p{};
    p.start = c.by_start ? base : std::max(0, base - 2);
    p.position = c.by_start ? base + 1 + i % 3 : base;
    p.noop = n > 3 && i == 3;
    skipped[size_t(i)] = c.by_start && p.noop;
    P[size_t(i)] = up_plane(std::vector<DevParams>{p});
    ring[size_t(i)] = up(randv(size_t(kHring) * H));
    std::vector<int> t(static_cast<size_t>(std::max(c.rows[size_t(i)], 1)));
    for (int& x : t) x = int(rng() % kVocab);
    tok[size_t(i)] = up_plane(t);
    seqs[size_t(i)] = GatherSeq{P[size_t(i)], ring[size_t(i)], tok[size_t(i)], first[size_t(i)], c.rows[size_t(i)]};
  }
  const float offset = 1.f, eps = 1e-6f;
  const float* h0 = c.h0 ? d_h0 : nullptr;
  const bf16* E = c.table ? d_E : nullptr;
  for (int i = 0; i < n; ++i) {
    if (c.rows[size_t(i)] < 1) continue;
    const size_t at = size_t(first[size_t(i)]);
    const float* own_h0 = h0 ? h0 + at * ldh : nullptr;
    mtp_gather(P[size_t(i)], pos_sel, c.by_start, own_h0, ring[size_t(i)], d_hn + at * ldh, ldh, tok[size_t(i)], E,
               d_emb + at * H, d_we, d_wh, offset, eps, H, c.rows[size_t(i)], d_cat[0] + at * 2 * H, 0);
    pair_hidden(P[size_t(i)], pos_sel, own_h0, ring[size_t(i)], H, d_out[0] + at * H, 0);
  }
  const auto together = [&](cudaStream_t st) {
    mtp_gather_seqs(seqs.data(), n, pos_sel, c.by_start, h0, d_hn, ldh, E, d_emb, d_we, d_wh, offset, eps, H, d_cat[1],
                    st);
    pair_hidden_seqs(seqs.data(), n, pos_sel, h0, ldh, H, d_out[1], st);
  };
  together(0);
  const int launches = kernel_launches(cap, [&] { together(cap); });
  const std::vector<uint8_t> cat = down_bytes(d_cat[1], cat0.size() * 4), out = down_bytes(d_out[1], out0.size() * 4);
  // The rows written: a sequence's rows of cat but a skipped one's, its first row of the paired hidden.
  std::vector<uint8_t> wrote(2 * size_t(R)), written(2 * size_t(R), 0);
  for (int r = 0; r < R; ++r) {
    wrote[size_t(r)] = std::memcmp(cat.data() + size_t(r) * 2 * H * 4, cat0.data() + size_t(r) * 2 * H, 2 * H * 4) != 0;
    wrote[size_t(R) + r] = std::memcmp(out.data() + size_t(r) * H * 4, out0.data() + size_t(r) * H, H * 4) != 0;
  }
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < c.rows[size_t(i)]; ++r) written[size_t(first[size_t(i)] + r)] = !skipped[size_t(i)];
    if (c.rows[size_t(i)] > 0) written[size_t(R) + first[size_t(i)]] = 1;
  }
  SameBytes same;
  same.add("cat", cat, down_bytes(d_cat[0], cat0.size() * 4));
  same.add("the paired hidden", out, down_bytes(d_out[0], out0.size() * 4));
  same.add("the rows written", wrote, written);
  same.add("a launch of each kernel", {uint8_t(launches)}, {uint8_t(2)});
  same.report(std::string("mtp_gather_seqs, pair_hidden_seqs == a launch a sequence, ") + c.what + ", hidden " +
              std::to_string(H) + (c.by_start ? ", from the round's start" : ", from the position") +
              (c.h0 ? ", the hidden before given" : ", the hidden before the ring's") +
              (c.table ? ", a bf16 table" : ", float32 embeddings"));
  for (int i = 0; i < n; ++i) {
    CK(cudaFree(P[size_t(i)]));
    CK(cudaFree(ring[size_t(i)]));
    CK(cudaFree(tok[size_t(i)]));
  }
  for (float* p : {d_hn, d_h0, d_emb, d_we, d_wh, d_cat[0], d_cat[1], d_out[0], d_out[1]}) CK(cudaFree(p));
  CK(cudaFree(d_E));
}

// mtp_choose_seqs and mtp_oracle_seqs against mtp_choose and mtp_oracle a sequence over the steps of chains of
// different widths (the widest first): a step takes the sequences whose chains reach it, each from candidates of its
// own that step, with its own sampling (greedy, penalties on its reply's counts and its drafts before, the target's
// filters and noise at its position) and, every third, an oracle that gives its first two drafts and then ends.
// Every chain's tokens byte for byte after each step's choices and after its oracles; a chain's cells written and
// none past its width; a launch of each kernel a step.
void choose_seqs_chains(const std::vector<int>& widths, int k, int vocab, cudaStream_t cap) {
  constexpr int kCells = FLYX_MAX_ROWS + 2;
  const int n = int(widths.size());
  seed("draft_step_seqs choose", n, k, vocab, widths[0]);
  std::vector<DevParams*> P(static_cast<size_t>(n));
  std::vector<DevGen*> G(static_cast<size_t>(n));
  std::vector<int*> count(static_cast<size_t>(n)), cand(static_cast<size_t>(n)), oracle(static_cast<size_t>(n));
  std::vector<float*> val(static_cast<size_t>(n));
  std::vector<int*> mtok[2] = {std::vector<int*>(static_cast<size_t>(n)), std::vector<int*>(static_cast<size_t>(n))};
  std::vector<ChooseSeq> seqs(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    DevParams p{};
    p.position = 10 + 7 * i;
    p.oracle_len = i % 3 == 1 ? p.position + 3 : 0;
    P[size_t(i)] = up_plane(std::vector<DevParams>{p});
    DevGen g{};
    g.temperature = i % 4 < 2 ? 0.f : i % 4 == 2 ? 0.7f : 1.3f;
    g.top_p = i % 4 == 2 ? 0.8f : 1.f;
    g.top_k = i % 4 == 2 ? 20 : 0;
    g.presence = i % 4 == 1 || i % 4 == 2 ? 1.5f : 0.f;
    g.frequency = i % 4 == 1 ? 0.25f : 0.f;
    g.seed = 99 + uint64_t(i);
    G[size_t(i)] = up_plane(std::vector<DevGen>{g});
    std::vector<int> counts(static_cast<size_t>(vocab)), given(static_cast<size_t>(p.position + 3));
    for (int& x : counts) x = int(rng() % 3);
    for (int& x : given) x = int(rng() % uint32_t(vocab));
    count[size_t(i)] = up_plane(counts);
    oracle[size_t(i)] = up_plane(given);
    cand[size_t(i)] = dev<int>(size_t(k));
    val[size_t(i)] = dev<float>(size_t(k));
    std::vector<int> cells(kCells, -1);
    cells[0] = int(rng() % uint32_t(vocab));  // the anchor
    for (int copy : {0, 1}) mtok[copy][size_t(i)] = up_plane(cells);
    seqs[size_t(i)] = ChooseSeq{P[size_t(i)],   G[size_t(i)],      count[size_t(i)],  cand[size_t(i)],
                                val[size_t(i)], oracle[size_t(i)], mtok[1][size_t(i)]};
  }
  const auto tokens = [&](int copy) {
    std::vector<uint8_t> all;
    for (int i = 0; i < n; ++i) {
      const std::vector<uint8_t> b = down_bytes(mtok[copy][size_t(i)], kCells * sizeof(int));
      all.insert(all.end(), b.begin(), b.end());
    }
    return all;
  };
  SameBytes same;
  int launches = 0, steps = 0;
  std::vector<int> ids(static_cast<size_t>(vocab));
  for (int step = 0, m = n; step < widths[0]; ++step, ++steps) {
    while (widths[size_t(m - 1)] <= step) --m;
    for (int i = 0; i < m; ++i) {  // the step's candidates: k tokens best first, the last of every other sequence none
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      std::vector<int> c(ids.begin(), ids.begin() + k);
      if (i % 2 == 1 && k > 2) c[size_t(k - 1)] = vocab + 3;
      std::vector<float> v(static_cast<size_t>(k));
      for (int x = 0; x < k; ++x) v[size_t(x)] = 4.f - 0.25f * float(x) - 0.2f * float(rng() % 1000) / 1000.f;
      CK(cudaMemcpy(cand[size_t(i)], c.data(), size_t(k) * sizeof(int), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(val[size_t(i)], v.data(), size_t(k) * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < m; ++i)
      mtp_choose(P[size_t(i)], G[size_t(i)], count[size_t(i)], cand[size_t(i)], val[size_t(i)], k, vocab, step,
                 mtok[0][size_t(i)], 0);
    mtp_choose_seqs(seqs.data(), m, k, vocab, step, 0);
    same.add("step " + std::to_string(step) + "'s choices", tokens(1), tokens(0));
    for (int i = 0; i < m; ++i) mtp_oracle(P[size_t(i)], oracle[size_t(i)], step, mtok[0][size_t(i)], 0);
    mtp_oracle_seqs(seqs.data(), m, step, 0);
    same.add("step " + std::to_string(step) + "'s oracles", tokens(1), tokens(0));
    launches += kernel_launches(cap, [&] {
      mtp_choose_seqs(seqs.data(), m, k, vocab, step, cap);
      mtp_oracle_seqs(seqs.data(), m, step, cap);
    });
  }
  std::vector<uint8_t> wrote, written;
  for (int i = 0; i < n; ++i) {
    const std::vector<int> cells = down_i(mtok[1][size_t(i)], kCells);
    for (int x = 1; x < kCells; ++x) {
      wrote.push_back(cells[size_t(x)] >= 0);
      written.push_back(x <= widths[size_t(i)]);
    }
  }
  same.add("the cells written", wrote, written);
  same.add("a launch of each kernel a step", {uint8_t(launches)}, {uint8_t(2 * steps)});
  std::string chains;
  for (int w : widths) chains += (chains.empty() ? "" : ", ") + std::to_string(w);
  same.report("mtp_choose_seqs, mtp_oracle_seqs == a launch a sequence, chains of " + chains + " drafts, " +
              std::to_string(k) + " candidates of " + std::to_string(vocab) + " tokens");
  for (int i = 0; i < n; ++i) {
    CK(cudaFree(P[size_t(i)]));
    CK(cudaFree(G[size_t(i)]));
    CK(cudaFree(val[size_t(i)]));
    for (int* p : {count[size_t(i)], cand[size_t(i)], oracle[size_t(i)], mtok[0][size_t(i)], mtok[1][size_t(i)]})
      CK(cudaFree(p));
  }
}

// copy_ints_seqs against copy_ints a sequence, byte for byte: each sequence's ints into its cells of dst, the cells
// between as they were.
void ints_seqs_case(const std::vector<int>& counts, cudaStream_t cap) {
  constexpr int kCells = 33;  // a sequence's cells of dst: 32 ints at most and one that stays
  const int n = int(counts.size());
  seed("draft_step_seqs ints", n, counts[0]);
  const std::vector<int> dst0(size_t(n) * kCells, -7);
  int* d_dst[2] = {up_plane(dst0), up_plane(dst0)};
  std::vector<int*> src(static_cast<size_t>(n));
  std::vector<IntsSeq> seqs(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    std::vector<int> s(32);
    for (int& x : s) x = int(rng() % 100000);
    src[size_t(i)] = up_plane(s);
    copy_ints(src[size_t(i)], d_dst[0] + size_t(i) * kCells, counts[size_t(i)], 0);
    seqs[size_t(i)] = IntsSeq{src[size_t(i)], d_dst[1] + size_t(i) * kCells, counts[size_t(i)]};
  }
  copy_ints_seqs(seqs.data(), n, 0);
  const int launches = kernel_launches(cap, [&] { copy_ints_seqs(seqs.data(), n, cap); });
  const std::vector<int> got = down_i(d_dst[1], dst0.size());
  std::vector<uint8_t> wrote, written;
  for (int i = 0; i < n; ++i)
    for (int x = 0; x < kCells; ++x) {
      wrote.push_back(got[size_t(i) * kCells + x] != -7);
      written.push_back(x < counts[size_t(i)]);
    }
  SameBytes same;
  same.add("dst", down_bytes(d_dst[1], dst0.size() * sizeof(int)), down_bytes(d_dst[0], dst0.size() * sizeof(int)));
  same.add("the cells written", wrote, written);
  same.add("one launch", {uint8_t(launches)}, {uint8_t(1)});
  std::string sizes;
  for (int c : counts) sizes += (sizes.empty() ? "" : ", ") + std::to_string(c);
  same.report("copy_ints_seqs == a launch a sequence, sequences of " + sizes + " ints");
  for (int* p : src) CK(cudaFree(p));
  for (int* p : d_dst) CK(cudaFree(p));
}

// What the launches refuse (more than kRoundSeqs sequences; candidates mtp_choose does not take), what they launch
// for no sequence (nothing), and their kernels' parameters within a round graph's node.
void seqs_bounds(cudaStream_t cap) {
  constexpr int kH = 64, kVocab = 50;
  seed("draft_step_seqs bounds");
  DevParams* P = params(10);
  DevGen* G = dev<DevGen>(1);
  float *d_x = up(randv(size_t(kRoundSeqs + 1) * 2 * kH)), *d_ring = up(randv(size_t(kHring) * kH));
  float* d_w = up(randv(kH));
  int* d_i = dev<int>(size_t(kRoundSeqs + 1) * FLYX_MAX_ROWS + kVocab);
  std::vector<GatherSeq> gather;
  std::vector<ChooseSeq> choose;
  std::vector<IntsSeq> ints;
  for (int i = 0; i <= kRoundSeqs; ++i) {
    gather.push_back(GatherSeq{P, d_ring, d_i, i, 1});
    choose.push_back(ChooseSeq{P, G, d_i, d_i, d_x, d_i, d_i + kVocab + size_t(i) * FLYX_MAX_ROWS});
    ints.push_back(IntsSeq{d_i, d_i + kVocab + size_t(i) * FLYX_MAX_ROWS, 1});
  }
  const auto all = [&](int n, cudaStream_t st) {
    mtp_gather_seqs(gather.data(), n, kPosPosition, false, nullptr, nullptr, kH, nullptr, d_x, d_w, d_w, 1.f, 1e-6f, kH,
                    d_x, st);
    pair_hidden_seqs(gather.data(), n, kPosPosition, nullptr, kH, kH, d_x, st);
    mtp_choose_seqs(choose.data(), n, 4, kVocab, 0, st);
    mtp_oracle_seqs(choose.data(), n, 0, st);
    copy_ints_seqs(ints.data(), n, st);
  };
  const int more = kRoundSeqs + 1;
  const bool bounded =
      refused([&] {
        mtp_gather_seqs(gather.data(), more, kPosPosition, false, nullptr, nullptr, kH, nullptr, d_x, d_w, d_w, 1.f,
                        1e-6f, kH, d_x, 0);
      }) &&
      refused([&] { pair_hidden_seqs(gather.data(), more, kPosPosition, nullptr, kH, kH, d_x, 0); }) &&
      refused([&] { mtp_choose_seqs(choose.data(), more, 4, kVocab, 0, 0); }) &&
      refused([&] { mtp_oracle_seqs(choose.data(), more, 0, 0); }) &&
      refused([&] { copy_ints_seqs(ints.data(), more, 0); });
  seqs_line(bounded, "mtp_gather_seqs, pair_hidden_seqs, mtp_choose_seqs, mtp_oracle_seqs, copy_ints_seqs: " +
                         std::to_string(more) + " sequences refused");
  int out_of_range = 0;
  for (const auto& [k, vocab] : {std::pair{0, kVocab}, std::pair{ops::kMtpCands + 1, kVocab}, std::pair{4, 3}}) {
    try {
      mtp_choose_seqs(choose.data(), 2, k, vocab, 0, 0);
    } catch (const std::runtime_error&) {
      ++out_of_range;
    }
  }
  seqs_line(out_of_range == 3, "mtp_choose_seqs: no candidate, more than " + std::to_string(ops::kMtpCands) +
                                   " and more than the vocabulary refused, as mtp_choose's");
  seqs_line(kernel_launches(cap, [&] { all(0, cap); }) == 0, "no sequence: nothing launched");
  expect_graph_params("a draft step's launches for several sequences",
                      launched_kernels(cap, [&] { all(kRoundSeqs, cap); }));
  CK(cudaDeviceSynchronize());
  for (float* p : {d_x, d_ring, d_w}) CK(cudaFree(p));
  CK(cudaFree(d_i));
  CK(cudaFree(G));
  CK(cudaFree(P));
}

}  // namespace

// A draft step's and a context's launches on the sequences' own state, several sequences a launch (mtp_gather_seqs,
// pair_hidden_seqs, mtp_choose_seqs, mtp_oracle_seqs, copy_ints_seqs): one case a kernel, what they refuse and their
// parameters.  The shapes: test_draft_step_seqs_shapes.
void test_draft_step_seqs() {
  std::printf("a draft step's launches, several sequences a launch\n");
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  gather_seqs_case({"3 + 1 + 2 rows", {3, 1, 2}, 300, true, false, true}, cap);
  choose_seqs_chains({3, 2, 2}, ops::kMtpCands, 500, cap);
  ints_seqs_case({1, 5, 32}, cap);
  seqs_bounds(cap);
  CK(cudaStreamDestroy(cap));
}

// The shapes of those launches.  The gather and the paired hidden: 1, 2, 3 and kRoundSeqs sequences of a row (a draft
// step's: from the position, the hidden before from the ring at the first step and given after it) and of 1 to 16
// rows (a context's: from the round's start, a round that did nothing skipped), a sequence of no rows, rows of no
// sequence between; the embeddings from a bf16 table and given as float32 rows; hidden widths below a block's threads,
// at the most a thread keeps in registers (5120) and past it.  The choices: chains of 1 to kRoundSeqs sequences whose
// widths differ (a step's sequences fewer and fewer, every one of kRoundSeqs at the first), the model tests'
// vocabulary and one of fewer tokens than kMtpCands.  The copies: 0 to 32 ints, kRoundSeqs sequences.
void test_draft_step_seqs_shapes() {
  std::printf("a draft step's launches, several sequences a launch: the shapes\n");
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  const std::vector<std::pair<const char*, std::vector<int>>> steps = {
      {"1 sequence of a row", {1}},
      {"2 sequences of a row", {1, 1}},
      {"3 sequences of a row", {1, 1, 1}},
      {"16 sequences of a row", std::vector<int>(kRoundSeqs, 1)},
  };
  for (const auto& [what, rows] : steps)
    for (const bool h0 : {false, true})
      for (const bool table : {true, false}) gather_seqs_case({what, rows, 300, false, h0, table}, cap);
  const std::vector<std::pair<const char*, std::vector<int>>> contexts = {
      {"one row", {1}},
      {"8 + 3 rows", {8, 3}},
      {"3 + 8 + 1 + 4 rows", {3, 8, 1, 4}},
      {"16 rows of one sequence", {16}},
      {"16 sequences of a row", std::vector<int>(kRoundSeqs, 1)},
      {"16 + 16 + 16 + 16 rows", {16, 16, 16, 16}},
      {"2 + 0 + 5 + 1 rows", {2, 0, 5, 1}},
  };
  for (const auto& [what, rows] : contexts)
    for (const bool table : {true, false}) gather_seqs_case({what, rows, 300, true, false, table}, cap);
  gather_seqs_case({"3 + 8 + 1 + 4 rows, 2 rows of none after each", {3, 8, 1, 4}, 300, true, false, true, 2}, cap);
  gather_seqs_case({"4 sequences of a row, a row of none after each", {1, 1, 1, 1}, 300, false, true, false, 1}, cap);
  for (const int H : {48, 5120, 5200}) {
    gather_seqs_case({"3 sequences of a row", {1, 1, 1}, H, false, true, true}, cap);
    gather_seqs_case({"3 + 8 + 1 + 4 rows", {3, 8, 1, 4}, H, true, false, false}, cap);
  }
  choose_seqs_chains({5}, ops::kMtpCands, 500, cap);
  choose_seqs_chains({7, 3}, ops::kMtpCands, 500, cap);
  choose_seqs_chains({7, 3, 1}, ops::kMtpCands, 500, cap);
  std::vector<int> widths;
  for (int i = 0; i < kRoundSeqs; ++i) widths.push_back(std::max(1, FLYX_MAX_ROWS - 1 - i));
  choose_seqs_chains(widths, ops::kMtpCands, 500, cap);
  choose_seqs_chains(std::vector<int>(kRoundSeqs, 4), 3, 3, cap);
  ints_seqs_case({0, 1, 31, 32}, cap);
  ints_seqs_case(std::vector<int>(kRoundSeqs, 1), cap);
  CK(cudaStreamDestroy(cap));
}

}  // namespace flyx::optest
