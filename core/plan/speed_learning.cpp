// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the rates learn from measured windows while the engine runs.
#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <utility>

#include "core/plan/hardware_speeds.h"

namespace flyx::plan {
namespace {

constexpr double kOnlineEwmaAlpha = 0.20;

double safe_rate(double bytes_or_flops, double ms) {
  if (!(bytes_or_flops > 0.0) || !(ms > 1e-6) || !std::isfinite(bytes_or_flops) || !std::isfinite(ms)) return 0.0;
  return bytes_or_flops / ms;
}

double blend_rate(double cur, double obs, double alpha) {
  if (!(obs > kMinRate) || !std::isfinite(obs)) return cur;
  if (!(cur > kMinRate) || !std::isfinite(cur)) return obs;
  // Robust Huber-bounded log-space update (P4): normal observations track with exact exponential step `alpha`,
  // while extreme single-step OS/WDDM outliers (>3x or <0.33x) have their per-sample step capped at +/-0.35 log-units
  // (~42% max shift per sample) so transient spikes cannot corrupt the speed table.
  const double log_ratio = std::log(obs / cur);
  constexpr double kHuberDelta = 0.65;
  const double huber_err =
      (std::fabs(log_ratio) <= kHuberDelta) ? log_ratio : std::copysign(kHuberDelta, log_ratio);
  const double step = std::clamp(alpha * huber_err, -0.35, 0.35);
  return std::max(cur * std::exp(step), kMinRate);
}

// Solves the n x n system a x = b in place (Gaussian elimination, partial pivoting).  False when a pivot vanishes.
template <size_t N>
bool solve_dense(std::array<std::array<double, N>, N> a, std::array<double, N> b, std::array<double, N>* x) {
  for (size_t c = 0; c < N; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < N; ++r)
      if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
    if (!(std::fabs(a[piv][c]) > 1e-300)) return false;
    std::swap(a[c], a[piv]);
    std::swap(b[c], b[piv]);
    for (size_t r = c + 1; r < N; ++r) {
      const double f = a[r][c] / a[c][c];
      if (f == 0.0) continue;
      for (size_t k = c; k < N; ++k) a[r][k] -= f * a[c][k];
      b[r] -= f * b[c];
    }
  }
  for (size_t c = N; c-- > 0;) {
    double s = b[c];
    for (size_t k = c + 1; k < N; ++k) s -= a[c][k] * (*x)[k];
    (*x)[c] = s / a[c][c];
    if (!std::isfinite((*x)[c])) return false;
  }
  return true;
}

// One decode round's terms: the rates' bytes in GB (coefficients in ms per GB), then the constant.
constexpr double kBytesPerGb = 1.0e9;

// The prior coefficient of a rate: ms per GB at that rate (0 when it has none, so its ridge pulls to "free").
double prior_coefficient(double rate_bytes_per_ms) {
  return (rate_bytes_per_ms > kMinRate && std::isfinite(rate_bytes_per_ms)) ? kBytesPerGb / rate_bytes_per_ms : 0.0;
}

}  // namespace

DecodeRoundRegression::Fit DecodeRoundRegression::observe(const std::array<double, kRates>& bytes, double ms,
                                                          const std::array<double, kRates>& prior_rates) {
  bool ok = ms > 0.0 && std::isfinite(ms);
  for (double b : bytes) ok = ok && b >= 0.0 && std::isfinite(b);
  if (!ok) return fit(prior_rates);
  std::array<double, kTerms> x{};
  for (int j = 0; j < kRates; ++j) x[size_t(j)] = bytes[size_t(j)] / kBytesPerGb;
  x[kRates] = 1.0;

  // Huber on the relative residual against the fit so far: a round far off it (a stall, a preemption) still counts,
  // with a weight that keeps its pull bounded.
  double w = 1.0;
  if (n_eff_ >= kMinSamples) {
    const Fit cur = fit(prior_rates);
    double pred = cur.intercept_ms;
    for (int j = 0; j < kRates; ++j) {
      const double r = cur.rate_bytes_per_ms[size_t(j)];
      if (r > 0.0) pred += bytes[size_t(j)] / r;
    }
    if (pred > 0.0 && std::isfinite(pred)) {
      const double rel = std::fabs(ms - pred) / pred;
      if (rel > kHuberRel) w = kHuberRel / rel;
    }
  }
  const double keep = 1.0 - 1.0 / kWindow;
  for (size_t j = 0; j < size_t(kTerms); ++j) {
    for (size_t k = 0; k < size_t(kTerms); ++k) sxx_[j][k] = keep * sxx_[j][k] + w * x[j] * x[k];
    sxy_[j] = keep * sxy_[j] + w * x[j] * ms;
  }
  n_eff_ = keep * n_eff_ + w;
  return fit(prior_rates);
}

DecodeRoundRegression::Fit DecodeRoundRegression::fit(const std::array<double, kRates>& prior_rates) const {
  Fit out;
  out.n_eff = n_eff_;
  constexpr size_t T = size_t(kTerms);
  constexpr size_t kConst = size_t(kRates);
  std::array<double, T> theta0{};
  for (size_t j = 0; j < size_t(kRates); ++j) theta0[j] = prior_coefficient(prior_rates[j]);
  // A rate's feature is present once its mean square is above a byte's: a term never seen is held at its prior.
  std::array<bool, T> present{};
  std::array<double, T> mean_sq{};
  for (size_t j = 0; j < T; ++j) {
    mean_sq[j] = n_eff_ > 0.0 ? sxx_[j][j] / n_eff_ : 0.0;
    present[j] = j == kConst ? n_eff_ > 0.0 : mean_sq[j] > 1.0e-18;
  }

  // Ridge to the priors: (S + L) theta = s + L theta0, L kRidgeWeight samples of each term's mean square (the
  // constant's: of 1, pulled to 0).  Equilibrated to a unit diagonal before the solve.
  std::array<std::array<double, T>, T> a{};
  std::array<double, T> b{};
  for (size_t j = 0; j < T; ++j) {
    if (!present[j]) {
      a[j][j] = 1.0;
      b[j] = theta0[j];
      continue;
    }
    for (size_t k = 0; k < T; ++k)
      if (present[k]) a[j][k] = sxx_[j][k];
    const double ridge = kRidgeWeight * mean_sq[j];  // the constant's mean square is 1
    a[j][j] += ridge;
    b[j] = sxy_[j] + ridge * theta0[j];
  }
  std::array<double, T> d{};
  for (size_t j = 0; j < T; ++j) d[j] = std::sqrt(a[j][j]);
  for (size_t j = 0; j < T; ++j) {
    for (size_t k = 0; k < T; ++k) a[j][k] /= d[j] * d[k];
    b[j] /= d[j];
  }
  std::array<double, T> theta{};
  if (!solve_dense(a, b, &theta)) return out;  // nothing identified
  for (size_t j = 0; j < T; ++j) theta[j] /= d[j];
  out.intercept_ms = theta[kConst];
  for (size_t j = 0; j < size_t(kRates); ++j) {
    out.rate_bytes_per_ms[j] = (theta[j] > 0.0 && std::isfinite(theta[j])) ? kBytesPerGb / theta[j] : 0.0;
  }
  if (n_eff_ < kMinSamples) return out;

  // Identification: each present rate's standardized partial variance given the other present terms and the constant
  // (1 / the diagonal of the inverse standardized Gram matrix).  Its root is the rate's own coefficient of variation:
  // what of its feature no other term explains.
  for (size_t j = 0; j < size_t(kRates); ++j) {
    if (!present[j]) continue;
    std::array<std::array<double, T>, T> g{};
    std::array<double, T> e{};
    for (size_t r = 0; r < T; ++r) {
      for (size_t c = 0; c < T; ++c) {
        if (r == c) {
          g[r][c] = 1.0 + 1.0e-12;
        } else if (present[r] && present[c]) {
          g[r][c] = (sxx_[r][c] / n_eff_) / std::sqrt(mean_sq[r] * mean_sq[c]);  // the constant's mean square is 1
        }
      }
    }
    e[j] = 1.0;
    std::array<double, T> col{};
    if (!solve_dense(g, e, &col) || !(col[j] > 0.0)) continue;
    const double cv = std::sqrt(std::max(0.0, 1.0 / col[j] - 1.0e-12));
    out.partial_cv[j] = cv;
    out.identified[j] = cv >= kMinPartialCv && out.rate_bytes_per_ms[j] > 0.0;
  }
  return out;
}

double HardwareSpeeds::param_value(SpeedParam p) const {
  switch (p) {
    case SpeedParam::hbm: return gpu_hbm_bytes_per_ms;
    case SpeedParam::pcie_h2d: return pcie_h2d_bytes_per_ms;
    case SpeedParam::pcie_d2h: return pcie_d2h_bytes_per_ms;
    case SpeedParam::host_read: return host_read_bytes_per_ms;
    case SpeedParam::stage: return stage_bytes_per_ms;
    case SpeedParam::cpu_cold: return cpu_cold_bytes_per_ms;
    case SpeedParam::gpu_compute: return gpu_compute_flops_per_ms;
    case SpeedParam::count: break;
  }
  return 0.0;
}

double HardwareSpeeds::param_anchor(SpeedParam p) const {
  const double a = param_stamps[size_t(p)].anchor;
  return a > 0.0 ? a : param_value(p);
}

void HardwareSpeeds::stamp_probe(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  s.source = ParamProvenance::kProbe;
  s.anchor = param_value(p);
}

void HardwareSpeeds::stamp_prior(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  s.source = ParamProvenance::kPrior;
  s.anchor = param_value(p);
}

void HardwareSpeeds::stamp_observed(SpeedParam p) {
  ParamStamp& s = param_stamps[size_t(p)];
  if (!(s.anchor > 0.0)) s.anchor = param_value(p);  // a rate never stamped keeps its first value as its centre
  s.source = ParamProvenance::kObserved;
}

namespace {

constexpr int kWideCalibrationRows = 512;  // a pass this wide rescales the GEMM curve; a narrower one refines an anchor
// The most of a compute window held at current rates (attention at its rate, memory-bound bytes at HBM, in-place reads
// at theirs) when GEMM is fitted from the rest.  Past it the held parts' own errors would dominate: GEMM and attention
// are not separable from that window, and it fits neither.
constexpr double kMaxHeldShare = 0.25;
constexpr double kVersionDrift = 0.15;
constexpr size_t kMaxGemmAnchors = 16;
constexpr double kFirstWideAlpha = 0.55;  // the first wide pass's weight against the seed
constexpr uint64_t kMinReadBytes = 1ull << 20;  // the least a copy or in-place reads tell a rate from

bool rate_drifted(double cur, double anchor) {
  return cur > 0.0 && anchor > 0.0 && std::abs(cur - anchor) / anchor >= kVersionDrift;
}

// The price `rows` had when plans were last versioned: kept the first time each anchor width is seen.
void note_version_price(std::vector<ComputeAnchor>* snap, int rows, double flops_per_ms) {
  for (const auto& s : *snap) {
    if (s.rows == rows) return;
  }
  snap->push_back({rows, flops_per_ms});
}

bool anchors_drifted(const std::vector<ComputeAnchor>& cur, const std::vector<ComputeAnchor>& snap) {
  for (const auto& a : cur) {
    for (const auto& s : snap) {
      if (s.rows == a.rows && rate_drifted(a.flops_per_ms, s.flops_per_ms)) return true;
    }
  }
  return false;
}

// The rates that plans are versioned by, each with its value at the last version bump.
constexpr struct {
  double HardwareSpeeds::*rate;
  double HardwareSpeeds::*anchor;
} kVersioned[] = {{&HardwareSpeeds::pcie_h2d_bytes_per_ms, &HardwareSpeeds::version_anchor_h2d},
                  {&HardwareSpeeds::pcie_d2h_bytes_per_ms, &HardwareSpeeds::version_anchor_d2h},
                  {&HardwareSpeeds::stage_bytes_per_ms, &HardwareSpeeds::version_anchor_stage},
                  {&HardwareSpeeds::gpu_hbm_bytes_per_ms, &HardwareSpeeds::version_anchor_hbm},
                  {&HardwareSpeeds::gpu_compute_flops_per_ms, &HardwareSpeeds::version_anchor_compute}};

// What one measured window teaches the rates.
class SpeedSample {
 public:
  SpeedSample(HardwareSpeeds* speeds, const ExecutionMetrics& m) : s_(*speeds), m_(m) {}

  void learn() {
    learn_copies();
    if (m_.is_decode_round && m_.round_reads)
      learn_round();
    else if (timed_prompt_kernels())
      learn_prompt_kernels();
  }

  // Whether it moved what pricing reads now, and whether anything at all (a fitted rate that waits for a bump too).
  bool prices_moved() const { return prices_moved_; }
  bool moved() const { return prices_moved_ || fitted_moved_; }

 private:
  // A blend that lands where it started moved nothing: no price is revised for it.
  void set_rate(double* rate, double next, SpeedParam p) {
    if (next == *rate) return;
    *rate = next;
    prices_moved_ = true;
    s_.stamp_observed(p);
  }
  void blend(double* rate, double observed, SpeedParam p) {
    set_rate(rate, blend_rate(*rate, observed, kOnlineEwmaAlpha), p);
  }
  // A rate the decode layout key reads live (host_read, cpu_cold) moves its estimate, which the live rate takes at the
  // next version bump: no price moves now.
  void blend_fitted(double* fitted, double live, double observed, SpeedParam p) {
    const double next = blend_rate(*fitted > 0.0 ? *fitted : live, sane(observed, p), kOnlineEwmaAlpha);
    if (next == *fitted) return;
    *fitted = next;
    fitted_moved_ = true;
    s_.stamp_observed(p);
  }
  void blend_host_read(double observed) {
    blend_fitted(&s_.fitted_host_read_bytes_per_ms, s_.host_read_bytes_per_ms, observed, SpeedParam::host_read);
  }

  // An observed rate stays within [kObservedFloor, kObservedCeil] of the prior or probe it is anchored to.
  double sane(double observed, SpeedParam p) const {
    const double anchor = s_.param_anchor(p);
    return anchor > kMinRate ? std::clamp(observed, anchor * HardwareSpeeds::kObservedFloor,
                                          anchor * HardwareSpeeds::kObservedCeil)
                             : observed;
  }

  // Copies count only from a window where no staging shared host DDR with them and no kernel's mapped reads shared the
  // link (or, for D2H, the host DDR the reads stream from: the window's copies stay unidentified beside them).
  void learn_copies() {
    if (m_.stage_bytes != 0 || m_.host_in_kernels) return;
    learn_copy(m_.h2d_bytes, m_.h2d_ms, &s_.pcie_h2d_bytes_per_ms, SpeedParam::pcie_h2d);
    learn_copy(m_.d2h_bytes, m_.d2h_ms, &s_.pcie_d2h_bytes_per_ms, SpeedParam::pcie_d2h);
  }
  void learn_copy(uint64_t bytes, double ms, double* rate, SpeedParam p) {
    if (bytes >= kMinReadBytes && ms > 0.05) blend(rate, safe_rate(double(bytes), ms), p);
  }

  // A sampled decode round, wherever it read its bytes, adds a row to the regression (DecodeRoundRegression).  A rate
  // moves only once its feature identifies it, toward its fitted value held within its anchor's bounds.
  void learn_round() {
    const ReadBytes& reads = *m_.round_reads;
    const auto fit = s_.decode_regression.observe(
        {reads.device_bytes, reads.host_bytes, reads.cpu_bytes}, m_.compute_ms,
        {s_.param_anchor(SpeedParam::hbm), s_.param_anchor(SpeedParam::host_read),
         s_.param_anchor(SpeedParam::cpu_cold)});
    ++s_.decode_regression_samples;
    if (fit.identified[0])
      blend(&s_.gpu_hbm_bytes_per_ms, sane(fit.rate_bytes_per_ms[0], SpeedParam::hbm), SpeedParam::hbm);
    if (fit.identified[1]) blend_host_read(fit.rate_bytes_per_ms[1]);
    if (fit.identified[2])
      blend_fitted(&s_.fitted_cpu_cold_bytes_per_ms, s_.cpu_cold_bytes_per_ms, fit.rate_bytes_per_ms[2],
                   SpeedParam::cpu_cold);
  }

  bool timed_prompt_kernels() const {
    return m_.compute_events && !m_.cpu_in_kernels && m_.compute_ms > 0.1 && m_.rows > 0 && m_.total_flops >= 0.0 &&
           std::isfinite(m_.total_flops) && std::isfinite(m_.compute_ms) && std::isfinite(m_.host_read_bytes);
  }

  static double ms_at(double work, double rate) { return work / std::max(rate, kMinRate); }

  // A prompt pass's window: its GEMMs, its attention, its memory-bound reads and what its kernels read in place from
  // host memory.  The rate of the larger of its GEMMs and its in-place reads, as priced, is fitted from what is left
  // of the window once the rest is held at its current price (attention is never rescaled by such a sample), only
  // where that rest is at most kMaxHeldShare of it.  A narrower last slice is priced at its own width.
  void learn_prompt_kernels() {
    const double attn = std::clamp(m_.attn_flops, 0.0, m_.total_flops);
    const double gemm = m_.total_flops - attn;
    const bool has_tail = m_.tail_rows > 0 && m_.tail_rows < m_.rows;
    const double tail = has_tail ? std::clamp(m_.tail_flops, 0.0, gemm) : 0.0;
    const double gemm_rate = s_.effective_flops_per_ms(m_.rows);
    const double attn_rate = s_.gpu_attn_flops_per_ms > kMinRate ? s_.gpu_attn_flops_per_ms : gemm_rate;  // as priced
    const double gemm_ms =
        ms_at(gemm - tail, gemm_rate) + (tail > 0.0 ? ms_at(tail, s_.effective_flops_per_ms(m_.tail_rows)) : 0.0);
    const double other_ms = (attn > 0.0 ? ms_at(attn, attn_rate) : 0.0) +
                            ms_at(std::max(0.0, m_.held_hbm_bytes), s_.gpu_hbm_bytes_per_ms);
    const double reads = m_.host_in_kernels ? std::max(0.0, m_.host_read_bytes) : 0.0;
    const double reads_ms = ms_at(reads, s_.host_read_bytes_per_ms);

    if (reads_ms > gemm_ms) {
      // A kernel's reads overlap its arithmetic, so the serial split understates the reads' time by at most the held
      // part: the fit is at most 1 / (1 - kMaxHeldShare) of the window's whole-window rate.
      if (reads < double(kMinReadBytes) || gemm_ms + other_ms > kMaxHeldShare * m_.compute_ms) return;
      const double observed = safe_rate(reads, m_.compute_ms - gemm_ms - other_ms);
      if (observed > 0.0) blend_host_read(observed);
      return;
    }
    // The GEMMs beside in-place reads only where the reads' price holds: their bytes known (host_read_bytes 0 beside
    // host_in_kernels: not known) and the link theirs alone, no copy or staging in the window to slow them or to keep
    // the kernels waiting on it.
    if (m_.host_in_kernels && (reads == 0.0 || m_.h2d_bytes != 0 || m_.d2h_bytes != 0 || m_.stage_bytes != 0)) return;
    const double held_ms = other_ms + reads_ms;
    if (gemm <= 0.0 || gemm_rate <= kMinRate || held_ms > kMaxHeldShare * m_.compute_ms) return;
    const double measured_ms = m_.compute_ms - held_ms;
    const double scale = gemm_ms / measured_ms;  // > 1: the GEMM curve is faster than it is priced
    if (!(scale > 0.0) || !std::isfinite(scale)) return;
    if (m_.rows >= kWideCalibrationRows)
      rescale_gemm_curve(scale);
    else if (!has_tail)
      refine_gemm_curve(gemm_rate, gemm / measured_ms);
  }

  // A wide pass moves the curve as a whole (its shape is the probe's): briskly on the first one, which replaces the
  // heuristic seed, then a gentle Huber-bounded EWMA, so that transient jitter never whipsaws it.
  void rescale_gemm_curve(double scale) {
    const double old = s_.gpu_compute_flops_per_ms, implied = old * scale;
    const double first = std::clamp(implied, old * 0.25, old * 4.0);
    const double next = s_.online_wide_samples == 0 ? old * (1.0 - kFirstWideAlpha) + first * kFirstWideAlpha
                                                    : blend_rate(old, implied, kOnlineEwmaAlpha);
    set_rate(&s_.gpu_compute_flops_per_ms, std::max(next, kMinRate), SpeedParam::gpu_compute);
    const double ratio = s_.gpu_compute_flops_per_ms / old;
    for (ComputeAnchor& a : s_.gemm_anchors) {
      const double moved = std::max(a.flops_per_ms * ratio, kMinRate);
      prices_moved_ = prices_moved_ || moved != a.flops_per_ms;
      a.flops_per_ms = moved;
    }
    ++s_.online_wide_samples;  // a wide pass seen, whether or not it moved the curve
  }

  // A narrow pass refines the anchor at its width (priced `rate` now).  A new anchor only inside the measured curve:
  // past the widest anchor effective_flops_per_ms holds the last one flat, so a lone narrow point would price every
  // wider pass.
  void refine_gemm_curve(double rate, double observed) {
    std::vector<ComputeAnchor>& curve = s_.gemm_anchors;  // sorted by rows
    auto at = std::find_if(curve.begin(), curve.end(), [&](const ComputeAnchor& a) { return a.rows >= m_.rows; });
    if (at == curve.end()) return;
    const bool fresh = at->rows != m_.rows;
    if (fresh) {
      if (curve.size() >= kMaxGemmAnchors) return;
      note_version_price(&s_.version_anchor_gemm, m_.rows, rate);
      at = curve.insert(at, ComputeAnchor{m_.rows, rate});
    }
    const double before = at->flops_per_ms;
    // Huber-bounded, a new point's too: one outlier cannot set it.  Then held between its neighbours' rates: the curve
    // stays monotone in rows (effective_flops_per_ms's contract).
    double next = blend_rate(before, observed, kOnlineEwmaAlpha);
    if (at != curve.begin()) next = std::max(next, std::prev(at)->flops_per_ms);
    if (std::next(at) != curve.end()) next = std::min(next, std::next(at)->flops_per_ms);
    at->flops_per_ms = std::max(next, kMinRate);
    // A new anchor is a new knot, a revision at any rate: the curve beside it is now interpolated from it (equal to
    // before only up to rounding).  An existing one revises only if it moved; held at a neighbour, it did not.
    if (!fresh && at->flops_per_ms == before) return;
    prices_moved_ = true;
    s_.stamp_observed(SpeedParam::gpu_compute);  // the curve's shape at a width, its peak unchanged
  }

  HardwareSpeeds& s_;
  const ExecutionMetrics& m_;
  bool prices_moved_ = false;
  bool fitted_moved_ = false;
};

}  // namespace

bool HardwareSpeeds::ingest(const ExecutionMetrics& m, bool allow_version_bump) {
  // Version anchors not yet set take the rates before this sample, so the sample's own change counts as drift.
  for (const auto& v : kVersioned)
    if (!(this->*v.anchor > 0.0)) this->*v.anchor = this->*v.rate;
  for (const ComputeAnchor& a : gemm_anchors) note_version_price(&version_anchor_gemm, a.rows, a.flops_per_ms);

  SpeedSample sample(this, m);
  sample.learn();
  if (!sample.moved()) return false;
  ++online_samples;
  if (sample.prices_moved()) ++price_revision;  // once a window, however many of its fits moved a price
  if (allow_version_bump) commit_version_if_drifted();
  return true;
}

bool HardwareSpeeds::commit_version_if_drifted() {
  // The estimates of the rates the decode layout key reads live, which those take now: with the bump that re-keys
  // every plan.
  const std::pair<double*, double> fitted[] = {{&host_read_bytes_per_ms, fitted_host_read_bytes_per_ms},
                                               {&cpu_cold_bytes_per_ms, fitted_cpu_cold_bytes_per_ms}};
  bool drifted = anchors_drifted(gemm_anchors, version_anchor_gemm);
  for (const auto& v : kVersioned) drifted = drifted || rate_drifted(this->*v.rate, this->*v.anchor);
  for (const auto& [live, estimate] : fitted) drifted = drifted || rate_drifted(estimate, *live);
  if (!drifted) return false;
  bool repriced = false;
  for (const auto& [live, estimate] : fitted) {
    if (!(estimate > 0.0) || estimate == *live) continue;
    *live = estimate;
    repriced = true;
  }
  if (repriced) ++price_revision;
  anchor_version();
  ++version;
  return true;
}

void HardwareSpeeds::anchor_version() {
  for (const auto& v : kVersioned) this->*v.anchor = this->*v.rate;
  version_anchor_gemm = gemm_anchors;
}

bool SpeedFeedbackQueue::push(const ExecutionMetrics& m) {
  std::lock_guard<std::mutex> lock(mu_);
  if (q_.size() >= capacity_) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
    q_.pop_front();
  }
  q_.push_back(m);
  return true;
}

size_t SpeedFeedbackQueue::drain_into(HardwareSpeeds* speeds, size_t max_items, bool allow_version_bump) {
  std::deque<ExecutionMetrics> local;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (max_items >= q_.size()) {
      local.swap(q_);
    } else {
      const auto cut = q_.begin() + std::ptrdiff_t(max_items);
      local.assign(std::make_move_iterator(q_.begin()), std::make_move_iterator(cut));
      q_.erase(q_.begin(), cut);
    }
  }
  size_t applied = 0;
  if (speeds) {
    for (const auto& m : local) {
      if (speeds->ingest(m, allow_version_bump)) ++applied;
    }
    // A bump an earlier held drain deferred is committed at the first drain allowed to.
    if (allow_version_bump) speeds->commit_version_if_drifted();
  }
  return applied;
}

size_t SpeedFeedbackQueue::pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  return q_.size();
}

}  // namespace flyx::plan
