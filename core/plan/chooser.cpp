// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/chooser.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include "core/interfaces/atomic_file.h"
#include "core/os/path.h"

namespace flyx::plan {
namespace {
constexpr const char* kCalibrationMagic = "flyx plan calibration 1";

bool is_ascii_space(char c) { return c == ' ' || c == '\t'; }
bool is_ascii_digit(char c) { return c >= '0' && c <= '9'; }

bool valid_ascii_float(std::string_view s) {
  size_t i = 0;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
  size_t int_digits = 0;
  while (i < s.size() && is_ascii_digit(s[i])) {
    ++i;
    ++int_digits;
  }
  size_t frac_digits = 0;
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && is_ascii_digit(s[i])) {
      ++i;
      ++frac_digits;
    }
  }
  if (int_digits == 0 && frac_digits == 0) return false;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    size_t exp_digits = 0;
    while (i < s.size() && is_ascii_digit(s[i])) {
      ++i;
      ++exp_digits;
    }
    if (exp_digits == 0) return false;
  }
  return i == s.size();
}

bool parse_calib_double(std::string_view tok, double* out) {
  if (!valid_ascii_float(tok)) return false;
  const bool neg = !tok.empty() && tok.front() == '-';
  // std::from_chars rejects a leading '+'; valid_ascii_float already validated the sign grammar.
  const std::string_view body = (!tok.empty() && tok.front() == '+') ? tok.substr(1) : tok;
  double v = 0.0;
  const char* begin = body.data();
  const char* end = body.data() + body.size();
  const auto res = std::from_chars(begin, end, v);
  if (res.ptr != end) return false;
  if (res.ec == std::errc{}) {
    if (!std::isfinite(v)) return false;
    *out = v;
    return true;
  }
  if (res.ec == std::errc::result_out_of_range) {
    // Distinguish underflow (finite 0.0, matching Python float("1e-500")) from overflow (reject).
    size_t i = (!body.empty() && body[0] == '-') ? 1 : 0;
    int64_t sig_pos = 0;
    bool seen_dot = false, seen_nz = false;
    while (i < body.size() && body[i] != 'e' && body[i] != 'E') {
      if (body[i] == '.') {
        seen_dot = true;
      } else if (!seen_nz) {
        if (body[i] != '0') {
          seen_nz = true;
          if (seen_dot) --sig_pos;
        } else if (seen_dot) {
          --sig_pos;
        }
      } else if (!seen_dot) {
        ++sig_pos;
      }
      ++i;
    }
    if (!seen_nz) {
      *out = neg ? -0.0 : 0.0;
      return true;
    }
    int64_t exp10 = 0;
    if (i < body.size() && (body[i] == 'e' || body[i] == 'E')) {
      ++i;
      bool eneg = false;
      if (i < body.size() && (body[i] == '+' || body[i] == '-')) eneg = body[i++] == '-';
      while (i < body.size() && is_ascii_digit(body[i])) {
        if (exp10 < 1000000) exp10 = exp10 * 10 + (body[i] - '0');
        ++i;
      }
      if (eneg) exp10 = -exp10;
    }
    if (sig_pos + exp10 < 0) {
      *out = neg ? -0.0 : 0.0;
      return true;
    }
  }
  return false;
}

bool parse_calib_int32(std::string_view tok, int* out) {
  if (tok.empty()) return false;
  size_t i = 0;
  bool neg = false;
  if (tok[i] == '+' || tok[i] == '-') {
    neg = tok[i] == '-';
    ++i;
  }
  if (i == tok.size()) return false;
  const uint64_t limit = neg ? (uint64_t(1) << 31) : ((uint64_t(1) << 31) - 1);
  uint64_t acc = 0;
  for (; i < tok.size(); ++i) {
    if (!is_ascii_digit(tok[i])) return false;
    const uint64_t d = uint64_t(tok[i] - '0');
    if (acc > (limit - d) / 10) return false;
    acc = acc * 10 + d;
  }
  *out = neg ? (acc == (uint64_t(1) << 31) ? INT_MIN : -int(acc)) : int(acc);
  return true;
}

bool parse_calib_hex64_nonzero(std::string_view tok, uint64_t* out) {
  if (tok.size() >= 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) tok.remove_prefix(2);
  if (tok.empty()) return false;
  uint64_t acc = 0;
  for (char c : tok) {
    uint64_t d = 0;
    if (c >= '0' && c <= '9') d = uint64_t(c - '0');
    else if (c >= 'a' && c <= 'f') d = uint64_t(10 + (c - 'a'));
    else if (c >= 'A' && c <= 'F') d = uint64_t(10 + (c - 'A'));
    else return false;
    if (acc > (UINT64_MAX - d) / 16) return false;
    acc = acc * 16 + d;
  }
  if (acc == 0) return false;
  *out = acc;
  return true;
}

std::vector<std::string_view> split_ascii_fields(std::string_view line) {
  std::vector<std::string_view> out;
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && is_ascii_space(line[i])) ++i;
    if (i == line.size()) break;
    const size_t start = i;
    while (i < line.size() && !is_ascii_space(line[i])) ++i;
    out.push_back(line.substr(start, i - start));
  }
  return out;
}

bool mapped_family(int path) { return path == kMapped || path == kHybrid; }

// Positions before the switch the rounds read exactly; past it a hosted copy's scan.  Milliseconds of G that change
// with the layout: the calibration's per-million-position slopes, below and past the switch.
double gpu_at(const Calibration& c, const Layout& l, int length, int rows) {
  const double s = std::max(0, std::min(length, l.strata_from));
  const double past = std::max(0, length - l.strata_from);
  return (c.gpu_exact_ms * s + c.gpu_strata_ms * past) / 1e6 * std::pow(std::max(1, rows), c.gpu_rows);
}

// The hybrid's cold time over the mapped path's for the same bytes (expert_path_times' split: the CPU's share s of
// gate and up at its rate beside the rest over the link, never faster than the CPU reads memory); 0: no hybrid.
double hybrid_ratio(const Rates& r, int rounds) {
  const double link = r.mapped > 0 ? r.mapped : r.link, exact = r.hybrid[std::clamp(rounds, 0, 2)];
  if (!(link > 0) || !(exact > 0)) return 0;
  const double a = 1 / link, b = 1 / exact;
  const double s = std::min(1.0, 3 * a / (2 * (a + b)));
  double t = std::max(a * (1 - 2 * s / 3), b * 2 * s / 3);
  const double cpu = std::max(r.cpu[0], r.cpu[1]);
  if (cpu > 0) t = std::max(t, 1 / cpu);
  return t / a;
}

int passes_of(int rows, int pass_rows) { return pass_rows > 0 && rows > 0 ? (rows + pass_rows - 1) / pass_rows : 0; }

// The calibration's model of a prompt on `path`: its passes' path-independent cost plus each pass's path extra.
double modelled_prompt_ms(const Calibration& c, int path, int pass_rows, int start, int rows) {
  if (pass_rows <= 0 || rows <= 0) return 0;
  double ms = 0;
  for (int at = 0; at < rows; at += pass_rows) {
    const int r = std::min(pass_rows, rows - at);
    const double mid = double(start) + at + r / 2.0;
    ms += c.pass_fixed_ms + (c.pass_row_ms + c.pass_row_extra_ms[std::clamp(path, 0, 3)]) * r +
          c.pass_attn_ms * r * mid / 1e6 + c.pass_ms[std::clamp(path, 0, 3)];
  }
  return ms;
}
}  // namespace

Candidate loaded_candidate(const ChooserInputs& in) {
  Candidate c;
  c.prefill_path = c.decode_path = in.loaded_path;
  c.rounds = in.loaded_rounds;
  c.gpu_order = in.loaded_gpu_order;
  c.pass_rows = in.loaded_pass_rows;
  c.drafter = in.loaded_drafter;
  return c;
}

const char* cold_path_name(int path) {
  switch (path) {
    case kMapped: return "mapped";
    case kHybrid: return "hybrid";
    case kCpuPath: return "cpu";
    default: return "none";
  }
}

std::string candidate_name(const Candidate& c) {
  static const char* rounds[] = {"mma", "vec", "q8"};
  std::string s = cold_path_name(c.prefill_path);
  if (c.decode_path != c.prefill_path) s += std::string(">") + cold_path_name(c.decode_path);
  if (c.decode_path == kCpuPath || c.prefill_path == kCpuPath) s += c.gpu_order ? "-gpu" : "-ggml";
  else if (c.decode_path == kHybrid && c.gpu_order) s += "-whole";
  s += std::string(" ") + rounds[std::clamp(c.rounds, 0, 2)] + " " + std::to_string(c.pass_rows) +
       (c.borrowed_scratch ? "L" : "") + (c.drafter ? " w" : c.drafter_freed ? " P" : " p");
  return s;
}

bool decode_calibration(const std::string& text, Calibration* out) {
  if (text.empty()) return false;
  auto next_line = [&](size_t& pos, std::string_view* line) {
    if (pos >= text.size()) return false;
    const size_t nl = text.find('\n', pos);
    std::string_view raw = nl == std::string::npos ? std::string_view(text).substr(pos)
                                                   : std::string_view(text).substr(pos, nl - pos);
    pos = nl == std::string::npos ? text.size() : nl + 1;
    if (!raw.empty() && raw.back() == '\r') raw.remove_suffix(1);
    *line = raw;
    return true;
  };
  size_t pos = 0;
  std::string_view line;
  if (!next_line(pos, &line)) return false;
  const size_t magic_len = std::strlen(kCalibrationMagic);
  if (line.size() < magic_len || line.compare(0, magic_len, kCalibrationMagic) != 0) return false;
  for (size_t i = magic_len; i < line.size(); ++i)
    if (!is_ascii_space(line[i])) return false;

  Calibration c;
  enum class Domain { kPos, kNonNeg, kAny };
  struct Field {
    const char* key;
    double* value;
    Domain domain;
  };
  const Field fields[] = {{"mapped_eff", &c.mapped_eff, Domain::kPos},
                          {"scan_eff", &c.scan_eff, Domain::kPos},
                          {"mapped_exposed", &c.mapped_exposed, Domain::kNonNeg},
                          {"cpu_exposed", &c.cpu_exposed, Domain::kNonNeg},
                          {"dedup", &c.dedup, Domain::kNonNeg},
                          {"cpu_eff", &c.cpu_eff, Domain::kPos},
                          {"cpu_rows", &c.cpu_rows, Domain::kNonNeg},
                          {"cpu_visit_ms", &c.cpu_visit_ms, Domain::kNonNeg},
                          {"cpu_round_ms", &c.cpu_round_ms, Domain::kNonNeg},
                          {"cpu_miss", &c.cpu_miss, Domain::kPos},
                          {"hybrid_eff", &c.hybrid_eff, Domain::kPos},
                          {"hybrid_rows", &c.hybrid_rows, Domain::kAny},
                          {"gpu_rows", &c.gpu_rows, Domain::kNonNeg},
                          {"gpu_rows_mpos", &c.gpu_rows_mpos, Domain::kAny},
                          {"gpu_exact_ms", &c.gpu_exact_ms, Domain::kNonNeg},
                          {"gpu_strata_ms", &c.gpu_strata_ms, Domain::kNonNeg},
                          {"pass_fixed_ms", &c.pass_fixed_ms, Domain::kNonNeg},
                          {"pass_row_ms", &c.pass_row_ms, Domain::kNonNeg},
                          {"pass_attn_ms", &c.pass_attn_ms, Domain::kNonNeg}};

  while (next_line(pos, &line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = split_ascii_fields(line);
    if (f.empty()) continue;
    const std::string_view key = f[0];
    if (key == "machine") {
      if (f.size() != 2 || !parse_calib_hex64_nonzero(f[1], &c.machine)) return false;
      continue;
    }
    if (key == "pass_row_extra_ms") {
      if (f.size() != 5) return false;
      for (size_t i = 0; i < 4; ++i)
        if (!parse_calib_double(f[i + 1], &c.pass_row_extra_ms[i])) return false;
      continue;
    }
    if (key == "pass_ms") {
      if (f.size() != 5) return false;
      for (size_t i = 0; i < 4; ++i)
        if (!parse_calib_double(f[i + 1], &c.pass_ms[i])) return false;
      continue;
    }
    if (key == "measured_rounds") {  // measured_rounds PATH MASK
      int path = 0, mask = 0;
      if (f.size() != 3 || !parse_calib_int32(f[1], &path) || !parse_calib_int32(f[2], &mask) || path < 0 ||
          path > 3 || mask < 0)
        return false;
      c.measured_rounds[path] = mask;
      continue;
    }
    if (key == "switch_ms") {  // switch_ms FROM TO MS
      int from = 0, to = 0;
      double ms = 0;
      if (f.size() != 4 || !parse_calib_int32(f[1], &from) || !parse_calib_int32(f[2], &to) ||
          !parse_calib_double(f[3], &ms) || from < 0 || from > 3 || to < 0 || to > 3 || ms < 0)
        return false;
      c.switch_ms[from][to] = ms;
      continue;
    }
    bool known = false;
    for (const Field& fld : fields)
      if (key == fld.key) {
        double v = 0;
        if (f.size() != 2 || !parse_calib_double(f[1], &v)) return false;
        if (fld.domain == Domain::kPos && !(v > 0)) return false;
        if (fld.domain == Domain::kNonNeg && !(v >= 0)) return false;
        *fld.value = v;
        known = true;
        break;
      }
    if (!known) return false;
  }
  *out = c;
  return true;
}

bool read_calibration_file(const std::string& path, Calibration* out) {
  if (!out) return false;
  const auto text = interfaces::read_small_file(os::to_path(path), kCalibrationMaxBytes);
  return text.has_value() && decode_calibration(*text, out);
}

std::string encode_calibration(const Calibration& c) {
  char line[160];
  std::string s = std::string(kCalibrationMagic) + "\n";
  if (c.machine) {
    std::snprintf(line, sizeof(line), "machine %016llx\n", static_cast<unsigned long long>(c.machine));
    s += line;
  }
  auto put = [&](const char* key, double v) {
    std::snprintf(line, sizeof(line), "%s %.6g\n", key, v);
    s += line;
  };
  put("mapped_eff", c.mapped_eff);
  put("scan_eff", c.scan_eff);
  put("mapped_exposed", c.mapped_exposed);
  put("cpu_exposed", c.cpu_exposed);
  put("dedup", c.dedup);
  put("cpu_eff", c.cpu_eff);
  put("cpu_rows", c.cpu_rows);
  put("cpu_visit_ms", c.cpu_visit_ms);
  put("cpu_round_ms", c.cpu_round_ms);
  put("cpu_miss", c.cpu_miss);
  put("hybrid_eff", c.hybrid_eff);
  put("hybrid_rows", c.hybrid_rows);
  put("gpu_rows", c.gpu_rows);
  put("gpu_rows_mpos", c.gpu_rows_mpos);
  put("gpu_exact_ms", c.gpu_exact_ms);
  put("gpu_strata_ms", c.gpu_strata_ms);
  put("pass_fixed_ms", c.pass_fixed_ms);
  put("pass_row_ms", c.pass_row_ms);
  put("pass_attn_ms", c.pass_attn_ms);
  std::snprintf(line, sizeof(line), "pass_ms %.6g %.6g %.6g %.6g\n", c.pass_ms[0], c.pass_ms[1], c.pass_ms[2],
                c.pass_ms[3]);
  s += line;
  if (c.pass_row_extra_ms[0] || c.pass_row_extra_ms[1] || c.pass_row_extra_ms[2] || c.pass_row_extra_ms[3]) {
    std::snprintf(line, sizeof(line), "pass_row_extra_ms %.6g %.6g %.6g %.6g\n", c.pass_row_extra_ms[0],
                  c.pass_row_extra_ms[1], c.pass_row_extra_ms[2], c.pass_row_extra_ms[3]);
  } else {
    line[0] = 0;
  }
  s += line;
  for (int path = 0; path < 4; ++path)
    if (c.measured_rounds[path]) {
      std::snprintf(line, sizeof(line), "measured_rounds %d %d\n", path, c.measured_rounds[path]);
      s += line;
    }
  for (int from = 0; from < 4; ++from)
    for (int to = 0; to < 4; ++to)
      if (c.switch_ms[from][to] > 0) {
        std::snprintf(line, sizeof(line), "switch_ms %d %d %.6g\n", from, to, c.switch_ms[from][to]);
        s += line;
      }
  return s;
}

double round_ms(const ChooserInputs& in, int path, int rounds, bool gpu_order, const Layout& layout, int length,
                int rows, double cold_pairs, double gpu_ms, Forecast* f) {
  const Shape& sh = in.shape;
  const Calibration& c = in.calib;
  const double mapped_rate = (in.rates.mapped > 0 ? in.rates.mapped : in.rates.link) * c.mapped_eff;
  const double scan_rate = in.rates.link * c.scan_eff;
  const int R = std::max(1, rows);
  // A hosted copy past the switch shares one scan across a round's rows. Before the switch the ordinary attention
  // reads the host suffix exactly. QSA's selected groups are billed separately from the ordinary suffix.
  const double scan_row = layout.hosted_copy_row_bytes ? double(*layout.hosted_copy_row_bytes)
                                                       : double(layout.hosted) * sh.copy_bytes;
  const double exact_row = layout.exact_host_row_bytes ? double(*layout.exact_host_row_bytes)
                                                       : double(sh.states) * sh.kv_bytes;
  const double scan_bytes = length >= layout.strata_from ? scan_row * double(length) : 0.0;
  const double exact_bytes = (layout.copies == 0 || length < layout.strata_from)
                                 ? exact_row * double(std::max(0, length - layout.device_positions))
                                 : 0.0;
  Forecast parts;
  parts.gpu_ms = gpu_ms;
  parts.exact_ms = mapped_rate > 0 ? exact_bytes / mapped_rate * 1e3 : 0;
  if (in.rates.link > 0)
    parts.exact_ms += double(layout.qsa_round_bytes) * std::clamp(length - layout.qsa_sink, 0, R) /
                      in.rates.link * 1e3;
  const double scan_ms = scan_rate > 0 ? scan_bytes / scan_rate * 1e3 : 0;
  const double pair_bytes = cold_pairs * sh.expert_bytes;
  if (path == kCpuPath) {
    const double cpu = in.rates.cpu[gpu_order ? 1 : 0] * c.cpu_eff;
    parts.cold_ms = cpu > 0 ? pair_bytes / cpu * 1e3 * std::pow(double(R), -c.cpu_rows) : 0;
    parts.fixed_ms = sh.moe_visits * c.cpu_visit_ms + c.cpu_round_ms;
    parts.scan_ms = scan_ms * c.cpu_exposed;
  } else {
    double cold = mapped_rate > 0 ? pair_bytes * std::pow(double(R), -c.dedup) / mapped_rate * 1e3 : 0;
    if (path == kHybrid)
      cold *= (gpu_order ? whole_pair_ratio(in.rates) : hybrid_ratio(in.rates, rounds)) * c.hybrid_eff *
              std::pow(double(R), c.hybrid_rows);
    parts.cold_ms = cold;
    parts.scan_ms = scan_ms * c.mapped_exposed;
  }
  const double total = parts.gpu_ms + parts.cold_ms + parts.scan_ms + parts.exact_ms + parts.fixed_ms;
  if (f) {
    f->gpu_ms = parts.gpu_ms;
    f->cold_ms = parts.cold_ms;
    f->scan_ms = parts.scan_ms;
    f->exact_ms = parts.exact_ms;
    f->fixed_ms = parts.fixed_ms;
  }
  return total;
}

double cold_pairs_on(const ChooserInputs& in, const Observed& o, int path, int rows) {
  if (!(o.cold_pairs > 0) || o.rows <= 0) return 0;
  double per_row = o.cold_pairs / o.rows;
  const double miss = in.calib.cpu_miss > 0 ? in.calib.cpu_miss : 1;
  // From the mapped path to the CPU path: the routes the CPU path's own placement misses, counted on this request's
  // routes where the backend counted them; else the calibration's ratio.
  if (mapped_family(o.path) && path == kCpuPath && o.cold_pairs_cpu > 0)
    return o.cold_pairs_cpu / o.rows * std::max(1, rows);
  if (mapped_family(o.path) && path == kCpuPath) per_row *= miss;
  if (o.path == kCpuPath && mapped_family(path)) per_row /= miss;
  return per_row * std::max(1, rows);
}

double path_ms(const ChooserInputs& in, const Observed& o, const Layout& layout) {
  Forecast parts;
  const bool order = o.path == kHybrid && o.hybrid_whole >= 0 ? o.hybrid_whole != 0 : in.loaded_gpu_order;
  round_ms(in, o.path, in.loaded_rounds, order, layout, o.length, o.rows, o.cold_pairs, 0, &parts);
  // The CPU path's cold work as its counters measured it, where they did (its pairs' cost is the model's least sure).
  const double cold = o.path == kCpuPath && o.cpu_ms > 0 ? o.cpu_ms : parts.cold_ms;
  return cold + parts.scan_ms + parts.exact_ms + parts.fixed_ms;
}

double gpu_ms_of(const ChooserInputs& in, const Observed& o, const Layout& layout) {
  return std::max(0.0, o.round_ms - path_ms(in, o, layout));
}

double prompt_ms(const ChooserInputs& in, const Observed& o, int path, int pass_rows, int start, int rows,
                 double observed_qsa_ms) {
  if (rows <= 0) return 0;
  const Calibration& c = in.calib;
  const bool model = c.pass_fixed_ms > 0 || c.pass_row_ms > 0 || c.pass_attn_ms > 0;
  if (o.prompt_ms > 0 && o.prompt_rows > 0) {
    // What this process measured, carried to this prompt by the model's shape, then each pass's path extra.
    const int o_pass = o.passes > 0 ? (o.prompt_rows + o.passes - 1) / o.passes : pass_rows;
    const double o_base = model ? modelled_prompt_ms(c, kNoPath, o_pass, o.prompt_start, o.prompt_rows) : 0;
    const double base = model ? modelled_prompt_ms(c, kNoPath, pass_rows, start, rows) : 0;
    const double own = o.prompt_ms - observed_qsa_ms -
                       passes_of(o.prompt_rows, o_pass) * c.pass_ms[std::clamp(o.path, 0, 3)] -
                       double(o.prompt_rows) * c.pass_row_extra_ms[std::clamp(o.path, 0, 3)];
    const double scaled = model && o_base > 0 ? own * base / o_base : own * double(rows) / o.prompt_rows;
    return std::max(0.0, scaled) + passes_of(rows, pass_rows) * c.pass_ms[std::clamp(path, 0, 3)] +
           double(rows) * c.pass_row_extra_ms[std::clamp(path, 0, 3)];
  }
  return model ? modelled_prompt_ms(c, path, pass_rows, start, rows) : 0;
}

std::vector<Forecast> forecast(const ChooserInputs& in_given, const Observed& o, const ForecastRequest& req,
                               const std::vector<Candidate>& candidates, const std::vector<Layout>& layouts,
                               const Layout* observed_layout) {
  std::vector<Forecast> out(candidates.size());
  // Where the CPU path ran and its counters timed its cold work, its rate is what they measured (the calibration's
  // row shape kept): every CPU-path forecast, either order, starts from it.
  ChooserInputs in = in_given;
  if (o.path == kCpuPath && o.cpu_ms > 0 && o.cold_pairs > 0) {
    Forecast probe;
    round_ms(in, kCpuPath, in.loaded_rounds, in.loaded_gpu_order, Layout{}, 0, o.rows, o.cold_pairs, 0, &probe);
    if (probe.cold_ms > 0) in.calib.cpu_eff *= probe.cold_ms / o.cpu_ms;
  }
  // The observation can be from a different session than this request.
  const Layout* ran = observed_layout;
  if (!ran)
    for (size_t i = 0; i < candidates.size() && i < layouts.size(); ++i)
      if (candidates[i] == loaded_candidate(in)) ran = &layouts[i];
  const bool have_round = o.round_ms > 0 && ran;
  const double g_observed = have_round ? gpu_ms_of(in, o, *ran) : 0;
  const double g_observed_layout = have_round ? gpu_at(in.calib, *ran, o.length, o.rows) : 0;
  auto qsa_prompt = [&](const Layout& l, int start, int rows) {
    const int after_sink = std::max(0, rows - std::max(0, l.qsa_sink - start));
    return in.rates.link > 0 ? double(l.qsa_prompt_bytes) * after_sink / in.rates.link * 1e3 : 0.0;
  };
  const double observed_qsa = have_round ? qsa_prompt(*ran, o.prompt_start, o.prompt_rows) : 0;
  const int length = req.prompt_start + req.prompt_rows + std::max(0, req.outputs) / 2;
  for (size_t i = 0; i < candidates.size(); ++i) {
    Forecast& f = out[i];
    const Candidate& c = candidates[i];
    f.plan = c;
    if (i < layouts.size()) f.layout = layouts[i];
    const Layout& l = f.layout;
    if (!l.fits) {
      f.why = "its session does not fit at this context";
      continue;
    }
    if (l.refused) {
      f.why = "beside the drafter the CPU path keeps plain decoding's split, which does not fit here";
      continue;
    }
    if (c.decode_path == kHybrid && (c.gpu_order ? whole_pair_ratio(in.rates) : hybrid_ratio(in.rates, c.rounds)) <= 0) {
      f.why = c.gpu_order ? "no GPU-order CPU rate for the hybrid's whole pairs"
                          : "the hybrid pairs with no CPU kernel under these rounds";
      continue;
    }
    if ((c.decode_path == kCpuPath || c.prefill_path == kCpuPath) && !(in.rates.cpu[c.gpu_order ? 1 : 0] > 0)) {
      f.why = "no CPU path rate measured";
      continue;
    }
    if (!have_round) {
      f.why = "no round measured yet";
      continue;
    }
    const int R = c.drafter ? std::max(1, req.rows) : 1;
    const double tpr = c.drafter ? std::max(1.0, req.tokens_per_round) : 1.0;
    // G at this request's length on this candidate's layout and rows: the observed one moved by the layout's slopes.
    const double g_rows = std::pow(double(R) / std::max(1, o.rows),
                                   in.calib.gpu_rows + in.calib.gpu_rows_mpos * double(length) / 1e6);
    const double g = std::max(0.0, g_observed * g_rows + gpu_at(in.calib, l, length, R) - g_observed_layout * g_rows);
    const double pairs = cold_pairs_on(in, o, c.decode_path, R);
    f.round_ms = round_ms(in, c.decode_path, c.rounds, c.gpu_order, l, length, R, pairs, g, &f);
    f.ms_per_token = f.round_ms / tpr;
    f.decode_ms = f.ms_per_token * std::max(0, req.outputs);
    const double qsa_ms = qsa_prompt(l, req.prompt_start, req.prompt_rows);
    const bool matched_prompt = req.prompt_rows > 0 && o.prompt_ms > 0 && req.prompt_start == o.prompt_start &&
                                req.prompt_rows == o.prompt_rows && c.prefill_path == o.path &&
                                c.pass_rows == in.loaded_pass_rows && qsa_ms == observed_qsa;
    // An estimated QSA bill can exceed the whole observation. A matched prompt already measured that traffic.
    f.prefill_ms = matched_prompt ? o.prompt_ms
                                  : prompt_ms(in, o, c.prefill_path, c.pass_rows, req.prompt_start, req.prompt_rows,
                                              observed_qsa) + qsa_ms;
    const auto& sw = in.calib.switch_ms;
    f.switch_ms = (c.prefill_path != in.loaded_path ? sw[std::clamp(in.loaded_path, 0, 3)][c.prefill_path] : 0) +
                  (c.decode_path != c.prefill_path ? sw[c.prefill_path][c.decode_path] : 0);
    f.whole_ms = f.prefill_ms + f.switch_ms + f.decode_ms;
    f.feasible = true;
    f.why = pairs > 0 ? "" : "no cold pairs measured";
    const int mask = in.calib.measured_rounds[std::clamp(c.decode_path, 0, 3)];
    if (mask && !(mask & (1 << std::clamp(c.rounds, 0, 2))) && !(c == loaded_candidate(in))) {
      f.feasible = false;  // forecast, never chosen: this machine's calibration measured another rounds kernel there
      f.why = "this rounds kernel is not calibrated on this path here";
    }
  }
  return out;
}

int choose(std::vector<Forecast>* forecasts, int incumbent, double slack, double min_gain) {
  auto& fs = *forecasts;
  auto finite_forecast = [](const Forecast& f) {
    return std::isfinite(f.whole_ms) && std::isfinite(f.prefill_ms) && std::isfinite(f.round_ms) &&
           std::isfinite(f.switch_ms);
  };
  const bool have_incumbent = incumbent >= 0 && size_t(incumbent) < fs.size() && fs[size_t(incumbent)].feasible &&
                              finite_forecast(fs[size_t(incumbent)]);
  int best = -1;
  for (size_t i = 0; i < fs.size(); ++i) {
    Forecast& f = fs[i];
    if (!f.feasible) continue;
    if (f.plan.borrowed_scratch) {
      f.why = "hypothetical reuse of unwritten KV capacity";
      continue;
    }
    if (!finite_forecast(f)) {
      f.feasible = false;
      f.why = "non-finite forecast";
      continue;
    }
    if (have_incumbent && int(i) != incumbent) {
      const Forecast& inc = fs[size_t(incumbent)];
      // TTFT: the prompt and the switch before its first token; inter-token: a round's time (tokens come a round at
      // a time).  Neither may be more than `slack` worse than the incumbent's.
      if (f.prefill_ms + f.switch_ms > (1 + slack) * inc.prefill_ms + 1e-9 ||
          f.round_ms > (1 + slack) * inc.round_ms + 1e-9) {
        f.why = "past the TTFT or inter-token guardrail";
        continue;
      }
    }
    if (best < 0 || f.whole_ms < fs[size_t(best)].whole_ms) best = int(i);
  }
  if (!have_incumbent || best < 0 || best == incumbent) return best;
  const Forecast& inc = fs[size_t(incumbent)];
  const Forecast& b = fs[size_t(best)];
  const double saved = inc.whole_ms - b.whole_ms;
  return saved >= min_gain * inc.whole_ms && saved >= 3 * b.switch_ms ? best : incumbent;
}

double hybrid_share(const Rates& r, int rounds) {
  const double link = r.mapped > 0 ? r.mapped : r.link, exact = r.hybrid[std::clamp(rounds, 0, 2)];
  if (!(link > 0) || !(exact > 0)) return 0;
  const double a = 1 / link, b = 1 / exact;
  return std::min(1.0, 3 * a / (2 * (a + b)));  // hybrid_ratio's s
}

double whole_pair_ratio(const Rates& r) {
  const double link = r.mapped > 0 ? r.mapped : r.link, rate = r.cpu[1];
  if (!(link > 0) || !(rate > 0)) return 0;
  const double a = 1 / link, b = 1 / rate;
  double t = a * b / (a + b);  // the share a / (a + b) of whole pairs on the CPU ends with the rest over the link
  const double cpu = std::max(r.cpu[0], r.cpu[1]);
  if (cpu > 0) t = std::max(t, 1 / cpu);
  return t / a;
}

double whole_pair_share(const Rates& r) {
  const double link = r.mapped > 0 ? r.mapped : r.link, rate = r.cpu[1];
  if (!(link > 0) || !(rate > 0)) return 0;
  return (1 / link) / (1 / link + 1 / rate);
}

bool same_plan_live(const Candidate& x, const Candidate& y) {
  // A hybrid load's prompt is the mapped path's (the candidates name it so); the loaded candidate names its own path.
  Candidate a = x, b = y;
  if (a.prefill_path == kHybrid) a.prefill_path = kMapped;
  if (b.prefill_path == kHybrid) b.prefill_path = kMapped;
  return a == b;
}

LiveAction live_action(const ChooserInputs& in, const Candidate& c) {
  LiveAction a;
  const Candidate loaded = loaded_candidate(in);
  Candidate same = c;
  same.decode_path = loaded.decode_path;
  // The mapped path has no order of its own; where the load takes both hybrid modes, the mode is a prior too.
  const bool both = (in.loaded_hybrid_modes & 6) == 6;
  if (c.decode_path == kMapped || both) same.gpu_order = loaded.gpu_order;
  if (in.loaded_path != kHybrid)
    a.why = "the load runs no hybrid take to restart";
  else if (!same_plan_live(same, loaded))
    a.why = c.decode_path == kCpuPath || c.prefill_path == kCpuPath ? "the CPU path's own archive (another representation)"
            : c.rounds != loaded.rounds                             ? "another rounds kernel (another load)"
            : c.pass_rows != loaded.pass_rows || c.borrowed_scratch != loaded.borrowed_scratch ? "other prompt passes (workspace)"
            : c.drafter_freed                                                        ? "the drafter's memory freed (a reload)"
            : c.drafter != loaded.drafter ? "the speculation chooser's width 0 drafts nothing a round at a time"
            : c.gpu_order != loaded.gpu_order ? "the hybrid's other mode, which this load does not take"
                                              : "another plan than the load's";
  else if (c.decode_path != kMapped && c.decode_path != kHybrid)
    a.why = "the CPU path's own archive (another representation)";
  else {
    a.live = true;
    a.hybrid_mode = both && c.decode_path == kHybrid ? (c.gpu_order ? 2 : 1) : -1;
    a.hybrid_start = c.decode_path == kMapped ? 0
                     : int(std::lround(255 * (c.gpu_order ? whole_pair_share(in.rates) : hybrid_share(in.rates, c.rounds))));
  }
  return a;
}

}  // namespace flyx::plan
