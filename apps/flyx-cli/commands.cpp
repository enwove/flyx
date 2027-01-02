// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-cli/commands.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <utility>

#include "core/os/os.h"
#include "core/os/path.h"
#include "core/render/chat_json.h"

namespace flyx::cli {

const Command* find_command(std::string_view name) {
  static constexpr Command kCommands[] = {
      {"run", cmd_run, true},         {"chat", cmd_chat, true},         {"bench", cmd_bench, true},
      {"capture", cmd_capture, true}, {"score", cmd_score, true},       {"solve-plan", cmd_solve_plan, true},
      {"tokenize", cmd_tokenize, false}, {"template", cmd_template, false},
  };
  const auto* at = std::find_if(std::begin(kCommands), std::end(kCommands),
                                [&](const Command& c) { return c.name == name; });
  return at == std::end(kCommands) ? nullptr : at;
}

int fail(const std::string& why, int status) {
  std::fprintf(stderr, "error: %s\n", why.c_str());
  return status;
}

void print(std::string_view text) {
  std::fwrite(text.data(), 1, text.size(), stdout);
  std::fflush(stdout);
}

int write_output(const std::string& text, const std::string& file) {
  if (file.empty()) return print(text), 0;
  std::ofstream f(os::to_path(file), std::ios::binary);
  f << text;
  f.close();
  return f ? 0 : fail("cannot write " + file);
}

std::string widths_str(const Engine& e) {
  std::string s;
  for (size_t i = 0; i < e.widths().size(); ++i) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s%s (%.1f ms)", i ? ", " : "", e.round_name(i).c_str(), e.round_ms()[i]);
    s += buf;
  }
  return s;
}

std::unique_ptr<Engine> load(const Args& a) {
  EngineOptions o = a.engine;
  o.verbose = a.verbose;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(a.model, o, &err)) std::exit(fail(err));
  if (a.verbose) {
    std::fprintf(stderr, "backend %s, widths %s\n", e->backend_name().c_str(), widths_str(*e).c_str());
    std::fprintf(stderr, "workload %s\n", e->workload_text().c_str());
  }
  return e;
}

ChatMessage msg(const std::string& role, const std::string& content) {
  ChatMessage m;
  m.role = role;
  m.content = content;
  return m;
}

bool read_messages(const std::string& file, std::vector<ChatMessage>* messages, std::vector<ojson>* tools,
                   std::string* err) {
  std::ifstream f(os::to_path(file));
  if (!f) return *err = "cannot read " + file, false;
  const ojson j = ojson::parse(f, nullptr, false);
  if (j.is_discarded() || (!j.is_array() && (!j.is_object() || !j.contains("messages"))))
    return *err = file + " is not valid messages JSON", false;
  if (!messages_from_openai(j.is_object() ? j["messages"] : j, messages, err)) return false;
  return !j.is_object() || !j.contains("tools") || tools_from_openai(j["tools"], tools, err);
}

PreparedRequest prepare(Engine& e, const Session& s, const Request& rq, bool branch_points) {
  std::string err;
  RenderedChat rc;
  PreparedRequest p;
  if (!render_request(e.chat(), e.tokenizer(), rq, &rc, &err, branch_points) ||
      !prepare_request(e, s, rq, rc, &p, &err))
    std::exit(fail(err));
  return p;
}

namespace {

bool solve3(double m[3][3], double r[3], double out[3]) {  // Gaussian elimination, partial pivoting
  int row[3] = {0, 1, 2};
  for (int c = 0; c < 3; ++c) {
    int best = c;
    for (int i = c + 1; i < 3; ++i)
      if (std::abs(m[row[i]][c]) > std::abs(m[row[best]][c])) best = i;
    std::swap(row[c], row[best]);
    const double piv = m[row[c]][c];
    if (std::abs(piv) < 1e-12) return false;
    for (int i = c + 1; i < 3; ++i) {
      const double f = m[row[i]][c] / piv;
      for (int j = c; j < 3; ++j) m[row[i]][j] -= f * m[row[c]][j];
      r[row[i]] -= f * r[row[c]];
    }
  }
  for (int c = 2; c >= 0; --c) {
    double v = r[row[c]];
    for (int j = c + 1; j < 3; ++j) v -= m[row[c]][j] * out[j];
    out[c] = v / m[row[c]][c];
  }
  return true;
}

}  // namespace

// The time left: a token at position p costs a + b p (its attention reads the p before it), so the time a pass ends
// is c + a (p - p0) + b (p^2 - p0^2) / 2 from position p0 on, c the time the first passes were launched ahead of the
// device; c, a and b fitted (least squares) to the passes past the first second.  A rate alone says a long document's
// prefill ends sooner than it does.
std::function<void(int, int)> prefill_progress() {
  if (!os::stderr_is_terminal()) return {};
  struct Shown {
    double start = 0, last = 0;
    double p0 = -1;                     // the tokens reused (the first call's)
    double mm[3][3] = {}, mr[3] = {};   // the fit's normal equations, over (1, u, v): u, v the terms scaled to 0..1
    int fitted = 0;                     // passes in them
    size_t width = 0;                   // of the line on the terminal, 0: none
  };
  auto st = std::make_shared<Shown>();
  return [st](int done, int total) {
    const double now = os::now_ms();
    if (st->p0 < 0) st->p0 = done, st->start = now;
    const double p0 = st->p0, span = std::max(1.0, total - p0);
    const double sq = std::max(1.0, (double(total) * total - p0 * p0) / 2);
    const double f[3] = {1, (done - p0) / span, (double(done) * done - p0 * p0) / 2 / sq};
    const double t = (now - st->start) / 1000;
    if (t >= 1) {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) st->mm[i][j] += f[i] * f[j];
        st->mr[i] += f[i] * t;
      }
      ++st->fitted;
    }
    std::string line;
    if (done < total) {
      if (t < 1 || now - st->last < 500) return;
      double m[3][3], r[3], k[3] = {0, 0, 0};
      std::copy(&st->mm[0][0], &st->mm[0][0] + 9, &m[0][0]);
      std::copy(st->mr, st->mr + 3, r);
      double end = 0;  // when the last pass ends: the fit at u = v = 1, or, too few passes to tell, the rate alone
      if (st->fitted >= 4 && solve3(m, r, k) && k[1] >= 0 && k[2] >= 0) end = k[0] + k[1] + k[2];
      else if (done > p0) end = t * span / (done - p0);
      const int left = int(std::max(0.0, end - t));
      char buf[160];
      std::snprintf(buf, sizeof(buf), "prefill %d / %d tokens (%d%%), %.0f tokens/s, about %d:%02d left", done, total,
                    int(100.0 * done / total), (done - p0) / t, left / 60, left % 60);
      line = buf;
    } else if (st->width == 0) {
      return;
    }
    st->last = now;
    // Over the last line: the new one, blanks where the last was longer; the cursor back at the start once wiped.
    const std::string blanks(st->width > line.size() ? st->width - line.size() : 0, ' ');
    std::fprintf(stderr, "\r%s%s%s", line.c_str(), blanks.c_str(), line.empty() ? "\r" : "");
    st->width = line.size();
  };
}

}  // namespace flyx::cli
