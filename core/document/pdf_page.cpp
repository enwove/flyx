// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_page.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::document::pdf {
namespace {

struct M {
  double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
};
// p * x then * y, as PDF composes them (row vectors).
M mul(const M& x, const M& y) {
  return {x.a * y.a + x.b * y.c,       x.a * y.b + x.b * y.d,       x.c * y.a + x.d * y.c,
          x.c * y.b + x.d * y.d,       x.e * y.a + x.f * y.c + y.e, x.e * y.b + x.f * y.d + y.f};
}
M matrix(const Obj* ops) {
  M m{num(ops[0], 1), num(ops[1]), num(ops[2]), num(ops[3], 1), num(ops[4]), num(ops[5])};
  for (double* v : {&m.a, &m.b, &m.c, &m.d, &m.e, &m.f})
    if (!std::isfinite(*v)) *v = 0;
  return m;
}

constexpr size_t kMaxOperators = size_t(4) << 20;  // a page's operators, its forms' included

class PageReader {
 public:
  // A page's text may take what the document's text budget has left.
  explicit PageReader(Doc& doc) : doc_(doc), b_(doc.budget()), cap_(doc.budget()->text) {}
  std::string text;
  Image largest;

  void run(const Obj& page, const Obj* resources) {
    const Obj& contents = doc_.at(page, "Contents");
    std::string data, part, why;
    if (contents.t == Obj::kStream) {
      doc_.decode(contents, &data, nullptr, &why);
    } else if (contents.t == Obj::kArr) {
      // Every part is spent from the budget as it is decoded (a raw stream named many times too), and the page's
      // content together is at most kMaxStream.
      for (const auto& c : contents.a) {
        const Obj& s = doc_.get(c);
        if (s.t == Obj::kStream && doc_.decode(s, &part, nullptr, &why)) {
          if (data.size() + part.size() + 1 > kMaxStream) {
            if (b_->ok()) b_->hit = Budget::kExpand;
            return;
          }
          data += part;
          data += '\n';
        }
        if (!b_->ok()) return;
      }
    }
    if (!b_->take(&b_->content, data.size(), Budget::kContent)) return;
    State st;
    interpret(data, resources ? *resources : kNull, st, 0);
  }

 private:
  struct State {
    M ctm, tm, tlm;
    double tc = 0, tw = 0, th = 1, tl = 0, ts = 0, size = 0;
    const Font* font = nullptr;
  };

  double glyph_height(const State& st) const {
    const double bc = st.size * st.tm.c, bd = st.size * st.tm.d;
    const double start_c = bc * st.ctm.a + bd * st.ctm.c;
    const double start_d = bc * st.ctm.b + bd * st.ctm.d;
    const double h = start_c == 0 ? std::abs(start_d) : start_d == 0 ? std::abs(start_c) : std::hypot(start_c, start_d);
    return h > 1e-9 ? h : std::max(1e-3, std::abs(st.size));
  }

  // The text of a string shown in the current font, each glyph a step of work; the page's text stops the document
  // (kText) the moment it passes what the document's text budget has left.
  void show_with_height(State& st, const std::string& bytes, double height) {
    if (!st.font || bytes.empty()) return;
    const Font& f = *st.font;
    const double be = st.ts * st.tm.c + st.tm.e, bf = st.ts * st.tm.d + st.tm.f;
    const double start_e = be * st.ctm.a + bf * st.ctm.c + st.ctm.e;
    const double start_f = be * st.ctm.b + bf * st.ctm.d + st.ctm.f;
    if (have_last_) {
      const double dy = start_f - last_y_, scale = std::max(height, last_h_);
      if (std::abs(dy) > 0.5 * scale) {
        if (!text.empty() && text.back() != '\n') text.push_back('\n');
      } else {
        const double dx = start_e - last_x_;
        if ((dx > 0.15 * height || dx < -0.5 * scale) && !text.empty() && text.back() != ' ' && text.back() != '\n')
          text.push_back(' ');
      }
    }
    const double tm_a = st.tm.a, tm_b = st.tm.b;
    const CMap* const tu = f.to_unicode.get();
    if (!f.composite) {
      for (size_t i = 0; i < bytes.size(); ++i) {
        if (!b_->step_fast()) return;
        if (text.size() > cap_) {
          if (b_->ok()) b_->hit = Budget::kText;
          return;
        }
        const uint32_t code = uint8_t(bytes[i]);
        uint32_t cp = 0;
        const size_t before = text.size();
        if (tu && tu->unicode(code, &text)) {
          cp = before < text.size() ? uint8_t(text[before]) : 0;
        } else {
          cp = f.simple[code];
          if (cp) put_text(cp, &text);
          else if (!f.symbolic && code >= 0x20 && code < 0x7f) put_text(cp = code, &text);
        }
        const double w = f.width(code, cp) * f.scale;
        const double tx = (w * st.size + st.tc + (code == 32 ? st.tw : 0)) * st.th;
        st.tm.e += tx * tm_a;
        st.tm.f += tx * tm_b;
      }
    } else {
      for (size_t i = 0; i < bytes.size();) {
        if (!b_->step_fast()) return;
        if (text.size() > cap_) {
          if (b_->ok()) b_->hit = Budget::kText;
          return;
        }
        const int len = f.encoding                   ? f.encoding->code_length(bytes, i, f.code_bytes)
                        : !f.identity && tu          ? tu->code_length(bytes, i, f.code_bytes)
                                                     : std::min<int>(f.code_bytes, int(bytes.size() - i));
        const size_t step = size_t(std::max(len, 1));
        const uint32_t code = code_of(std::string_view(bytes).substr(i, step));
        i += step;
        uint32_t cp = 0;
        const size_t before = text.size();
        if (tu && tu->unicode(code, &text)) {
          cp = before < text.size() ? uint8_t(text[before]) : 0;
        } else if (f.utf16) {
          cp = code;
          put_text(code, &text);
        }
        const double w = f.width(code, cp) * f.scale;
        const double tx = (w * st.size + st.tc + (len == 1 && code == 32 ? st.tw : 0)) * st.th;
        st.tm.e += tx * tm_a;
        st.tm.f += tx * tm_b;
      }
    }
    const double end_be = st.ts * st.tm.c + st.tm.e, end_bf = st.ts * st.tm.d + st.tm.f;
    last_x_ = end_be * st.ctm.a + end_bf * st.ctm.c + st.ctm.e;
    last_y_ = start_f;
    last_h_ = height;
    have_last_ = true;
  }

  void show(State& st, const Obj& string) {
    if (string.t == Obj::kStr && st.font && !string.s.empty()) show_with_height(st, string.s, glyph_height(st));
  }

  void line(State& st, double tx, double ty) {
    st.tlm.e += tx * st.tlm.a + ty * st.tlm.c;
    st.tlm.f += tx * st.tlm.b + ty * st.tlm.d;
    st.tm = st.tlm;
  }

  void inline_image(Lexer& L) {
    // The image dictionary up to ID, then its data up to an EI between white space.
    for (;;) {
      Obj v;
      if (L.value(&v)) continue;
      if (L.end()) return;
      const std::string_view w = L.word();
      if (w == "ID") break;
      if (w.empty()) ++L.i;
    }
    if (L.i < L.n) ++L.i;
    const size_t from = L.i;
    L.i = L.n;
    for (size_t j = from; j + 1 < L.n;) {
      const auto* hit = static_cast<const uint8_t*>(std::memchr(L.p + j, 'E', L.n - 1 - j));
      if (!hit) break;
      j = size_t(hit - L.p);
      if (L.p[j + 1] == 'I' && (j == 0 || ws(L.p[j - 1])) && (j + 2 >= L.n || ws(L.p[j + 2]))) {
        L.i = j + 2;
        break;
      }
      ++j;
    }
    L.scanned(from);
  }

  // A content stream as it runs: its page's or its form's resources, and the graphics state.
  struct Content {
    const Obj& resources;
    State st;
    int depth = 0;
    std::vector<State> saved;  // by q, for Q
  };

  // The operands before an operator: the first kKept of them.
  class Operands {
   public:
    static constexpr size_t kKept = 64;
    Operands() { v_.reserve(16); }
    Obj* next() { return n_ == kKept ? &past_ : n_ == v_.size() ? &v_.emplace_back() : &v_[n_]; }
    void keep() { n_ += n_ < kKept; }
    void clear() { n_ = 0; }
    bool has(size_t n) const { return n_ >= n; }
    const Obj& last(size_t back = 0) const { return v_[n_ - 1 - back]; }
    double number(size_t back = 0, double other = 0) const { return num(last(back), other); }
    M last_matrix() const { return matrix(&v_[n_ - 6]); }

   private:
    std::vector<Obj> v_;
    size_t n_ = 0;
    Obj past_;
  };

  // An operator of one or two letters as a number (0 for any other: none that matters here is longer).
  static constexpr uint32_t op_code(std::string_view op) {
    if (op.size() == 1) return uint8_t(op[0]);
    return op.size() == 2 ? uint32_t(uint8_t(op[0])) << 8 | uint8_t(op[1]) : 0;
  }

  // A content stream's operators.  Its operands are steps of work and, until their operator has run, an allowance
  // of transient objects (an operand of more objects than that stops the document).
  void interpret(std::string_view content, const Obj& resources, const State& st, int depth) {
    uint64_t allowance = kMaxTransient;
    Lexer L{reinterpret_cast<const uint8_t*>(content.data()), content.size(), 0, b_, &allowance, false, false, false};
    Content c{resources, st, depth, {}};
    Operands args;
    for (;;) {
      if (L.value(args.next())) {
        args.keep();
        continue;
      }
      if (L.stopped() || L.end() || !b_->ok() || ++operators_ > kMaxOperators) break;
      const std::string_view op = L.word();
      if (op.empty()) ++L.i;
      else if (op == "BI") inline_image(L);
      else operate(op_code(op), args, c);
      args.clear();
      allowance = kMaxTransient;
    }
  }

  void operate(uint32_t op, const Operands& a, Content& c) {
    State& st = c.st;
    switch (op) {
      case op_code("q"):
        if (c.saved.size() < 64) c.saved.push_back(st);
        break;
      case op_code("Q"):
        if (!c.saved.empty()) {  // all but where the text stands
          const M tm = st.tm, tlm = st.tlm;
          st = c.saved.back();
          st.tm = tm;
          st.tlm = tlm;
          c.saved.pop_back();
        }
        break;
      case op_code("cm"):
        if (a.has(6)) st.ctm = mul(a.last_matrix(), st.ctm);
        break;
      case op_code("BT"): st.tm = st.tlm = M{}; break;
      case op_code("Tc"):
        if (a.has(1)) st.tc = a.number();
        break;
      case op_code("Tw"):
        if (a.has(1)) st.tw = a.number();
        break;
      case op_code("Tz"):
        if (a.has(1)) st.th = a.number(0, 100) / 100;
        break;
      case op_code("TL"):
        if (a.has(1)) st.tl = a.number();
        break;
      case op_code("Ts"):
        if (a.has(1)) st.ts = a.number();
        break;
      case op_code("Tf"):
        if (a.has(2)) {
          if (a.last(1).t == Obj::kName) st.font = doc_.font(c.resources, a.last(1).s);
          st.size = a.number();
        }
        break;
      case op_code("Tm"):
        if (a.has(6)) st.tm = st.tlm = a.last_matrix();
        break;
      case op_code("Td"):
        if (a.has(2)) line(st, a.number(1), a.number());
        break;
      case op_code("TD"):
        if (a.has(2)) {
          st.tl = -a.number();
          line(st, a.number(1), a.number());
        }
        break;
      case op_code("T*"): line(st, 0, -st.tl); break;
      case op_code("Tj"):
        if (a.has(1)) show(st, a.last());
        break;
      case op_code("TJ"):
        if (a.has(1)) show_spaced(st, a.last().a);
        break;
      case op_code("'"):
        if (a.has(1)) {
          line(st, 0, -st.tl);
          show(st, a.last());
        }
        break;
      case op_code("\""):
        if (a.has(3)) {
          st.tw = a.number(2);
          st.tc = a.number(1);
          line(st, 0, -st.tl);
          show(st, a.last());
        }
        break;
      case op_code("Do"):
        if (a.has(1) && a.last().t == Obj::kName && b_->step())
          draw(doc_.at(doc_.at(c.resources, "XObject"), a.last().s), c);
        break;
      default: break;
    }
  }

  // Strings with the space between them, in thousandths of the font's size.
  void show_spaced(State& st, const std::vector<Obj>& items) {
    const double height = st.font ? glyph_height(st) : 0;
    for (const Obj& item : items) {
      if (item.t == Obj::kStr) {
        show_with_height(st, item.s, height);
      } else if (item.t == Obj::kNum) {
        const double tx = -item.n / 1000 * st.size * st.th;
        st.tm.e += tx * st.tm.a;
        st.tm.f += tx * st.tm.b;
      }
    }
  }

  // An image, of which the page's largest is kept, or a form: a content stream of its own, run once at a time.
  void draw(const Obj& x, const Content& c) {
    const Obj& subtype = doc_.at(x, "Subtype");
    if (subtype.s == "Image") {
      const int w = int(whole(doc_.at(x, "Width"), 0, 0, 1000000));
      const int h = int(whole(doc_.at(x, "Height"), 0, 0, 1000000));
      if (int64_t(w) * h > int64_t(largest.w) * largest.h) largest = {&x, w, h};
    } else if (subtype.s == "Form" && c.depth < 8 && active_.insert(&x).second) {
      if (const std::string* form = doc_.form(x); form && b_->take(&b_->content, form->size(), Budget::kContent)) {
        State inner = c.st;
        if (const Obj& own = doc_.at(x, "Matrix"); own.a.size() >= 6) {
          Obj m[6];
          for (size_t k = 0; k < 6; ++k) m[k] = doc_.get(own.a[k]);
          inner.ctm = mul(matrix(m), c.st.ctm);
        }
        const Obj& own = doc_.at(x, "Resources");
        interpret(*form, own.dict() ? own : c.resources, inner, c.depth + 1);
      }
      active_.erase(&x);
    }
  }

  Doc& doc_;
  Budget* b_;
  size_t cap_;
  bool have_last_ = false;
  double last_x_ = 0, last_y_ = 0, last_h_ = 0;
  size_t operators_ = 0;
  std::unordered_set<const Obj*> active_;
};

}  // namespace

PageContent read_page(Doc& doc, const Doc::Page& page) {
  PageReader reader(doc);
  reader.run(*page.dict, page.resources);
  return {std::move(reader.text), reader.largest};
}

}  // namespace flyx::document::pdf
