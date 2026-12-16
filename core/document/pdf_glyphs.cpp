// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_glyphs.h"

#include <algorithm>
#include <array>

namespace flyx::document::pdf {
namespace {

// WinAnsiEncoding's 0x80-0x9F (Windows code page 1252); the rest of it is Latin-1.
constexpr uint16_t kWinAnsiHigh[32] = {
    0x20ac, 0, 0x201a, 0x0192, 0x201e, 0x2026, 0x2020, 0x2021, 0x02c6, 0x2030, 0x0160, 0x2039,
    0x0152, 0, 0x017d, 0, 0, 0x2018, 0x2019, 0x201c, 0x201d, 0x2022, 0x2013, 0x2014,
    0x02dc, 0x2122, 0x0161, 0x203a, 0x0153, 0, 0x017e, 0x0178};

// MacRomanEncoding's 0x80-0xFF; below that, ASCII.
constexpr uint16_t kMacRomanHigh[128] = {
    0x00c4, 0x00c5, 0x00c7, 0x00c9, 0x00d1, 0x00d6, 0x00dc, 0x00e1, 0x00e0, 0x00e2, 0x00e4, 0x00e3,
    0x00e5, 0x00e7, 0x00e9, 0x00e8, 0x00ea, 0x00eb, 0x00ed, 0x00ec, 0x00ee, 0x00ef, 0x00f1, 0x00f3,
    0x00f2, 0x00f4, 0x00f6, 0x00f5, 0x00fa, 0x00f9, 0x00fb, 0x00fc, 0x2020, 0x00b0, 0x00a2, 0x00a3,
    0x00a7, 0x2022, 0x00b6, 0x00df, 0x00ae, 0x00a9, 0x2122, 0x00b4, 0x00a8, 0x2260, 0x00c6, 0x00d8,
    0x221e, 0x00b1, 0x2264, 0x2265, 0x00a5, 0x00b5, 0x2202, 0x2211, 0x220f, 0x03c0, 0x222b, 0x00aa,
    0x00ba, 0x03a9, 0x00e6, 0x00f8, 0x00bf, 0x00a1, 0x00ac, 0x221a, 0x0192, 0x2248, 0x2206, 0x00ab,
    0x00bb, 0x2026, 0x00a0, 0x00c0, 0x00c3, 0x00d5, 0x0152, 0x0153, 0x2013, 0x2014, 0x201c, 0x201d,
    0x2018, 0x2019, 0x00f7, 0x25ca, 0x00ff, 0x0178, 0x2044, 0x00a4, 0x2039, 0x203a, 0xfb01, 0xfb02,
    0x2021, 0x00b7, 0x201a, 0x201e, 0x2030, 0x00c2, 0x00ca, 0x00c1, 0x00cb, 0x00c8, 0x00cd, 0x00ce,
    0x00cf, 0x00cc, 0x00d3, 0x00d4, 0, 0x00d2, 0x00da, 0x00db, 0x00d9, 0x0131, 0x02c6, 0x02dc,
    0x00af, 0x02d8, 0x02d9, 0x02da, 0x00b8, 0x02dd, 0x02db, 0x02c7};

// StandardEncoding's 0xA0-0xFF; below that, ASCII but for 0x27 (quoteright) and 0x60 (quoteleft).
constexpr uint16_t kStandardHigh[96] = {
    0, 0x00a1, 0x00a2, 0x00a3, 0x2044, 0x00a5, 0x0192, 0x00a7, 0x00a4, 0x0027, 0x201c, 0x00ab,
    0x2039, 0x203a, 0xfb01, 0xfb02, 0, 0x2013, 0x2020, 0x2021, 0x00b7, 0, 0x00b6, 0x2022,
    0x201a, 0x201e, 0x201d, 0x00bb, 0x2026, 0x2030, 0, 0x00bf, 0, 0x0060, 0x00b4, 0x02c6,
    0x02dc, 0x00af, 0x02d8, 0x02d9, 0x00a8, 0, 0x02da, 0x00b8, 0, 0x02dd, 0x02db, 0x02c7,
    0x2014, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0x00c6, 0, 0x00aa, 0, 0, 0, 0,
    0x0141, 0x00d8, 0x0152, 0x00ba, 0, 0, 0, 0, 0, 0x00e6, 0, 0,
    0, 0x0131, 0, 0, 0x0142, 0x00f8, 0x0153, 0x00df, 0, 0, 0, 0};

struct Named {
  const char* name;
  uint32_t cp;
};

// Glyph names by their usual meaning: ASCII punctuation and digits, Latin-1, the WinAnsi and MacRoman extras,
// ligatures, and the Latin Extended-A, Greek and symbol names common in text fonts.  Single letters are handled apart.
constexpr Named kNames[] = {
    {"space", 0x20}, {"exclam", 0x21}, {"quotedbl", 0x22}, {"numbersign", 0x23}, {"dollar", 0x24},
    {"percent", 0x25}, {"ampersand", 0x26}, {"quotesingle", 0x27}, {"parenleft", 0x28}, {"parenright", 0x29},
    {"asterisk", 0x2a}, {"plus", 0x2b}, {"comma", 0x2c}, {"hyphen", 0x2d}, {"period", 0x2e}, {"slash", 0x2f},
    {"zero", 0x30}, {"one", 0x31}, {"two", 0x32}, {"three", 0x33}, {"four", 0x34}, {"five", 0x35}, {"six", 0x36},
    {"seven", 0x37}, {"eight", 0x38}, {"nine", 0x39}, {"colon", 0x3a}, {"semicolon", 0x3b}, {"less", 0x3c},
    {"equal", 0x3d}, {"greater", 0x3e}, {"question", 0x3f}, {"at", 0x40}, {"bracketleft", 0x5b},
    {"backslash", 0x5c}, {"bracketright", 0x5d}, {"asciicircum", 0x5e}, {"underscore", 0x5f}, {"grave", 0x60},
    {"braceleft", 0x7b}, {"bar", 0x7c}, {"braceright", 0x7d}, {"asciitilde", 0x7e},
    {"exclamdown", 0xa1}, {"cent", 0xa2}, {"sterling", 0xa3}, {"currency", 0xa4}, {"yen", 0xa5},
    {"brokenbar", 0xa6}, {"section", 0xa7}, {"dieresis", 0xa8}, {"copyright", 0xa9}, {"ordfeminine", 0xaa},
    {"guillemotleft", 0xab}, {"logicalnot", 0xac}, {"sfthyphen", 0xad}, {"registered", 0xae}, {"macron", 0xaf},
    {"degree", 0xb0}, {"plusminus", 0xb1}, {"twosuperior", 0xb2}, {"threesuperior", 0xb3}, {"acute", 0xb4},
    {"mu", 0xb5}, {"paragraph", 0xb6}, {"periodcentered", 0xb7}, {"cedilla", 0xb8}, {"onesuperior", 0xb9},
    {"ordmasculine", 0xba}, {"guillemotright", 0xbb}, {"onequarter", 0xbc}, {"onehalf", 0xbd},
    {"threequarters", 0xbe}, {"questiondown", 0xbf}, {"Agrave", 0xc0}, {"Aacute", 0xc1}, {"Acircumflex", 0xc2},
    {"Atilde", 0xc3}, {"Adieresis", 0xc4}, {"Aring", 0xc5}, {"AE", 0xc6}, {"Ccedilla", 0xc7}, {"Egrave", 0xc8},
    {"Eacute", 0xc9}, {"Ecircumflex", 0xca}, {"Edieresis", 0xcb}, {"Igrave", 0xcc}, {"Iacute", 0xcd},
    {"Icircumflex", 0xce}, {"Idieresis", 0xcf}, {"Eth", 0xd0}, {"Ntilde", 0xd1}, {"Ograve", 0xd2},
    {"Oacute", 0xd3}, {"Ocircumflex", 0xd4}, {"Otilde", 0xd5}, {"Odieresis", 0xd6}, {"multiply", 0xd7},
    {"Oslash", 0xd8}, {"Ugrave", 0xd9}, {"Uacute", 0xda}, {"Ucircumflex", 0xdb}, {"Udieresis", 0xdc},
    {"Yacute", 0xdd}, {"Thorn", 0xde}, {"germandbls", 0xdf}, {"agrave", 0xe0}, {"aacute", 0xe1},
    {"acircumflex", 0xe2}, {"atilde", 0xe3}, {"adieresis", 0xe4}, {"aring", 0xe5}, {"ae", 0xe6},
    {"ccedilla", 0xe7}, {"egrave", 0xe8}, {"eacute", 0xe9}, {"ecircumflex", 0xea}, {"edieresis", 0xeb},
    {"igrave", 0xec}, {"iacute", 0xed}, {"icircumflex", 0xee}, {"idieresis", 0xef}, {"eth", 0xf0},
    {"ntilde", 0xf1}, {"ograve", 0xf2}, {"oacute", 0xf3}, {"ocircumflex", 0xf4}, {"otilde", 0xf5},
    {"odieresis", 0xf6}, {"divide", 0xf7}, {"oslash", 0xf8}, {"ugrave", 0xf9}, {"uacute", 0xfa},
    {"ucircumflex", 0xfb}, {"udieresis", 0xfc}, {"yacute", 0xfd}, {"thorn", 0xfe}, {"ydieresis", 0xff},
    {"Euro", 0x20ac}, {"quotesinglbase", 0x201a}, {"florin", 0x0192}, {"quotedblbase", 0x201e},
    {"ellipsis", 0x2026}, {"dagger", 0x2020}, {"daggerdbl", 0x2021}, {"circumflex", 0x02c6},
    {"perthousand", 0x2030}, {"Scaron", 0x0160}, {"guilsinglleft", 0x2039}, {"OE", 0x0152}, {"Zcaron", 0x017d},
    {"quoteleft", 0x2018}, {"quoteright", 0x2019}, {"quotedblleft", 0x201c}, {"quotedblright", 0x201d},
    {"bullet", 0x2022}, {"endash", 0x2013}, {"emdash", 0x2014}, {"tilde", 0x02dc}, {"trademark", 0x2122},
    {"scaron", 0x0161}, {"guilsinglright", 0x203a}, {"oe", 0x0153}, {"zcaron", 0x017e}, {"Ydieresis", 0x0178},
    {"fi", 0xfb01}, {"fl", 0xfb02}, {"ff", 0xfb00}, {"ffi", 0xfb03}, {"ffl", 0xfb04}, {"dotlessi", 0x0131},
    {"dotlessj", 0x0237}, {"Lslash", 0x0141}, {"lslash", 0x0142}, {"caron", 0x02c7}, {"ring", 0x02da},
    {"ogonek", 0x02db}, {"hungarumlaut", 0x02dd}, {"breve", 0x02d8}, {"dotaccent", 0x02d9}, {"fraction", 0x2044},
    {"minus", 0x2212}, {"nbspace", 0xa0}, {"nonbreakingspace", 0xa0}, {"notequal", 0x2260}, {"infinity", 0x221e},
    {"lessequal", 0x2264}, {"greaterequal", 0x2265}, {"partialdiff", 0x2202}, {"summation", 0x2211},
    {"product", 0x220f}, {"integral", 0x222b}, {"radical", 0x221a}, {"approxequal", 0x2248}, {"Delta", 0x2206},
    {"lozenge", 0x25ca}, {"arrowleft", 0x2190}, {"arrowup", 0x2191}, {"arrowright", 0x2192},
    {"arrowdown", 0x2193}, {"arrowboth", 0x2194}, {"minute", 0x2032}, {"second", 0x2033}, {"checkmark", 0x2713},
    {"Amacron", 0x0100}, {"amacron", 0x0101}, {"Abreve", 0x0102}, {"abreve", 0x0103}, {"Aogonek", 0x0104},
    {"aogonek", 0x0105}, {"Cacute", 0x0106}, {"cacute", 0x0107}, {"Ccaron", 0x010c}, {"ccaron", 0x010d},
    {"Dcaron", 0x010e}, {"dcaron", 0x010f}, {"Dcroat", 0x0110}, {"dcroat", 0x0111}, {"Emacron", 0x0112},
    {"emacron", 0x0113}, {"Edotaccent", 0x0116}, {"edotaccent", 0x0117}, {"Eogonek", 0x0118}, {"eogonek", 0x0119},
    {"Ecaron", 0x011a}, {"ecaron", 0x011b}, {"Gbreve", 0x011e}, {"gbreve", 0x011f}, {"Imacron", 0x012a},
    {"imacron", 0x012b}, {"Iogonek", 0x012e}, {"iogonek", 0x012f}, {"Idotaccent", 0x0130}, {"Lacute", 0x0139},
    {"lacute", 0x013a}, {"Lcaron", 0x013d}, {"lcaron", 0x013e}, {"Nacute", 0x0143}, {"nacute", 0x0144},
    {"Ncaron", 0x0147}, {"ncaron", 0x0148}, {"Omacron", 0x014c}, {"omacron", 0x014d}, {"Ohungarumlaut", 0x0150},
    {"ohungarumlaut", 0x0151}, {"Racute", 0x0154}, {"racute", 0x0155}, {"Rcaron", 0x0158}, {"rcaron", 0x0159},
    {"Sacute", 0x015a}, {"sacute", 0x015b}, {"Scedilla", 0x015e}, {"scedilla", 0x015f}, {"Tcaron", 0x0164},
    {"tcaron", 0x0165}, {"Tcommaaccent", 0x0162}, {"tcommaaccent", 0x0163}, {"Umacron", 0x016a},
    {"umacron", 0x016b}, {"Uring", 0x016e}, {"uring", 0x016f}, {"Uhungarumlaut", 0x0170}, {"uhungarumlaut", 0x0171},
    {"Uogonek", 0x0172}, {"uogonek", 0x0173}, {"Zacute", 0x0179}, {"zacute", 0x017a}, {"Zdotaccent", 0x017b},
    {"zdotaccent", 0x017c}, {"Alpha", 0x0391}, {"Beta", 0x0392}, {"Gamma", 0x0393}, {"Epsilon", 0x0395},
    {"Zeta", 0x0396}, {"Eta", 0x0397}, {"Theta", 0x0398}, {"Iota", 0x0399}, {"Kappa", 0x039a}, {"Lambda", 0x039b},
    {"Mu", 0x039c}, {"Nu", 0x039d}, {"Xi", 0x039e}, {"Omicron", 0x039f}, {"Pi", 0x03a0}, {"Rho", 0x03a1},
    {"Sigma", 0x03a3}, {"Tau", 0x03a4}, {"Upsilon", 0x03a5}, {"Phi", 0x03a6}, {"Chi", 0x03a7}, {"Psi", 0x03a8},
    {"Omega", 0x03a9}, {"alpha", 0x03b1}, {"beta", 0x03b2}, {"gamma", 0x03b3}, {"delta", 0x03b4},
    {"epsilon", 0x03b5}, {"zeta", 0x03b6}, {"eta", 0x03b7}, {"theta", 0x03b8}, {"iota", 0x03b9}, {"kappa", 0x03ba},
    {"lambda", 0x03bb}, {"nu", 0x03bd}, {"xi", 0x03be}, {"omicron", 0x03bf}, {"pi", 0x03c0}, {"rho", 0x03c1},
    {"sigma1", 0x03c2}, {"sigma", 0x03c3}, {"tau", 0x03c4}, {"upsilon", 0x03c5}, {"phi", 0x03c6}, {"chi", 0x03c7},
    {"psi", 0x03c8}, {"omega", 0x03c9}};

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

bool scalar(uint32_t cp) { return cp > 0 && cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff); }

// One component of a name ("eacute", "uni00E9", "u1F600", "A").
bool component(std::string_view name, uint32_t out[4], int* n) {
  constexpr size_t kMask = 511;
  auto hash_sv = [](std::string_view s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
      h ^= c;
      h *= 16777619u;
    }
    return h;
  };
  static const auto table = [&] {
    std::array<Named, kMask + 1> t{};
    for (const auto& e : kNames) {
      size_t slot = hash_sv(e.name) & kMask;
      while (t[slot].name) slot = (slot + 1) & kMask;
      t[slot] = e;
    }
    return t;
  }();
  if (name.size() == 1 && ((name[0] >= 'A' && name[0] <= 'Z') || (name[0] >= 'a' && name[0] <= 'z'))) {
    if (*n >= 4) return false;
    out[(*n)++] = uint32_t(name[0]);
    return true;
  }
  // "uniXXXX..." (code units of 4 hex digits) or "uXXXX" to "uXXXXXX": names that are not hex ("uring") are looked up.
  auto hex = [](std::string_view digits, uint32_t* cp) {
    *cp = 0;
    for (const char c : digits) {
      const int d = hex_digit(c);
      if (d < 0) return false;
      *cp = *cp * 16 + uint32_t(d);
    }
    return !digits.empty();
  };
  if (name.size() >= 7 && name.starts_with("uni") && (name.size() - 3) % 4 == 0) {
    uint32_t cps[4];
    int k = 0;
    bool all = true;
    for (size_t i = 3; i < name.size() && all; i += 4) {
      uint32_t cp = 0;
      all = k < 4 && hex(name.substr(i, 4), &cp) && scalar(cp);
      if (all) cps[k++] = cp;
    }
    if (all) {
      if (*n + k > 4) return false;
      for (int i = 0; i < k; ++i) out[(*n)++] = cps[i];
      return true;
    }
  }
  if (name.size() >= 5 && name.size() <= 7 && name[0] == 'u') {
    uint32_t cp = 0;
    if (hex(name.substr(1), &cp) && scalar(cp)) {
      if (*n >= 4) return false;
      out[(*n)++] = cp;
      return true;
    }
  }
  size_t slot = hash_sv(name) & kMask;
  while (table[slot].name) {
    if (std::string_view(table[slot].name) == name) {
      if (*n >= 4) return false;
      out[(*n)++] = table[slot].cp;
      return true;
    }
    slot = (slot + 1) & kMask;
  }
  return false;
}

}  // namespace

uint32_t encoding_unicode(BaseEncoding enc, uint8_t code) {
  switch (enc) {
    case BaseEncoding::kWinAnsi:
      if (code >= 0x80 && code < 0xa0) return kWinAnsiHigh[code - 0x80];
      if (code == 0xa0) return 0x20;  // WinAnsi's 0xA0 is a space
      return code >= 0x20 ? code : 0;
    case BaseEncoding::kMacRoman:
      if (code >= 0x80) return kMacRomanHigh[code - 0x80];
      return code >= 0x20 && code < 0x7f ? code : 0;
    case BaseEncoding::kStandard:
      if (code == 0x27) return 0x2019;
      if (code == 0x60) return 0x2018;
      if (code >= 0xa0) return kStandardHigh[code - 0xa0];
      return code >= 0x20 && code < 0x7f ? code : 0;
  }
  return 0;
}

bool glyph_unicode(std::string_view name, uint32_t out[4], int* n) {
  *n = 0;
  if (const size_t dot = name.find('.'); dot != std::string_view::npos) name = name.substr(0, dot);  // "a.sc"
  if (name.empty()) return false;
  size_t start = 0;
  while (start <= name.size()) {  // "f_f_i": its parts' code points in turn
    const size_t end = std::min(name.find('_', start), name.size());
    if (!component(name.substr(start, end - start), out, n)) return false;
    start = end + 1;
  }
  return *n > 0;
}

}  // namespace flyx::document::pdf
