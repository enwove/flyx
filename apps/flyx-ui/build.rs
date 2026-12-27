// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Build script that extracts the 7-language console i18n tables and
// rules from `i18n/`, deduplicates all strings into one static
// UTF-8 pool, compiles all regex rules into Thompson NFA bytecode with literal anchors,
// and folds arrow-function rules into generated Rust match arms.  The pool and the console's
// font are embedded deflated (src/packed.rs).

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const LANG_CODES: &[&str] = &["zh", "es", "fr", "de", "ja", "ko"];
const EXPECTED_PARAS: &[&str] = &[
    "sessions1",
    "sessionsCompact",
    "sessionsDisk",
    "sessions2",
    "sessionsInspect",
    "more",
];

/// Writes `bytes` deflated to `name` in `out_dir`, for src/packed.rs to embed.
fn pack(out_dir: &Path, name: &str, bytes: &[u8]) {
    let path = out_dir.join(name);
    fs::write(&path, miniz_oxide::deflate::compress_to_vec_zlib(bytes, 10))
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

/// Links flyx's icon into flyx-ui.exe: the taskbar and the Explorer show the one in the file. Only
/// into the binary, as flyx.exe, which links the library, has its own.
fn embed_windows_icon(manifest_dir: &Path, out_dir: &Path) {
    let target = |name: &str| env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "windows" || target("CARGO_CFG_TARGET_ENV") != "msvc" {
        return;
    }
    let ico_path = manifest_dir.join("../flyx-cli/flyx.ico");
    println!("cargo::rerun-if-changed={}", ico_path.display());
    let ico = fs::read(&ico_path).unwrap_or_else(|e| panic!("{}: {e}", ico_path.display()));
    let res_path = out_dir.join("icon.res");
    fs::write(&res_path, icon_resource(&ico)).unwrap_or_else(|e| panic!("icon.res: {e}"));
    println!("cargo::rustc-link-arg-bins={}", res_path.display());
}

/// The pictures of an .ico file as a compiled resource script (.res), under the name 1.
fn icon_resource(ico: &[u8]) -> Vec<u8> {
    const RT_ICON: u16 = 3;
    const RT_GROUP_ICON: u16 = 14;
    fn add(res: &mut Vec<u8>, kind: u16, name: u16, data: &[u8]) {
        res.extend((data.len() as u32).to_le_bytes());
        res.extend(32u32.to_le_bytes()); // the size of this header
        for ordinal in [kind, name] {
            res.extend(0xffffu16.to_le_bytes());
            res.extend(ordinal.to_le_bytes());
        }
        res.extend([0; 16]); // version, flags, language, characteristics
        res.extend(data);
        res.resize(res.len().next_multiple_of(4), 0);
    }
    let at = |i: usize| u32::from_le_bytes(ico[i..i + 4].try_into().expect("four bytes")) as usize;
    let count = u16::from_le_bytes([ico[4], ico[5]]);

    let mut res = Vec::new();
    add(&mut res, 0, 0, &[]); // what tells a 32-bit .res file
    // The group lists what the file's directory does, by resource name instead of by offset.
    let mut group = ico[..6].to_vec();
    for i in 0..count {
        let entry = 6 + 16 * usize::from(i);
        let (size, offset) = (at(entry + 8), at(entry + 12));
        add(&mut res, RT_ICON, i + 1, &ico[offset..offset + size]);
        group.extend(&ico[entry..entry + 12]);
        group.extend((i + 1).to_le_bytes());
    }
    add(&mut res, RT_GROUP_ICON, 1, &group);
    res
}

fn main() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    embed_windows_icon(Path::new(&manifest_dir), Path::new(&out_dir));
    let font_path = Path::new(&manifest_dir).join("../../third_party/inter/InterVariable.ttf");
    println!("cargo::rerun-if-changed={}", font_path.display());
    let font = fs::read(&font_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", font_path.display()));
    pack(Path::new(&out_dir), "inter.ttf.z", &font);
    let i18n_dir = Path::new(&manifest_dir).join("i18n");

    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::rerun-if-changed={}",
        i18n_dir.join("rules.js").display()
    );
    for &code in LANG_CODES {
        println!(
            "cargo::rerun-if-changed={}",
            i18n_dir.join(format!("{code}.js")).display()
        );
    }

    let rules_path = i18n_dir.join("rules.js");
    let rules_src = fs::read_to_string(&rules_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rules_path.display()));
    let patterns = parse_rules_js(&rules_src, "rules.js");

    let mut pattern_index: HashMap<String, usize> = HashMap::with_capacity(patterns.len());
    let mut compiled_rules: Vec<CompiledRule> = Vec::with_capacity(patterns.len());
    let mut all_insts: Vec<Inst> = Vec::new();
    let mut class_items: Vec<(char, char)> = Vec::new();
    let mut class_defs: Vec<ClassDef> = Vec::new();
    let mut class_dedup: ClassDedup = HashMap::new();
    let mut pool = StringPool::new();
    let mut max_cap_groups: usize = 0;

    for (idx, pat) in patterns.iter().enumerate() {
        if pattern_index.insert(pat.id.clone(), idx).is_some() {
            panic!("rules.js: duplicate pattern id {:?}", pat.id);
        }
        let parsed = parse_regex(&pat.pattern, &pat.id);
        if parsed.num_caps > max_cap_groups {
            max_cap_groups = parsed.num_caps;
        }
        let compiled = compile_rule(
            &parsed,
            &mut pool,
            &mut all_insts,
            &mut class_items,
            &mut class_defs,
            &mut class_dedup,
        );
        compiled_rules.push(compiled);
    }

    let mut locales: Vec<LocaleData> = Vec::with_capacity(LANG_CODES.len());
    for &code in LANG_CODES {
        let filename = format!("{code}.js");
        let path = i18n_dir.join(&filename);
        let src = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let locale = parse_locale_js(&src, &filename, &pattern_index, &compiled_rules);
        for &pkey in EXPECTED_PARAS {
            assert!(
                locale.paras.contains_key(pkey),
                "{filename}: missing expected para key {pkey:?}"
            );
        }
        locales.push(locale);
    }

    // Build sorted union tables for dict, html, paras.
    let dict_table = build_keyed_table(&locales, |l| &l.dict, &mut pool);
    let html_table = build_keyed_table(&locales, |l| &l.html, &mut pool);
    let paras_table = build_keyed_table(&locales, |l| &l.paras, &mut pool);

    // Build rule action matrix (patterns.len() x LANG_CODES.len()) and folded fn arms.
    let mut fn_arms: Vec<FnArm> = Vec::new();
    let mut rule_actions: Vec<[ActionSpec; 6]> =
        vec![[ActionSpec::None; 6]; patterns.len()];

    for (lang_idx, locale) in locales.iter().enumerate() {
        for (rule_id, rhs) in &locale.rules {
            let &rule_idx = pattern_index
                .get(rule_id)
                .unwrap_or_else(|| panic!("{}.js: unknown rule id {rule_id:?}", LANG_CODES[lang_idx]));
            let num_caps = compiled_rules[rule_idx].num_caps;
            match rhs {
                RuleRhs::Template(tpl) => {
                    validate_template(tpl, num_caps, LANG_CODES[lang_idx], rule_id);
                    let span = pool.intern(tpl);
                    rule_actions[rule_idx][lang_idx] = ActionSpec::Template(span);
                }
                RuleRhs::Fn { expr } => {
                    let folded = fold_expr(expr, &compiled_rules[rule_idx].cap_ascii_numeric);
                    let fn_id = u16::try_from(fn_arms.len()).expect("too many fn rules");
                    fn_arms.push(FnArm {
                        id: fn_id,
                        lang: LANG_CODES[lang_idx],
                        rule_id: rule_id.clone(),
                        expr: folded,
                    });
                    rule_actions[rule_idx][lang_idx] = ActionSpec::Fn(fn_id);
                }
            }
        }
    }

    // Write deduplicated UTF-8 string pool.
    pack(Path::new(&out_dir), "i18n_pool.txt.z", pool.buf.as_bytes());

    // Emit Rust source into $OUT_DIR/i18n_generated.rs.
    let generated = emit_generated_rs(
        &locales,
        &dict_table,
        &html_table,
        &paras_table,
        &compiled_rules,
        &rule_actions,
        &all_insts,
        &class_items,
        &class_defs,
        &fn_arms,
        max_cap_groups,
        pool.unique_count(),
        pool.buf.len(),
    );
    let gen_path = Path::new(&out_dir).join("i18n_generated.rs");
    fs::write(&gen_path, generated.as_bytes())
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", gen_path.display()));
}

// ============================================================================
// String Pool
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span(u32, u16);

impl Span {
    const NONE: Self = Self(u32::MAX, 0);
}

struct StringPool {
    buf: String,
    index: HashMap<String, Span>,
}

impl StringPool {
    fn new() -> Self {
        Self {
            buf: String::new(),
            index: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> Span {
        if let Some(&span) = self.index.get(s) {
            return span;
        }
        let off = u32::try_from(self.buf.len()).expect("string pool exceeded u32::MAX bytes");
        assert!(off != u32::MAX, "string pool collided with Span::NONE sentinel");
        let len = u16::try_from(s.len())
            .unwrap_or_else(|_| panic!("string exceeds u16::MAX bytes ({} bytes)", s.len()));
        self.buf.push_str(s);
        let span = Span(off, len);
        self.index.insert(s.to_owned(), span);
        span
    }

    fn unique_count(&self) -> usize {
        self.index.len()
    }
}

struct KeyedTable {
    keys: Vec<Span>,
    vals: Vec<[Span; 6]>,
}

fn build_keyed_table<F>(locales: &[LocaleData], pick: F, pool: &mut StringPool) -> KeyedTable
where
    F: Fn(&LocaleData) -> &BTreeMap<String, String>,
{
    let mut union: BTreeMap<&str, [Option<&str>; 6]> = BTreeMap::new();
    for (lang_idx, locale) in locales.iter().enumerate() {
        for (k, v) in pick(locale) {
            let entry = union.entry(k.as_str()).or_insert([None; 6]);
            entry[lang_idx] = Some(v.as_str());
        }
    }

    let mut keys = Vec::with_capacity(union.len());
    let mut vals = Vec::with_capacity(union.len());
    for (k, per_lang) in union {
        keys.push(pool.intern(k));
        let mut row = [Span::NONE; 6];
        for (i, v) in per_lang.iter().enumerate() {
            if let Some(s) = v {
                row[i] = pool.intern(s);
            }
        }
        vals.push(row);
    }
    KeyedTable { keys, vals }
}

// ============================================================================
// JS Lexer
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Str(String),
    Regex { pattern: String, flags: String },
    Num(usize),
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Colon,
    Comma,
    Semi,
    Question,
    Plus,
    Dot,
    Eq,
    Arrow,
    EqEq,
    EqEqEq,
    NotEq,
    NotEqEq,
}

#[derive(Debug, Clone)]
struct SpannedTok {
    tok: Tok,
    offset: usize,
}

fn is_js_ws(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}'
            | '\u{0020}'
            | '\u{00A0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202F}'
            | '\u{205F}'
            | '\u{3000}'
            | '\u{FEFF}'
    )
}

fn lex_js(src: &str, filename: &str, allow_regex: bool) -> Vec<SpannedTok> {
    let bytes = src.as_bytes();
    let mut i = if src.starts_with('\u{FEFF}') { 3 } else { 0 };
    let mut out: Vec<SpannedTok> = Vec::new();

    while i < bytes.len() {
        let ch = src[i..].chars().next().unwrap();
        if is_js_ws(ch) {
            i += ch.len_utf8();
            continue;
        }

        // Line comments
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }

        // Block comments
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            assert!(closed, "{filename}:{start}: unterminated block comment");
            continue;
        }

        // Regex literal (in rules.js after delimiter/operator tokens)
        if allow_regex
            && bytes[i] == b'/'
            && matches!(
                out.last().map(|t| &t.tok),
                None | Some(
                    Tok::Comma
                        | Tok::LParen
                        | Tok::LBracket
                        | Tok::Colon
                        | Tok::Eq
                        | Tok::Arrow
                        | Tok::Question
                        | Tok::Semi
                )
            )
        {
            let start = i;
            i += 1;
            let mut pattern = String::new();
            let mut in_class = false;
            let mut closed = false;
            while i < bytes.len() {
                let c = src[i..].chars().next().unwrap();
                if c == '\n' || c == '\r' {
                    panic!("{filename}:{start}: unterminated regex literal");
                }
                if c == '\\' {
                    i += 1;
                    assert!(i < bytes.len(), "{filename}:{start}: trailing backslash in regex");
                    let next = src[i..].chars().next().unwrap();
                    i += next.len_utf8();
                    if next == '/' {
                        pattern.push('/');
                    } else {
                        pattern.push('\\');
                        pattern.push(next);
                    }
                    continue;
                }
                i += c.len_utf8();
                if c == '[' && !in_class {
                    in_class = true;
                    pattern.push(c);
                } else if c == ']' && in_class {
                    in_class = false;
                    pattern.push(c);
                } else if c == '/' && !in_class {
                    closed = true;
                    break;
                } else {
                    pattern.push(c);
                }
            }
            assert!(closed, "{filename}:{start}: unterminated regex literal");
            let mut flags = String::new();
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                flags.push(bytes[i] as char);
                i += 1;
            }
            out.push(SpannedTok {
                tok: Tok::Regex { pattern, flags },
                offset: start,
            });
            continue;
        }

        // String literal ("..." or '...')
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let start = i;
            let quote = bytes[i];
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                let b = bytes[i];
                if b == quote {
                    i += 1;
                    closed = true;
                    break;
                }
                if b == b'\n' || b == b'\r' {
                    panic!("{filename}:{start}: unescaped newline in string literal");
                }
                if b == b'\\' {
                    i += 1;
                    assert!(i < bytes.len(), "{filename}:{start}: trailing backslash in string");
                    let esc = bytes[i];
                    i += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'b' => s.push('\u{0008}'),
                        b'f' => s.push('\u{000C}'),
                        b'v' => s.push('\u{000B}'),
                        b'0' => {
                            assert!(
                                i >= bytes.len() || !bytes[i].is_ascii_digit(),
                                "{filename}:{start}: octal escape not supported"
                            );
                            s.push('\0');
                        }
                        b'\n' => {}
                        b'\r' => {
                            if i < bytes.len() && bytes[i] == b'\n' {
                                i += 1;
                            }
                        }
                        b'x' => {
                            let val = parse_hex_exact(src, &mut i, 2, filename, start);
                            s.push(char::from(val as u8));
                        }
                        b'u' => {
                            if i < bytes.len() && bytes[i] == b'{' {
                                i += 1;
                                let hex_start = i;
                                while i < bytes.len() && bytes[i] != b'}' {
                                    i += 1;
                                }
                                assert!(
                                    i < bytes.len() && i > hex_start,
                                    "{filename}:{start}: malformed \\u{{...}} escape"
                                );
                                let val = u32::from_str_radix(&src[hex_start..i], 16)
                                    .unwrap_or_else(|_| {
                                        panic!("{filename}:{start}: invalid hex in \\u{{...}}")
                                    });
                                i += 1; // consume '}'
                                let ch = char::from_u32(val).unwrap_or_else(|| {
                                    panic!("{filename}:{start}: invalid unicode scalar U+{val:X}")
                                });
                                s.push(ch);
                            } else {
                                let code = parse_hex_exact(src, &mut i, 4, filename, start);
                                if (0xD800..=0xDBFF).contains(&code) {
                                    assert!(
                                        i + 2 <= bytes.len()
                                            && bytes[i] == b'\\'
                                            && bytes[i + 1] == b'u',
                                        "{filename}:{start}: lone high surrogate \\u{code:04X}"
                                    );
                                    i += 2;
                                    let low = parse_hex_exact(src, &mut i, 4, filename, start);
                                    assert!(
                                        (0xDC00..=0xDFFF).contains(&low),
                                        "{filename}:{start}: invalid low surrogate \\u{low:04X}"
                                    );
                                    let combined =
                                        0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                                    let ch = char::from_u32(combined).unwrap();
                                    s.push(ch);
                                } else {
                                    let ch = char::from_u32(code).unwrap_or_else(|| {
                                        panic!(
                                            "{filename}:{start}: invalid unicode escape \\u{code:04X}"
                                        )
                                    });
                                    s.push(ch);
                                }
                            }
                        }
                        other => {
                            panic!(
                                "{filename}:{start}: unsupported string escape \\{}",
                                other as char
                            );
                        }
                    }
                    continue;
                }
                let c = src[i..].chars().next().unwrap();
                s.push(c);
                i += c.len_utf8();
            }
            assert!(closed, "{filename}:{start}: unterminated string literal");
            out.push(SpannedTok {
                tok: Tok::Str(s),
                offset: start,
            });
            continue;
        }

        // Multi-char operators
        let start = i;
        if src[i..].starts_with("===") {
            out.push(SpannedTok { tok: Tok::EqEqEq, offset: start });
            i += 3;
            continue;
        }
        if src[i..].starts_with("!==") {
            out.push(SpannedTok { tok: Tok::NotEqEq, offset: start });
            i += 3;
            continue;
        }
        if src[i..].starts_with("=>") {
            out.push(SpannedTok { tok: Tok::Arrow, offset: start });
            i += 2;
            continue;
        }
        if src[i..].starts_with("==") {
            out.push(SpannedTok { tok: Tok::EqEq, offset: start });
            i += 2;
            continue;
        }
        if src[i..].starts_with("!=") {
            out.push(SpannedTok { tok: Tok::NotEq, offset: start });
            i += 2;
            continue;
        }

        // Single-char punctuation
        let single = match bytes[i] {
            b'{' => Some(Tok::LBrace),
            b'}' => Some(Tok::RBrace),
            b'[' => Some(Tok::LBracket),
            b']' => Some(Tok::RBracket),
            b'(' => Some(Tok::LParen),
            b')' => Some(Tok::RParen),
            b':' => Some(Tok::Colon),
            b',' => Some(Tok::Comma),
            b';' => Some(Tok::Semi),
            b'?' => Some(Tok::Question),
            b'+' => Some(Tok::Plus),
            b'.' => Some(Tok::Dot),
            b'=' => Some(Tok::Eq),
            _ => None,
        };
        if let Some(tok) = single {
            out.push(SpannedTok { tok, offset: start });
            i += 1;
            continue;
        }

        // Integer literal
        if bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let num: usize = src[start..i]
                .parse()
                .unwrap_or_else(|_| panic!("{filename}:{start}: invalid integer literal"));
            out.push(SpannedTok {
                tok: Tok::Num(num),
                offset: start,
            });
            continue;
        }

        // Identifier
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' || bytes[i] == b'$' {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            out.push(SpannedTok {
                tok: Tok::Ident(src[start..i].to_owned()),
                offset: start,
            });
            continue;
        }

        panic!("{filename}:{start}: unexpected character {:?}", ch);
    }

    out
}

fn parse_hex_exact(src: &str, i: &mut usize, digits: usize, filename: &str, start: usize) -> u32 {
    assert!(
        *i + digits <= src.len(),
        "{filename}:{start}: truncated hex escape"
    );
    let slice = &src[*i..*i + digits];
    let val = u32::from_str_radix(slice, 16)
        .unwrap_or_else(|_| panic!("{filename}:{start}: invalid hex escape {slice:?}"));
    *i += digits;
    val
}

// ============================================================================
// JS Parser (rules.js + locale *.js + arrow-function expressions)
// ============================================================================

struct PatternDef {
    id: String,
    pattern: String,
}

struct LocaleData {
    name: String,
    tag: String,
    dict: BTreeMap<String, String>,
    rules: BTreeMap<String, RuleRhs>,
    html: BTreeMap<String, String>,
    paras: BTreeMap<String, String>,
}

enum RuleRhs {
    Template(String),
    Fn { expr: Expr },
}

#[derive(Debug, Clone)]
enum Expr {
    Str(String),
    Cap(usize),
    Concat(Vec<Expr>),
    Eq {
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        negated: bool,
    },
    Cond {
        cond: Box<Expr>,
        then_br: Box<Expr>,
        else_br: Box<Expr>,
    },
    Replace {
        target: Box<Expr>,
        pat: Box<Expr>,
        rep: Box<Expr>,
    },
}

struct Cursor<'a> {
    toks: &'a [SpannedTok],
    pos: usize,
    filename: &'a str,
}

impl<'a> Cursor<'a> {
    fn new(toks: &'a [SpannedTok], filename: &'a str) -> Self {
        Self { toks, pos: 0, filename }
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos).map(|t| &t.tok)
    }

    fn offset(&self) -> usize {
        self.toks.get(self.pos).map(|t| t.offset).unwrap_or(usize::MAX)
    }

    fn next(&mut self) -> &'a Tok {
        let t = self
            .toks
            .get(self.pos)
            .unwrap_or_else(|| panic!("{}: unexpected EOF", self.filename));
        self.pos += 1;
        &t.tok
    }

    fn expect(&mut self, expected: &Tok) {
        let off = self.offset();
        let got = self.next();
        assert!(
            got == expected,
            "{}:{}: expected {:?}, got {:?}",
            self.filename,
            off,
            expected,
            got
        );
    }

    fn expect_ident(&mut self, name: &str) {
        let off = self.offset();
        match self.next() {
            Tok::Ident(s) if s == name => {}
            other => panic!(
                "{}:{}: expected identifier {:?}, got {:?}",
                self.filename, off, name, other
            ),
        }
    }

    fn expect_str(&mut self) -> String {
        let off = self.offset();
        match self.next() {
            Tok::Str(s) => s.clone(),
            other => panic!("{}:{}: expected string literal, got {:?}", self.filename, off, other),
        }
    }

    fn expect_key(&mut self) -> String {
        let off = self.offset();
        match self.next() {
            Tok::Str(s) | Tok::Ident(s) => s.clone(),
            other => panic!("{}:{}: expected object key, got {:?}", self.filename, off, other),
        }
    }
}

fn parse_rules_js(src: &str, filename: &str) -> Vec<PatternDef> {
    let toks = lex_js(src, filename, true);
    let mut cur = Cursor::new(&toks, filename);

    // Seek `PATTERNS = [`
    let mut found = false;
    while cur.pos < toks.len() {
        if matches!(cur.peek(), Some(Tok::Ident(s)) if s == "PATTERNS") {
            cur.next();
            cur.expect(&Tok::Eq);
            cur.expect(&Tok::LBracket);
            found = true;
            break;
        }
        cur.next();
    }
    assert!(found, "{filename}: could not find `PATTERNS = [`");

    let mut patterns = Vec::new();
    while !matches!(cur.peek(), Some(Tok::RBracket)) {
        cur.expect(&Tok::LBracket);
        let id = cur.expect_str();
        cur.expect(&Tok::Comma);
        let off = cur.offset();
        let (pattern, flags) = match cur.next() {
            Tok::Regex { pattern, flags } => (pattern.clone(), flags.clone()),
            other => panic!("{filename}:{off}: expected regex literal, got {other:?}"),
        };
        assert!(
            flags.is_empty(),
            "{filename}:{off}: rule {id:?} has unsupported regex flags {flags:?}"
        );
        assert!(
            pattern.starts_with('^') && pattern.ends_with('$'),
            "{filename}:{off}: rule {id:?} must be anchored ^...$, got {pattern:?}"
        );
        if matches!(cur.peek(), Some(Tok::Comma)) {
            cur.next();
        }
        cur.expect(&Tok::RBracket);
        if matches!(cur.peek(), Some(Tok::Comma)) {
            cur.next();
        }
        patterns.push(PatternDef { id, pattern });
    }
    cur.expect(&Tok::RBracket);
    assert!(!patterns.is_empty(), "{filename}: PATTERNS is empty");
    patterns
}

fn parse_locale_js(
    src: &str,
    filename: &str,
    pattern_index: &HashMap<String, usize>,
    compiled_rules: &[CompiledRule],
) -> LocaleData {
    let toks = lex_js(src, filename, false);
    let mut cur = Cursor::new(&toks, filename);

    // Seek `export default {`
    let mut found = false;
    while cur.pos + 2 < toks.len() {
        if matches!(cur.peek(), Some(Tok::Ident(s)) if s == "export") {
            cur.next();
            if matches!(cur.peek(), Some(Tok::Ident(s)) if s == "default") {
                cur.next();
                cur.expect(&Tok::LBrace);
                found = true;
                break;
            }
        } else {
            cur.next();
        }
    }
    assert!(found, "{filename}: could not find `export default {{`");

    let mut name: Option<String> = None;
    let mut tag: Option<String> = None;
    let mut dict: Option<BTreeMap<String, String>> = None;
    let mut rules: Option<BTreeMap<String, RuleRhs>> = None;
    let mut html: Option<BTreeMap<String, String>> = None;
    let mut paras: Option<BTreeMap<String, String>> = None;

    while !matches!(cur.peek(), Some(Tok::RBrace)) {
        let field = cur.expect_key();
        cur.expect(&Tok::Colon);
        match field.as_str() {
            "name" => {
                assert!(name.is_none(), "{filename}: duplicate field `name`");
                name = Some(cur.expect_str());
            }
            "tag" => {
                assert!(tag.is_none(), "{filename}: duplicate field `tag`");
                tag = Some(cur.expect_str());
            }
            "dict" => {
                assert!(dict.is_none(), "{filename}: duplicate field `dict`");
                dict = Some(parse_string_map(&mut cur, "dict"));
            }
            "html" => {
                assert!(html.is_none(), "{filename}: duplicate field `html`");
                html = Some(parse_string_map(&mut cur, "html"));
            }
            "paras" => {
                assert!(paras.is_none(), "{filename}: duplicate field `paras`");
                paras = Some(parse_string_map(&mut cur, "paras"));
            }
            "rules" => {
                assert!(rules.is_none(), "{filename}: duplicate field `rules`");
                cur.expect_ident("buildRules");
                cur.expect(&Tok::LParen);
                cur.expect(&Tok::LBrace);
                let mut map = BTreeMap::new();
                while !matches!(cur.peek(), Some(Tok::RBrace)) {
                    let key_off = cur.offset();
                    let id = cur.expect_key();
                    cur.expect(&Tok::Colon);
                    let &rule_idx = pattern_index.get(&id).unwrap_or_else(|| {
                        panic!("{filename}:{key_off}: unknown rule id {id:?} (not in rules.js)")
                    });
                    let num_caps = compiled_rules[rule_idx].num_caps;
                    let rhs = match cur.peek() {
                        Some(Tok::Str(_)) => RuleRhs::Template(cur.expect_str()),
                        Some(Tok::LParen) | Some(Tok::Ident(_)) => {
                            let expr = parse_fn_rule(&mut cur, num_caps, &id);
                            RuleRhs::Fn { expr }
                        }
                        other => panic!(
                            "{}:{}: expected string or arrow fn for rule {:?}, got {:?}",
                            filename,
                            cur.offset(),
                            id,
                            other
                        ),
                    };
                    assert!(
                        map.insert(id.clone(), rhs).is_none(),
                        "{filename}:{key_off}: duplicate rule id {id:?}"
                    );
                    if matches!(cur.peek(), Some(Tok::Comma)) {
                        cur.next();
                    }
                }
                cur.expect(&Tok::RBrace);
                cur.expect(&Tok::RParen);
                rules = Some(map);
            }
            other => panic!("{filename}: unexpected top-level field {other:?}"),
        }
        if matches!(cur.peek(), Some(Tok::Comma)) {
            cur.next();
        }
    }
    cur.expect(&Tok::RBrace);

    LocaleData {
        name: name.unwrap_or_else(|| panic!("{filename}: missing `name`")),
        tag: tag.unwrap_or_else(|| panic!("{filename}: missing `tag`")),
        dict: dict.unwrap_or_else(|| panic!("{filename}: missing `dict`")),
        rules: rules.unwrap_or_else(|| panic!("{filename}: missing `rules`")),
        html: html.unwrap_or_else(|| panic!("{filename}: missing `html`")),
        paras: paras.unwrap_or_else(|| panic!("{filename}: missing `paras`")),
    }
}

fn parse_string_map(cur: &mut Cursor<'_>, section: &str) -> BTreeMap<String, String> {
    cur.expect(&Tok::LBrace);
    let mut map = BTreeMap::new();
    while !matches!(cur.peek(), Some(Tok::RBrace)) {
        let off = cur.offset();
        let k = cur.expect_key();
        cur.expect(&Tok::Colon);
        let v = cur.expect_str();
        assert!(
            map.insert(k.clone(), v).is_none(),
            "{}:{}: duplicate key {:?} in `{}`",
            cur.filename,
            off,
            k,
            section
        );
        if matches!(cur.peek(), Some(Tok::Comma)) {
            cur.next();
        }
    }
    cur.expect(&Tok::RBrace);
    map
}

fn parse_fn_rule(cur: &mut Cursor<'_>, num_caps: usize, rule_id: &str) -> Expr {
    let param = if matches!(cur.peek(), Some(Tok::LParen)) {
        cur.next();
        let name = match cur.next() {
            Tok::Ident(s) => s.clone(),
            other => panic!(
                "{}:{}: expected arrow parameter name for rule {rule_id:?}, got {other:?}",
                cur.filename,
                cur.offset()
            ),
        };
        cur.expect(&Tok::RParen);
        name
    } else {
        match cur.next() {
            Tok::Ident(s) => s.clone(),
            other => panic!(
                "{}:{}: expected arrow parameter name for rule {rule_id:?}, got {other:?}",
                cur.filename,
                cur.offset()
            ),
        }
    };
    cur.expect(&Tok::Arrow);
    parse_cond_expr(cur, &param, num_caps, rule_id)
}

fn parse_cond_expr(cur: &mut Cursor<'_>, param: &str, num_caps: usize, rule_id: &str) -> Expr {
    let cond = parse_eq_expr(cur, param, num_caps, rule_id);
    if matches!(cur.peek(), Some(Tok::Question)) {
        cur.next();
        let then_br = parse_cond_expr(cur, param, num_caps, rule_id);
        cur.expect(&Tok::Colon);
        let else_br = parse_cond_expr(cur, param, num_caps, rule_id);
        Expr::Cond {
            cond: Box::new(cond),
            then_br: Box::new(then_br),
            else_br: Box::new(else_br),
        }
    } else {
        cond
    }
}

fn parse_eq_expr(cur: &mut Cursor<'_>, param: &str, num_caps: usize, rule_id: &str) -> Expr {
    let lhs = parse_add_expr(cur, param, num_caps, rule_id);
    let negated = match cur.peek() {
        Some(Tok::EqEqEq | Tok::EqEq) => Some(false),
        Some(Tok::NotEqEq | Tok::NotEq) => Some(true),
        _ => None,
    };
    if let Some(negated) = negated {
        cur.next();
        let rhs = parse_add_expr(cur, param, num_caps, rule_id);
        Expr::Eq {
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            negated,
        }
    } else {
        lhs
    }
}

fn parse_add_expr(cur: &mut Cursor<'_>, param: &str, num_caps: usize, rule_id: &str) -> Expr {
    let first = parse_postfix_expr(cur, param, num_caps, rule_id);
    if !matches!(cur.peek(), Some(Tok::Plus)) {
        return first;
    }
    let mut parts = vec![first];
    while matches!(cur.peek(), Some(Tok::Plus)) {
        cur.next();
        parts.push(parse_postfix_expr(cur, param, num_caps, rule_id));
    }
    Expr::Concat(parts)
}

fn parse_postfix_expr(cur: &mut Cursor<'_>, param: &str, num_caps: usize, rule_id: &str) -> Expr {
    let mut expr = parse_primary_expr(cur, param, num_caps, rule_id);
    while matches!(cur.peek(), Some(Tok::Dot)) {
        cur.next();
        cur.expect_ident("replace");
        cur.expect(&Tok::LParen);
        let pat = parse_cond_expr(cur, param, num_caps, rule_id);
        cur.expect(&Tok::Comma);
        let rep = parse_cond_expr(cur, param, num_caps, rule_id);
        cur.expect(&Tok::RParen);
        expr = Expr::Replace {
            target: Box::new(expr),
            pat: Box::new(pat),
            rep: Box::new(rep),
        };
    }
    expr
}

fn parse_primary_expr(cur: &mut Cursor<'_>, param: &str, num_caps: usize, rule_id: &str) -> Expr {
    let off = cur.offset();
    match cur.next() {
        Tok::Str(s) => Expr::Str(s.clone()),
        Tok::LParen => {
            let inner = parse_cond_expr(cur, param, num_caps, rule_id);
            cur.expect(&Tok::RParen);
            inner
        }
        Tok::Ident(ident) => {
            assert!(
                ident == param,
                "{}:{}: unexpected identifier {:?} in rule {:?} (expected {:?})",
                cur.filename,
                off,
                ident,
                rule_id,
                param
            );
            cur.expect(&Tok::LBracket);
            let idx_off = cur.offset();
            let idx = match cur.next() {
                Tok::Num(n) => *n,
                other => panic!(
                    "{}:{}: expected integer capture index, got {:?}",
                    cur.filename, idx_off, other
                ),
            };
            cur.expect(&Tok::RBracket);
            assert!(
                (1..=num_caps).contains(&idx),
                "{}:{}: capture m[{}] out of range 1..={} for rule {:?}",
                cur.filename,
                idx_off,
                idx,
                num_caps,
                rule_id
            );
            Expr::Cap(idx)
        }
        other => panic!(
            "{}:{}: unexpected token {:?} in arrow function for rule {:?}",
            cur.filename, off, other, rule_id
        ),
    }
}

// ============================================================================
// Constant Folding for `.replace("$k", m[k])` and Concat Flattening
// ============================================================================

fn fold_expr(expr: &Expr, cap_ascii_numeric: &[bool]) -> Expr {
    match expr {
        Expr::Str(s) => Expr::Str(s.clone()),
        Expr::Cap(k) => Expr::Cap(*k),
        Expr::Eq { lhs, rhs, negated } => Expr::Eq {
            lhs: Box::new(fold_expr(lhs, cap_ascii_numeric)),
            rhs: Box::new(fold_expr(rhs, cap_ascii_numeric)),
            negated: *negated,
        },
        Expr::Cond {
            cond,
            then_br,
            else_br,
        } => Expr::Cond {
            cond: Box::new(fold_expr(cond, cap_ascii_numeric)),
            then_br: Box::new(fold_expr(then_br, cap_ascii_numeric)),
            else_br: Box::new(fold_expr(else_br, cap_ascii_numeric)),
        },
        Expr::Concat(parts) => {
            let mut flat = Vec::new();
            for p in parts {
                push_flattened(&mut flat, fold_expr(p, cap_ascii_numeric));
            }
            simplify_concat(flat)
        }
        Expr::Replace { target, pat, rep } => {
            let target = fold_expr(target, cap_ascii_numeric);
            let pat = fold_expr(pat, cap_ascii_numeric);
            let rep = fold_expr(rep, cap_ascii_numeric);

            // Sound constant-folding when `pat` is a non-empty literal string and `rep`
            // cannot contain JS `$` replacement metacharacters (either a literal without `$`,
            // or a capture group guaranteed to match only ASCII numeric/dot/comma chars).
            if let Expr::Str(p) = &pat {
                let rep_is_dollar_free = match &rep {
                    Expr::Str(r) => !r.contains('$'),
                    Expr::Cap(k) => cap_ascii_numeric.get(*k).copied().unwrap_or(false),
                    _ => false,
                };
                if let Some(folded) = (!p.is_empty() && rep_is_dollar_free)
                    .then(|| try_fold_replace_in_expr(&target, p, &rep, cap_ascii_numeric))
                    .flatten()
                {
                    return folded;
                }
            }

            Expr::Replace {
                target: Box::new(target),
                pat: Box::new(pat),
                rep: Box::new(rep),
            }
        }
    }
}

fn try_fold_replace_in_expr(
    target: &Expr,
    pat: &str,
    rep: &Expr,
    cap_ascii_numeric: &[bool],
) -> Option<Expr> {
    let parts: Vec<Expr> = match target {
        Expr::Str(s) => vec![Expr::Str(s.clone())],
        Expr::Concat(v) => v.clone(),
        _ => return None,
    };

    // Only fold across a preceding dynamic `Cap(k)` if `pat` contains a char that `Cap(k)`
    // can never produce (e.g. `$` against `[\d.]+`), so neither `Cap(k)` nor any boundary
    // spanning `Cap(k)` can ever match `pat`.
    let pat_has_non_numeric = pat.bytes().any(|b| !matches!(b, b'0'..=b'9' | b'.' | b','));

    let mut out: Vec<Expr> = Vec::with_capacity(parts.len() + 2);
    let mut replaced = false;
    for part in parts {
        if replaced {
            push_flattened(&mut out, part);
            continue;
        }
        match part {
            Expr::Str(ref s) => {
                if let Some(idx) = s.find(pat) {
                    let before = &s[..idx];
                    let after = &s[idx + pat.len()..];
                    if !before.is_empty() {
                        push_flattened(&mut out, Expr::Str(before.to_owned()));
                    }
                    push_flattened(&mut out, rep.clone());
                    if !after.is_empty() {
                        push_flattened(&mut out, Expr::Str(after.to_owned()));
                    }
                    replaced = true;
                } else {
                    push_flattened(&mut out, part);
                }
            }
            Expr::Cap(k)
                if pat_has_non_numeric && cap_ascii_numeric.get(k).copied().unwrap_or(false) =>
            {
                push_flattened(&mut out, Expr::Cap(k));
            }
            _ => return None,
        }
    }
    // Even if `pat` was not found in any literal piece, since all dynamic pieces were proven
    // disjoint from `pat`, `.replace(pat, rep)` is a provable no-op!
    Some(simplify_concat(out))
}

fn push_flattened(dst: &mut Vec<Expr>, item: Expr) {
    match item {
        Expr::Concat(v) => {
            for x in v {
                push_flattened(dst, x);
            }
        }
        Expr::Str(s) => {
            if s.is_empty() {
                return;
            }
            if let Some(Expr::Str(prev)) = dst.last_mut() {
                prev.push_str(&s);
            } else {
                dst.push(Expr::Str(s));
            }
        }
        other => dst.push(other),
    }
}

fn simplify_concat(parts: Vec<Expr>) -> Expr {
    match parts.len() {
        0 => Expr::Str(String::new()),
        1 => parts.into_iter().next().unwrap(),
        _ => Expr::Concat(parts),
    }
}

fn validate_template(tpl: &str, num_caps: usize, lang: &str, rule_id: &str) {
    let bytes = tpl.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next == b'$' || next == b'&' || next == b'`' || next == b'\'' {
                i += 2;
                continue;
            }
            if next.is_ascii_digit() {
                let d1 = (next - b'0') as usize;
                if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                    let d2 = d1 * 10 + (bytes[i + 2] - b'0') as usize;
                    if (1..=num_caps).contains(&d2) {
                        i += 3;
                        continue;
                    }
                }
                assert!(
                    (1..=num_caps).contains(&d1),
                    "{lang}.js: rule {rule_id:?} template references ${d1} but pattern has only {num_caps} capture group(s)"
                );
                i += 2;
                continue;
            }
        }
        i += 1;
    }
}

// ============================================================================
// Regex AST, Thompson NFA Compiler, and Anchor Extractor
// ============================================================================

#[derive(Debug, Clone)]
enum RegexAst {
    Empty,
    Literal(char),
    Any,
    Digit,
    NonWs,
    Class { negated: bool, ranges: Vec<(char, char)> },
    Concat(Vec<RegexAst>),
    Alt(Vec<RegexAst>),
    Group { cap: Option<usize>, inner: Box<RegexAst> },
    Repeat { inner: Box<RegexAst>, min: usize, max: Option<usize>, greedy: bool },
}

struct ParsedRegex {
    ast: RegexAst,
    num_caps: usize,
    cap_ascii_numeric: Vec<bool>,
}

struct RegexParser<'a> {
    chars: Vec<char>,
    pos: usize,
    rule_id: &'a str,
    next_cap: usize,
    cap_ascii_numeric: Vec<bool>,
}

fn parse_regex(pattern: &str, rule_id: &str) -> ParsedRegex {
    assert!(
        pattern.starts_with('^') && pattern.ends_with('$'),
        "rule {rule_id:?}: pattern must be anchored ^...$"
    );
    let inner = &pattern[1..pattern.len() - 1];
    let mut parser = RegexParser {
        chars: inner.chars().collect(),
        pos: 0,
        rule_id,
        next_cap: 1,
        cap_ascii_numeric: vec![false], // index 0 unused (whole match)
    };
    let ast = parser.parse_alt();
    assert!(
        parser.pos == parser.chars.len(),
        "rule {rule_id:?}: unparsed trailing regex tokens at char {}",
        parser.pos
    );
    ParsedRegex {
        ast,
        num_caps: parser.next_cap - 1,
        cap_ascii_numeric: parser.cap_ascii_numeric,
    }
}

impl<'a> RegexParser<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        Some(c)
    }

    fn parse_alt(&mut self) -> RegexAst {
        let mut branches = vec![self.parse_concat()];
        while self.peek() == Some('|') {
            self.next();
            branches.push(self.parse_concat());
        }
        if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            RegexAst::Alt(branches)
        }
    }

    fn parse_concat(&mut self) -> RegexAst {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == ')' || c == '|' {
                break;
            }
            items.push(self.parse_quantified());
        }
        match items.len() {
            0 => RegexAst::Empty,
            1 => items.pop().unwrap(),
            _ => RegexAst::Concat(items),
        }
    }

    fn parse_quantified(&mut self) -> RegexAst {
        let atom = self.parse_atom();
        let (min, max) = match self.peek() {
            Some('?') => {
                self.next();
                (0, Some(1))
            }
            Some('*') => {
                self.next();
                (0, None)
            }
            Some('+') => {
                self.next();
                (1, None)
            }
            Some('{') => self.parse_counted_quantifier(),
            _ => return atom,
        };
        let greedy = if self.peek() == Some('?') {
            self.next();
            false
        } else {
            true
        };
        RegexAst::Repeat {
            inner: Box::new(atom),
            min,
            max,
            greedy,
        }
    }

    fn parse_counted_quantifier(&mut self) -> (usize, Option<usize>) {
        assert_eq!(self.next(), Some('{'));
        let min = self.parse_uint();
        let max = match self.peek() {
            Some('}') => {
                self.next();
                Some(min)
            }
            Some(',') => {
                self.next();
                if self.peek() == Some('}') {
                    self.next();
                    None
                } else {
                    let m = self.parse_uint();
                    assert_eq!(
                        self.next(),
                        Some('}'),
                        "rule {:?}: unterminated {{m,n}} quantifier",
                        self.rule_id
                    );
                    assert!(
                        m >= min,
                        "rule {:?}: quantifier max < min ({{{min},{m}}})",
                        self.rule_id
                    );
                    Some(m)
                }
            }
            other => panic!(
                "rule {:?}: unexpected char {other:?} inside quantifier",
                self.rule_id
            ),
        };
        (min, max)
    }

    fn parse_uint(&mut self) -> usize {
        let mut val: usize = 0;
        let mut digits = 0;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                self.next();
                val = val * 10 + d as usize;
                digits += 1;
            } else {
                break;
            }
        }
        assert!(
            digits > 0,
            "rule {:?}: expected number in quantifier",
            self.rule_id
        );
        val
    }

    fn parse_atom(&mut self) -> RegexAst {
        let c = self
            .next()
            .unwrap_or_else(|| panic!("rule {:?}: unexpected end of regex", self.rule_id));
        match c {
            '.' => RegexAst::Any,
            '^' | '$' => panic!(
                "rule {:?}: unescaped anchor {c:?} inside pattern body is unsupported",
                self.rule_id
            ),
            '?' | '*' | '+' | '{' => panic!(
                "rule {:?}: unescaped quantifier {c:?} with no atom",
                self.rule_id
            ),
            '(' => {
                let cap = if self.peek() == Some('?') {
                    self.next();
                    match self.next() {
                        Some(':') => None,
                        other => panic!(
                            "rule {:?}: unsupported group prefix (?{:?}",
                            self.rule_id, other
                        ),
                    }
                } else {
                    let id = self.next_cap;
                    self.next_cap += 1;
                    self.cap_ascii_numeric.push(false);
                    Some(id)
                };
                let inner = self.parse_alt();
                assert_eq!(
                    self.next(),
                    Some(')'),
                    "rule {:?}: unclosed '('",
                    self.rule_id
                );
                if let Some(id) = cap {
                    self.cap_ascii_numeric[id] = ast_matches_only_ascii_numeric(&inner);
                }
                RegexAst::Group {
                    cap,
                    inner: Box::new(inner),
                }
            }
            '[' => self.parse_class(),
            '\\' => self.parse_escape(),
            other => RegexAst::Literal(other),
        }
    }

    fn parse_escape(&mut self) -> RegexAst {
        let c = self
            .next()
            .unwrap_or_else(|| panic!("rule {:?}: trailing backslash in regex", self.rule_id));
        match c {
            'd' => RegexAst::Digit,
            'D' => RegexAst::Class {
                negated: true,
                ranges: vec![('0', '9')],
            },
            'S' => RegexAst::NonWs,
            's' => RegexAst::Class {
                negated: false,
                ranges: js_ws_ranges(),
            },
            'w' => RegexAst::Class {
                negated: false,
                ranges: vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')],
            },
            'W' => RegexAst::Class {
                negated: true,
                ranges: vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')],
            },
            'n' => RegexAst::Literal('\n'),
            'r' => RegexAst::Literal('\r'),
            't' => RegexAst::Literal('\t'),
            '(' | ')' | '+' | '.' | '/' | '?' | '[' | ']' | '{' | '}' | '*' | '|' | '^' | '$'
            | '\\' | '-' => RegexAst::Literal(c),
            other => panic!(
                "rule {:?}: unsupported regex escape \\{}",
                self.rule_id, other
            ),
        }
    }

    fn parse_class(&mut self) -> RegexAst {
        let negated = if self.peek() == Some('^') {
            self.next();
            true
        } else {
            false
        };
        let mut ranges: Vec<(char, char)> = Vec::new();
        while let Some(c) = self.peek() {
            if c == ']' && !ranges.is_empty() {
                self.next();
                return RegexAst::Class { negated, ranges };
            }
            let item = self.parse_class_item();
            if self.peek() == Some('-') && self.chars.get(self.pos + 1) != Some(&']') {
                self.next(); // consume '-'
                let end = self.parse_class_item();
                match (item, end) {
                    (ClassAtom::Single(a), ClassAtom::Single(b)) => {
                        assert!(
                            a <= b,
                            "rule {:?}: reversed char class range {a:?}-{b:?}",
                            self.rule_id
                        );
                        ranges.push((a, b));
                    }
                    _ => panic!(
                        "rule {:?}: shorthand escape cannot be used in char class range",
                        self.rule_id
                    ),
                }
            } else {
                match item {
                    ClassAtom::Single(ch) => ranges.push((ch, ch)),
                    ClassAtom::Ranges(rs) => ranges.extend(rs),
                }
            }
        }
        panic!("rule {:?}: unterminated character class '['", self.rule_id);
    }

    fn parse_class_item(&mut self) -> ClassAtom {
        let c = self
            .next()
            .unwrap_or_else(|| panic!("rule {:?}: unterminated '['", self.rule_id));
        if c != '\\' {
            return ClassAtom::Single(c);
        }
        let esc = self
            .next()
            .unwrap_or_else(|| panic!("rule {:?}: trailing '\\' in '['", self.rule_id));
        match esc {
            'd' => ClassAtom::Ranges(vec![('0', '9')]),
            's' => ClassAtom::Ranges(js_ws_ranges()),
            'w' => ClassAtom::Ranges(vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')]),
            'n' => ClassAtom::Single('\n'),
            'r' => ClassAtom::Single('\r'),
            't' => ClassAtom::Single('\t'),
            '\\' | ']' | '[' | '-' | '^' | '.' | '/' | '(' | ')' | '+' | '*' | '?' | '{' | '}'
            | '|' | '$' => ClassAtom::Single(esc),
            other => panic!(
                "rule {:?}: unsupported escape \\{} in character class",
                self.rule_id, other
            ),
        }
    }
}

enum ClassAtom {
    Single(char),
    Ranges(Vec<(char, char)>),
}

fn js_ws_ranges() -> Vec<(char, char)> {
    vec![
        ('\u{0009}', '\u{000D}'),
        ('\u{0020}', '\u{0020}'),
        ('\u{00A0}', '\u{00A0}'),
        ('\u{1680}', '\u{1680}'),
        ('\u{2000}', '\u{200A}'),
        ('\u{2028}', '\u{2029}'),
        ('\u{202F}', '\u{202F}'),
        ('\u{205F}', '\u{205F}'),
        ('\u{3000}', '\u{3000}'),
        ('\u{FEFF}', '\u{FEFF}'),
    ]
}

fn ast_matches_only_ascii_numeric(ast: &RegexAst) -> bool {
    match ast {
        RegexAst::Empty => true,
        RegexAst::Literal(c) => matches!(c, '0'..='9' | '.' | ','),
        RegexAst::Digit => true,
        RegexAst::Class { negated: false, ranges } => ranges.iter().all(|&(a, b)| {
            (a..=b).all(|c| matches!(c, '0'..='9' | '.' | ','))
        }),
        RegexAst::Concat(xs) | RegexAst::Alt(xs) => xs.iter().all(ast_matches_only_ascii_numeric),
        RegexAst::Group { inner, .. } | RegexAst::Repeat { inner, .. } => {
            ast_matches_only_ascii_numeric(inner)
        }
        _ => false,
    }
}

// ============================================================================
// Thompson NFA Bytecode + Anchors
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum Inst {
    Char(char),
    Any,
    Digit,
    NonWs,
    Class(u16),
    Jump(u16),
    Split(u16, u16),
    Save(u8),
    End,
    Match,
}

#[derive(Debug, Clone, Copy)]
struct ClassDef {
    negated: bool,
    start: u16,
    len: u16,
}

enum CompiledMatcher {
    Exact(Span),
    Nfa {
        start: u16,
        len: u16,
        num_caps: u8,
        min_len: u16,
        prefix: Span,
        suffix: Span,
        needle: Span,
    },
}

struct CompiledRule {
    matcher: CompiledMatcher,
    num_caps: usize,
    cap_ascii_numeric: Vec<bool>,
}

type ClassDedup = HashMap<(bool, Vec<(char, char)>), u16>;

fn compile_rule(
    parsed: &ParsedRegex,
    pool: &mut StringPool,
    all_insts: &mut Vec<Inst>,
    class_items: &mut Vec<(char, char)>,
    class_defs: &mut Vec<ClassDef>,
    class_dedup: &mut ClassDedup,
) -> CompiledRule {
    if let Some(exact) = (parsed.num_caps == 0)
        .then(|| try_extract_exact_literal(&parsed.ast))
        .flatten()
    {
        let span = pool.intern(&exact);
        return CompiledRule {
            matcher: CompiledMatcher::Exact(span),
            num_caps: 0,
            cap_ascii_numeric: parsed.cap_ascii_numeric.clone(),
        };
    }

    let mut local: Vec<Inst> = Vec::new();
    emit_nfa(&parsed.ast, &mut local, class_items, class_defs, class_dedup);
    local.push(Inst::End);
    local.push(Inst::Match);

    let start = u16::try_from(all_insts.len()).expect("NFA bytecode exceeded u16::MAX");
    let len = u16::try_from(local.len()).expect("single rule NFA exceeded u16::MAX");
    all_insts.extend(local);

    let (prefix_str, suffix_str, needle_str) = extract_anchors(&parsed.ast);
    let prefix = if prefix_str.is_empty() {
        Span::NONE
    } else {
        pool.intern(&prefix_str)
    };
    let suffix = if suffix_str.is_empty() {
        Span::NONE
    } else {
        pool.intern(&suffix_str)
    };
    let needle = if needle_str.is_empty()
        || needle_str == prefix_str
        || needle_str == suffix_str
        || prefix_str.contains(&needle_str)
        || suffix_str.contains(&needle_str)
    {
        Span::NONE
    } else {
        pool.intern(&needle_str)
    };
    let min_len = u16::try_from(min_byte_len(&parsed.ast)).unwrap_or(u16::MAX);

    CompiledRule {
        matcher: CompiledMatcher::Nfa {
            start,
            len,
            num_caps: u8::try_from(parsed.num_caps).expect("too many capture groups"),
            min_len,
            prefix,
            suffix,
            needle,
        },
        num_caps: parsed.num_caps,
        cap_ascii_numeric: parsed.cap_ascii_numeric.clone(),
    }
}

fn try_extract_exact_literal(ast: &RegexAst) -> Option<String> {
    let mut s = String::new();
    fn rec(ast: &RegexAst, out: &mut String) -> bool {
        match ast {
            RegexAst::Empty => true,
            RegexAst::Literal(c) => {
                out.push(*c);
                true
            }
            RegexAst::Concat(xs) => xs.iter().all(|x| rec(x, out)),
            RegexAst::Group { cap: None, inner } => rec(inner, out),
            _ => false,
        }
    }
    if rec(ast, &mut s) { Some(s) } else { None }
}

fn emit_nfa(
    ast: &RegexAst,
    insts: &mut Vec<Inst>,
    class_items: &mut Vec<(char, char)>,
    class_defs: &mut Vec<ClassDef>,
    class_dedup: &mut ClassDedup,
) {
    match ast {
        RegexAst::Empty => {}
        RegexAst::Literal(c) => insts.push(Inst::Char(*c)),
        RegexAst::Any => insts.push(Inst::Any),
        RegexAst::Digit => insts.push(Inst::Digit),
        RegexAst::NonWs => insts.push(Inst::NonWs),
        RegexAst::Class { negated, ranges } => {
            let key = (*negated, ranges.clone());
            let cid = if let Some(&id) = class_dedup.get(&key) {
                id
            } else {
                let start = u16::try_from(class_items.len()).expect("class_items overflow");
                let len = u16::try_from(ranges.len()).expect("class len overflow");
                class_items.extend_from_slice(ranges);
                let id = u16::try_from(class_defs.len()).expect("class_defs overflow");
                class_defs.push(ClassDef {
                    negated: *negated,
                    start,
                    len,
                });
                class_dedup.insert(key, id);
                id
            };
            insts.push(Inst::Class(cid));
        }
        RegexAst::Concat(xs) => {
            for x in xs {
                emit_nfa(x, insts, class_items, class_defs, class_dedup);
            }
        }
        RegexAst::Group { cap, inner } => {
            if let Some(id) = *cap {
                let s0 = u8::try_from((id - 1) * 2).expect("save slot overflow");
                insts.push(Inst::Save(s0));
                emit_nfa(inner, insts, class_items, class_defs, class_dedup);
                insts.push(Inst::Save(s0 + 1));
            } else {
                emit_nfa(inner, insts, class_items, class_defs, class_dedup);
            }
        }
        RegexAst::Alt(branches) => {
            let mut end_jumps = Vec::with_capacity(branches.len().saturating_sub(1));
            for (idx, br) in branches.iter().enumerate() {
                if idx + 1 < branches.len() {
                    let split_pc = insts.len();
                    insts.push(Inst::Split(0, 0));
                    let first_pc = insts.len() as u16;
                    emit_nfa(br, insts, class_items, class_defs, class_dedup);
                    let jmp_pc = insts.len();
                    insts.push(Inst::Jump(0));
                    end_jumps.push(jmp_pc);
                    let second_pc = insts.len() as u16;
                    insts[split_pc] = Inst::Split(first_pc, second_pc);
                } else {
                    emit_nfa(br, insts, class_items, class_defs, class_dedup);
                }
            }
            let end_pc = insts.len() as u16;
            for jmp_pc in end_jumps {
                insts[jmp_pc] = Inst::Jump(end_pc);
            }
        }
        RegexAst::Repeat {
            inner,
            min,
            max,
            greedy,
        } => {
            match (*min, *max) {
                (0, Some(1)) => {
                    emit_optional(inner, *greedy, insts, class_items, class_defs, class_dedup);
                }
                (0, None) => {
                    emit_star(inner, *greedy, insts, class_items, class_defs, class_dedup);
                }
                (1, None) => {
                    emit_plus(inner, *greedy, insts, class_items, class_defs, class_dedup);
                }
                (m, Some(n)) => {
                    for _ in 0..m {
                        emit_nfa(inner, insts, class_items, class_defs, class_dedup);
                    }
                    for _ in m..n {
                        emit_optional(inner, *greedy, insts, class_items, class_defs, class_dedup);
                    }
                }
                (m, None) => {
                    for _ in 0..m {
                        emit_nfa(inner, insts, class_items, class_defs, class_dedup);
                    }
                    emit_star(inner, *greedy, insts, class_items, class_defs, class_dedup);
                }
            }
        }
    }
}

fn emit_optional(
    inner: &RegexAst,
    greedy: bool,
    insts: &mut Vec<Inst>,
    class_items: &mut Vec<(char, char)>,
    class_defs: &mut Vec<ClassDef>,
    class_dedup: &mut ClassDedup,
) {
    let split_pc = insts.len();
    insts.push(Inst::Split(0, 0));
    let body_pc = insts.len() as u16;
    emit_nfa(inner, insts, class_items, class_defs, class_dedup);
    let after_pc = insts.len() as u16;
    insts[split_pc] = if greedy {
        Inst::Split(body_pc, after_pc)
    } else {
        Inst::Split(after_pc, body_pc)
    };
}

fn emit_star(
    inner: &RegexAst,
    greedy: bool,
    insts: &mut Vec<Inst>,
    class_items: &mut Vec<(char, char)>,
    class_defs: &mut Vec<ClassDef>,
    class_dedup: &mut ClassDedup,
) {
    let split_pc = insts.len();
    insts.push(Inst::Split(0, 0));
    let body_pc = insts.len() as u16;
    emit_nfa(inner, insts, class_items, class_defs, class_dedup);
    insts.push(Inst::Jump(split_pc as u16));
    let after_pc = insts.len() as u16;
    insts[split_pc] = if greedy {
        Inst::Split(body_pc, after_pc)
    } else {
        Inst::Split(after_pc, body_pc)
    };
}

fn emit_plus(
    inner: &RegexAst,
    greedy: bool,
    insts: &mut Vec<Inst>,
    class_items: &mut Vec<(char, char)>,
    class_defs: &mut Vec<ClassDef>,
    class_dedup: &mut ClassDedup,
) {
    let body_pc = insts.len() as u16;
    emit_nfa(inner, insts, class_items, class_defs, class_dedup);
    let after_pc = (insts.len() + 1) as u16;
    insts.push(if greedy {
        Inst::Split(body_pc, after_pc)
    } else {
        Inst::Split(after_pc, body_pc)
    });
}

fn min_byte_len(ast: &RegexAst) -> usize {
    match ast {
        RegexAst::Empty => 0,
        RegexAst::Literal(c) => c.len_utf8(),
        RegexAst::Any | RegexAst::Digit | RegexAst::NonWs | RegexAst::Class { .. } => 1,
        RegexAst::Concat(xs) => xs.iter().map(min_byte_len).sum(),
        RegexAst::Alt(xs) => xs.iter().map(min_byte_len).min().unwrap_or(0),
        RegexAst::Group { inner, .. } => min_byte_len(inner),
        RegexAst::Repeat { inner, min, .. } => min.saturating_mul(min_byte_len(inner)),
    }
}

/// Flatten mandatory top-level literal runs separated by dynamic gaps (`None`).
fn extract_anchors(ast: &RegexAst) -> (String, String, String) {
    let mut segs: Vec<Option<String>> = Vec::new();
    fn collect(ast: &RegexAst, segs: &mut Vec<Option<String>>) {
        match ast {
            RegexAst::Empty => {}
            RegexAst::Literal(c) => {
                if let Some(Some(s)) = segs.last_mut() {
                    s.push(*c);
                } else {
                    segs.push(Some(c.to_string()));
                }
            }
            RegexAst::Concat(xs) => {
                for x in xs {
                    collect(x, segs);
                }
            }
            RegexAst::Group { inner, .. } => collect(inner, segs),
            _ => {
                if !matches!(segs.last(), Some(None)) {
                    segs.push(None);
                }
            }
        }
    }
    collect(ast, &mut segs);

    let prefix = match segs.first() {
        Some(Some(s)) => s.clone(),
        _ => String::new(),
    };
    let suffix = match segs.last() {
        Some(Some(s)) if segs.len() > 1 => s.clone(),
        _ => String::new(),
    };
    let needle = segs
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            if i == 0 || (i + 1 == segs.len() && segs.len() > 1) {
                None
            } else {
                s.as_deref()
            }
        })
        .max_by_key(|s| s.len())
        .unwrap_or("")
        .to_owned();
    (prefix, suffix, needle)
}

// ============================================================================
// Rust Code Emitter (`$OUT_DIR/i18n_generated.rs`)
// ============================================================================

#[derive(Clone, Copy)]
enum ActionSpec {
    None,
    Template(Span),
    Fn(u16),
}

struct FnArm {
    id: u16,
    lang: &'static str,
    rule_id: String,
    expr: Expr,
}

#[allow(clippy::too_many_arguments)]
fn emit_generated_rs(
    locales: &[LocaleData],
    dict: &KeyedTable,
    html: &KeyedTable,
    paras: &KeyedTable,
    rules: &[CompiledRule],
    rule_actions: &[[ActionSpec; 6]],
    insts: &[Inst],
    class_items: &[(char, char)],
    class_defs: &[ClassDef],
    fn_arms: &[FnArm],
    max_cap_groups: usize,
    unique_strings: usize,
    pool_bytes: usize,
) -> String {
    let mut s = String::with_capacity(256 * 1024);
    writeln!(s, "// @generated by apps/flyx-ui/build.rs — do not edit manually.").unwrap();
    writeln!(
        s,
        "// Pool: {unique_strings} unique strings, {pool_bytes} UTF-8 bytes; Rules: {} ({} NFA insts, {} classes, {} fn arms).",
        rules.len(),
        insts.len(),
        class_defs.len(),
        fn_arms.len()
    )
    .unwrap();
    writeln!(s).unwrap();
    writeln!(
        s,
        "static POOL: std::sync::LazyLock<&'static str> = std::sync::LazyLock::new(crate::packed::i18n_pool);"
    )
    .unwrap();
    writeln!(s, "const MAX_CAP_GROUPS: usize = {max_cap_groups};").unwrap();
    writeln!(s, "const MAX_SAVE_SLOTS: usize = MAX_CAP_GROUPS * 2;").unwrap();
    writeln!(s).unwrap();

    // Span helper
    writeln!(
        s,
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]\n\
         struct Span(u32, u16);\n\
         impl Span {{\n\
             const NONE: Self = Self(u32::MAX, 0);\n\
             #[inline]\n\
             fn get(self) -> Option<&'static str> {{\n\
                 if self.0 == u32::MAX {{\n\
                     None\n\
                 }} else {{\n\
                     let start = self.0 as usize;\n\
                     Some(&POOL[start..start + self.1 as usize])\n\
                 }}\n\
             }}\n\
         }}"
    )
    .unwrap();
    writeln!(s).unwrap();

    // Language metadata (non-English locales in canonical order)
    writeln!(s, "static LANG_META: [(&str, &str, &str); 6] = [").unwrap();
    for (i, loc) in locales.iter().enumerate() {
        writeln!(s, "    ({:?}, {:?}, {:?}),", LANG_CODES[i], loc.name, loc.tag).unwrap();
    }
    writeln!(s, "];\n").unwrap();

    // Static pool stats (useful for tests/diagnostics)
    writeln!(s, "#[cfg(test)]\nconst GENERATED_POOL_BYTES: usize = {pool_bytes};").unwrap();
    writeln!(s, "#[cfg(test)]\nconst GENERATED_UNIQUE_STRINGS: usize = {unique_strings};").unwrap();
    writeln!(s, "#[cfg(test)]\nconst GENERATED_NFA_INSTS: usize = {};", insts.len()).unwrap();
    writeln!(s, "#[cfg(test)]\nconst GENERATED_CHAR_CLASSES: usize = {};", class_defs.len()).unwrap();
    writeln!(s, "#[cfg(test)]\nconst GENERATED_FN_RULES: usize = {};\n", fn_arms.len()).unwrap();

    emit_keyed_table(&mut s, "DICT", dict);
    emit_keyed_table(&mut s, "HTML", html);
    emit_keyed_table(&mut s, "PARAS", paras);

    // NFA bytecode types
    writeln!(
        s,
        "#[derive(Clone, Copy)]\n\
         enum Inst {{\n\
             Char(char),\n\
             Any,\n\
             Digit,\n\
             NonWs,\n\
             Class(u16),\n\
             Jump(u16),\n\
             Split(u16, u16),\n\
             Save(u8),\n\
             End,\n\
             Match,\n\
         }}\n\
         \n\
         #[derive(Clone, Copy)]\n\
         struct ClassDef {{\n\
             negated: bool,\n\
             start: u16,\n\
             len: u16,\n\
         }}\n\
         \n\
         #[derive(Clone, Copy)]\n\
         enum RuleMatcher {{\n\
             Exact(Span),\n\
             Nfa {{\n\
                 start: u16,\n\
                 len: u16,\n\
                 num_caps: u8,\n\
                 min_len: u16,\n\
                 prefix: Span,\n\
                 suffix: Span,\n\
                 needle: Span,\n\
             }},\n\
         }}\n\
         \n\
         #[derive(Clone, Copy)]\n\
         enum RuleAction {{\n\
             None,\n\
             Template(Span),\n\
             Fn(u16),\n\
         }}\n"
    )
    .unwrap();

    // Char class items and defs
    writeln!(s, "static CLASS_ITEMS: &[(char, char)] = &[").unwrap();
    for &(a, b) in class_items {
        writeln!(s, "    ({a:?}, {b:?}),").unwrap();
    }
    writeln!(s, "];\n").unwrap();

    writeln!(s, "static CLASS_DEFS: &[ClassDef] = &[").unwrap();
    for cd in class_defs {
        writeln!(
            s,
            "    ClassDef {{ negated: {}, start: {}, len: {} }},",
            cd.negated, cd.start, cd.len
        )
        .unwrap();
    }
    writeln!(s, "];\n").unwrap();

    // NFA instructions
    writeln!(s, "static NFA_INSTS: &[Inst] = &[").unwrap();
    for inst in insts {
        match *inst {
            Inst::Char(c) => writeln!(s, "    Inst::Char({c:?}),").unwrap(),
            Inst::Any => writeln!(s, "    Inst::Any,").unwrap(),
            Inst::Digit => writeln!(s, "    Inst::Digit,").unwrap(),
            Inst::NonWs => writeln!(s, "    Inst::NonWs,").unwrap(),
            Inst::Class(id) => writeln!(s, "    Inst::Class({id}),").unwrap(),
            Inst::Jump(pc) => writeln!(s, "    Inst::Jump({pc}),").unwrap(),
            Inst::Split(a, b) => writeln!(s, "    Inst::Split({a}, {b}),").unwrap(),
            Inst::Save(slot) => writeln!(s, "    Inst::Save({slot}),").unwrap(),
            Inst::End => writeln!(s, "    Inst::End,").unwrap(),
            Inst::Match => writeln!(s, "    Inst::Match,").unwrap(),
        }
    }
    writeln!(s, "];\n").unwrap();

    // Rule matchers
    writeln!(s, "static RULE_MATCHERS: &[RuleMatcher] = &[").unwrap();
    for rule in rules {
        match rule.matcher {
            CompiledMatcher::Exact(span) => {
                writeln!(s, "    RuleMatcher::Exact({}),", fmt_span(span)).unwrap();
            }
            CompiledMatcher::Nfa {
                start,
                len,
                num_caps,
                min_len,
                prefix,
                suffix,
                needle,
            } => {
                writeln!(
                    s,
                    "    RuleMatcher::Nfa {{ start: {start}, len: {len}, num_caps: {num_caps}, min_len: {min_len}, prefix: {}, suffix: {}, needle: {} }},",
                    fmt_span(prefix),
                    fmt_span(suffix),
                    fmt_span(needle),
                )
                .unwrap();
            }
        }
    }
    writeln!(s, "];\n").unwrap();

    // Rule actions
    writeln!(s, "static RULE_ACTIONS: &[[RuleAction; 6]] = &[").unwrap();
    for row in rule_actions {
        write!(s, "    [").unwrap();
        for (i, act) in row.iter().enumerate() {
            if i > 0 {
                write!(s, ", ").unwrap();
            }
            match *act {
                ActionSpec::None => write!(s, "RuleAction::None").unwrap(),
                ActionSpec::Template(span) => {
                    write!(s, "RuleAction::Template({})", fmt_span(span)).unwrap()
                }
                ActionSpec::Fn(id) => write!(s, "RuleAction::Fn({id})").unwrap(),
            }
        }
        writeln!(s, "],").unwrap();
    }
    writeln!(s, "];\n").unwrap();

    // Generated arrow-function evaluator
    writeln!(s, "fn eval_fn_rule(fn_id: u16, m: &[Option<&str>], out: &mut String) {{").unwrap();
    writeln!(s, "    match fn_id {{").unwrap();
    for arm in fn_arms {
        writeln!(s, "        // {}.{}", arm.lang, arm.rule_id).unwrap();
        writeln!(s, "        {} => {{", arm.id).unwrap();
        emit_expr_stmt(&mut s, &arm.expr, 12);
        writeln!(s, "        }}").unwrap();
    }
    writeln!(s, "        _ => unreachable!(),").unwrap();
    writeln!(s, "    }}").unwrap();
    writeln!(s, "}}").unwrap();

    s
}

fn fmt_span(span: Span) -> String {
    if span == Span::NONE {
        "Span::NONE".to_owned()
    } else {
        format!("Span({}, {})", span.0, span.1)
    }
}

fn emit_keyed_table(out: &mut String, prefix: &str, table: &KeyedTable) {
    writeln!(out, "static {prefix}_KEYS: &[Span] = &[").unwrap();
    for &k in &table.keys {
        writeln!(out, "    {},", fmt_span(k)).unwrap();
    }
    writeln!(out, "];\n").unwrap();

    writeln!(out, "static {prefix}_VALS: &[[Span; 6]] = &[").unwrap();
    for row in &table.vals {
        write!(out, "    [").unwrap();
        for (i, &sp) in row.iter().enumerate() {
            if i > 0 {
                write!(out, ", ").unwrap();
            }
            write!(out, "{}", fmt_span(sp)).unwrap();
        }
        writeln!(out, "],").unwrap();
    }
    writeln!(out, "];\n").unwrap();
}

fn emit_expr_stmt(out: &mut String, expr: &Expr, indent: usize) {
    let pad = " ".repeat(indent);
    match expr {
        Expr::Str(s) => {
            if !s.is_empty() {
                writeln!(out, "{pad}out.push_str({s:?});").unwrap();
            }
        }
        Expr::Cap(k) => {
            writeln!(
                out,
                "{pad}if let Some(s) = m.get({k}).and_then(|s| *s) {{ out.push_str(s); }}"
            )
            .unwrap();
        }
        Expr::Concat(parts) => {
            for p in parts {
                emit_expr_stmt(out, p, indent);
            }
        }
        Expr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            let cond_code = emit_bool_expr(cond);
            let else_empty = matches!(else_br.as_ref(), Expr::Str(s) if s.is_empty());
            writeln!(out, "{pad}if {cond_code} {{").unwrap();
            emit_expr_stmt(out, then_br, indent + 4);
            if else_empty {
                writeln!(out, "{pad}}}").unwrap();
            } else {
                writeln!(out, "{pad}}} else {{").unwrap();
                emit_expr_stmt(out, else_br, indent + 4);
                writeln!(out, "{pad}}}").unwrap();
            }
        }
        Expr::Replace { target, pat, rep } => {
            writeln!(out, "{pad}{{").unwrap();
            writeln!(out, "{pad}    let mut _t = String::new();").unwrap();
            writeln!(out, "{pad}    let mut _p = String::new();").unwrap();
            writeln!(out, "{pad}    let mut _r = String::new();").unwrap();
            emit_expr_into(out, target, "_t", indent + 4);
            emit_expr_into(out, pat, "_p", indent + 4);
            emit_expr_into(out, rep, "_r", indent + 4);
            writeln!(out, "{pad}    out.push_str(&_t.replacen(&_p, &_r, 1));").unwrap();
            writeln!(out, "{pad}}}").unwrap();
        }
        Expr::Eq { .. } => {
            let b = emit_bool_expr(expr);
            writeln!(out, "{pad}out.push_str(if {b} {{ \"true\" }} else {{ \"false\" }});").unwrap();
        }
    }
}

fn emit_expr_into(out: &mut String, expr: &Expr, var: &str, indent: usize) {
    let pad = " ".repeat(indent);
    writeln!(out, "{pad}{{").unwrap();
    writeln!(out, "{pad}    let out = &mut {var};").unwrap();
    emit_expr_stmt(out, expr, indent + 4);
    writeln!(out, "{pad}}}").unwrap();
}

fn emit_bool_expr(expr: &Expr) -> String {
    match expr {
        Expr::Eq { lhs, rhs, negated } => {
            let op = if *negated { "!=" } else { "==" };
            match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Cap(k), Expr::Str(s)) => {
                    format!("m.get({k}).and_then(|s| *s) {op} Some({s:?})")
                }
                (Expr::Str(s), Expr::Cap(k)) => {
                    format!("Some({s:?}) {op} m.get({k}).and_then(|s| *s)")
                }
                (Expr::Cap(a), Expr::Cap(b)) => {
                    format!("m.get({a}).and_then(|s| *s) {op} m.get({b}).and_then(|s| *s)")
                }
                (l, r) => {
                    let mut ls = String::new();
                    let mut rs = String::new();
                    emit_expr_stmt(&mut ls, l, 0);
                    emit_expr_stmt(&mut rs, r, 0);
                    format!(
                        "{{ let mut _a = String::new(); {{ let out = &mut _a; {ls} }} let mut _b = String::new(); {{ let out = &mut _b; {rs} }} _a {op} _b }}"
                    )
                }
            }
        }
        Expr::Cap(k) => {
            format!("m.get({k}).and_then(|s| *s).is_some_and(|s| !s.is_empty())")
        }
        Expr::Str(s) => format!("{}", !s.is_empty()),
        other => {
            let mut body = String::new();
            emit_expr_stmt(&mut body, other, 0);
            format!("{{ let mut _c = String::new(); {{ let out = &mut _c; {body} }} !_c.is_empty() }}")
        }
    }
}
