// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The reference's sentences: `i18n::tx` and `i18n::para` give them with `<code>` and `<a href>` in place.

use cpui::{Color, Ui};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HtmlSegment {
    Text(String),
    Code(String),
    Link { label: String, href: String },
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&amp;", "&")
}

/// Splits `<code>...</code>` and `<a href="...">...</a>` from the text around them; other tags are dropped.
pub fn parse_segments(html: &str) -> Vec<HtmlSegment> {
    let mut out = Vec::new();
    let mut rest = html;
    let text = |out: &mut Vec<HtmlSegment>, s: &str| match out.last_mut() {
        _ if s.is_empty() => {}
        Some(HtmlSegment::Text(prev)) => prev.push_str(&unescape(s)),
        _ => out.push(HtmlSegment::Text(unescape(s))),
    };
    while let Some(lt) = rest.find('<') {
        text(&mut out, &rest[..lt]);
        rest = &rest[lt..];
        if let Some((code, after)) = rest.strip_prefix("<code>").and_then(|b| b.split_once("</code>")) {
            out.push(HtmlSegment::Code(unescape(code)));
            rest = after;
        } else if let Some(((href, label), after)) = rest
            .strip_prefix("<a href=\"")
            .and_then(|b| b.split_once("</a>"))
            .and_then(|(a, after)| Some((a.split_once("\">")?, after)))
        {
            out.push(HtmlSegment::Link {
                label: unescape(label),
                href: href.to_owned(),
            });
            rest = after;
        } else if let Some(gt) = rest.find('>') {
            rest = &rest[gt + 1..];
        } else {
            break;
        }
    }
    text(&mut out, rest);
    out
}

/// Shows `html` as a paragraph, and returns the target of the link clicked.
pub fn rich_html(ui: &mut Ui<'_>, html: &str, size: f32, color: Color) -> Option<String> {
    ui.rich_text::<String>(|rt| {
        for seg in parse_segments(html) {
            match seg {
                HtmlSegment::Text(s) => rt.text(s),
                HtmlSegment::Code(s) => rt.code(s),
                HtmlSegment::Link { label, href } => rt.link(label, href),
            };
        }
    })
    .text_size(size)
    .line_height(size * 1.6)
    .text_color(color)
    .w_fill()
    .selectable()
    .clicked_key()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_code_and_links_from_text() {
        let text = |s: &str| HtmlSegment::Text(s.to_owned());
        let code = |s: &str| HtmlSegment::Code(s.to_owned());
        assert_eq!(
            parse_segments("Open <a href=\"#requests\">Requests</a> and pass <code>--kv-disk</code>."),
            vec![
                text("Open "),
                HtmlSegment::Link {
                    label: "Requests".to_owned(),
                    href: "#requests".to_owned()
                },
                text(" and pass "),
                code("--kv-disk"),
                text("."),
            ]
        );
        assert_eq!(
            parse_segments("<b>a</b> &amp;lt; 1 < 2"),
            vec![text("a &lt; 1 < 2")]
        );
        assert_eq!(parse_segments("<code>{\"a\": 1}</code>"), vec![code("{\"a\": 1}")]);
    }
}
