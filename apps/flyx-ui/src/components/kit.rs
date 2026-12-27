// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The console's shared look: panels, badges, figures in a row, form fields and code blocks.

use crate::i18n::{Lang, t};
use crate::theme::FlyxPalette;
use cpui::{
    BoxShadow, Color, Container, IconName, IconSource, Rect, Response, Theme, Ui,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Ok,
    Warn,
    Bad,
    Info,
    Neutral,
}

impl Tone {
    /// `(ink, fill)` of a badge or tile in this tone.
    pub fn colors(self, p: &FlyxPalette) -> (Color, Color) {
        match self {
            Tone::Ok => (p.ok, p.ok_bg()),
            Tone::Warn => (p.warn, p.warn_bg()),
            Tone::Bad => (p.bad, p.bad_bg()),
            Tone::Info => (p.info, p.info_bg()),
            Tone::Neutral => (p.muted, p.surface_2),
        }
    }
}

/// The ground a page's parts stand on: borderless, lifted off the frame by a faint shadow.
pub fn panel<'u, 'a>(ui: &'u mut Ui<'a>) -> Container<'u, 'a> {
    let p = FlyxPalette::from_ui(ui);
    let panel = ui.column().w_fill().bg(p.surface).rounded(12);
    if p.is_dark {
        panel.border(1, p.text.alpha(0.05))
    } else {
        panel.box_shadow(BoxShadow::new(8, p.text.alpha(0.06)).offset(0, 1))
    }
}

/// What reaches a panel's edges, cut to its corners.
pub fn clipped(ui: &mut Ui<'_>, f: impl FnOnce(&mut Ui<'_>)) {
    // Along its own direction a box that cuts does not grow with its content: hence a row.
    ui.row().w_fill().rounded(12).overflow_hidden().children(|ui| {
        ui.column().w_fill().children(f);
    });
}

/// A panel's title, with what stands at its right end.
pub fn panel_head(ui: &mut Ui<'_>, title: &str, aside: impl FnOnce(&mut Ui<'_>)) {
    ui.row().w_fill().min_h(24).gap(12).items_center().children(|ui| {
        ui.text(title).text_size(15).font_semibold().layout_priority(1.0);
        ui.spacer();
        aside(ui);
    });
}

/// A line parting what stands above from what stands below in a panel.
pub fn hairline(ui: &mut Ui<'_>) {
    let p = FlyxPalette::from_ui(ui);
    ui.column().w_fill().h(1).bg(p.border).children(|_| {});
}

pub fn dot(ui: &mut Ui<'_>, size: f32, color: Color) {
    ui.canvas(size, size).pointer_events_none().paint(move |p| {
        p.rounded(Rect::new(0.0, 0.0, size, size), size * 0.5, color);
    });
}

/// Something to know about, tinted by how much it matters, with what to do about it under it.
pub fn callout(ui: &mut Ui<'_>, tone: Tone, title: &str, body: &str, actions: impl FnOnce(&mut Ui<'_>)) {
    let p = FlyxPalette::from_ui(ui);
    let (ink, fill) = match tone {
        Tone::Neutral => (p.text, p.bg),
        _ => tone.colors(&p),
    };
    ui.row().w_fill().px(16).py(14).gap(16).rounded(8).bg(fill).items_center().children(|ui| {
        ui.column().w_fill().gap(3).children(|ui| {
            ui.text(title).font_medium().text_color(ink).w_fill();
            if !body.is_empty() {
                ui.text(body).text_size(13).muted().w_fill();
            }
        });
        ui.row().gap(8).items_center().children(actions);
    });
}

/// A small tinted label; `lamp` puts a dot before it, for a state.
pub fn badge(ui: &mut Ui<'_>, tone: Tone, lamp: bool, text: &str) {
    let (ink, fill) = tone.colors(&FlyxPalette::from_ui(ui));
    ui.row().px(8).py(3).gap(6).rounded(6).bg(fill).items_center().layout_priority(1.0).children(|ui| {
        if lamp {
            dot(ui, 6.0, ink);
        }
        ui.text(text).text_size(12).font_medium().text_color(ink).truncate();
    });
}

/// An icon on a tinted square, `size` wide: the head of a card about one thing.
pub fn icon_tile(ui: &mut Ui<'_>, size: f32, icon: IconName, tone: Tone) {
    let p = FlyxPalette::from_ui(ui);
    let (ink, fill) = match tone {
        Tone::Ok => (p.accent, p.primary_soft),
        Tone::Neutral => (p.faint, p.bg),
        _ => tone.colors(&p),
    };
    let radius = size * 0.27;
    ui.row().size(size, size).rounded(radius).bg(fill).center().children(|ui| {
        ui.icon(icon).size(size * 0.5).text_color(ink);
    });
}

/// Figures in a row, each under what it is and parted by hairlines; wraps when narrow.
pub fn figures(ui: &mut Ui<'_>, items: &[(&str, &str)]) {
    let p = FlyxPalette::from_ui(ui);
    ui.row().w_fill().flex_wrap().gap_x(18).gap_y(12).items_stretch().children(|ui| {
        for (i, (label, value)) in items.iter().enumerate() {
            ui.row().gap(18).items_stretch().children(|ui| {
                if i > 0 {
                    ui.column().w(1).h_fill().bg(p.border).children(|_| {});
                }
                ui.column().gap(3).children(|ui| {
                    ui.text(label).text_size(11.5).muted();
                    ui.text(value).text_size(14).font_semibold().tabular_nums(true);
                });
            });
        }
    });
}

/// A form field: its name over the control, what it takes under it.
pub fn field(ui: &mut Ui<'_>, label: &str, help: &str, control: impl FnOnce(&mut Ui<'_>)) {
    let p = FlyxPalette::from_ui(ui);
    ui.column().w_fill().gap(6).children(|ui| {
        ui.text(label).text_size(12.5).font_medium();
        control(ui);
        if !help.is_empty() {
            ui.text(help).text_size(12).text_color(p.faint).w_fill();
        }
    });
}

/// What few need, behind its name until asked for.
pub fn more(ui: &mut Ui<'_>, label: &str, open: &mut bool, f: impl FnOnce(&mut Ui<'_>)) {
    let p = FlyxPalette::from_ui(ui);
    let mut theme = ui.theme();
    (theme.accent, theme.accent_hover) = (p.muted, p.text);
    ui.column().w_fill().gap(12).children(|ui| {
        let icon = if *open { IconName::ChevronDown } else { IconName::ChevronRight };
        if ui.with_theme(theme, |ui| ui.button(label).link().small().icon(icon).clicked()) {
            *open = !*open;
        }
        if *open {
            f(ui);
        }
    });
}

/// A chip to pick among a few: outlined, tinted while it is the one chosen.
pub fn choice(ui: &mut Ui<'_>, chosen: bool, label: &str, icon: Option<IconSource>) -> bool {
    let p = FlyxPalette::from_ui(ui);
    let mut theme = ui.theme();
    if chosen {
        theme.surface = p.primary_soft;
        theme.muted = p.primary_soft;
        theme.border_strong = p.accent.alpha(0.45);
        theme.foreground = p.accent;
    }
    ui.with_theme(theme, |ui| {
        let chip = ui.button(label).outline();
        match icon {
            Some(icon) => chip.icon(icon),
            None => chip,
        }
        .clicked()
    })
}

/// An icon alone as a button, in quiet ink, for what may be done to the thing beside it.
pub fn quiet_icon(ui: &mut Ui<'_>, icon: IconName, name: &str, enabled: bool) -> Response {
    let mut theme = ui.theme();
    theme.foreground = theme.muted_foreground;
    ui.with_theme(theme, |ui| {
        ui.button(name)
            .ghost()
            .small()
            .icon(icon)
            .icon_only()
            .tooltip(name)
            .disabled(!enabled)
            .response()
    })
}

/// A line of text to press that leads somewhere else, flush with what it stands under.
pub fn link(ui: &mut Ui<'_>, label: &str) -> bool {
    let mut theme = ui.theme();
    theme.accent = FlyxPalette::from_ui(ui).accent;
    ui.row()
        .mx(-3)
        .children(|ui| ui.with_theme(theme, |ui| ui.button(label).link().small().clicked()))
}

/// A quiet line under a panel's toolbar: why what follows is not the whole of it.
pub fn note(ui: &mut Ui<'_>, text: &str) {
    let p = FlyxPalette::from_ui(ui);
    ui.row().w_fill().px(24).pt(14).pb(6).gap(8).items_center().children(|ui| {
        ui.icon(IconName::Info).size(15).text_color(p.faint);
        ui.text(text).text_size(12.5).muted().w_fill();
    });
}

/// The theme that gives a dialog 24 px inside its edges.
pub fn dialog_theme(ui: &Ui<'_>) -> Theme {
    let mut theme = ui.theme();
    theme.spacing = 9.6;
    theme
}

/// Shows segmented controls inside `f` on a well, their chosen segment raised in both themes.
pub fn on_well<R>(ui: &mut Ui<'_>, f: impl FnOnce(&mut Ui<'_>) -> R) -> R {
    let p = FlyxPalette::from_ui(ui);
    let mut theme = ui.theme();
    if p.is_dark {
        theme.muted = p.bg;
        theme.surface = p.surface_2.mix(p.text, 0.06);
    }
    ui.with_theme(theme, f)
}

/// A fact of [`facts`].
pub enum Fact<'t> {
    /// Code, with a button that copies it.
    Copy(&'t str),
    Text(&'t str),
}

/// Facts one under another, their names sharing a column.
pub fn facts(ui: &mut Ui<'_>, lang: Lang, items: &[(&str, Fact<'_>)]) {
    let p = FlyxPalette::from_ui(ui);
    // First lines and buttons share a centre line, however far a value wraps.
    const LINE: f32 = 26.0;
    ui.column().w_fill().gap(6).children(|ui| {
        for (i, (label, fact)) in items.iter().enumerate() {
            ui.key(("fact", i), |ui| {
                ui.row().w_fill().gap(16).items_start().children(|ui| {
                    ui.column().w(224).py(3).children(|ui| {
                        ui.text(label).text_size(12.5).line_height(20).muted().w_fill();
                    });
                    match fact {
                        Fact::Copy(value) => {
                            ui.row().w_fill().h(LINE).gap(6).items_center().children(|ui| {
                                ui.text(value).mono().text_size(12.5).truncate().selectable();
                                if ui
                                    .button(t(lang, "Copy"))
                                    .ghost()
                                    .small()
                                    .icon(IconName::Copy)
                                    .icon_only()
                                    .tooltip(t(lang, "Copy"))
                                    .clicked()
                                {
                                    copy(ui, lang, value);
                                }
                            });
                        }
                        Fact::Text(value) => {
                            ui.column().w_fill().py(3).children(|ui| {
                                ui.text(value).text_size(12.5).line_height(20).text_color(p.text).w_fill();
                            });
                        }
                    }
                });
            });
        }
    });
}

/// Code to copy: the text in a well, wrapped, its copy button over the top right corner.
pub fn snippet(ui: &mut Ui<'_>, lang: Lang, code: &str) {
    well(ui).pl(16).pr(8).py(8).gap(8).items_start().children(|ui| {
        ui.column().w_fill().py(6).children(|ui| {
            ui.text(code).mono().text_size(12.5).line_height(20).w_fill().selectable();
        });
        copy_button(ui, lang, code);
    });
}

/// As [`snippet`], for code whose line breaks matter: what is too long for the well scrolls sideways.
pub fn code(ui: &mut Ui<'_>, lang: Lang, code: &str) {
    well(ui).children(|ui| {
        ui.scroll().flex_row().w_fill().px(16).py(14).children(|ui| {
            ui.text(code).mono().text_size(12.5).line_height(20).selectable();
        });
        ui.row().absolute().top(8).right(8).children(|ui| copy_button(ui, lang, code));
    });
}

fn well<'u, 'a>(ui: &'u mut Ui<'a>) -> Container<'u, 'a> {
    let p = FlyxPalette::from_ui(ui);
    let line = p.border.alpha(p.border.a * 0.7);
    ui.row().w_fill().bg(p.bg).border(1, line).rounded(8)
}

fn copy_button(ui: &mut Ui<'_>, lang: Lang, code: &str) {
    if ui
        .button(t(lang, "Copy"))
        .outline()
        .small()
        .icon(IconName::Copy)
        .clicked()
    {
        copy(ui, lang, code);
    }
}

fn copy(ui: &mut Ui<'_>, lang: Lang, text: &str) {
    ui.copy_text(text);
    ui.toast(t(lang, "Copied"));
}
