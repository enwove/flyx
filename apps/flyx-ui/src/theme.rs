// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! FLYX visual design tokens matching `apps/flyx-server/dashboard/style.css`.

use cpui::{Appearance, Color, Theme};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    System,
    Light,
    Dark,
}

impl ThemeMode {
    pub const ALL: &'static [ThemeMode] = &[ThemeMode::System, ThemeMode::Light, ThemeMode::Dark];

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "system" | "auto" => Some(Self::System),
            "light" => Some(Self::Light),
            "dark" => Some(Self::Dark),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::System => "Match system",
            Self::Light => "Light",
            Self::Dark => "Dark",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::System => Self::Light,
            Self::Light => Self::Dark,
            Self::Dark => Self::System,
        }
    }

    pub fn to_appearance(self) -> Appearance {
        match self {
            Self::System => Appearance::System,
            Self::Light => Appearance::Light,
            Self::Dark => Appearance::Dark,
        }
    }
}

/// Complete semantic FLYX palette mapped 1-to-1 from `style.css` tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyxPalette {
    pub is_dark: bool,
    /// `--frame`: App canvas, sidebar, nested code wells.
    pub bg: Color,
    /// `--surface`: Floating cards, panes, modals, inputs.
    pub surface: Color,
    /// Alias for card/pane surface (`--surface`).
    pub card: Color,
    /// `--surface-2`: Hover fill, meter tracks, neutral badges, snippets.
    pub surface_2: Color,
    /// `--border`: Hairlines, inputs, dividers.
    pub border: Color,
    /// `--text`: Primary ink.
    pub text: Color,
    /// `--muted`: Secondary labels, metadata, icons.
    pub muted: Color,
    /// `--faint`: Tertiary labels, axis ticks, timestamps.
    pub faint: Color,
    /// `--primary`: Primary buttons, send button, active pill, avatar.
    pub primary: Color,
    /// `--on-primary`: Ink on `--primary`.
    pub on_primary: Color,
    /// `--primary-soft`: Active nav, selected row, user bubble, ok badge bg.
    pub primary_soft: Color,
    /// `--accent`: Links, active underline, focus border, switch on.
    pub accent: Color,
    /// `--success`: Done / ok text & dot.
    pub ok: Color,
    /// `--warning`: Length / warning text & meter.
    pub warn: Color,
    /// `--warning-tone`: Tint base for warning badges & banners.
    pub warn_tone: Color,
    /// `--warning-line`: Warning hint border.
    pub warn_line: Color,
    /// `--danger`: Error / danger text, dot, meter, button.
    pub bad: Color,
    /// `--on-danger`: Ink on solid danger button.
    pub on_bad: Color,
    /// `--info`: Tool calls / GET / mmproj icon.
    pub info: Color,
    /// `--jade`: Busy pulse dot & selection accent.
    pub jade: Color,
    /// `--chart`: Series 1 (decode, tok/round, SystemStrip, sparkline).
    pub chart: Color,
    /// `--chart-fill`: Series 1 & sparkline area fill.
    pub chart_fill: Color,
    /// `--chart-2`: Series 2 (prefill, acceptance %).
    pub chart_2: Color,
    /// `--mem-own`: FLYX VRAM/RAM bar segment.
    pub mem_own: Color,
    /// `--mem-other`: Other apps VRAM/RAM bar segment.
    pub mem_other: Color,
    /// `--ring`: Focus ring.
    pub ring: Color,
    /// `--scrim`: Modal backdrop.
    pub scrim: Color,
    /// `--knob`: Toggle thumb.
    pub knob: Color,
    /// Brand lockup 5-pill gradient bars + wordmark colors.
    pub brand_pills: [Color; 5],
    pub brand_fly: Color,
    pub brand_x: Color,
}

impl FlyxPalette {
    pub const fn light() -> Self {
        Self {
            is_dark: false,
            bg: Color::hex(0xf7f4ec),
            surface: Color::hex(0xfbf9f4),
            card: Color::hex(0xfbf9f4),
            surface_2: Color::hex(0xefeadc),
            border: Color::hex(0xddd6c3),
            text: Color::hex(0x12352a),
            muted: Color::hex(0x4d5b54),
            faint: Color::hex(0x7f8a83),
            primary: Color::hex(0x12352a),
            on_primary: Color::hex(0xf3efe3),
            primary_soft: Color::hex(0xe1f0e6),
            accent: Color::hex(0x26704f),
            ok: Color::hex(0x22663f),
            warn: Color::hex(0x8a5a10),
            warn_tone: Color::hex(0xe6b45c),
            warn_line: Color::hex(0xb07a1e).alpha(0.30),
            bad: Color::hex(0xa8322b),
            on_bad: Color::hex(0xffffff),
            info: Color::hex(0x2a78d6),
            jade: Color::hex(0x7cc4a0),
            chart: Color::hex(0x26704f),
            chart_fill: Color::hex(0x26704f).alpha(0.10),
            chart_2: Color::hex(0xeb6834),
            mem_own: Color::hex(0x26704f),
            mem_other: Color::hex(0x7f8a83),
            ring: Color::hex(0x12352a).alpha(0.35),
            scrim: Color::hex(0x081a14).alpha(0.28),
            knob: Color::hex(0xfbf9f4),
            brand_pills: [
                Color::hex(0xd7f3e5),
                Color::hex(0x9dd9bc),
                Color::hex(0x70bc96),
                Color::hex(0x439e72),
                Color::hex(0x00814f),
            ],
            brand_fly: Color::hex(0x12352a),
            brand_x: Color::hex(0x00814f),
        }
    }

    pub const fn dark() -> Self {
        Self {
            is_dark: true,
            bg: Color::hex(0x0e0f12),
            surface: Color::hex(0x17191d),
            card: Color::hex(0x17191d),
            surface_2: Color::hex(0x212328),
            border: Color::hex(0x2c2f36),
            text: Color::hex(0xe6e8eb),
            muted: Color::hex(0xa4a9b1),
            faint: Color::hex(0x878c95),
            primary: Color::hex(0xe6e8eb),
            on_primary: Color::hex(0x111214),
            primary_soft: Color::hex(0x272a30),
            accent: Color::hex(0x5cc795),
            ok: Color::hex(0x5cc795),
            warn: Color::hex(0xe5ac52),
            warn_tone: Color::hex(0xe5ac52),
            warn_line: Color::hex(0xe5ac52).alpha(0.32),
            bad: Color::hex(0xf2766d),
            on_bad: Color::hex(0x111214),
            info: Color::hex(0x6aa7f5),
            jade: Color::hex(0x7cc4a0),
            chart: Color::hex(0x5cc795),
            chart_fill: Color::hex(0x5cc795).alpha(0.14),
            chart_2: Color::hex(0xf08a5d),
            mem_own: Color::hex(0x5cc795),
            mem_other: Color::hex(0x6e737c),
            ring: Color::hex(0x5cc795).alpha(0.55),
            scrim: Color::hex(0x000000).alpha(0.60),
            knob: Color::hex(0xe6e8eb),
            brand_pills: [
                Color::hex(0x174e37),
                Color::hex(0x2f7053),
                Color::hex(0x4d9472),
                Color::hex(0x6db992),
                Color::hex(0x8fdfb4),
            ],
            brand_fly: Color::hex(0xf3efe3),
            brand_x: Color::hex(0x8fdfb4),
        }
    }

    pub const fn for_dark(is_dark: bool) -> Self {
        if is_dark { Self::dark() } else { Self::light() }
    }

    /// Resolves the active palette from `ThemeMode` and the resolved `cpui` dark state
    /// (`ui.theme().is_dark()`).
    pub const fn resolve(mode: ThemeMode, resolved_dark: bool) -> Self {
        match mode {
            ThemeMode::Light => Self::light(),
            ThemeMode::Dark => Self::dark(),
            ThemeMode::System => Self::for_dark(resolved_dark),
        }
    }

    /// Reads the active FLYX palette directly from `ui.theme().is_dark()`.
    pub fn from_ui(ui: &cpui::Ui<'_>) -> Self {
        Self::for_dark(ui.theme().is_dark())
    }

    // Derived semantic fills matching `style.css` color-mix rules.
    pub const fn ok_bg(&self) -> Color {
        self.primary_soft
    }

    pub const fn warn_bg(&self) -> Color {
        self.warn_tone.alpha(0.16)
    }

    pub const fn bad_bg(&self) -> Color {
        self.bad.alpha(0.10)
    }

    pub const fn info_bg(&self) -> Color {
        self.info.alpha(0.10)
    }

    pub const fn hint_ok_border(&self) -> Color {
        self.accent.alpha(0.28)
    }

    pub const fn hint_warn_bg(&self) -> Color {
        self.warn_tone.alpha(0.10)
    }

    pub const fn hint_bad_bg(&self) -> Color {
        self.bad.alpha(0.05)
    }

    pub const fn hint_bad_border(&self) -> Color {
        self.bad.alpha(0.26)
    }

    pub const fn error_row_bg(&self) -> Color {
        self.bad.alpha(0.04)
    }
}

/// Builds the FLYX light ("Paper") `cpui::Theme`.
pub fn light_theme() -> Theme {
    let p = FlyxPalette::light();
    Theme {
        background: p.bg,
        foreground: p.text,
        surface: p.surface,
        muted: p.surface_2,
        muted_foreground: p.muted,
        border: p.border,
        border_strong: Color::hex(0xc8bfa7),
        accent: p.accent,
        accent_hover: Color::hex(0x1f5e42),
        accent_active: Color::hex(0x184b34),
        accent_foreground: p.on_primary,
        switch_thumb_off: p.knob,
        secondary: p.surface_2,
        secondary_foreground: p.text,
        danger: p.bad,
        danger_hover: Color::hex(0x8e2721),
        danger_active: Color::hex(0x751f1a),
        danger_foreground: p.on_bad,
        success: p.ok,
        success_foreground: p.on_primary,
        warning: p.warn,
        warning_foreground: p.on_primary,
        ring: p.ring,
        shadow: Color::hex(0x12352a).alpha(0.08),
        scrim: p.scrim,
        tooltip: p.primary,
        tooltip_foreground: p.on_primary,
        selection: p.jade.alpha(0.35),
        radius_sm: 3.0,
        radius: 5.0,
        radius_lg: 8.0,
        ..Theme::light()
    }
}

/// Builds the FLYX dark `cpui::Theme`.
pub fn dark_theme() -> Theme {
    let p = FlyxPalette::dark();
    Theme {
        background: p.bg,
        foreground: p.text,
        surface: p.surface,
        muted: p.surface_2,
        muted_foreground: p.muted,
        border: p.border,
        border_strong: Color::hex(0x3e424c),
        accent: p.accent,
        accent_hover: Color::hex(0x6fd4a4),
        accent_active: Color::hex(0x48b482),
        accent_foreground: p.on_primary,
        switch_thumb_off: p.knob,
        secondary: p.surface_2,
        secondary_foreground: p.text,
        danger: p.bad,
        danger_hover: Color::hex(0xf58b83),
        danger_active: Color::hex(0xd95f56),
        danger_foreground: p.on_bad,
        success: p.ok,
        success_foreground: p.on_primary,
        warning: p.warn,
        warning_foreground: p.on_primary,
        ring: p.ring,
        shadow: Color::hex(0x000000).alpha(0.45),
        scrim: p.scrim,
        tooltip: p.surface_2,
        tooltip_foreground: p.text,
        selection: p.jade.alpha(0.28),
        radius_sm: 3.0,
        radius: 5.0,
        radius_lg: 8.0,
        ..Theme::dark()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn themes_have_expected_polarity_and_tokens() {
        let light = light_theme();
        let dark = dark_theme();
        assert!(!light.is_dark());
        assert!(dark.is_dark());
        assert_eq!(light.background, Color::hex(0xf7f4ec));
        assert_eq!(dark.background, Color::hex(0x0e0f12));
        assert_eq!(light.accent, Color::hex(0x26704f));
        assert_eq!(dark.accent, Color::hex(0x5cc795));
    }

    #[test]
    fn theme_mode_cycle_and_resolve() {
        assert_eq!(ThemeMode::System.next(), ThemeMode::Light);
        assert_eq!(ThemeMode::Light.next(), ThemeMode::Dark);
        assert_eq!(ThemeMode::Dark.next(), ThemeMode::System);
        assert!(!FlyxPalette::resolve(ThemeMode::Light, true).is_dark);
        assert!(FlyxPalette::resolve(ThemeMode::Dark, false).is_dark);
        assert!(FlyxPalette::resolve(ThemeMode::System, true).is_dark);
        assert!(!FlyxPalette::resolve(ThemeMode::System, false).is_dark);
    }
}
