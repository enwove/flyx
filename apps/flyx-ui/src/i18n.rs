// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Internationalization contract for `flyx-ui`.
//!
//! This lightweight stub preserves the exact public API that Wave 2c replaces
//! with the full 7-language build-time translation table generated from
//! `apps/flyx-server/dashboard/i18n/`.

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    En,
    Zh,
    Es,
    Fr,
    De,
    Ja,
    Ko,
}

impl Lang {
    pub const ALL: &'static [Lang] = &[
        Lang::En,
        Lang::Zh,
        Lang::Es,
        Lang::Fr,
        Lang::De,
        Lang::Ja,
        Lang::Ko,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Zh => "zh",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Ja => "ja",
            Self::Ko => "ko",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Zh => "中文",
            Self::Es => "Español",
            Self::Fr => "Français",
            Self::De => "Deutsch",
            Self::Ja => "日本語",
            Self::Ko => "한국어",
        }
    }

    pub fn from_code(s: &str) -> Option<Self> {
        let base = s
            .trim()
            .split(['-', '_', '.'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        match base.as_str() {
            "en" => Some(Self::En),
            "zh" => Some(Self::Zh),
            "es" => Some(Self::Es),
            "fr" => Some(Self::Fr),
            "de" => Some(Self::De),
            "ja" => Some(Self::Ja),
            "ko" => Some(Self::Ko),
            _ => None,
        }
    }

    pub fn detect_system() -> Self {
        for tag in cpui::preferred_languages() {
            if let Some(lang) = Self::from_code(&tag) {
                return lang;
            }
        }
        for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(key)
                && let Some(lang) = Self::from_code(&val)
            {
                return lang;
            }
        }
        Self::En
    }
}

pub fn t(_lang: Lang, s: &str) -> Cow<'static, str> {
    Cow::Owned(s.to_owned())
}

pub fn t_err(_lang: Lang, s: &str) -> String {
    s.to_owned()
}

pub fn tx(_lang: Lang, en: &str) -> Cow<'static, str> {
    Cow::Owned(en.to_owned())
}

pub fn para(_lang: Lang, _key: &str) -> &'static str {
    ""
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_codes_roundtrip() {
        assert_eq!(Lang::ALL.len(), 7);
        for &lang in Lang::ALL {
            assert_eq!(Lang::from_code(lang.code()), Some(lang));
            assert!(!lang.label().is_empty());
        }
        assert_eq!(Lang::from_code("zh-CN"), Some(Lang::Zh));
        assert_eq!(Lang::from_code("en_US.UTF-8"), Some(Lang::En));
        assert_eq!(Lang::from_code("unknown"), None);
    }

    #[test]
    fn stub_passthrough() {
        assert_eq!(t(Lang::Zh, "Overview").as_ref(), "Overview");
        assert_eq!(t_err(Lang::De, "Load failed"), "Load failed");
        assert_eq!(tx(Lang::Ja, "API"), "API");
        assert_eq!(para(Lang::En, "sessions1"), "");
    }
}
