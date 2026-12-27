// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Library crate for `flyx-ui`: exposes API client/worker, desktop console
//! runner and C ABI entry point (`flyx_ui_run`), formatting, markdown,
//! persistence, telemetry, theming, application state, shared components, and
//! console pages.

pub mod api;
pub mod app;
pub mod components;
pub mod format;
pub mod i18n;
pub mod markdown;
mod packed;
pub mod pages;
pub mod state;
pub mod storage;
pub mod telemetry;
pub mod theme;
pub mod tray;

pub use app::flyx_ui_run;
