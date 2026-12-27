// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Top-level console pages. Each page exposes `pub fn render(ui: &mut Ui<'_>, state: &mut AppState)`
//! so Wave 3 parallel page builders can implement each page independently.

pub mod chat;
pub mod integration;
pub mod logs;
pub mod model;
pub mod model_hub;
pub mod model_library;
pub mod overview;
pub mod requests;
pub mod settings;
