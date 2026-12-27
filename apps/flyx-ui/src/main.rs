// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! `flyx-ui`: native CPU-rendered desktop console for `flyx-server`.

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    std::process::exit(flyx_ui::app::run_from_env());
}
