// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Integration guide page stub (full implementation owned by Wave 3).

use crate::components::agent_setup::render_agent_setup;
use crate::state::AppState;
use cpui::Ui;

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    render_agent_setup(ui, state);
}
