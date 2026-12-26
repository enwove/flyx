// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Overview page stub (full implementation owned by Wave 3).

use crate::components::charts::{ChartSeries, TimeChartConfig, render_time_chart};
use crate::components::system_strip::render_system_strip;
use crate::format::{fmt_num, now_unix_s};
use crate::i18n::t;
use crate::state::AppState;
use crate::theme::FlyxPalette;
use cpui::Ui;

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    ui.column().w_fill().gap(14).children(|ui| {
        render_system_strip(ui, state);

        let now_s = state
            .telemetry
            .as_ref()
            .map(|tm| tm.sampled_at)
            .unwrap_or_else(now_unix_s);
        let decode_pts: Vec<(f64, f64)> = state
            .history
            .by_second
            .iter()
            .map(|(&sec, c)| (sec as f64, c.out as f64))
            .collect();
        let prefill_pts: Vec<(f64, f64)> = state
            .history
            .by_second
            .iter()
            .filter_map(|(&sec, c)| c.pre.map(|p| (sec as f64, p as f64)))
            .collect();
        let cur_decode = state
            .telemetry
            .as_ref()
            .map(|tm| tm.rates.decode_tok_s)
            .filter(|&v| v > 0.0);

        ui.column()
            .w_fill()
            .bg(palette.surface)
            .border(1, palette.border)
            .rounded(8)
            .p(16)
            .gap(10)
            .children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Throughput")).font_semibold();
                        ui.text(format!("{} tok/s", fmt_num(cur_decode, 1)))
                            .mono()
                            .tabular_nums(true)
                            .muted();
                    });
                let cfg = TimeChartConfig::last_two_minutes(now_s, 180.0);
                let series = vec![
                    ChartSeries {
                        label: "decode".to_owned(),
                        unit: "tok/s".to_owned(),
                        color: palette.chart,
                        fill: Some(palette.chart_fill),
                        dashed: false,
                        secondary_axis: false,
                        min_top: 10.0,
                        fixed_top: None,
                        points: decode_pts,
                    },
                    ChartSeries {
                        label: "prefill".to_owned(),
                        unit: "tok/s".to_owned(),
                        color: palette.chart_2,
                        fill: None,
                        dashed: false,
                        secondary_axis: true,
                        min_top: 100.0,
                        fixed_top: None,
                        points: prefill_pts,
                    },
                ];
                render_time_chart(ui, palette, &cfg, &series, &mut state.overview.throughput_hover_t);
            });
    });
}
