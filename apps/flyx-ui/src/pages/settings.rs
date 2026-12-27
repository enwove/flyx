// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The Settings page: what the server keeps (`/v1/settings/network` and `/startup`) and what this
//! window keeps in `ui.json`, a row each.

use crate::api::types::{NetworkSettings, StartupSettings, UpdateNetworkSettingsRequest};
use crate::api::worker::WorkerCommand;
use crate::components::kit::{on_well, panel, panel_head};
use crate::format::secs;
use crate::i18n::{Lang, t, t_err};
use crate::state::{AppState, SettingsPageState};
use crate::storage::{DEFAULT_SERVER_URL, OnClose, config_file_path};
use crate::theme::{FlyxPalette, ThemeMode};
use cpui::{Align, Color, IconName, Ui};
use std::borrow::Cow;
use std::cell::Cell;

thread_local! {
    /// Tracks `telemetry.server.started_at` to auto-reload settings after a server restart.
    static LAST_SERVER_STARTED_AT: Cell<Option<f64>> = const { Cell::new(None) };
}

/// Formats `listen_host:port`, bracketing IPv6 addresses.
pub fn format_listen_addr(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Returns copyable LAN API URLs from server settings, falling back to a placeholder.
pub fn effective_api_urls(net: &NetworkSettings) -> Vec<String> {
    if !net.api_urls.is_empty() {
        net.api_urls.clone()
    } else {
        vec![format!("http://<this-PC-IP>:{}/v1", net.port)]
    }
}

/// Computes the effective LAN management status text and whether unauthenticated LAN
/// management is currently active.
pub fn remote_manage_status(net: &NetworkSettings) -> (bool, &'static str) {
    let effective = net.remote_manage_effective
        || (net.serving_lan && !net.api_key_set && net.remote_manage);
    let msg = if net.no_auth_from_cli {
        "The --no-auth flag controls this launch."
    } else if net.api_key_set {
        "An API key is configured (--api-key or FLYX_API_KEY)."
    } else if effective {
        "Enabled immediately. Anyone on this network can load models, browse folders, and view logs or requests."
    } else if net.remote_manage {
        "Saved. Takes effect once LAN access is enabled and flyx is restarted."
    } else {
        "Only this machine can manage models, logs, and settings unless --api-key is set or this option is enabled on a trusted LAN."
    };
    (effective, msg)
}

/// What the controls asked for, carried out once the page is drawn.
#[derive(Default)]
struct Asked {
    refresh: bool,
    network: Option<UpdateNetworkSettingsRequest>,
    startup: Option<StartupSettings>,
    url: Option<String>,
    key: Option<String>,
    theme: Option<ThemeMode>,
    lang: Option<Lang>,
    on_close: Option<OnClose>,
    stop_server: bool,
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    // Read on the first visit, and again once the server has restarted.
    let started_at = state.telemetry.as_ref().map(|tm| tm.server.started_at);
    let before = LAST_SERVER_STARTED_AT.replace(started_at);
    let restarted = before.is_some() && started_at.is_some() && before != started_at;
    if (!state.settings.loaded_once || restarted)
        && !state.settings.network_loading
        && !state.settings.startup_loading
        && !state.offline
        && state.telemetry.is_some()
    {
        state.refresh_settings();
    }

    let mut asked = Asked::default();
    ui.column().w_fill().gap(16).children(|ui| {
        render_server(ui, state, &mut asked);
        render_app(ui, state, &mut asked);
        render_versions(ui, state);
    });

    if asked.refresh {
        state.refresh_settings();
    }
    if let Some(request) = asked.network {
        state.settings.network_saving = true;
        state.settings.network_error = None;
        state.send_cmd(WorkerCommand::UpdateNetworkSettings(request));
    }
    if let Some(request) = asked.startup {
        state.settings.startup_saving = true;
        state.settings.startup_error = None;
        state.send_cmd(WorkerCommand::UpdateStartupSettings(request));
    }
    if let Some(url) = asked.url {
        state.apply_server_url(url);
    }
    if let Some(key) = asked.key {
        state.apply_api_key(key);
    }
    if let Some(mode) = asked.theme {
        state.set_theme_mode(mode);
        ui.set_appearance(mode.to_appearance());
    }
    if let Some(lang) = asked.lang {
        state.set_lang(lang);
    }
    if let Some(way) = asked.on_close {
        state.store.on_close = way;
        state.persist_store();
    }
    state.stop_local_server_requested |= asked.stop_server;
}

/// The room of a control with a text field.
const FIELD_WIDTH: f32 = 440.0;

fn rule(ui: &mut Ui<'_>) {
    let color = FlyxPalette::from_ui(ui).border;
    ui.column().w_fill().h(1).bg(color).children(|_| {});
}

/// One setting: its name and what there is to say of it, and its control at the right.
fn setting(
    ui: &mut Ui<'_>,
    name: &str,
    said: &[(Color, &str)],
    control: impl FnOnce(&mut Ui<'_>),
) {
    ui.row().w_fill().py(16).gap(40).items_center().children(|ui| {
        name_of(ui, name, said);
        ui.row().layout_priority(1.0).children(control);
    });
}

/// A [`setting`] with a text field, which goes under the name where the page is narrow.
fn field_setting(
    ui: &mut Ui<'_>,
    name: &str,
    said: &[(Color, &str)],
    control: impl FnOnce(&mut Ui<'_>),
) {
    if ui.available_width() < FIELD_WIDTH + 200.0 {
        ui.column().w_fill().py(16).gap(10).children(|ui| {
            name_of(ui, name, said);
            ui.row().w_fill().max_w(FIELD_WIDTH).gap(8).items_center().children(control);
        });
    } else {
        setting(ui, name, said, |ui| {
            ui.row().w(FIELD_WIDTH).gap(8).items_center().children(control);
        });
    }
}

fn name_of(ui: &mut Ui<'_>, name: &str, said: &[(Color, &str)]) {
    ui.column().w_fill().gap(4).children(|ui| {
        ui.text(name).text_size(13.5).font_medium().w_fill();
        for (ink, line) in said {
            ui.text(line).text_size(12.5).line_height(18).text_color(*ink).w_fill();
        }
    });
}
/// An icon to press at a row's right end, its drawing rather than its padding on the edge.
fn tool(ui: &mut Ui<'_>, icon: IconName, label: &str, disabled: bool) -> bool {
    ui.row().mr(-7).children(|ui| {
        let tool = ui.button(label).ghost().small().icon(icon).icon_only();
        tool.tooltip(label).disabled(disabled).clicked()
    })
}

fn copy(ui: &mut Ui<'_>, lang: Lang, value: &str) {
    if tool(ui, IconName::Copy, &t(lang, "Copy"), false) {
        ui.copy_text(value);
        ui.toast(t(lang, "Copied"));
    }
}

fn switch(ui: &mut Ui<'_>, on: &mut bool, disabled: bool) -> bool {
    // The switch is padded as a labelled one is.
    ui.row().mx(-8).children(|ui| ui.switch(on, "").disabled(disabled).changed())
}

/// The settings the server keeps.
fn render_server(ui: &mut Ui<'_>, state: &AppState, asked: &mut Asked) {
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    let settings = &state.settings;
    let loading = settings.network_loading || settings.startup_loading;
    panel(ui).px(24).pt(20).pb(8).children(|ui| {
        panel_head(ui, &t(lang, "Server"), |ui| {
            if state.telemetry.is_some() && !state.offline {
                asked.refresh = tool(ui, IconName::Refresh, &t(lang, "Refresh"), loading);
            }
        });
        if settings.network.is_none() && settings.startup.is_none() {
            let error = settings.network_error.as_ref().or(settings.startup_error.as_ref());
            let said = match error {
                Some(error) => t_err(lang, error),
                None if loading => t(lang, "Loading…").into_owned(),
                None => t(lang, "Connect to a server to change its settings.").into_owned(),
            };
            ui.row().w_fill().pt(24).pb(36).center().children(|ui| {
                ui.text(said).text_size(13).muted().text_align(Align::Center);
            });
            return;
        }
        if let Some(startup) = &settings.startup {
            let mut said = vec![(p.muted, t(lang, if startup.load_last {
                "Started without a model, flyx loads the one it served last."
            } else {
                "Started without a model, flyx loads none. Load the last model again on the Current model page."
            }))];
            said.extend(settings.startup_error.iter().map(|e| (p.bad, t_err(lang, e).into())));
            let name = t(lang, "Load the last model when flyx starts");
            setting(ui, &name, &lines(&said), |ui| {
                let mut load_last = startup.load_last;
                let busy = loading || settings.startup_saving;
                if switch(ui, &mut load_last, busy) {
                    asked.startup = Some(StartupSettings { load_last });
                }
            });
        }
        if let Some(net) = &settings.network {
            let busy = loading || settings.network_saving;
            render_network(ui, lang, net, settings, busy, asked);
        }
    });
}

/// `said` as [`setting`] takes it.
fn lines<'s>(said: &'s [(Color, Cow<'_, str>)]) -> Vec<(Color, &'s str)> {
    said.iter().map(|(ink, line)| (*ink, &**line)).collect()
}

fn render_network(
    ui: &mut Ui<'_>,
    lang: Lang,
    net: &NetworkSettings,
    settings: &SettingsPageState,
    busy: bool,
    asked: &mut Asked,
) {
    let p = FlyxPalette::from_ui(ui);
    let mut said = vec![(
        p.muted,
        t(
            lang,
            "Devices that can reach this PC can use the API. Set FLYX_API_KEY or --api-key to require a key.",
        ),
    )];
    said.push(if net.host_from_cli {
        (p.muted, t(lang, "The --host flag controls this launch."))
    } else if net.restart_required {
        (p.warn, t(lang, "Saved. Close and reopen flyx to apply this change."))
    } else {
        (p.muted, t(lang, "Restart flyx to apply changes."))
    });
    let errors = [&settings.network_error, &net.settings_error];
    for error in errors.into_iter().flatten().filter(|e| !e.is_empty()) {
        said.push((p.bad, t_err(lang, error).into()));
    }
    if settings.startup.is_some() {
        rule(ui);
    }
    setting(ui, &t(lang, "Serve on local network"), &lines(&said), |ui| {
        let mut on = if net.host_from_cli { net.serving_lan } else { net.lan_access };
        if switch(ui, &mut on, busy || net.host_from_cli) {
            asked.network = Some(UpdateNetworkSettingsRequest {
                lan_access: Some(on),
                remote_manage: None,
            });
        }
    });

    let fixed = net.no_auth_from_cli || net.api_key_set;
    let (open, says) = remote_manage_status(net);
    let ink = if open && !fixed { p.warn } else { p.muted };
    let name = t(lang, "Allow LAN management without an API key");
    rule(ui);
    setting(ui, &name, &[(ink, &t(lang, says))], |ui| {
        let mut on = net.remote_manage;
        if switch(ui, &mut on, busy || fixed) {
            asked.network = Some(UpdateNetworkSettingsRequest {
                lan_access: None,
                remote_manage: Some(on),
            });
        }
    });

    let listens = format_listen_addr(&net.listen_host, net.port);
    let listens = format!("{} {listens}", t(lang, "Listening on"));
    rule(ui);
    setting(ui, &t(lang, "Active API address"), &[(p.muted, &listens)], |ui| {
        ui.column().gap(4).items_end().children(|ui| {
            for (i, url) in effective_api_urls(net).iter().enumerate() {
                ui.key(("api-url", i), |ui| {
                    ui.row().gap(4).items_center().children(|ui| {
                        ui.text(url).mono().text_size(12.5).selectable();
                        copy(ui, lang, url);
                    });
                });
            }
        });
    });
}

/// The settings of this window, kept in `ui.json`.
fn render_app(ui: &mut Ui<'_>, state: &mut AppState, asked: &mut Asked) {
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    panel(ui).px(24).pt(20).pb(8).children(|ui| {
        panel_head(ui, &t(lang, "This app"), |_| {});

        let help = if state.offline {
            (p.bad, t(lang, "Offline"))
        } else {
            (p.muted, t(lang, "Any flyx serve, on this machine or another."))
        };
        field_setting(ui, &t(lang, "Server address"), &[(help.0, &help.1)], |ui| {
            let address = ui.text_input(&mut state.server_url_draft);
            let address = address.placeholder(DEFAULT_SERVER_URL).mono().w_fill().response();
            let connect = ui.button(t(lang, "Reconnect")).outline().clicked();
            if connect || address.submitted() {
                asked.url = Some(state.server_url_draft.clone());
            }
            if state.server_url != DEFAULT_SERVER_URL
                && ui.button(t(lang, "Default")).ghost().tooltip(DEFAULT_SERVER_URL).clicked()
            {
                asked.url = Some(DEFAULT_SERVER_URL.to_owned());
            }
        });

        let has_key = state.api_key.is_some();
        let required = state.telemetry.as_ref().is_some_and(|tm| tm.server.api_key_required);
        let help = if required && !has_key {
            (p.warn, t(lang, "The server wants its API key."))
        } else {
            (p.muted, t(lang, "Kept for this session only. FLYX_API_KEY sets it at the start."))
        };
        rule(ui);
        field_setting(ui, &t(lang, "API key"), &[(help.0, &help.1)], |ui| {
            let hint = if has_key { "••••••••" } else { "sk-…" };
            let key = ui.text_input(&mut state.api_key_draft).placeholder(hint);
            let key = key.password().revealable().w_fill().response();
            let empty = state.api_key_draft.trim().is_empty();
            let apply = ui.button(t(lang, "Use key")).outline().disabled(empty).clicked();
            if (apply || key.submitted()) && !empty {
                asked.key = Some(state.api_key_draft.clone());
            }
            if has_key && ui.button(t(lang, "Clear")).ghost().clicked() {
                asked.key = Some(String::new());
            }
        });

        rule(ui);
        setting(ui, &t(lang, "Appearance"), &[], |ui| {
            let mut mode = state.theme_mode;
            on_well(ui, |ui| {
                ui.segmented(&mut mode).children(|g| {
                    for one in [ThemeMode::System, ThemeMode::Light, ThemeMode::Dark] {
                        g.item(one, t(lang, one.label()));
                    }
                });
            });
            asked.theme = Some(mode).filter(|&mode| mode != state.theme_mode);
        });

        rule(ui);
        setting(ui, &t(lang, "Language"), &[], |ui| {
            let mut chosen = lang;
            let langs: Vec<_> = Lang::ALL.iter().map(|&one| (one, one.label())).collect();
            if ui.select(&mut chosen, &langs).w(200).changed() {
                asked.lang = Some(chosen);
            }
        });

        rule(ui);
        let here = t(lang, "Applies while the server runs on this machine.");
        setting(ui, &t(lang, "When the window is closed"), &[(p.muted, &here)], |ui| {
            let ways = [
                (OnClose::Ask, t(lang, "Ask each time")),
                (OnClose::Background, t(lang, "Keep in the background")),
                (OnClose::Quit, t(lang, "Quit with the server")),
            ];
            let mut way = state.store.on_close;
            if ui.select(&mut way, &ways).w(200).changed() {
                asked.on_close = Some(way);
            }
        });

        if let Some(path) = config_file_path() {
            let path = path.display().to_string();
            // A path has no spaces: it may break after its separators.
            let shown = path.replace('\\', "\\\u{200b}").replace('/', "/\u{200b}");
            rule(ui);
            setting(ui, &t(lang, "Configuration file"), &[(p.muted, &shown)], |ui| {
                copy(ui, lang, &path);
            });
        }

        if state.local_server_running {
            let help = t(lang, "Started by this app. Stopping it ends every request.");
            rule(ui);
            setting(ui, &t(lang, "Local server"), &[(p.muted, &help)], |ui| {
                asked.stop_server = ui.button(t(lang, "Stop")).outline().clicked();
            });
        }
    });
}

fn render_versions(ui: &mut Ui<'_>, state: &AppState) {
    let p = FlyxPalette::from_ui(ui);
    let mut said = format!("flyx-ui {}", env!("CARGO_PKG_VERSION"));
    if let Some(tm) = &state.telemetry {
        let server = &tm.server;
        let name = if server.name.is_empty() { "flyx-server" } else { &server.name };
        let up = format!("{} {}", t(state.lang, "Uptime"), secs(Some(server.uptime_s)));
        said += &format!("  ·  {name} {}  ·  PID {}  ·  {up}", server.version, server.pid);
    }
    ui.row().w_fill().px(24).children(|ui| {
        ui.text(said).text_size(12).text_color(p.faint).tabular_nums(true).selectable();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_ipv4_and_ipv6_listen_addresses_and_urls() {
        assert_eq!(format_listen_addr("127.0.0.1", 8080), "127.0.0.1:8080");
        assert_eq!(format_listen_addr("0.0.0.0", 9000), "0.0.0.0:9000");
        assert_eq!(format_listen_addr("::1", 8080), "[::1]:8080");
        assert_eq!(format_listen_addr("[::1]", 8080), "[::1]:8080");

        let mut net = NetworkSettings {
            port: 8080,
            ..Default::default()
        };
        assert_eq!(effective_api_urls(&net), vec!["http://<this-PC-IP>:8080/v1"]);

        net.api_urls = vec!["http://192.168.1.42:8080/v1".to_owned()];
        assert_eq!(
            effective_api_urls(&net),
            vec!["http://192.168.1.42:8080/v1"]
        );
    }

    #[test]
    fn resolves_all_five_remote_manage_status_branches() {
        let base = NetworkSettings::default();
        assert_eq!(
            remote_manage_status(&base),
            (
                false,
                "Only this machine can manage models, logs, and settings unless --api-key is set or this option is enabled on a trusted LAN."
            )
        );

        let cli_no_auth = NetworkSettings {
            no_auth_from_cli: true,
            ..Default::default()
        };
        assert_eq!(
            remote_manage_status(&cli_no_auth).1,
            "The --no-auth flag controls this launch."
        );

        let keyed = NetworkSettings {
            api_key_set: true,
            ..Default::default()
        };
        assert_eq!(
            remote_manage_status(&keyed).1,
            "An API key is configured (--api-key or FLYX_API_KEY)."
        );

        let pending_lan = NetworkSettings {
            remote_manage: true,
            serving_lan: false,
            ..Default::default()
        };
        assert_eq!(
            remote_manage_status(&pending_lan),
            (
                false,
                "Saved. Takes effect once LAN access is enabled and flyx is restarted."
            )
        );

        let active_lan = NetworkSettings {
            remote_manage: true,
            serving_lan: true,
            remote_manage_effective: true,
            ..Default::default()
        };
        assert_eq!(
            remote_manage_status(&active_lan),
            (
                true,
                "Enabled immediately. Anyone on this network can load models, browse folders, and view logs or requests."
            )
        );
    }
}
