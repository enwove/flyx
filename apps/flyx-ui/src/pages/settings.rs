// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Server & native console settings page:
//! - Network Access (`GET/POST /v1/settings/network`: LAN access, remote management, listen URLs)
//! - Startup (`GET/POST /v1/settings/startup`: load last model on startup)
//! - Native Console Preferences (Server URL + Reconnect, Client API Key, Appearance,
//!   Language, `ui.json` path, and app/server metadata)

use crate::api::types::{NetworkSettings, StartupSettings, UpdateNetworkSettingsRequest};
use crate::api::worker::WorkerCommand;
use crate::format::secs;
use crate::i18n::{Lang, t, t_err};
use crate::state::AppState;
use crate::storage::{DEFAULT_SERVER_URL, config_file_path};
use crate::theme::{FlyxPalette, ThemeMode};
use cpui::{IconName, Ui};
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

/// Returns copyable LAN API URLs from server settings, with dashboard-parity fallback.
pub fn effective_api_urls(net: &NetworkSettings) -> Vec<String> {
    if !net.api_urls.is_empty() {
        net.api_urls.clone()
    } else {
        vec![format!("http://<this-PC-IP>:{}/v1", net.port)]
    }
}

/// Computes the effective LAN management status text and whether unauthenticated LAN
/// management is currently active (matching `dashboard/pages/settings.js`).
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

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let palette = FlyxPalette::from_ui(ui);
    let lang = state.lang;

    // Auto-fetch on first mount or if server restarted (started_at changed)
    let current_started_at = state.telemetry.as_ref().map(|tm| tm.server.started_at);
    let server_restarted = LAST_SERVER_STARTED_AT.with(|cell| {
        let prev = cell.get();
        if current_started_at != prev {
            cell.set(current_started_at);
            prev.is_some() && current_started_at.is_some()
        } else {
            false
        }
    });
    if (!state.settings.loaded_once || server_restarted)
        && !state.settings.network_loading
        && !state.settings.startup_loading
        && !state.offline
        && state.telemetry.is_some()
    {
        state.refresh_settings();
    }

    let mut refresh_all = false;
    let mut update_network: Option<UpdateNetworkSettingsRequest> = None;
    let mut update_startup: Option<StartupSettings> = None;
    let mut apply_url: Option<String> = None;
    let mut apply_key: Option<String> = None;
    let mut chosen_theme: Option<ThemeMode> = None;
    let mut chosen_lang: Option<Lang> = None;
    let mut stop_local_server = false;

    ui.column().w_fill().max_w(880).gap(16).children(|ui| {
        // 1. Network Access Card
        render_network_card(
            ui,
            palette,
            lang,
            state,
            &mut refresh_all,
            &mut update_network,
        );

        // 2. Startup Card
        render_startup_card(
            ui,
            palette,
            lang,
            state,
            &mut refresh_all,
            &mut update_startup,
        );

        // 3. Native Console Preferences Card
        render_console_preferences_card(
            ui,
            palette,
            lang,
            state,
            &mut apply_url,
            &mut apply_key,
            &mut chosen_theme,
            &mut chosen_lang,
            &mut stop_local_server,
        );
    });

    if refresh_all {
        state.refresh_settings();
    }
    if let Some(req) = update_network {
        state.settings.network_saving = true;
        state.settings.network_error = None;
        state.send_cmd(WorkerCommand::UpdateNetworkSettings(req));
    }
    if let Some(req) = update_startup {
        state.settings.startup_saving = true;
        state.settings.startup_error = None;
        state.send_cmd(WorkerCommand::UpdateStartupSettings(req));
    }
    if let Some(url) = apply_url {
        state.apply_server_url(url);
        ui.toast(t(lang, "Reconnecting to server"));
    }
    if let Some(key) = apply_key {
        let cleared = key.trim().is_empty();
        state.apply_api_key(key);
        ui.toast(if cleared {
            t(lang, "Cleared API key")
        } else {
            t(lang, "Applied API key for this session")
        });
    }
    if let Some(mode) = chosen_theme {
        state.set_theme_mode(mode);
        ui.set_appearance(mode.to_appearance());
    }
    if let Some(new_lang) = chosen_lang {
        state.set_lang(new_lang);
    }
    if stop_local_server {
        state.stop_local_server_requested = true;
    }
}

fn render_network_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    state: &AppState,
    refresh_all: &mut bool,
    update_network: &mut Option<UpdateNetworkSettingsRequest>,
) {
    let busy = state.settings.network_loading || state.settings.network_saving;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(12)
        .children(|ui| {
            // Card header
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.icon(IconName::Globe)
                            .size(18)
                            .text_color(palette.accent);
                        ui.heading(t(lang, "LAN access"));
                        if let Some(ref net) = state.settings.network {
                            if net.serving_lan {
                                ui.badge(t(lang, "Serving LAN")).success();
                            } else {
                                ui.badge(t(lang, "Localhost only"));
                            }
                        }
                    });
                    if ui
                        .button(t(lang, "Refresh"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .loading(state.settings.network_loading)
                        .clicked()
                    {
                        *refresh_all = true;
                    }
                });

            if let Some(ref err) = state.settings.network_error {
                ui.alert(t_err(lang, err)).danger();
            }

            let Some(ref net) = state.settings.network else {
                if state.settings.network_loading {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner().size(14);
                        ui.text(t(lang, "Loading network settings…")).text_sm().muted();
                    });
                } else {
                    ui.text(t(
                        lang,
                        "Connect to flyx-server to view and change network settings.",
                    ))
                    .text_sm()
                    .muted();
                }
                return;
            };

            if let Some(ref serr) = net.settings_error
                && !serr.is_empty()
            {
                ui.alert(t_err(lang, serr)).warning();
            }

            // Switch 1: LAN access (pessimistic toggle)
            let locked = net.host_from_cli;
            let lan_current = if locked {
                net.serving_lan
            } else {
                net.lan_access
            };
            let mut lan_val = lan_current;
            let lan_label = if locked {
                t(lang, "Serve on local network").into_owned()
            } else {
                format!("{} (0.0.0.0)", t(lang, "Serve on local network"))
            };
            if ui
                .switch(&mut lan_val, lan_label)
                .disabled(busy || locked)
                .changed()
                && lan_val != lan_current
            {
                *update_network = Some(UpdateNetworkSettingsRequest {
                    lan_access: Some(lan_val),
                    remote_manage: None,
                });
            }

            if net.restart_required {
                ui.alert(t(
                    lang,
                    "Saved. Close and reopen flyx to apply this change.",
                ))
                .warning();
            } else {
                let lan_status = if locked {
                    "The --host flag controls this launch."
                } else {
                    "Restart flyx to apply changes."
                };
                ui.text(t(lang, lan_status)).text_sm().muted().w_fill();
            }

            ui.text(t(
                lang,
                "Devices that can reach this PC can use the API. Set FLYX_API_KEY or --api-key to require a key.",
            ))
            .text_sm()
            .muted()
            .w_fill();

            ui.separator();

            // Switch 2: Remote management (immediate effect)
            ui.text(t(lang, "LAN dashboard & management"))
                .font_semibold()
                .text_size(14.5);

            let auth_locked = net.no_auth_from_cli || net.api_key_set;
            let mut remote_val = net.remote_manage;
            if ui
                .switch(
                    &mut remote_val,
                    t(lang, "Allow LAN management without an API key"),
                )
                .disabled(busy || auth_locked)
                .changed()
                && remote_val != net.remote_manage
            {
                *update_network = Some(UpdateNetworkSettingsRequest {
                    lan_access: None,
                    remote_manage: Some(remote_val),
                });
            }

            let (remote_effective, remote_msg) = remote_manage_status(net);
            if remote_effective && !net.no_auth_from_cli && !net.api_key_set {
                ui.alert(t(lang, remote_msg)).warning();
            } else {
                ui.text(t(lang, remote_msg)).text_sm().muted().w_fill();
            }

            ui.separator();

            // Active API address & copyable LAN URLs
            ui.text(t(lang, "Active API address"))
                .font_semibold()
                .text_size(14.5);
            ui.row().gap(6).items_center().children(|ui| {
                ui.text(t(lang, "Listening on")).text_sm().muted();
                ui.text(format_listen_addr(&net.listen_host, net.port))
                    .mono()
                    .text_size(12.5)
                    .font_medium()
                    .selectable();
            });

            let urls = effective_api_urls(net);
            ui.column().w_fill().gap(6).children(|ui| {
                for url in &urls {
                    ui.key(("lan-url", url), |ui| {
                        ui.row()
                            .w_fill()
                            .px(10)
                            .py(6)
                            .bg(palette.bg)
                            .border(1, palette.border)
                            .rounded(6)
                            .justify_between()
                            .items_center()
                            .children(|ui| {
                                ui.text(url)
                                    .mono()
                                    .text_size(12.5)
                                    .w_fill()
                                    .selectable();
                                if ui
                                    .button(t(lang, "Copy"))
                                    .ghost()
                                    .small()
                                    .icon(IconName::Copy)
                                    .clicked()
                                {
                                    ui.copy_text(url);
                                    ui.toast(t(lang, "Copied"));
                                }
                            });
                    });
                }
            });
        });
}

fn render_startup_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    state: &AppState,
    refresh_all: &mut bool,
    update_startup: &mut Option<StartupSettings>,
) {
    let busy = state.settings.startup_loading || state.settings.startup_saving;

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
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.icon(IconName::Rocket)
                            .size(18)
                            .text_color(palette.accent);
                        ui.heading(t(lang, "Model at start"));
                    });
                    if ui
                        .button(t(lang, "Refresh"))
                        .outline()
                        .small()
                        .icon(IconName::Refresh)
                        .loading(state.settings.startup_loading)
                        .clicked()
                    {
                        *refresh_all = true;
                    }
                });

            if let Some(ref err) = state.settings.startup_error {
                ui.alert(t_err(lang, err)).danger();
            }

            let Some(ref st) = state.settings.startup else {
                if state.settings.startup_loading {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.spinner().size(14);
                        ui.text(t(lang, "Loading startup settings…")).text_sm().muted();
                    });
                } else {
                    ui.text(t(
                        lang,
                        "Connect to flyx-server to configure startup behavior.",
                    ))
                    .text_sm()
                    .muted();
                }
                return;
            };

            let mut load_last = st.load_last;
            if ui
                .switch(&mut load_last, t(lang, "Load the last model when flyx starts"))
                .disabled(busy)
                .changed()
                && load_last != st.load_last
            {
                *update_startup = Some(StartupSettings { load_last });
            }

            let desc = if st.load_last {
                "Started without a model, flyx loads the one it served last."
            } else {
                "Started without a model, flyx loads none. Load the last model again on the Current model page."
            };
            ui.text(t(lang, desc)).text_sm().muted().w_fill();
            ui.text(t(lang, "Saved in serve.json on the server."))
                .text_size(11.5)
                .text_color(palette.faint);
        });
}

#[allow(clippy::too_many_arguments)]
fn render_console_preferences_card(
    ui: &mut Ui<'_>,
    palette: FlyxPalette,
    lang: Lang,
    state: &mut AppState,
    apply_url: &mut Option<String>,
    apply_key: &mut Option<String>,
    chosen_theme: &mut Option<ThemeMode>,
    chosen_lang: &mut Option<Lang>,
    stop_local_server: &mut bool,
) {
    let config_path_str = config_file_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "ui.json".to_owned());
    let has_saved_key = state.api_key.is_some();
    let server_requires_key = state
        .telemetry
        .as_ref()
        .is_some_and(|tm| tm.server.api_key_required);
    let server_meta = state.telemetry.as_ref().map(|tm| {
        (
            tm.server.name.clone(),
            tm.server.version.clone(),
            tm.server.pid,
            tm.server.uptime_s,
        )
    });
    let is_default_url = state.server_url == DEFAULT_SERVER_URL;
    let offline = state.offline;
    let local_running = state.local_server_running;

    ui.column()
        .w_fill()
        .bg(palette.surface)
        .border(1, palette.border)
        .rounded(8)
        .p(16)
        .gap(14)
        .children(|ui| {
            // Header
            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap(8)
                .children(|ui| {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.icon(IconName::Monitor)
                            .size(18)
                            .text_color(palette.accent);
                        ui.heading(t(lang, "Native console preferences"));
                    });
                    ui.badge("CPU-rendered · 0 MiB VRAM").primary();
                });

            // Server URL editor + Reconnect
            ui.column().w_fill().gap(6).children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Server URL"))
                            .text_sm()
                            .font_semibold();
                        if offline {
                            ui.badge(t(lang, "Offline")).danger();
                        } else if state.telemetry.is_some() {
                            ui.badge(t(lang, "Connected")).success();
                        } else {
                            ui.badge(t(lang, "Connecting"));
                        }
                    });
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.server_url_draft)
                        .placeholder(DEFAULT_SERVER_URL)
                        .mono()
                        .w_fill()
                        .response();
                    if inp.submitted() {
                        *apply_url = Some(state.server_url_draft.clone());
                    }
                    if ui
                        .button(t(lang, "Reconnect"))
                        .primary()
                        .small()
                        .icon(IconName::Refresh)
                        .clicked()
                    {
                        *apply_url = Some(state.server_url_draft.clone());
                    }
                    if !is_default_url
                        && ui.button(t(lang, "Default")).outline().small().clicked()
                    {
                        *apply_url = Some(DEFAULT_SERVER_URL.to_owned());
                    }
                });
                ui.text(t(
                    lang,
                    "Point flyx-ui at any local or remote flyx serve address.",
                ))
                .text_size(12.0)
                .muted();

                if local_running {
                    ui.row().gap(8).items_center().children(|ui| {
                        ui.text(t(lang, "Managed local flyx serve process is running."))
                            .text_sm()
                            .text_color(palette.ok);
                        if ui
                            .button(t(lang, "Stop local server"))
                            .danger()
                            .small()
                            .icon(IconName::Stop)
                            .clicked()
                        {
                            *stop_local_server = true;
                        }
                    });
                }
            });

            ui.separator();

            // Client API Key (session memory only; never written to ui.json)
            ui.column().w_fill().gap(6).children(|ui| {
                ui.row()
                    .w_fill()
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(t(lang, "Client API key"))
                            .text_sm()
                            .font_semibold();
                        ui.row().gap(6).items_center().children(|ui| {
                            if has_saved_key {
                                ui.badge(t(lang, "Session only")).success();
                            } else {
                                ui.badge(t(lang, "Not set"));
                            }
                            if server_requires_key {
                                ui.badge(t(lang, "Server requires key")).warning();
                            }
                        });
                    });
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let inp = ui
                        .text_input(&mut state.api_key_draft)
                        .placeholder(if has_saved_key {
                            "Enter a new API key for this session"
                        } else {
                            "Bearer API key (session memory only, not saved to ui.json)"
                        })
                        .password()
                        .revealable()
                        .w_fill()
                        .response();
                    if inp.submitted() && !state.api_key_draft.trim().is_empty() {
                        *apply_key = Some(state.api_key_draft.clone());
                    }
                    if ui
                        .button(t(lang, "Use key"))
                        .primary()
                        .small()
                        .icon(IconName::Key)
                        .disabled(state.api_key_draft.trim().is_empty())
                        .clicked()
                    {
                        *apply_key = Some(state.api_key_draft.clone());
                    }
                    if has_saved_key
                        && ui
                            .button(t(lang, "Clear key"))
                            .outline()
                            .small()
                            .icon(IconName::Trash)
                            .clicked()
                    {
                        *apply_key = Some(String::new());
                    }
                });
                ui.text(t(
                    lang,
                    "Held in memory for this session only and never written to ui.json. Set FLYX_API_KEY or FLYX_UI_API_KEY in the environment to pass a key at startup.",
                ))
                .text_size(12.0)
                .muted()
                .w_fill();
            });

            ui.separator();

            // Appearance & Language (mirrored with TopBar)
            ui.grid_cols(2).w_fill().gap(14).children(|ui| {
                ui.column().w_fill().gap(6).children(|ui| {
                    ui.text(t(lang, "Appearance"))
                        .text_sm()
                        .font_semibold();
                    let mut mode = state.theme_mode;
                    ui.segmented(&mut mode).small().children(|g| {
                        g.item(ThemeMode::System, t(lang, ThemeMode::System.label()))
                            .icon(IconName::Contrast);
                        g.item(ThemeMode::Light, t(lang, ThemeMode::Light.label()))
                            .icon(IconName::Sun);
                        g.item(ThemeMode::Dark, t(lang, ThemeMode::Dark.label()))
                            .icon(IconName::Moon);
                    });
                    if mode != state.theme_mode {
                        *chosen_theme = Some(mode);
                    }
                });

                ui.column().w_fill().gap(6).children(|ui| {
                    ui.text(t(lang, "Language"))
                        .text_sm()
                        .font_semibold();
                    let mut lang_val = state.lang;
                    let lang_opts: Vec<(Lang, &str)> =
                        Lang::ALL.iter().map(|&l| (l, l.label())).collect();
                    if ui.select(&mut lang_val, &lang_opts).small().w(200).changed()
                        && lang_val != state.lang
                    {
                        *chosen_lang = Some(lang_val);
                    }
                });
            });

            ui.separator();

            // Config file path & App info
            ui.column().w_fill().gap(6).children(|ui| {
                ui.text(t(lang, "Configuration file"))
                    .text_sm()
                    .font_semibold();
                ui.row()
                    .w_fill()
                    .px(10)
                    .py(6)
                    .bg(palette.bg)
                    .border(1, palette.border)
                    .rounded(6)
                    .justify_between()
                    .items_center()
                    .children(|ui| {
                        ui.text(&config_path_str)
                            .mono()
                            .text_size(12.0)
                            .muted()
                            .w_fill()
                            .selectable();
                        if ui
                            .button(t(lang, "Copy"))
                            .ghost()
                            .small()
                            .icon(IconName::Copy)
                            .clicked()
                        {
                            ui.copy_text(&config_path_str);
                            ui.toast(t(lang, "Copied"));
                        }
                    });
            });

            ui.row()
                .w_fill()
                .justify_between()
                .items_center()
                .flex_wrap()
                .gap(8)
                .children(|ui| {
                    ui.text(format!(
                        "flyx-ui v{} · CPU-rendered · 0 MiB VRAM",
                        env!("CARGO_PKG_VERSION")
                    ))
                    .mono()
                    .text_size(11.5)
                    .text_color(palette.faint);

                    if let Some((name, ver, pid, up)) = server_meta {
                        let srv_name = if name.is_empty() {
                            "flyx-server"
                        } else {
                            name.as_str()
                        };
                        ui.text(format!(
                            "{srv_name} {ver} · PID {pid} · up {}",
                            secs(Some(up))
                        ))
                        .mono()
                        .text_size(11.5)
                        .text_color(palette.faint);
                    }
                });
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
