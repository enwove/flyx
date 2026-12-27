// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Desktop console runner, CLI parsing, local `flyx serve` launcher, and C ABI
//! entry point (`flyx_ui_run`) for embedding in `flyx-standalone`.

use crate::api::client::{ApiClient, ApiError};
use crate::api::types::{CloseDeviceAppRequest, DeviceMemKind};
use crate::api::worker::{BackendWorker, RepaintSignal, WorkerCommand};
use crate::components::closing::{self, Closing};
use crate::components::connection::{render_connection, render_notice_bar};
use crate::components::hints::render_hints;
use crate::components::kit;
use crate::components::sidebar::render_sidebar;
use crate::components::topbar::render_topbar;
use crate::components::vram_modal::render_vram_modal;
use crate::format::{gb, gb2};
use crate::i18n::{Lang, t};
use crate::pages;
use crate::state::{AppState, ConfirmAction, ModelView, Tab};
use crate::telemetry::display_phase;
use crate::theme::{self, FlyxPalette, ThemeMode};
use crate::tray::{self, Tray, TrayAction, TrayClicks};
use cpui::{
    App, AppControl, Bitmap, Locale, Options, Shortcut, Ui, Waker, Window,
};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

const APP_ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");
const CONFIRM_DIALOG_KEY: &str = "flyx-global-confirm";

#[derive(Debug, Default, PartialEq, Eq)]
struct CliArgs {
    url: Option<String>,
    page: Option<Tab>,
    lang: Option<Lang>,
    theme: Option<ThemeMode>,
    help: bool,
    version: bool,
}

fn parse_cli_args<I, S>(args: I) -> Result<CliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut parsed = CliArgs::default();
    let mut it = args.into_iter();
    let _prog = it.next();
    while let Some(arg) = it.next() {
        let a = arg.as_ref();
        match a {
            "-h" | "--help" => parsed.help = true,
            "-V" | "--version" => parsed.version = true,
            "--url" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--url requires a URL argument".to_owned())?;
                parsed.url = Some(v.as_ref().to_owned());
            }
            "--page" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--page requires a tab name".to_owned())?;
                let tab = Tab::from_str_opt(v.as_ref()).ok_or_else(|| {
                    format!(
                        "Unknown --page '{}'. Expected: overview, model, requests, chat, logs, integration, settings",
                        v.as_ref()
                    )
                })?;
                parsed.page = Some(tab);
            }
            "--lang" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--lang requires a language code".to_owned())?;
                let lang = Lang::from_code(v.as_ref()).ok_or_else(|| {
                    format!(
                        "Unknown --lang '{}'. Expected: en, zh, es, fr, de, ja, ko",
                        v.as_ref()
                    )
                })?;
                parsed.lang = Some(lang);
            }
            "--theme" => {
                let v = it
                    .next()
                    .ok_or_else(|| "--theme requires system, light, or dark".to_owned())?;
                let theme = ThemeMode::from_str_opt(v.as_ref()).ok_or_else(|| {
                    format!(
                        "Unknown --theme '{}'. Expected: system, light, or dark",
                        v.as_ref()
                    )
                })?;
                parsed.theme = Some(theme);
            }
            other => {
                if let Some(val) = other.strip_prefix("--url=") {
                    parsed.url = Some(val.to_owned());
                } else if let Some(val) = other.strip_prefix("--page=") {
                    parsed.page = Some(
                        Tab::from_str_opt(val)
                            .ok_or_else(|| format!("Unknown --page '{val}'"))?,
                    );
                } else if let Some(val) = other.strip_prefix("--lang=") {
                    parsed.lang = Some(
                        Lang::from_code(val)
                            .ok_or_else(|| format!("Unknown --lang '{val}'"))?,
                    );
                } else if let Some(val) = other.strip_prefix("--theme=") {
                    parsed.theme = Some(
                        ThemeMode::from_str_opt(val)
                            .ok_or_else(|| format!("Unknown --theme '{val}'"))?,
                    );
                } else {
                    return Err(format!("Unknown argument: {other} (try --help)"));
                }
            }
        }
    }
    Ok(parsed)
}

fn print_help() {
    println!(
        "flyx-ui {} — Native desktop console for flyx-server\n\n\
         USAGE:\n\
         \x20 flyx-ui [OPTIONS]\n\n\
         OPTIONS:\n\
         \x20 --url <URL>                Server URL (default: saved or http://127.0.0.1:8080)\n\
         \x20 --page <TAB>               Initial tab: overview|model|requests|chat|logs|integration|settings\n\
         \x20 --lang <CODE>              UI language: en|zh|es|fr|de|ja|ko\n\
         \x20 --theme <MODE>             Theme: system|light|dark\n\
         \x20 -V, --version              Print version\n\
         \x20 -h, --help                 Print help\n\n\
         ENVIRONMENT:\n\
         \x20 FLYX_UI_API_KEY            API key passed by `flyx serve` (falls back to FLYX_API_KEY / FLYX_KEY)",
        env!("CARGO_PKG_VERSION")
    );
}

fn read_env_api_key() -> Option<String> {
    for var in ["FLYX_UI_API_KEY", "FLYX_API_KEY", "FLYX_KEY"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn lang_to_cpui_locale(lang: Lang) -> Locale {
    match lang {
        Lang::En => Locale::en(),
        Lang::Zh => Locale::zh_cn(),
        Lang::Ja => Locale::ja(),
        Lang::Ko => Locale::ko(),
        _ => Locale::for_language(lang.code()).unwrap_or_else(Locale::en),
    }
}

struct CpuiRepaintSignal(Waker);

impl RepaintSignal for CpuiRepaintSignal {
    fn request_repaint(&self) {
        self.0.wake();
    }
}

enum LocalServerMsg {
    ListeningUrl(String),
    /// It ended, with the last error it wrote.
    Exited(Option<String>),
}

#[cfg(windows)]
struct KillOnCloseJob(*mut std::ffi::c_void);

#[cfg(windows)]
impl KillOnCloseJob {
    fn attach(child: &Child) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;

        #[repr(C)]
        struct JobObjectBasicLimitInformation {
            per_process_user_time_limit: i64,
            per_job_user_time_limit: i64,
            limit_flags: u32,
            minimum_working_set_size: usize,
            maximum_working_set_size: usize,
            active_process_limit: u32,
            affinity: usize,
            priority_class: u32,
            scheduling_class: u32,
        }

        #[repr(C)]
        struct IoCounters {
            read_operation_count: u64,
            write_operation_count: u64,
            other_operation_count: u64,
            read_transfer_count: u64,
            write_transfer_count: u64,
            other_transfer_count: u64,
        }

        #[repr(C)]
        struct JobObjectExtendedLimitInformation {
            basic_limit_information: JobObjectBasicLimitInformation,
            io_info: IoCounters,
            process_memory_limit: usize,
            job_memory_limit: usize,
            peak_process_memory_used: usize,
            peak_job_memory_used: usize,
        }

        const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
        const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateJobObjectW(
                lp_job_attributes: *mut std::ffi::c_void,
                lp_name: *const u16,
            ) -> *mut std::ffi::c_void;
            fn SetInformationJobObject(
                h_job: *mut std::ffi::c_void,
                job_object_information_class: u32,
                lp_job_object_information: *const std::ffi::c_void,
                cb_job_object_information_length: u32,
            ) -> i32;
            fn AssignProcessToJobObject(
                h_job: *mut std::ffi::c_void,
                h_process: *mut std::ffi::c_void,
            ) -> i32;
            fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
        }

        // SAFETY: Creating an unnamed Win32 Job Object with default attributes.
        let job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        if job.is_null() {
            return None;
        }
        // SAFETY: All-zero initialization is valid for Win32 POD limit structs.
        let mut info: JobObjectExtendedLimitInformation = unsafe { std::mem::zeroed() };
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `info` matches Win32 JOBOBJECT_EXTENDED_LIMIT_INFORMATION ABI and size.
        let ok_set = unsafe {
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const info).cast(),
                std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok_set == 0 {
            // SAFETY: `job` is a valid handle returned by `CreateJobObjectW`.
            unsafe { CloseHandle(job) };
            return None;
        }
        // SAFETY: `child.as_raw_handle()` is a valid live process HANDLE.
        let ok_assign = unsafe { AssignProcessToJobObject(job, child.as_raw_handle()) };
        if ok_assign == 0 {
            // SAFETY: `job` is a valid handle returned by `CreateJobObjectW`.
            unsafe { CloseHandle(job) };
            return None;
        }
        Some(Self(job))
    }
}

#[cfg(windows)]
impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
        }
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `CreateJobObjectW` and is closed once here.
            unsafe { CloseHandle(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

struct ManagedLocalServer {
    child: Child,
    rx: Receiver<LocalServerMsg>,
    #[cfg(windows)]
    job: Option<KillOnCloseJob>,
}

impl ManagedLocalServer {
    fn stop(&mut self) {
        #[cfg(windows)]
        {
            self.job = None;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedLocalServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The console: its state, worker and the local server it may have started.
pub struct FlyxConsoleApp {
    state: AppState,
    builtin_self_serve: bool,
    waker: Option<Waker>,
    last_window_visible: bool,
    last_locale: Option<Lang>,
    managed_server: Option<ManagedLocalServer>,
    /// Shown while the console waits in the background.
    tray: Option<Tray>,
    tray_clicks: Option<TrayClicks>,
    /// The server's answer to being told to end.
    stopping: Option<Receiver<Result<(), ApiError>>>,
}

impl FlyxConsoleApp {
    fn new(state: AppState, builtin_self_serve: bool) -> Self {
        Self {
            state,
            builtin_self_serve,
            waker: None,
            last_window_visible: true,
            last_locale: None,
            managed_server: None,
            tray: None,
            tray_clicks: None,
            stopping: None,
        }
    }

    /// The console on `url` opened at `page`, for a host that draws it without a window
    /// ([`cpui::Offscreen`]).
    #[doc(hidden)]
    pub fn for_offscreen(url: &str, page: &str, lang: &str, theme: &str) -> Self {
        Self::new(
            AppState::from_store_and_overrides(
                Some(url.to_owned()),
                Tab::from_str_opt(page),
                Lang::from_code(lang),
                ThemeMode::from_str_opt(theme),
                None,
            ),
            false,
        )
    }

    fn ensure_worker_started(&mut self, waker: Waker) {
        if self.state.worker.is_some() {
            return;
        }
        self.waker = Some(waker.clone());
        let repaint: Arc<dyn RepaintSignal> = Arc::new(CpuiRepaintSignal(waker));
        let worker = BackendWorker::spawn(self.state.connection_config(), repaint);
        worker.send(WorkerCommand::SetActiveTab(self.state.tab.to_active_tab()));
        self.state.worker = Some(worker);
    }

    fn poll_managed_server(&mut self) {
        let lang = self.state.lang;
        if self.state.start_local_server_requested {
            self.state.start_local_server_requested = false;
            self.spawn_local_flyx_serve();
        }
        if self.state.stop_local_server_requested {
            self.state.stop_local_server_requested = false;
            if let Some(mut srv) = self.managed_server.take() {
                srv.stop();
            }
            self.state.local_server_running = false;
            self.state.server_spawn_status = Some(t(lang, "The local server stopped.").into_owned());
        }

        let mut exited: Option<Option<String>> = None;
        let mut new_url: Option<String> = None;
        if let Some(srv) = &self.managed_server {
            while let Ok(msg) = srv.rx.try_recv() {
                match msg {
                    LocalServerMsg::ListeningUrl(u) => new_url = Some(u),
                    LocalServerMsg::Exited(error) => exited = Some(error),
                }
            }
        }
        if let Some(url) = new_url {
            self.state.server_spawn_status = None;
            self.state.apply_server_url(url);
        }
        if let Some(error) = exited {
            self.managed_server = None;
            self.state.local_server_running = false;
            let stopped = || t(lang, "The local server stopped.").into_owned();
            self.state.server_spawn_status = Some(error.unwrap_or_else(stopped));
        }
    }

    fn spawn_local_flyx_serve(&mut self) {
        if self.managed_server.is_some() {
            return;
        }
        let lang = self.state.lang;
        let Some(exe) = resolve_local_serve_executable(self.builtin_self_serve) else {
            let missing = "flyx was not found beside this app or on PATH. Start flyx serve yourself.";
            self.state.server_spawn_status = Some(t(lang, missing).into_owned());
            return;
        };

        let mut cmd = Command::new(&exe);
        cmd.args(["serve", "--no-monitor", "--ui", "none"])
            .env_remove("FLYX_UI_API_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        match cmd.spawn() {
            Ok(mut child) => {
                let stderr = child.stderr.take();
                let (tx, rx) = mpsc::channel();
                let waker = self.waker.clone();
                let _ = thread::Builder::new()
                    .name("flyx-local-serve".to_owned())
                    .spawn(move || {
                        let mut error = None;
                        if let Some(pipe) = stderr {
                            let reader = BufReader::new(pipe);
                            for line in reader.lines().map_while(Result::ok) {
                                if let Some(url) = extract_listening_url(&line) {
                                    let _ = tx.send(LocalServerMsg::ListeningUrl(url));
                                    if let Some(ref w) = waker {
                                        w.wake();
                                    }
                                } else if line.contains("error:") {
                                    error = Some(line);
                                }
                            }
                        }
                        let _ = tx.send(LocalServerMsg::Exited(error));
                        if let Some(ref w) = waker {
                            w.wake();
                        }
                    });

                #[cfg(windows)]
                let job = KillOnCloseJob::attach(&child);

                self.managed_server = Some(ManagedLocalServer {
                    child,
                    rx,
                    #[cfg(windows)]
                    job,
                });
                self.state.local_server_running = true;
                self.state.server_spawn_status =
                    Some(t(lang, "Starting the local server…").into_owned());
            }
            Err(err) => {
                let failed = t(lang, "The local server did not start");
                self.state.server_spawn_status = Some(format!("{failed}: {err}"));
            }
        }
    }

    /// Ends the console, and the server it started if there is one.
    fn finish(&mut self, app: &mut AppControl<'_>) {
        if let Some(worker) = self.state.worker.take() {
            worker.shutdown();
        }
        if let Some(mut srv) = self.managed_server.take() {
            srv.stop();
        }
        app.quit();
    }

    /// Carries out what closing the window came to, once chosen.
    fn carry_out_closing(&mut self, ui: &mut Ui<'_>) {
        match self.state.closing {
            Some(Closing::ToBackground) => {
                self.state.closing = None;
                if tray::HAS_TRAY {
                    let waker = ui.waker();
                    self.tray_clicks.get_or_insert_with(|| TrayClicks::listen(&waker));
                    let icon = Bitmap::from_png(APP_ICON_PNG).ok();
                    self.tray = icon.and_then(|icon| Tray::show(self.state.lang, &icon));
                }
                // Hidden only where something brings it back.
                if self.tray.is_some() {
                    ui.hide_window();
                } else {
                    ui.minimize_window();
                }
            }
            Some(Closing::Stopping) => self.stop_server(ui.waker()),
            _ => {}
        }
    }

    fn stop_server(&mut self, waker: Waker) {
        if self.stopping.is_some() {
            return;
        }
        let client = ApiClient::new(&self.state.server_url, self.state.api_key.clone());
        let (tx, rx) = mpsc::channel();
        self.stopping = Some(rx);
        thread::spawn(move || {
            let _ = tx.send(client.stop_server().map(drop));
            waker.wake();
        });
    }

    fn leave_background(&mut self, app: &mut AppControl<'_>) {
        self.tray = None;
        app.focus_window(Window::MAIN);
    }

    fn update_window_title(&self, ui: &mut Ui<'_>) {
        let title = match &self.state.telemetry {
            None => "FLYX".to_owned(),
            Some(tm) => {
                let phase = display_phase(Some(tm));
                if phase.is_busy_load() {
                    let target = tm
                        .load
                        .target
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or(phase.label());
                    format!("{target} · FLYX")
                } else if let Some(id) = tm.model.id.as_deref().filter(|s| !s.is_empty()) {
                    if phase.is_busy_inference() {
                        format!("▸ {id} · FLYX")
                    } else {
                        format!("{id} · FLYX")
                    }
                } else {
                    "No model loaded · FLYX".to_owned()
                }
            }
        };
        ui.set_title(title);
    }

    fn handle_shortcuts(&mut self, ui: &mut Ui<'_>) {
        let digits = ['1', '2', '3', '4', '5', '6', '7'];
        for (idx, ch) in digits.into_iter().enumerate() {
            if ui.shortcut_pressed(Shortcut::command(ch))
                && let Some(tab) = Tab::from_shortcut_digit(idx + 1)
            {
                self.state.switch_tab(tab);
            }
        }

        if ui.shortcut_pressed(Shortcut::command('[')) {
            self.state
                .set_sidebar_collapsed(!self.state.sidebar_collapsed);
        }
    }
}

impl FlyxConsoleApp {
    /// The page chosen, under the notice or hint the server's state calls for.
    fn render_page(&mut self, ui: &mut Ui<'_>, full_height: bool) {
        let state = &mut self.state;
        let page = ui.column().pl(12).pr(20).pt(8).pb(20).gap(16);
        let page = if full_height { page.fill() } else { page.w_fill() };
        page.children(|ui| {
            if awaits_server(state) {
                render_connection(ui, state);
                return;
            }
            render_notice_bar(ui, state);
            render_hints(ui, state);
            render_active_page(ui, state);
        });
    }
}

impl App for FlyxConsoleApp {
    fn update(&mut self, app: &mut AppControl<'_>) {
        self.ensure_worker_started(app.waker());

        if app.windows().is_empty() {
            self.finish(app);
            return;
        }

        while let Some(action) = self.tray_clicks.as_ref().and_then(TrayClicks::next) {
            match action {
                TrayAction::Open => self.leave_background(app),
                TrayAction::Quit => {
                    self.state.closing = Some(Closing::Stopping);
                    self.stop_server(app.waker());
                }
            }
        }
        if app.reopened() && self.tray.is_some() {
            self.leave_background(app);
        }
        match self.stopping.as_ref().and_then(|rx| rx.try_recv().ok()) {
            None => {}
            Some(Ok(())) => {
                self.finish(app);
                return;
            }
            Some(Err(why)) => {
                self.stopping = None;
                self.state.closing = Some(Closing::Failed(why.message));
                self.leave_background(app);
            }
        }

        let visible = app.is_window_visible(Window::MAIN) && !app.is_window_minimized(Window::MAIN);
        if visible != self.last_window_visible {
            self.last_window_visible = visible;
            self.state
                .send_cmd(WorkerCommand::SetWindowVisible(visible));
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        self.ensure_worker_started(ui.waker());

        if self.last_locale != Some(self.state.lang) {
            self.last_locale = Some(self.state.lang);
            ui.set_locale(lang_to_cpui_locale(self.state.lang));
        }

        self.state.poll_events(ui);
        self.poll_managed_server();
        self.handle_shortcuts(ui);
        self.update_window_title(ui);

        let palette = FlyxPalette::from_ui(ui);

        // Without the system's frame, Linux draws no edge around the window; Windows and macOS do.
        let edge = cfg!(target_os = "linux") && !ui.window_maximized();
        ui.column()
            .fill()
            .bg(palette.bg)
            .when(edge, |c| c.border(1, palette.border))
            .children(|ui| {
                render_topbar(ui, &mut self.state);
                ui.row().fill().items_stretch().children(|ui| {
                    render_sidebar(ui, &mut self.state);

                    // The chat, the request log, the server log and the model library fill the window's
                    // height, scrolling inside; the other pages scroll whole.
                    let full_height = match self.state.tab {
                        Tab::Chat | Tab::Requests | Tab::Logs => true,
                        Tab::Model if self.state.model.view == ModelView::Library => true,
                        _ => awaits_server(&self.state),
                    };
                    if full_height {
                        ui.column().fill().children(|ui| self.render_page(ui, true));
                    } else {
                        ui.scroll().fill().children(|ui| self.render_page(ui, false));
                    }
                });
            });

        // Global modals
        render_vram_modal(ui, &mut self.state);
        render_confirm_dialog(ui, &mut self.state);
        closing::render(ui, &mut self.state);
        self.carry_out_closing(ui);
    }

    fn close_requested(&mut self, _window: Window) -> bool {
        // Already out of sight, only the system asks: it is ending the console.
        self.tray.is_some() || closing::requested(&mut self.state)
    }
}

/// Whether the page has nothing to show before the server first answers.
fn awaits_server(state: &AppState) -> bool {
    state.telemetry.is_none() && !matches!(state.tab, Tab::Settings | Tab::Chat)
}

fn render_active_page(ui: &mut Ui<'_>, state: &mut AppState) {
    match state.tab {
        Tab::Overview => pages::overview::render(ui, state),
        Tab::Model => pages::model::render(ui, state),
        Tab::Chat => pages::chat::render(ui, state),
        Tab::Requests => pages::requests::render(ui, state),
        Tab::Logs => pages::logs::render(ui, state),
        Tab::Integration => pages::integration::render(ui, state),
        Tab::Settings => pages::settings::render(ui, state),
    }
}

/// The question an action asks before it runs, what it does, its button and whether it destroys.
fn confirm_text(
    state: &AppState,
    action: &ConfirmAction,
) -> (String, Vec<String>, &'static str, bool) {
    let tm = state.telemetry.as_ref();
    let asked = tm.map_or(0, |tm| tm.state.running + tm.state.queued);
    let stopped = (asked > 0).then(|| format!("{asked} running or waiting request(s) are stopped."));
    match action {
        ConfirmAction::ReloadModel(want) => {
            let loaded = tm.and_then(|tm| tm.load.loaded.as_ref());
            let served = tm.and_then(|tm| tm.model.id.as_deref()).unwrap_or(&want.model);
            let (title, does, confirm) = if loaded.is_none_or(|l| l.model == want.model) {
                let does = if loaded.is_none_or(|l| *l == **want) {
                    format!("{served} is unloaded and loaded again with the same settings.")
                } else {
                    format!("{served} is unloaded first; its GPU memory comes back before the new one loads.")
                };
                (format!("Reload {served} with these settings?"), does, "Reload")
            } else {
                let does = format!("{served} is unloaded first; its GPU memory comes back before the new one loads.");
                (format!("Switch to {}?", want.model), does, "Switch")
            };
            (title, stopped.into_iter().chain([does]).collect(), confirm, false)
        }
        ConfirmAction::UnloadModel(name) => {
            let does =
                format!("{name} leaves the GPU; requests get 503 until a model is loaded again.");
            let lines = stopped.into_iter().chain([does]).collect();
            (format!("Unload {name}?"), lines, "Unload", true)
        }
        ConfirmAction::ForceQuitApp { name, kind, .. } => {
            let memory = match kind {
                DeviceMemKind::Vram => "GPU memory",
                DeviceMemKind::Ram => "memory",
            };
            let lines = vec![
                format!("Any unsaved work in {name} may be lost."),
                format!("All processes of {name} will be ended to free {memory}."),
            ];
            (format!("Force quit {name}?"), lines, "Force quit", true)
        }
        ConfirmAction::DeleteCached { name, size_bytes } => {
            let size = if *size_bytes < 100_000_000 { gb2(*size_bytes) } else { gb(*size_bytes) };
            let does = format!(
                "{name} ({size} GB) is removed from the Hugging Face cache, freeing its space."
            );
            (format!("Delete {name}?"), vec![does], "Delete", true)
        }
        ConfirmAction::ClearAllChats(count) => {
            let does = format!("{}: {count}", t(state.lang, "Conversations that will be deleted"));
            ("Delete the whole history?".to_owned(), vec![does], "Delete all", true)
        }
    }
}

fn render_confirm_dialog(ui: &mut Ui<'_>, state: &mut AppState) {
    let Some(action) = state.confirm_action.clone() else {
        if ui.is_dialog_open(CONFIRM_DIALOG_KEY) {
            ui.close_dialog(CONFIRM_DIALOG_KEY);
        }
        return;
    };

    if !ui.is_dialog_open(CONFIRM_DIALOG_KEY) {
        ui.open_dialog(CONFIRM_DIALOG_KEY);
    }

    let lang = state.lang;
    let (title, lines, confirm, danger) = confirm_text(state, &action);
    let lines: Vec<_> = lines.iter().map(|line| t(lang, line)).collect();
    let confirmed = ui.with_theme(kit::dialog_theme(ui), |ui| {
        let dialog = ui.alert_dialog(CONFIRM_DIALOG_KEY, t(lang, &title));
        let dialog = dialog.description(lines.join("\n"));
        let dialog = dialog.cancel(t(lang, "Cancel")).confirm(t(lang, confirm));
        if danger { dialog.danger() } else { dialog }.confirmed()
    });
    if confirmed {
        state.confirm_action = None;
        match action {
            ConfirmAction::ReloadModel(want) => {
                state.send_cmd(WorkerCommand::LoadModel { want: *want });
            }
            ConfirmAction::UnloadModel(_) => {
                state.send_cmd(WorkerCommand::UnloadModel);
            }
            ConfirmAction::ForceQuitApp { id, kind, .. } => {
                state.send_cmd(WorkerCommand::CloseDeviceApp {
                    req: CloseDeviceAppRequest {
                        id,
                        force: true,
                        kind,
                    },
                });
            }
            ConfirmAction::DeleteCached { name, .. } => {
                state.send_cmd(WorkerCommand::DeleteCached { name });
            }
            ConfirmAction::ClearAllChats(_) => {
                if state.chat.streaming && state.chat.active_stream_id > 0 {
                    let stream_id = state.chat.active_stream_id;
                    state.send_cmd(WorkerCommand::CancelChat { stream_id });
                }
                state.chat.streaming = false;
                state.chat.active_stream_id = 0;
                state.chat.chats.clear();
                state.chat.messages.clear();
                state.chat.active_chat_id = None;
                state.persist_store();
            }
        }
    } else if ui.dialog_dismissed(CONFIRM_DIALOG_KEY) {
        state.confirm_action = None;
    }
}

fn resolve_local_serve_executable(builtin_self_serve: bool) -> Option<PathBuf> {
    if builtin_self_serve {
        std::env::current_exe().ok()
    } else {
        find_flyx_executable()
    }
}

fn find_flyx_executable() -> Option<PathBuf> {
    #[cfg(windows)]
    let bin_name = "flyx.exe";
    #[cfg(not(windows))]
    let bin_name = "flyx";

    // 1. Sibling in executable directory
    if let Ok(cur) = std::env::current_exe()
        && let Some(dir) = cur.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }

    // 2. PATH lookup (skipping empty / relative entries like `.`)
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            if !dir.is_absolute() {
                continue;
            }
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Extracts `<base>` from `flyx-server: listening on http://<host>:<port> (local API at <base>)`
/// or `flyx-server: listening on <base>`.
fn extract_listening_url(line: &str) -> Option<String> {
    let parse_url = |rest: &str| -> Option<String> {
        let tok = rest.split_whitespace().next()?;
        let url = tok.trim_end_matches(['/', ',', '.', ')', ';']);
        let after = url
            .strip_prefix("http://")
            .or_else(|| url.strip_prefix("https://"))?;
        (!after.is_empty()).then(|| url.to_owned())
    };

    if let Some(idx) = line.find("local API at ")
        && let Some(url) = parse_url(&line[idx + "local API at ".len()..])
    {
        return Some(url);
    }
    line.strip_prefix("flyx-server: listening on ")
        .and_then(parse_url)
}

/// Runs the native CPUI console using the provided argument iterator.
///
/// When `builtin_self_serve` is `true`, "Start local flyx serve" spawns the
/// current executable (`std::env::current_exe()`) directly with
/// `["serve", "--no-monitor", "--ui", "none"]` rather than searching for a
/// sibling `flyx` binary.
pub fn run_with_args<I, S>(args: I, builtin_self_serve: bool) -> i32
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let cli = match parse_cli_args(args) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}");
            return 2;
        }
    };
    if cli.help {
        print_help();
        return 0;
    }
    if cli.version {
        println!("flyx-ui {}", env!("CARGO_PKG_VERSION"));
        return 0;
    }

    let env_key = read_env_api_key();
    let state = AppState::from_store_and_overrides(
        cli.url,
        cli.page,
        cli.lang,
        cli.theme,
        env_key,
    );

    let mut options = Options::new("FLYX")
        .size(1280, 820)
        .min_size(900, 600)
        .centered()
        // The top bar is the title bar: macOS lays its window buttons over it, elsewhere it draws its own.
        .decorations(cfg!(target_os = "macos"))
        .integrated_title_bar(true)
        .app_id("dev.flyx.desktop")
        .themes(theme::light_theme(), theme::dark_theme())
        .fonts(theme::fonts())
        .appearance(state.theme_mode.to_appearance())
        .locale(lang_to_cpui_locale(state.lang));

    if let Ok(icon) = Bitmap::from_png(APP_ICON_PNG) {
        options = options.icon(icon);
    }

    let app = FlyxConsoleApp::new(state, builtin_self_serve);
    if let Err(err) = cpui::run(options, app) {
        eprintln!("flyx-ui error: {err}");
        return 1;
    }
    0
}

/// Runs the standalone `flyx-ui` executable using `std::env::args()`.
pub fn run_from_env() -> i32 {
    run_with_args(std::env::args(), false)
}

/// Collects `argv[0..argc]` from a C ABI `(argc, argv)` pair into owned UTF-8
/// strings, falling back to `["flyx-ui"]` when empty or null.
///
/// # Safety
/// If `argc > 0` and `argv` is non-null, `argv` must point to at least `argc`
/// pointers, each either null (terminating the list early) or a valid
/// NUL-terminated C string.
unsafe fn collect_c_args(
    argc: std::ffi::c_int,
    argv: *const *const std::ffi::c_char,
) -> Vec<String> {
    let mut args = Vec::new();
    if argc > 0 && !argv.is_null() {
        for i in 0..(argc as usize) {
            // SAFETY: Caller guarantees `argv` points to at least `argc` valid pointers.
            let ptr = unsafe { *argv.add(i) };
            if ptr.is_null() {
                break;
            }
            // SAFETY: Caller guarantees each non-null pointer is a valid NUL-terminated C string.
            let s = unsafe { std::ffi::CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            args.push(s);
        }
    }
    if args.is_empty() {
        args.push("flyx-ui".to_owned());
    }
    args
}

/// C ABI entry point linked into `flyx-standalone` so `flyx ui ...` runs
/// the native CPUI console directly without extracting any file to disk.
///
/// # Safety
/// If `argc > 0`, `argv` must be a valid non-null pointer to `argc`
/// NUL-terminated C string pointers (UTF-8).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flyx_ui_run(
    argc: std::ffi::c_int,
    argv: *const *const std::ffi::c_char,
) -> std::ffi::c_int {
    let result = std::panic::catch_unwind(|| {
        // SAFETY: Caller upholds the `flyx_ui_run` pointer validity contract.
        let args = unsafe { collect_c_args(argc, argv) };
        run_with_args(args, true)
    });
    match result {
        Ok(code) => code as std::ffi::c_int,
        Err(payload) => {
            // Neither a closed stderr nor the payload's own drop may unwind into the C caller.
            let _ = std::io::Write::write_all(
                &mut std::io::stderr(),
                b"flyx-ui: fatal internal panic\n",
            );
            let dropped = std::panic::AssertUnwindSafe(|| drop(payload));
            if let Err(second) = std::panic::catch_unwind(dropped) {
                std::mem::forget(second);
            }
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::LoadWant;
    use std::ffi::{c_char, c_int};

    #[test]
    fn confirm_dialogs_say_what_the_action_does_in_every_language() {
        let mut state = FlyxConsoleApp::for_offscreen("", "", "en", "").state;
        let served = LoadWant { model: "acme/A".into(), ..Default::default() };
        let mut tm = crate::api::types::TelemetrySnapshot::default();
        tm.model.id = Some("A".into());
        tm.load.loaded = Some(served.clone());
        tm.state.running = 1;
        state.telemetry = Some(tm);

        let reload = |want: LoadWant| ConfirmAction::ReloadModel(Box::new(want));
        let changed = LoadWant { drafters: vec!["mtp".into()], ..served.clone() };
        let other = LoadWant { model: "acme/B".into(), ..Default::default() };
        let cases = [
            (reload(served), "Reload A with these settings?", "same settings"),
            (reload(changed), "Reload A with these settings?", "is unloaded first"),
            (reload(other), "Switch to acme/B?", "is unloaded first"),
            (ConfirmAction::UnloadModel("A".into()), "Unload A?", "leaves the GPU"),
            (
                ConfirmAction::DeleteCached { name: "A".into(), size_bytes: 12_000_000 },
                "Delete A?",
                "(0.01 GB)",
            ),
            (
                ConfirmAction::ForceQuitApp {
                    id: "1".into(),
                    name: "App".into(),
                    kind: DeviceMemKind::Ram,
                },
                "Force quit App?",
                "to free memory.",
            ),
        ];
        for (action, asks, does) in cases {
            let (title, lines, confirm, _) = confirm_text(&state, &action);
            assert_eq!(title, asks);
            assert!(lines.last().unwrap().contains(does), "{lines:?}");
            for &lang in Lang::ALL.iter().filter(|&&lang| lang != Lang::En) {
                for said in lines.iter().chain([&title]).map(String::as_str).chain([confirm]) {
                    assert_ne!(t(lang, said), said, "{lang:?}");
                }
            }
        }
    }

    #[test]
    fn parses_cli_flags_and_rejects_invalid_values() {
        let args = parse_cli_args([
            "flyx-ui",
            "--url",
            "http://127.0.0.1:9000",
            "--page",
            "chat",
            "--lang",
            "zh",
            "--theme",
            "dark",
        ])
        .unwrap();
        assert_eq!(args.url.as_deref(), Some("http://127.0.0.1:9000"));
        assert_eq!(args.page, Some(Tab::Chat));
        assert_eq!(args.lang, Some(Lang::Zh));
        assert_eq!(args.theme, Some(ThemeMode::Dark));

        let eq_args = parse_cli_args(["flyx-ui", "--page=integration", "--theme=light"]).unwrap();
        assert_eq!(eq_args.page, Some(Tab::Integration));
        assert_eq!(eq_args.theme, Some(ThemeMode::Light));

        assert!(parse_cli_args(["flyx-ui", "--page", "invalid"]).is_err());
        assert!(parse_cli_args(["flyx-ui", "--lang", "xx"]).is_err());
        assert!(parse_cli_args(["flyx-ui", "--theme", "neon"]).is_err());
    }

    #[test]
    fn extracts_listening_url_from_flyx_server_stderr() {
        let lan_v4 =
            "flyx-server: listening on http://0.0.0.0:8080 (local API at http://127.0.0.1:8080)";
        assert_eq!(
            extract_listening_url(lan_v4).as_deref(),
            Some("http://127.0.0.1:8080")
        );

        let lan_v6 =
            "flyx-server: listening on http://[::]:8080 (local API at http://[::1]:8080)";
        assert_eq!(
            extract_listening_url(lan_v6).as_deref(),
            Some("http://[::1]:8080")
        );

        let loopback_v4 = "flyx-server: listening on http://127.0.0.1:8080";
        assert_eq!(
            extract_listening_url(loopback_v4).as_deref(),
            Some("http://127.0.0.1:8080")
        );

        let loopback_v6 = "flyx-server: listening on http://[::1]:8080/";
        assert_eq!(
            extract_listening_url(loopback_v6).as_deref(),
            Some("http://[::1]:8080")
        );

        let port_in_use =
            "flyx-server: port 8080 is in use; listening on http://127.0.0.1:8081 instead";
        assert_eq!(extract_listening_url(port_in_use), None);

        assert_eq!(extract_listening_url("unrelated log line"), None);
    }

    #[test]
    fn embedded_app_icon_decodes_cleanly() {
        let bmp = Bitmap::from_png(APP_ICON_PNG).expect("embedded PNG icon must decode");
        let (w, h) = bmp.size();
        assert!(w > 0 && h > 0);
    }

    #[test]
    fn flyx_ui_run_handles_version_help_and_unknown_flags() {
        let ver_argv: [*const c_char; 2] = [c"flyx".as_ptr(), c"--version".as_ptr()];
        // SAFETY: `ver_argv` contains 2 valid NUL-terminated static C strings.
        assert_eq!(unsafe { flyx_ui_run(ver_argv.len() as c_int, ver_argv.as_ptr()) }, 0);

        let help_argv: [*const c_char; 2] = [c"flyx".as_ptr(), c"--help".as_ptr()];
        // SAFETY: `help_argv` contains 2 valid NUL-terminated static C strings.
        assert_eq!(unsafe { flyx_ui_run(help_argv.len() as c_int, help_argv.as_ptr()) }, 0);

        let bad_argv: [*const c_char; 2] = [c"flyx".as_ptr(), c"--bogus".as_ptr()];
        // SAFETY: `bad_argv` contains 2 valid NUL-terminated static C strings.
        assert_eq!(unsafe { flyx_ui_run(bad_argv.len() as c_int, bad_argv.as_ptr()) }, 2);

        let null_term_argv: [*const c_char; 4] = [
            c"flyx".as_ptr(),
            c"--version".as_ptr(),
            std::ptr::null(),
            c"--bogus".as_ptr(),
        ];
        // SAFETY: Stops at the null sentinel before reading any further entries.
        assert_eq!(
            unsafe { flyx_ui_run(null_term_argv.len() as c_int, null_term_argv.as_ptr()) },
            0
        );
    }

    #[test]
    fn collect_c_args_handles_empty_negative_and_null_argv_safely() {
        // SAFETY: `argc == 0` and `argv` is null; `collect_c_args` must not dereference `argv`.
        let zero_args = unsafe { collect_c_args(0, std::ptr::null()) };
        assert_eq!(zero_args, vec!["flyx-ui".to_owned()]);
        assert_eq!(parse_cli_args(&zero_args).unwrap(), CliArgs::default());

        // SAFETY: Negative `argc` with null `argv` must not dereference `argv`.
        let neg_args = unsafe { collect_c_args(-5, std::ptr::null()) };
        assert_eq!(neg_args, vec!["flyx-ui".to_owned()]);

        // SAFETY: Positive `argc` with null `argv` must guard against null dereference.
        let null_args = unsafe { collect_c_args(3, std::ptr::null()) };
        assert_eq!(null_args, vec!["flyx-ui".to_owned()]);
    }

    #[test]
    fn builtin_self_serve_resolves_current_executable() {
        let cur = std::env::current_exe().expect("current_exe should succeed in tests");
        assert_eq!(resolve_local_serve_executable(true).as_ref(), Some(&cur));
    }
}
