// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! The model library: Hugging Face's repositories or this PC's files on one panel, and under them
//! the line that loads the file chosen.

use crate::api::types::{KnownDrafter, LoadStateKind, LoadWant, LocalModelEntry, TelemetrySnapshot};
use crate::api::worker::WorkerCommand;
use crate::components::kit::{self, Tone};
use crate::components::marks::{Mark, mark_icon};
use crate::format::{ago, base_name, fetch_eta_secs, gb, gb_bytes, now_unix_s, rate_bytes_s, secs};
use crate::i18n::{Lang, t, t_err};
use super::{
    build_load_want_for_target, dispatch_load_request, drafter_label, is_served_entry,
    is_standalone, parent_dir, path_under, same_path, trim_trailing_sep,
};
use super::hub::{self, FitBadge, FitLevel};
use crate::state::{
    AppState, ConfirmAction, DraftSourceMode, ModelGearMode, ModelSettingsTab, ModelView,
    VisionSourceMode,
};
use crate::storage::ModelsTab;
use crate::theme::FlyxPalette;
use cpui::{Align, FileDialog, FileDialogOutcome, IconName, Ui};
use std::cell::RefCell;

const FOLDER_DIALOG: &str = "flyx-model-browse-folder";
/// Below this the panes give up columns: at the smallest window the page is some 640 wide.
const NARROW: f32 = 1080.0;
pub(super) const LIST_W: f32 = 304.0;
pub(super) const LIST_NARROW_W: f32 = 228.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum KindFilter {
    #[default]
    All,
    Models,
    Drafters,
    Vision,
    Lora,
}

impl KindFilter {
    fn takes(self, role: &Role) -> bool {
        match self {
            Self::All => true,
            Self::Models => *role == Role::Model,
            Self::Drafters => matches!(role, Role::Drafter(_)),
            Self::Vision => *role == Role::Projector,
            Self::Lora => *role == Role::Lora,
        }
    }
}

/// Whose files On this PC lists.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum Place {
    /// The Hugging Face cache, the server's model folders and the user's own.
    #[default]
    Listed,
    Cache,
    /// This one, by `dir_listing`.
    Folder(String),
}

#[derive(Debug, Default)]
pub(super) struct LibraryUi {
    kind: KindFilter,
    place: Place,
    /// What the user's own folders hold, and the one being asked for.
    found: Vec<(String, Vec<LocalModelEntry>)>,
    looking_in: Option<String>,
    /// Whether the tab, once opened, has chosen what to show.
    settled: bool,
    lora: Option<String>,
}

thread_local! {
    static LIBRARY_UI: RefCell<LibraryUi> = RefCell::new(LibraryUi::default());
}

/// What a file is to a load.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) enum Role {
    #[default]
    Model,
    /// With the kind its header proves, if it does.
    Drafter(Option<String>),
    Projector,
    Lora,
}

/// One file of the right pane's table.
#[derive(Debug, Clone, Default)]
pub(super) struct FileRow {
    /// What a load names it by.
    pub spec: String,
    pub role: Role,
    pub name: String,
    /// Muted, after the name.
    pub notes: Vec<String>,
    pub size: u64,
    pub when: String,
    pub fit: Option<FitBadge>,
    pub serving: bool,
    pub on_disk: bool,
    pub loadable: bool,
    /// The name a file of the Hugging Face cache is deleted by.
    pub cached_as: Option<String>,
    /// The repository it is all of, for a drafter known by its repository.
    pub repo: Option<String>,
    pub path: Option<String>,
}

impl FileRow {
    pub(super) fn new(spec: &str, role: Role, name: &str) -> Self {
        Self {
            spec: spec.to_owned(),
            role,
            name: name.to_owned(),
            loadable: true,
            ..Self::default()
        }
    }
}

/// The columns the table shows after the name and size.
#[derive(Debug, Clone, Copy)]
pub(super) struct Columns {
    pub when: bool,
    pub on_disk: bool,
    pub fit_words: bool,
}

pub(super) enum RowAction {
    Pick,
    Settings,
    Delete(String),
    Repository(String),
    Folder(String),
}

pub fn render(ui: &mut Ui<'_>, state: &mut AppState) {
    let mut local = LIBRARY_UI.with(|cell| cell.take());
    poll_folder_dialog(ui, state, &mut local);
    if state.model.library_tab == ModelsTab::Hub {
        hub::sync(ui, state);
    }

    let p = FlyxPalette::from_ui(ui);
    let narrow = ui.window_size().0 < NARROW;
    kit::panel(ui).h_fill().children(|ui| {
        render_header(ui, state, &mut local, narrow);
        hairline(ui, p);
        match state.model.library_tab {
            ModelsTab::Hub => hub::render(ui, state, &mut local, narrow),
            ModelsTab::Local => render_local(ui, state, &mut local, narrow),
        }
        render_progress(ui, state, p, narrow);
    });
    hub::render_endpoint_dialog(ui, state);
    LIBRARY_UI.with(|cell| cell.replace(local));
}

pub(super) fn hairline(ui: &mut Ui<'_>, p: FlyxPalette) {
    ui.row().w_fill().h(1).bg(p.border).children(|_| {});
}

/// A pane with nothing to list: one line in its middle, and what may help.
pub(super) fn blank(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    busy: bool,
    text: &str,
    action: Option<&str>,
) -> bool {
    ui.column().w_fill().h_fill().p(24).gap(14).center().children(|ui| {
        if busy {
            ui.spinner().size(18);
        }
        ui.column().max_w(520).children(|ui| {
            ui.text(text).text_size(13.5).text_color(p.muted).text_align(Align::Center);
        });
        action.is_some_and(|label| ui.button(label).outline().clicked())
    })
}

// ============================================================================
// Header
// ============================================================================

fn render_header(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi, narrow: bool) {
    let lang = state.lang;
    let before = state.model.library_tab;
    let mark = mark_icon(ui, Mark::HuggingFace, FlyxPalette::from_ui(ui).text);
    ui.row().w_fill().h(60).px(16).gap(12).items_center().children(|ui| {
        kit::on_well(ui, |ui| {
            ui.segmented(&mut state.model.library_tab).children(|g| {
                g.item(ModelsTab::Hub, "Hugging Face").icon(&mark);
                g.item(ModelsTab::Local, t(lang, "On this PC")).icon(IconName::HardDrive);
            });
        });
        match before {
            ModelsTab::Hub => hub::render_tools(ui, state, narrow),
            ModelsTab::Local => {
                ui.text_input(&mut state.model.local_filter)
                    .placeholder(t(lang, if narrow { "Search" } else { "Filter by name or quantization" }))
                    .icon(IconName::Search)
                    .clearable()
                    .w_fill();
                let kinds = [
                    (KindFilter::All, t(lang, "All")),
                    (KindFilter::Models, t(lang, "Models")),
                    (KindFilter::Drafters, t(lang, "Drafters")),
                    (KindFilter::Vision, t(lang, "Vision")),
                    (KindFilter::Lora, t(lang, "LoRA")),
                ];
                ui.select(&mut local.kind, &kinds).w(if narrow { 104 } else { 132 });
            }
        }
    });
    if state.model.library_tab != before {
        local.settled = false;
        state.persist_store();
    }
}

// ============================================================================
// On this PC
// ============================================================================

/// A row of the left list: a repository's files here, or one file of a folder.
struct Group<'x> {
    key: String,
    name: String,
    /// The publisher, or the folder.
    under: String,
    entries: Vec<&'x LocalModelEntry>,
    serving: bool,
}

impl Group<'_> {
    fn role(&self) -> Role {
        let model = self.entries.iter().any(|m| is_standalone(m));
        if model { Role::Model } else { role_of(self.entries[0]) }
    }

    fn matches(&self, kind: KindFilter, query: &str) -> bool {
        let has = |s: &str| s.to_lowercase().contains(query);
        self.entries.iter().any(|m| kind.takes(&role_of(m)))
            && (query.is_empty()
                || has(&self.name)
                || has(&self.under)
                || self.entries.iter().any(|m| has(&m.name) || m.quant.as_deref().is_some_and(has)))
    }
}

fn role_of(m: &LocalModelEntry) -> Role {
    match m.kind.as_str() {
        "drafter" => Role::Drafter(m.drafter_mode.clone().filter(|k| !k.is_empty())),
        "mmproj" => Role::Projector,
        "lora" => Role::Lora,
        _ => Role::Model,
    }
}

fn spec_of(m: &LocalModelEntry) -> String {
    let by_name = m.source == "hub" || m.path.is_empty();
    if by_name { m.name.clone() } else { m.path.clone() }
}

fn groups<'x>(
    entries: &[&'x LocalModelEntry],
    tm: Option<&TelemetrySnapshot>,
    win: bool,
) -> Vec<Group<'x>> {
    let mut groups: Vec<Group<'x>> = Vec::new();
    for &m in entries {
        let serving = is_served_entry(&m.name, Some(&m.path), tm, win);
        let repo = m.repo.as_deref().filter(|r| m.source == "hub" && !r.is_empty());
        let key = repo.map_or_else(|| spec_of(m), ToOwned::to_owned);
        if let Some(g) = groups.iter_mut().find(|g| g.key == key) {
            g.entries.push(m);
            g.serving |= serving;
            continue;
        }
        let (under, name) = match repo {
            Some(repo) => {
                let (owner, name) = hub::split_repo_id(repo);
                (owner.to_owned(), name)
            }
            None => (parent_dir(&m.path, win).unwrap_or_default(), base_name(&key, win)),
        };
        let name = name.to_owned();
        groups.push(Group { key, name, under, entries: vec![m], serving });
    }
    for g in &mut groups {
        g.entries.sort_by_key(|m| m.size);
    }
    groups.sort_by_cached_key(|g| (!g.serving, g.role() != Role::Model, g.name.to_lowercase()));
    groups
}

fn win_paths(state: &AppState) -> bool {
    state.model.cached.as_ref().map_or(cfg!(windows), |c| c.win_paths)
}

fn ask_folder(state: &mut AppState, path: String) {
    let seq = state.next_request_seq();
    state.model.dir_seq = seq;
    state.model.dir_loading = true;
    state.model.dir_error = None;
    state.send_cmd(WorkerCommand::HubDir { seq, path });
}

fn open_folder(state: &mut AppState, local: &mut LibraryUi, path: String) {
    local.place = Place::Folder(path.clone());
    local.looking_in = None;
    state.model.dir_path_input = path.clone();
    ask_folder(state, path);
}

/// The user's own folders: the server lists its cache and model folders, not these.
fn own_folders(state: &AppState) -> Vec<String> {
    let win = win_paths(state);
    let given = state.model.cached.iter().flat_map(|c| c.dirs.iter().chain([&c.cache]));
    let given: Vec<&String> = given.collect();
    let own = state.folders.iter().filter(|f| !given.iter().any(|d| same_path(d, f, win)));
    own.cloned().collect()
}

/// Asks for the user's folders one after the other, and keeps what each holds.
fn look_in_folders(state: &mut AppState, local: &mut LibraryUi) {
    if local.place != Place::Listed || state.model.cached.is_none() || state.offline {
        return;
    }
    if let Some(folder) = local.looking_in.clone() {
        if state.model.dir_loading {
            return;
        }
        let found = state.model.dir_listing.as_ref().filter(|_| state.model.dir_error.is_none());
        let found = found.map(|d| d.models.clone()).unwrap_or_default();
        local.found.push((folder, found));
        local.looking_in = None;
        state.model.dir_error = None;
    }
    let next = own_folders(state).into_iter().find(|f| !local.found.iter().any(|(k, _)| k == f));
    if let Some(folder) = next {
        local.looking_in = Some(folder.clone());
        ask_folder(state, folder);
    }
}

fn add_folder(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi) {
    if state.is_loopback_server() {
        let title = t(state.lang, "Choose a folder of model files");
        ui.show_file_dialog(FOLDER_DIALOG, FileDialog::open_folder().title(title));
    } else {
        pick_on_server(state, local);
    }
}

/// The folder chosen on the server's machine, by its own window.
fn pick_on_server(state: &mut AppState, local: &mut LibraryUi) {
    let start = state.model.dir_path_input.trim().to_owned();
    local.place = Place::Folder(start.clone());
    local.looking_in = None;
    state.model.picking_dir = true;
    state.send_cmd(WorkerCommand::PickHubDir {
        title: Some(t(state.lang, "Choose a folder of model files").into_owned()),
        start: (!start.is_empty()).then_some(start),
    });
}

fn poll_folder_dialog(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi) {
    match ui.file_dialog_outcome(FOLDER_DIALOG) {
        Some(FileDialogOutcome::Chosen(paths)) => {
            let Some(folder) = paths.first().map(|f| f.to_string_lossy().into_owned()) else {
                return;
            };
            let win = win_paths(state);
            if !state.folders.iter().any(|f| same_path(f, &folder, win)) {
                state.folders.push(folder.clone());
                state.persist_store();
            }
            open_folder(state, local, folder);
        }
        Some(FileDialogOutcome::Unavailable) => pick_on_server(state, local),
        _ => {}
    }
}

fn render_local(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi, narrow: bool) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let win = win_paths(state);
    let tm = state.telemetry.clone();
    look_in_folders(state, local);

    let in_folder = matches!(local.place, Place::Folder(_));
    let shown = if in_folder {
        let dir = state.model.dir_listing.as_ref().filter(|_| state.model.dir_error.is_none());
        dir.map(|d| d.models.clone())
    } else {
        state.model.cached.as_ref().map(|c| {
            let mut all = c.models.clone();
            if local.place == Place::Listed {
                for m in local.found.iter().flat_map(|(_, found)| found) {
                    if !all.iter().any(|x| same_path(&x.path, &m.path, win)) {
                        all.push(m.clone());
                    }
                }
            }
            all
        })
    };
    let known = shown.is_some();
    let shown = shown.unwrap_or_default();
    let entries: Vec<&LocalModelEntry> =
        shown.iter().filter(|m| local.place != Place::Cache || m.source == "hub").collect();
    let groups = groups(&entries, tm.as_ref(), win);

    // The one chosen, else the one served, else the first: the right side has something to show.
    let at = |key: &str| groups.iter().position(|g| g.key == key);
    let chosen = state.model.selected_local_path.as_deref().and_then(at);
    let chosen = chosen.or_else(|| groups.iter().position(|g| g.serving));
    let mut chosen = chosen.or((!groups.is_empty()).then_some(0));
    let mut settle = !local.settled;

    ui.row().w_fill().h_fill().items_stretch().children(|ui| {
        ui.column().w(if narrow { LIST_NARROW_W } else { LIST_W }).h_fill().children(|ui| {
            if let Some(i) = render_local_list(ui, state, local, p, &groups, chosen, known) {
                settle |= chosen != Some(i);
                chosen = Some(i);
            }
        });
        ui.column().w(1).h_fill().bg(p.border).children(|_| {});
        ui.column().w_fill().h_fill().children(|ui| {
            let Some(group) = chosen.map(|i| &groups[i]) else {
                if known && !in_folder {
                    let action = t(lang, "Browse Hugging Face");
                    if blank(ui, p, false, &t(lang, "Nothing downloaded yet."), Some(&action)) {
                        show_hub(state);
                    }
                }
                return;
            };
            if settle || state.model.selected_local_path.as_ref() != Some(&group.key) {
                local.settled = true;
                choose_group(state, local, group);
            }
            render_group(ui, state, local, group, &entries, narrow);
        });
    });
}

fn show_hub(state: &mut AppState) {
    state.model.library_tab = ModelsTab::Hub;
    state.persist_store();
}

/// Shows `group`, with the file of it that is served, or its only one, chosen.
fn choose_group(state: &mut AppState, local: &mut LibraryUi, group: &Group<'_>) {
    let win = win_paths(state);
    let tm = state.telemetry.as_ref();
    let models: Vec<_> = group.entries.iter().filter(|m| is_standalone(m)).collect();
    let served = models.iter().find(|m| is_served_entry(&m.name, Some(&m.path), tm, win));
    let one = served.or(models.first().filter(|_| models.len() == 1));
    state.model.selected_file = one.map(|m| spec_of(m));
    state.model.selected_local_path = Some(group.key.clone());
    state.model.selected_drafter_companion = None;
    state.model.selected_vision_companion = None;
    local.lora = None;
}

/// The left pane: which place, what is in it, and the button that adds a folder. Returns the
/// row pressed.
fn render_local_list(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut LibraryUi,
    p: FlyxPalette,
    groups: &[Group<'_>],
    chosen: Option<usize>,
    known: bool,
) -> Option<usize> {
    let lang = state.lang;
    render_places(ui, state, local);

    let in_folder = matches!(local.place, Place::Folder(_));
    let query = state.model.local_filter.trim().to_lowercase();
    let error = if in_folder { &state.model.dir_error } else { &state.model.cached_error }.clone();
    let looking = if in_folder { state.model.dir_loading } else { state.model.cached_loading };
    let dir = state.model.dir_listing.as_ref().filter(|_| in_folder && query.is_empty());
    let dir = dir.filter(|_| error.is_none());
    // Above a drive are the drives, and above them nothing. A folder that did not open has one too.
    let above = match (&local.place, dir) {
        (Place::Folder(path), None) if error.is_some() => {
            Some(parent_dir(path, win_paths(state)).unwrap_or_default())
        }
        (_, dir) => dir
            .filter(|d| d.path.as_deref().is_some_and(|path| !path.is_empty()))
            .map(|d| d.parent.clone().unwrap_or_default()),
    };
    let dirs = dir.map(|d| d.dirs.clone()).unwrap_or_default();
    let (mut pressed, mut open, mut again) = (None, None, false);

    ui.key(("local", &state.model.dir_path_input, in_folder), |ui| {
        ui.scroll().w_fill().h_fill().p(12).gap(2).children(|ui| {
            if let Some(above) = above
                && folder_row(ui, p, IconName::ArrowUp, &t(lang, "The folder above"))
            {
                open = Some(above);
            }
            for d in &dirs {
                if folder_row(ui, p, IconName::Folder, &d.name) {
                    open = Some(d.path.clone());
                }
            }
            let mut any = false;
            for (i, g) in groups.iter().enumerate() {
                if g.matches(local.kind, &query) {
                    any = true;
                    if group_row(ui, p, lang, g, chosen == Some(i)) {
                        pressed = Some(i);
                    }
                }
            }
            if any {
                return;
            }
            let (text, action) = match &error {
                Some(err) => (t_err(lang, err).into(), Some(t(lang, "Retry"))),
                None if looking || !known => (t(lang, "Looking..."), None),
                None if !groups.is_empty() => (t(lang, "Nothing matches."), None),
                None if in_folder => (t(lang, "No .gguf or .flyx model files here."), None),
                None => return,
            };
            again = blank(ui, p, error.is_none() && looking, &text, action.as_deref());
        });
    });

    hairline(ui, p);
    ui.row().w_fill().h(FOOTER_H).px(12).gap(8).items_center().children(|ui| {
        if ui
            .button(t(lang, "Add a folder…"))
            .ghost()
            .small()
            .icon(IconName::Plus)
            .loading(state.model.picking_dir)
            .clicked()
        {
            add_folder(ui, state, local);
        }
        ui.spacer();
        again |= ui
            .button(t(lang, "Refresh"))
            .ghost()
            .small()
            .icon(IconName::Refresh)
            .icon_only()
            .tooltip(t(lang, "Refresh"))
            .loading(state.model.cached_loading)
            .clicked();
    });
    if again {
        state.refresh_cached_models();
        local.found.clear();
        if let Place::Folder(path) = &local.place {
            open = Some(path.clone());
        }
    }
    if let Some(path) = open {
        open_folder(state, local, path);
    }
    pressed
}

/// Which files to list, and beside it a path to open or keep.
fn render_places(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi) {
    let lang = state.lang;
    let win = win_paths(state);
    let mut places = vec![
        (Place::Listed, t(lang, "All folders").into_owned()),
        (Place::Cache, t(lang, "Hugging Face cache").into_owned()),
    ];
    let given = state.model.cached.as_ref().map(|c| c.dirs.clone()).unwrap_or_default();
    let own = own_folders(state);
    for dir in given.iter().chain(&own) {
        let name = base_name(trim_trailing_sep(dir, win), win);
        places.push((Place::Folder(dir.clone()), name.to_owned()));
    }
    let here = match &local.place {
        Place::Folder(path) => Some(path.clone()),
        _ => None,
    };
    if let Some(path) = &here
        && !places.iter().any(|(place, _)| *place == local.place)
    {
        let name = base_name(trim_trailing_sep(path, win), win);
        let name = if path.is_empty() { t(lang, "Start from").into_owned() } else { name.to_owned() };
        places.push((local.place.clone(), name));
    }

    let mut open = None;
    ui.row().w_fill().px(12).pt(12).gap(8).items_center().children(|ui| {
        let before = local.place.clone();
        ui.select(&mut local.place, &places).small().w_fill();
        if local.place != before
            && let Place::Folder(path) = &local.place
        {
            open = Some(path.clone());
        }
        let label = t(lang, "Folder");
        let trigger = ui
            .button(&label)
            .outline()
            .small()
            .icon(IconName::FolderOpen)
            .icon_only()
            .tooltip(&label)
            .response();
        ui.popover(&trigger).w(360).children(|ui| {
            let help = t(lang, "A folder or a model file on the server's machine");
            kit::field(ui, &help, "", |ui| {
                ui.row().w_fill().gap(8).items_center().children(|ui| {
                    let typed = ui.text_input(&mut state.model.dir_path_input).w_fill().response();
                    if ui.button(t(lang, "Open")).outline().clicked() || typed.submitted() {
                        open = Some(state.model.dir_path_input.trim().to_owned());
                    }
                });
            });
            if open.is_some() {
                ui.close_popover();
            }
            let Some(path) = here.filter(|h| !h.is_empty()) else {
                return;
            };
            let kept = state.folders.iter().any(|f| same_path(f, &path, win));
            let label = if kept { "Remove from the list" } else { "Keep in the list" };
            if ui.button(t(lang, label)).outline().small().clicked() {
                if kept {
                    state.folders.retain(|f| !same_path(f, &path, win));
                } else {
                    state.folders.push(path);
                }
                state.persist_store();
                ui.close_popover();
            }
        });
    });
    if let Some(path) = open {
        open_folder(state, local, path);
    }
}

fn folder_row(ui: &mut Ui<'_>, p: FlyxPalette, icon: IconName, name: &str) -> bool {
    ui.key(("folder", name), |ui| {
        let row = ui.row().w_fill().h(36).px(12).gap(10).rounded(8).items_center();
        let (_, response) = row.hover(|s| s.bg(p.surface_2)).children_with_response(|ui| {
            ui.icon(icon).size(15).text_color(p.muted);
            ui.text(name).text_size(13).w_fill().truncate();
        });
        response.clicked()
    })
}

/// A row of either tab's left list: a name with its marks, and under it whose it is with what
/// it counts.
pub(super) fn list_row(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    (key, name, under): (&str, &str, &str),
    (chosen, faint): (bool, bool),
    marks: impl FnOnce(&mut Ui<'_>),
    counts: impl FnOnce(&mut Ui<'_>),
) -> bool {
    ui.key(("row", key), |ui| {
        let row = ui.column().w_fill().h(52).px(12).gap(3).rounded(8).justify_center();
        let row = if chosen { row.bg(p.primary_soft) } else { row.hover(|s| s.bg(p.surface_2)) };
        let (_, response) = row.children_with_response(|ui| {
            ui.row().w_fill().gap(6).items_center().children(|ui| {
                let ink = if faint { p.faint } else { p.text };
                ui.text(name).text_size(13).font_medium().text_color(ink).w_fill().truncate();
                marks(ui);
            });
            ui.row().w_fill().gap(4).items_center().children(|ui| {
                ui.text(under).text_size(12).text_color(p.muted).w_fill().truncate();
                counts(ui);
            });
        });
        response.clicked()
    })
}

fn group_row(ui: &mut Ui<'_>, p: FlyxPalette, lang: Lang, g: &Group<'_>, chosen: bool) -> bool {
    let kind = match g.role() {
        Role::Model => None,
        Role::Drafter(_) => Some((IconName::Zap, "drafter")),
        Role::Projector => Some((IconName::Image, "Vision projector")),
        Role::Lora => Some((IconName::Layers, "LoRA")),
    };
    list_row(
        ui,
        p,
        (&g.key, &g.name, &g.under),
        (chosen, false),
        |ui| {
            if let Some((icon, tip)) = kind {
                ui.icon(icon).size(13).text_color(p.faint).tooltip(t(lang, tip));
            }
            if g.serving {
                let (_, lamp) = ui.row().p(2).children_with_response(|ui| kit::dot(ui, 7.0, p.ok));
                ui.tooltip(&lamp, t(lang, "serving"));
            }
        },
        |ui| {
            let size = g.entries.iter().map(|m| m.size).sum();
            ui.text(gb_bytes(size)).text_size(12).text_color(p.faint).tabular_nums(true);
        },
    )
}

/// The right pane: the group's files, and what of this PC goes with them.
fn render_group(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut LibraryUi,
    group: &Group<'_>,
    entries: &[&LocalModelEntry],
    narrow: bool,
) {
    let lang = state.lang;
    let win = win_paths(state);
    let tm = state.telemetry.as_ref();
    let now = tm.map_or_else(now_unix_s, |t| t.sampled_at);
    let hub = group.entries[0].source == "hub";
    let mut rows: Vec<FileRow> =
        group.entries.iter().map(|m| local_row(m, group, tm, lang, win, now)).collect();
    rows.sort_by_key(|r| r.role != Role::Model);

    if group.role() == Role::Model {
        for k in group.entries.iter().flat_map(|m| &m.known_drafters) {
            if !rows.iter().any(|r| r.spec == k.repo) {
                rows.push(known_drafter_row(state, k));
            }
        }
        let sees = group.entries.iter().any(|m| m.vision != Some(false));
        let beside = entries.iter().filter(|m| {
            !hub && m.source != "hub" && !is_standalone(m) && path_under(&m.path, &group.under, win)
        });
        for m in beside.filter(|m| sees || m.kind != "mmproj") {
            rows.push(local_row(m, group, tm, lang, win, now));
        }
    }

    let size: u64 = group.entries.iter().map(|m| m.size).sum();
    let mut stats = Vec::new();
    if group.entries.len() > 1 {
        stats.push(t(lang, &format!("{} files", group.entries.len())).into_owned());
    }
    stats.push(t(lang, &format!("{} on disk", gb_bytes(size))).into_owned());
    let detail = Detail {
        name: &group.name,
        owner: &group.under,
        revision: "",
        stats,
        note: None,
        rows: &rows,
        columns: Columns { when: !narrow, on_disk: false, fit_words: !narrow },
        empty: "",
    };
    let (mut hub_repo, mut folder) = (false, false);
    render_detail(ui, state, local, &detail, |ui, _| {
        if hub {
            let mark = mark_icon(ui, Mark::HuggingFace, FlyxPalette::from_ui(ui).text);
            let label = t(lang, "All its quantizations");
            let button = ui.button(&label).ghost().small().icon(&mark).icon_only();
            hub_repo = button.tooltip(&label).clicked();
        } else {
            let label = t(lang, "Open its folder");
            let button = ui.button(&label).ghost().small().icon(IconName::FolderOpen).icon_only();
            folder = button.tooltip(&label).clicked();
        }
        copy_button(ui, lang, &group.key);
    });
    if hub_repo {
        show_hub(state);
        hub::open_repo(state, &group.key);
    } else if folder {
        open_folder(state, local, group.under.clone());
    }
}

pub(super) fn copy_button(ui: &mut Ui<'_>, lang: Lang, name: &str) {
    let label = t(lang, "Copy name");
    let button = ui.button(&label).ghost().small().icon(IconName::Copy).icon_only();
    if button.tooltip(&label).clicked() {
        ui.copy_text(name);
        ui.toast(t(lang, "Copied"));
    }
}

fn local_row(
    m: &LocalModelEntry,
    group: &Group<'_>,
    tm: Option<&TelemetrySnapshot>,
    lang: Lang,
    win: bool,
    now: f64,
) -> FileRow {
    let hub = m.source == "hub";
    let role = role_of(m);
    let quant = m.quant.as_deref().unwrap_or_default();
    let twin = group.entries.iter().filter(|x| x.quant == m.quant).count() > 1;
    let name = if hub && !quant.is_empty() && !twin {
        quant
    } else if !m.file.is_empty() {
        base_name(&m.file, win)
    } else {
        &group.name
    };
    let mut notes = Vec::new();
    match role {
        Role::Drafter(_) => {
            notes.push(drafter_label(m.drafter_kind.as_deref().unwrap_or_default()).to_owned());
        }
        Role::Projector => notes.push(t(lang, "Vision projector").into_owned()),
        Role::Lora => notes.push("LoRA".to_owned()),
        Role::Model => {
            if hub && m.kind == "flyx" && name == quant {
                notes.push(".flyx".to_owned());
            }
            if m.mtp.as_deref() == Some("in-file") {
                notes.push(t(lang, "MTP inside").into_owned());
            } else if m.mtp.as_deref() == Some("in-repo") {
                notes.push(t(lang, "+ MTP file").into_owned());
            }
            if m.dflash2.as_deref() == Some("in-repo") {
                notes.push("+ DFlash2".to_owned());
            }
            if m.mmproj.as_deref() == Some("in-repo") {
                notes.push(t(lang, "+ Vision").into_owned());
            }
        }
    }
    if let Some(n) = m.parts.filter(|&n| n > 1) {
        notes.push(t(lang, &format!("{n} parts")).into_owned());
    }
    if hub && !m.current && m.revision.is_some() {
        notes.push(t(lang, "older revision").into_owned());
    }
    let serving = is_served_entry(&m.name, Some(&m.path), tm, win);
    FileRow {
        size: m.size,
        when: if m.modified > 0.0 {
            t(lang, &ago(m.modified, now)).into_owned()
        } else {
            String::new()
        },
        notes,
        fit: (role == Role::Model)
            .then(|| hub::compute_fit_badge(m.size, m.fit.as_ref(), serving, tm)),
        serving,
        on_disk: true,
        cached_as: hub.then(|| m.name.clone()),
        path: Some(m.path.clone()).filter(|s| !s.is_empty()),
        ..FileRow::new(&spec_of(m), role, name)
    }
}

pub(super) fn known_drafter_row(state: &AppState, k: &KnownDrafter) -> FileRow {
    let cached = state.model.cached.as_ref();
    let (_, name) = hub::split_repo_id(&k.repo);
    let mut notes = vec![drafter_label(&k.kind).to_owned()];
    if let Some(speed) = k.tok_s.filter(|v| v.is_finite() && *v > 0.0) {
        notes.push(format!("{} tok/s", speed.round()));
    }
    FileRow {
        notes,
        size: k.size.unwrap_or(0),
        on_disk: cached.is_some_and(|c| c.models.iter().any(|m| m.repo.as_ref() == Some(&k.repo))),
        repo: Some(k.repo.clone()),
        ..FileRow::new(&k.repo, Role::Drafter(Some(k.kind.clone()).filter(|s| !s.is_empty())), name)
    }
}

// ============================================================================
// The right pane of both tabs
// ============================================================================

pub(super) struct Detail<'x> {
    pub name: &'x str,
    pub owner: &'x str,
    pub revision: &'x str,
    pub stats: Vec<String>,
    pub note: Option<String>,
    /// Models first, then what goes with them.
    pub rows: &'x [FileRow],
    pub columns: Columns,
    /// Said in place of the files when there are none.
    pub empty: &'x str,
}

pub(super) fn render_detail(
    ui: &mut Ui<'_>,
    state: &mut AppState,
    local: &mut LibraryUi,
    d: &Detail<'_>,
    tools: impl FnOnce(&mut Ui<'_>, &mut AppState),
) {
    let p = FlyxPalette::from_ui(ui);
    let lang = state.lang;
    let mut act = None;
    ui.scroll().w_fill().h_fill().children(|ui| {
        ui.column().w_fill().px(24).pt(20).pb(16).gap(6).children(|ui| {
            ui.row().w_fill().h(28).gap(8).items_center().children(|ui| {
                ui.text(d.name).text_size(17).font_semibold().truncate().layout_priority(1.0);
                ui.text(d.owner).text_size(13).muted().truncate();
                if !d.revision.is_empty() {
                    let revision = format!("@{}", d.revision);
                    ui.text(revision).text_size(12).mono().text_color(p.faint).truncate();
                }
                ui.spacer();
                ui.row().gap(2).children(|ui| tools(ui, state));
            });
            let stats = d.stats.join(" · ");
            if !stats.is_empty() {
                ui.text(&stats).text_size(12.5).muted().w_fill().truncate().tooltip(&stats);
            }
            if let Some(note) = &d.note {
                ui.text(note).text_size(12.5).text_color(p.warn).w_fill();
            }
        });
        ui.column().w_fill().px(12).pb(12).gap(2).children(|ui| {
            if d.rows.is_empty() {
                ui.column().w_fill().py(48).children(|ui| {
                    let text = ui.text(d.empty).text_size(13.5).muted().w_fill();
                    text.text_align(Align::Center);
                });
            }
            let split = d.rows.iter().take_while(|r| r.role == Role::Model).count();
            let (models, companions) = d.rows.split_at(split);
            for (title, group) in [("Files", models), ("Companion files", companions)] {
                if group.is_empty() {
                    continue;
                }
                let first = title == "Files" || models.is_empty();
                table_head(ui, p, lang, title, first.then_some(d.columns));
                for row in group {
                    let chosen = is_chosen(state, local, row);
                    if let Some(a) = file_row(ui, p, lang, row, chosen, d.columns) {
                        act = Some((row, a));
                    }
                }
                ui.row().h(12).children(|_| {});
            }
        });
    });
    hairline(ui, p);
    render_footer(ui, state, local, d);
    if let Some((row, action)) = act {
        run(state, local, row, action);
    }
}

const SIZE_W: f32 = 72.0;
const WHEN_W: f32 = 84.0;
const FIT_W: f32 = 124.0;
const LAMP_W: f32 = 10.0;
const DISK_W: f32 = 18.0;
const MORE_W: f32 = 28.0;
/// About what the "serving" badge takes beside a file's name, and the least room there that the
/// file's notes are worth.
const BADGE_W: f32 = 76.0;
const NOTES_LEAST: f32 = 72.0;

/// About how wide a file's name is in its row's text size.
fn name_width(name: &str) -> f32 {
    name.chars().map(|c| if c.is_ascii_uppercase() || !c.is_ascii() { 9.5 } else { 7.6 }).sum()
}

/// A group's title, and over the first group what the columns are.
fn table_head(ui: &mut Ui<'_>, p: FlyxPalette, lang: Lang, title: &str, cols: Option<Columns>) {
    ui.row().w_fill().h(32).px(12).gap(12).items_center().children(|ui| {
        ui.text(t(lang, title)).text_size(12).text_color(p.faint).w_fill();
        let Some(cols) = cols else {
            return;
        };
        let cell = |ui: &mut Ui<'_>, w: f32, align: Align, text: &str| {
            let text = if text.is_empty() { "".into() } else { t(lang, text) };
            ui.text(text).text_size(12).text_color(p.faint).w(w).text_align(align);
        };
        cell(ui, SIZE_W, Align::End, "Size");
        cell(ui, if cols.fit_words { FIT_W } else { LAMP_W }, Align::Start, "");
        if cols.when {
            cell(ui, WHEN_W, Align::Start, "Modified");
        }
        if cols.on_disk {
            cell(ui, DISK_W, Align::Start, "");
        }
        cell(ui, MORE_W, Align::Start, "");
    });
}

fn file_row(
    ui: &mut Ui<'_>,
    p: FlyxPalette,
    lang: Lang,
    row: &FileRow,
    chosen: bool,
    cols: Columns,
) -> Option<RowAction> {
    ui.key(("file", &row.spec), |ui| {
        let mut action = None;
        let line = ui.row().w_fill().h(40).px(12).gap(12).rounded(8).items_center();
        // Grey, so that the tinted badges on it keep their shape; the ring says which is chosen.
        let line = if chosen {
            line.bg(p.surface_2.alpha(0.8))
        } else {
            line.hover(|s| s.bg(p.surface_2.alpha(0.4)))
        };
        let (_, response) = line.children_with_response(|ui| {
            pick_mark(ui, p, row.role == Role::Model, chosen);
            ui.row().w_fill().gap(8).items_center().children(|ui| {
                // Notes without room for a word are in the name's tooltip.
                let notes = row.notes.join(" · ");
                let badge = if row.serving { BADGE_W } else { 0.0 };
                let beside = ui.available_width() - name_width(&row.name) - badge >= NOTES_LEAST;
                {
                    let name = ui.text(&row.name).text_size(13.5).font_medium();
                    let name = name.text_color(if row.loadable { p.text } else { p.faint });
                    let name = name.truncate().layout_priority(1.0);
                    if !beside {
                        let sep = if notes.is_empty() { "" } else { " · " };
                        name.tooltip(format!("{}{sep}{notes}", row.name));
                    }
                }
                if row.serving {
                    kit::badge(ui, Tone::Ok, true, &t(lang, "serving"));
                }
                if beside && !notes.is_empty() {
                    ui.text(&notes).text_size(12).text_color(p.faint).truncate().tooltip(&notes);
                }
            });
            let size = if row.size > 0 { gb_bytes(row.size) } else { String::new() };
            ui.text(size)
                .text_size(13)
                .text_color(p.muted)
                .tabular_nums(true)
                .w(SIZE_W)
                .text_align(Align::End);
            fit_cell(ui, p, lang, row.fit.as_ref(), cols.fit_words);
            if cols.when {
                ui.text(&row.when).text_size(13).text_color(p.muted).w(WHEN_W).truncate();
            }
            if cols.on_disk {
                ui.row().w(DISK_W).justify_center().children(|ui| {
                    if row.on_disk {
                        ui.icon(IconName::Check)
                            .size(14)
                            .text_color(p.accent)
                            .tooltip(t(lang, "downloaded"));
                    }
                });
            }
            action = row_menu(ui, lang, row);
        });
        if response.clicked() && row.loadable {
            action = Some(RowAction::Pick);
        }
        action
    })
}

/// A ring for the one model to load, a box for each companion to go with it.
fn pick_mark(ui: &mut Ui<'_>, p: FlyxPalette, one: bool, chosen: bool) {
    let mark = ui.row().size(16, 16).rounded(if one { 8 } else { 5 }).center();
    let mark = if chosen {
        mark.bg(p.primary)
    } else {
        mark.border(1.5, p.faint.alpha(0.55))
    };
    mark.children(|ui| {
        if chosen && one {
            kit::dot(ui, 6.0, p.on_primary);
        } else if chosen {
            ui.icon(IconName::Check).size(11).text_color(p.on_primary);
        }
    });
}

/// Whether a file fits this machine, in a word, or as a lamp where the column is thin.
fn fit_cell(ui: &mut Ui<'_>, p: FlyxPalette, lang: Lang, fit: Option<&FitBadge>, words: bool) {
    let known = fit.and_then(|f| Some((f, fit_words(f.level)?)));
    ui.row().w(if words { FIT_W } else { LAMP_W }).items_center().children(|ui| {
        let Some((fit, (tone, text))) = known else {
            return;
        };
        let (_, cell) = ui.row().children_with_response(|ui| {
            if words {
                kit::badge(ui, tone, false, &t(lang, text));
            } else {
                kit::dot(ui, 8.0, tone.colors(&p).0);
            }
        });
        let tip = if words { fit.summary.clone() } else { t(lang, text).into_owned() };
        if !tip.is_empty() {
            ui.tooltip(&cell, tip);
        }
    });
}

fn fit_words(level: FitLevel) -> Option<(Tone, &'static str)> {
    match level {
        FitLevel::Good => Some((Tone::Ok, "fits")),
        FitLevel::Warning => Some((Tone::Warn, "fits with RAM")),
        FitLevel::Danger => Some((Tone::Bad, "too big")),
        FitLevel::Unknown => None,
    }
}

fn row_menu(ui: &mut Ui<'_>, lang: Lang, row: &FileRow) -> Option<RowAction> {
    let more = ui
        .button(t(lang, "More"))
        .ghost()
        .small()
        .icon(IconName::More)
        .icon_only()
        .tooltip(t(lang, "More"))
        .response();
    let mark = mark_icon(ui, Mark::HuggingFace, FlyxPalette::from_ui(ui).text);
    let mut action = None;
    ui.dropdown_menu(&more).align(Align::End).children(|ui| {
        if row.role == Role::Model
            && row.loadable
            && ui.menu_item(t(lang, "Load settings")).icon(IconName::Settings).clicked()
        {
            action = Some(RowAction::Settings);
        }
        if ui.menu_item(t(lang, "Copy name")).icon(IconName::Copy).clicked() {
            ui.copy_text(&row.spec);
            ui.toast(t(lang, "Copied"));
        }
        if let Some(repo) = &row.repo
            && ui.menu_item(t(lang, "Repository")).icon(&mark).clicked()
        {
            action = Some(RowAction::Repository(repo.clone()));
        }
        if let Some(path) = &row.path
            && ui.menu_item(t(lang, "Open its folder")).icon(IconName::FolderOpen).clicked()
        {
            action = Some(RowAction::Folder(path.clone()));
        }
        if let Some(name) = row.cached_as.as_ref().filter(|_| !row.serving) {
            ui.menu_separator();
            if ui.menu_item(t(lang, "Delete")).icon(IconName::Trash).danger().clicked() {
                action = Some(RowAction::Delete(name.clone()));
            }
        }
    });
    action
}

fn run(state: &mut AppState, local: &mut LibraryUi, row: &FileRow, action: RowAction) {
    match action {
        RowAction::Pick => pick(state, local, row),
        RowAction::Settings => {
            state.model.selected_file = Some(row.spec.clone());
            open_settings(state, local);
        }
        RowAction::Delete(name) => {
            state.confirm_action =
                Some(ConfirmAction::DeleteCached { name, size_bytes: row.size });
        }
        RowAction::Repository(repo) => {
            show_hub(state);
            hub::open_repo(state, &repo);
        }
        RowAction::Folder(file) => {
            let win = win_paths(state);
            if let Some(dir) = parent_dir(&file, win) {
                state.model.library_tab = ModelsTab::Local;
                state.persist_store();
                open_folder(state, local, dir);
            }
        }
    }
}

fn pick(state: &mut AppState, local: &mut LibraryUi, row: &FileRow) {
    let slot = match row.role {
        Role::Model => &mut state.model.selected_file,
        Role::Drafter(_) => &mut state.model.selected_drafter_companion,
        Role::Projector => &mut state.model.selected_vision_companion,
        Role::Lora => &mut local.lora,
    };
    *slot = (slot.as_ref() != Some(&row.spec)).then(|| row.spec.clone());
}

fn is_chosen(state: &AppState, local: &LibraryUi, row: &FileRow) -> bool {
    let slot = match row.role {
        Role::Model => &state.model.selected_file,
        Role::Drafter(_) => &state.model.selected_drafter_companion,
        Role::Projector => &state.model.selected_vision_companion,
        Role::Lora => &local.lora,
    };
    slot.as_ref() == Some(&row.spec)
}

fn open_settings(state: &mut AppState, local: &LibraryUi) {
    if let Some(lora) = &local.lora {
        state.model.form.lora = lora.clone();
    }
    state.model.gear_modal = Some(ModelGearMode::Library);
}

// ============================================================================
// Footer: what is chosen, and its load
// ============================================================================

pub(super) const FOOTER_H: f32 = 64.0;

/// The file chosen, what its load does, and the one button that starts it. With only
/// a companion chosen, the button gives it to the model being served.
fn render_footer(ui: &mut Ui<'_>, state: &mut AppState, local: &mut LibraryUi, d: &Detail<'_>) {
    let rows = d.rows;
    let lang = state.lang;
    let p = FlyxPalette::from_ui(ui);
    let tm = state.telemetry.as_ref();
    let busy = tm.is_some_and(|t| t.load.state.is_busy());
    let served = tm.is_some_and(|t| {
        t.model.loaded && t.model.id.as_deref().is_some_and(|id| !id.is_empty())
    });
    let chosen = |r: &&FileRow| is_chosen(state, local, r);
    let model = rows.iter().filter(|r| r.role == Role::Model).find(chosen);
    let extras: Vec<&FileRow> = rows.iter().filter(|r| r.role != Role::Model).filter(chosen).collect();

    let failure = state.model.action_error.clone().or_else(|| {
        let load = &tm?.load;
        let ours = load.target.as_deref() == Some(model?.spec.as_str());
        load.error.clone().filter(|_| ours && load.state == LoadStateKind::Failed)
    });
    let (title, file) = match (model, extras.first()) {
        (Some(m), _) if m.name == d.name => (d.name, String::new()),
        (Some(m), _) => (d.name, format!(" · {}", m.name)),
        (None, Some(e)) => (e.name.as_str(), String::new()),
        (None, None) => ("", String::new()),
    };
    let note = match (model, extras.first()) {
        (Some(m), _) => load_note(m, &extras, lang),
        (None, Some(e)) => t(lang, alone(&e.role).0).into_owned(),
        (None, None) if rows.iter().any(|r| r.loadable) => {
            t(lang, "Choose one of these to load.").into_owned()
        }
        (None, None) => t(lang, "Nothing here to load.").into_owned(),
    };
    let label = match (model, extras.first()) {
        (Some(m), _) if m.serving => "Reload model",
        (None, Some(e)) => alone(&e.role).1,
        _ => "Load model",
    };
    let ready = !busy && (model.is_some() || (served && !extras.is_empty()));

    let (mut settings, mut go) = (false, false);
    ui.row().w_fill().h(FOOTER_H).pl(24).pr(20).gap(12).items_center().children(|ui| {
        ui.column().w_fill().gap(2).children(|ui| {
            if !title.is_empty() {
                ui.row().w_fill().children(|ui| {
                    ui.text(title).text_size(13.5).font_medium().truncate();
                    ui.text(&file).text_size(13.5).font_medium().truncate().layout_priority(1.0);
                });
            }
            match &failure {
                Some(why) => {
                    let why = t_err(lang, why);
                    ui.text(&why).text_size(12).text_color(p.bad).truncate().tooltip(&why);
                }
                None => {
                    ui.text(&note).text_size(12).text_color(p.muted).truncate();
                }
            }
        });
        if model.is_some() {
            settings = ui
                .button(t(lang, "Load settings"))
                .outline()
                .icon(IconName::Settings)
                .icon_only()
                .tooltip(t(lang, "Load settings"))
                .clicked();
        }
        go = ui.button(t(lang, label)).primary().disabled(!ready).clicked();
    });

    let model = model.cloned();
    let extras: Vec<FileRow> = extras.into_iter().cloned().collect();
    if settings {
        open_settings(state, local);
    } else if go {
        match model {
            Some(m) => {
                let want = load_want(state, &m, &extras);
                dispatch_load_request(state, want, true);
            }
            None => give_to_served(state, &extras),
        }
    }
}

/// Why a companion is not loaded, and what is done with it instead.
fn alone(role: &Role) -> (&'static str, &'static str) {
    match role {
        Role::Projector => ("A vision projector is not loaded on its own.", "Use as projector"),
        Role::Lora => ("A LoRA adapter is not loaded on its own.", "Use with the model"),
        _ => ("A drafter is not loaded on its own.", "Draft with it"),
    }
}

fn load_note(m: &FileRow, extras: &[&FileRow], lang: Lang) -> String {
    let mut parts = Vec::new();
    let files = || std::iter::once(m).chain(extras.iter().copied());
    let missing: u64 = files().filter(|r| !r.on_disk).map(|r| r.size).sum();
    if m.serving {
        parts.push(t(lang, "This is the model being served.").into_owned());
    } else if missing > 0 {
        parts.push(t(lang, &format!("{} to download first", gb_bytes(missing))).into_owned());
    } else {
        parts.push(t(lang, &format!("{} on disk", gb_bytes(m.size))).into_owned());
        if let Some((_, words)) = m.fit.as_ref().and_then(|f| fit_words(f.level)) {
            parts.push(t(lang, words).into_owned());
        }
    }
    parts.extend(extras.iter().map(|e| format!("+ {}", e.name)));
    parts.join(" · ")
}

fn load_want(state: &AppState, m: &FileRow, extras: &[FileRow]) -> LoadWant {
    let loaded = state.telemetry.as_ref().and_then(|t| t.load.loaded.as_ref());
    let spec = match loaded {
        Some(l) if m.serving => l.model.as_str(),
        _ => m.spec.as_str(),
    };
    let drafter = extras.iter().find_map(|e| match &e.role {
        Role::Drafter(kind) => Some((e.spec.as_str(), kind.as_deref())),
        _ => None,
    });
    let projector = extras.iter().find(|e| e.role == Role::Projector).map(|e| e.spec.as_str());
    let form = &state.model.form;
    let mut want = if drafter.is_none() && projector.is_none() {
        build_load_want_for_target(spec, loaded, form)
    } else {
        hub::build_load_want(spec, form, loaded, drafter, projector)
    };
    if let Some(lora) = extras.iter().find(|e| e.role == Role::Lora) {
        want.lora = Some(lora.spec.clone());
    }
    want
}

/// Puts the companions into the served model's settings, and shows them there.
fn give_to_served(state: &mut AppState, extras: &[FileRow]) {
    let form = &mut state.model.form;
    let mut probe = None;
    for e in extras.iter().rev() {
        state.model.settings_tab = match &e.role {
            Role::Drafter(kind) => {
                form.spec = true;
                form.draft_source = DraftSourceMode::Custom;
                form.saved_drafter = None;
                form.saved_drafters.clear();
                form.drafter = e.spec.clone();
                form.draft_auto = false;
                form.drafter_kind =
                    kind.clone().filter(|k| hub::is_file_drafter_kind(k)).unwrap_or_default();
                probe = Some(e.spec.clone());
                ModelSettingsTab::Speculative
            }
            Role::Projector => {
                form.vision = true;
                form.vision_source = VisionSourceMode::Custom;
                form.mmproj = e.spec.clone();
                ModelSettingsTab::Vision
            }
            Role::Lora => {
                form.lora = e.spec.clone();
                ModelSettingsTab::Lora
            }
            Role::Model => continue,
        };
    }
    state.model.view = ModelView::Current;
    if let Some(name) = probe {
        let seq = state.next_request_seq();
        state.model.drafter_probe_seq = seq;
        state.model.drafter_probing = true;
        state.send_cmd(WorkerCommand::HubDrafterProbe { seq, name });
    }
}

// ============================================================================
// The download or load under way
// ============================================================================

fn render_progress(ui: &mut Ui<'_>, state: &mut AppState, p: FlyxPalette, narrow: bool) {
    let lang = state.lang;
    let Some(load) = state.telemetry.as_ref().map(|t| &t.load).filter(|l| l.state.is_busy()) else {
        return;
    };
    let fetching = load.state == LoadStateKind::Fetching;
    let name = load.target.as_deref().or(load.model.as_deref()).unwrap_or_default();
    let name = base_name(name, cfg!(windows));
    let progress = load.progress.as_ref().filter(|f| fetching && f.total > 0);
    let share = progress.map(|f| (f.done as f64 / f.total as f64).clamp(0.0, 1.0));
    let figures = match progress {
        Some(f) => {
            let mut parts = vec![format!("{:.0}%", share.unwrap_or(0.0) * 100.0)];
            if !narrow {
                parts.push(format!("{} / {} GB", gb(f.done), gb(f.total)));
            }
            if !narrow && f.bytes_per_s.is_finite() && f.bytes_per_s > 0.0 && !f.checking {
                let (value, unit) = rate_bytes_s(Some(f.bytes_per_s));
                parts.push(format!("{value} {unit}"));
            }
            if let Some(left) = fetch_eta_secs(f) {
                parts.push(secs(Some(left)));
            }
            parts.join(" · ")
        }
        None if fetching => {
            t(lang, "asking Hugging Face which files it needs").into_owned()
        }
        None => load.elapsed_s.map(|s| secs(Some(s))).unwrap_or_default(),
    };

    hairline(ui, p);
    let cancel = ui.row().w_fill().h(48).pl(24).pr(20).gap(14).items_center().children(|ui| {
        if fetching {
            ui.icon(IconName::Download).size(15).text_color(p.muted).tooltip(t(lang, "Fetching"));
        } else {
            ui.spinner().size(15).tooltip(t(lang, "Loading"));
        }
        ui.text(name).text_size(13).font_medium().truncate().layout_priority(1.0);
        ui.row().w_fill().min_w(80).children(|ui| {
            ui.progress(share).w_fill();
        });
        ui.text(figures).text_size(12.5).muted().tabular_nums(true).truncate().layout_priority(2.0);
        fetching && ui.button(t(lang, "Cancel")).ghost().small().clicked()
    });
    if cancel {
        state.send_cmd(WorkerCommand::CancelFetch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::LoadWant;

    fn file(name: &str, repo: Option<&str>, path: &str, kind: &str, size: u64) -> LocalModelEntry {
        LocalModelEntry {
            name: name.to_owned(),
            kind: kind.to_owned(),
            source: if repo.is_some() { "hub" } else { "dir" }.to_owned(),
            repo: repo.map(ToOwned::to_owned),
            path: path.to_owned(),
            size,
            ..Default::default()
        }
    }

    #[test]
    fn local_files_group_by_repository_with_the_served_one_first() {
        let files = [
            file("a/Alpha-GGUF:Q8_0", Some("a/Alpha-GGUF"), "/hub/alpha-q8", "gguf", 8),
            file("draft.gguf", None, "/models/draft.gguf", "drafter", 1),
            file("z/Zeta-GGUF:Q8_0", Some("z/Zeta-GGUF"), "/hub/zeta-q8", "gguf", 9),
            file("z/Zeta-GGUF:Q4_0", Some("z/Zeta-GGUF"), "/hub/zeta-q4", "gguf", 5),
        ];
        let mut tm = TelemetrySnapshot::default();
        tm.model.loaded = true;
        tm.model.id = Some("Zeta".to_owned());
        let loaded = LoadWant { model: "z/Zeta-GGUF:Q8_0".to_owned(), ..Default::default() };
        tm.load.loaded = Some(loaded);

        let entries: Vec<_> = files.iter().collect();
        let found = groups(&entries, Some(&tm), false);
        let shown: Vec<_> =
            found.iter().map(|g| (g.name.as_str(), g.under.as_str(), g.serving)).collect();
        assert_eq!(
            shown,
            [("Zeta-GGUF", "z", true), ("Alpha-GGUF", "a", false), ("draft.gguf", "/models", false)]
        );
        let sizes: Vec<_> = found[0].entries.iter().map(|m| m.size).collect();
        assert_eq!(sizes, [5, 9]);
    }
}
