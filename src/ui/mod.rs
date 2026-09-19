//! The renderer: turns one `&Sample` into a full terminal frame, btop-styled.
//!
//! This module owns layout and drawing only. It never reads `/proc` (that is `platform::*`'s
//! job) and never touches the terminal or the event loop (that is `main`'s and `term.rs`'s
//! job). `render` and `render_menu` are the two entry points main's draw step calls every
//! frame; everything else here is either a pure translation from `config::Settings` into
//! render-facing state, or a small piece of state (`Histories`, `ProcView`, `MenuState`) main
//! owns across frames and mutates from keystrokes.
//!
//! # Panels and btop's four box colours
//!
//! btop has four panel-border keys (`cpu_box`/`mem_box`/`net_box`/`proc_box`); ntop has nine
//! panels. Rather than inventing four more keys, each of ntop's panels borrows the existing
//! colour of the btop panel it is closest to in kind, via [`box_color`]:
//!
//! | ntop panel        | border colour | why                                              |
//! |--------------------|---------------|---------------------------------------------------|
//! | Cpu, Npu           | `cpu_box`     | both are compute gauges (NPU also reuses the `cpu_` gradient itself) |
//! | Mem, MediaMem, Disks | `mem_box`   | real btop draws its disks sub-panel inside the mem box already |
//! | Net, Encoder        | `net_box`    | both are throughput/streaming panels             |
//! | Proc, App           | `proc_box`   | both are row-per-item status lists               |
//!
//! # `Settings` -> render-facing state
//!
//! `render`'s signature is `(buf, sample, layout, theme, histories, proc_view, w, h)`. The
//! functions below are the *only* translation main needs between a loaded `Settings` and that
//! call, so the per-frame draw step is a straight-line read of a few fields:
//!
//! - [`Layout::from_settings`] covers `shown_boxes`, `rounded_corners`, `theme_background`,
//!   `truecolor`, `show_uptime` and `graph_symbol` in one call.
//! - [`load_themes`] reads every `.theme` file next to the config file; [`pick_theme`] resolves
//!   `color_theme` against that list (falling back to the built-in default), and forces
//!   [`theme::Theme::MONO`] when `NO_COLOR` is set or `TERM=dumb` -- independent of
//!   `color_theme`, since a colourless terminal is not a theme preference.
//! - [`sort_processes`] applies `proc_sorting`/`proc_reversed` to `Sample::processes` in place
//!   and records the pre-sort length in `Sample::process_count`, so `Sample` arrives at
//!   `render` already in the shape its own doc comment promises.
//! - `npu_detail` is different from the flags above: it never touches `Layout`, because it
//!   gates a `/proc` *read*, not a draw. `main` tells the platform backend directly, once per
//!   tick, via `Platform::set_npu_detail`; this module just draws however many rows
//!   `Sample::npu.recent_tasks` holds (empty when the setting is off, or the platform has
//!   nothing there -- see that field's own doc comment). The always-on per-model summary
//!   table is unconditional and untouched by this setting. `disks_filter`/`net_iface` are the
//!   platform backend's job for the same on/off-the-`Sample` reason.
//! - [`step_setting`] and [`toggle_panel`] turn one keystroke plus `config::metadata()` into a
//!   new `Settings` value, so main's key handler never branches on which setting it is.
//! - `update_ms` and `color_theme`'s *storage* are main's own concern (refresh timing,
//!   picking which `.theme` file to read); nothing here needs to know about them beyond what
//!   `pick_theme`/`load_themes` already cover.
//!
//! [`Histories`] is the one piece of state genuinely outside `Sample`/`Layout`/`Theme`:
//! sparkline history is caller-owned (main holds one `Histories` for the process's lifetime),
//! so `render` borrows it rather than deriving it from a single `Sample`. `ProcView` is
//! similarly caller-owned and long-lived across frames (it carries `selected`/`scroll`, which
//! must survive being recomputed every tick the way `Layout` is).

pub mod theme;
pub mod widgets;

use std::fmt::Write as _;
use std::path::Path;

use crate::config::{self, Kind, Settings, SettingMeta, Value};
use crate::model::{AppStatus, Disk, EncoderChannel, MediaMemory, Memory, NetInterface, Npu, Sample, Severity};
use theme::Color;
pub use theme::Theme;
use widgets::{box_bottom, box_line, box_line_end, box_top, box_top_with, gauge, na_or, severity_color, sparkline, write_bytes, write_box_bottom, write_box_left, write_box_right, write_box_top, write_duration, write_rate, GraphSymbol, History, LineWriter, Paint};

/// One of ntop's nine panels, and the fixed token each uses in `Settings::shown_boxes` --
/// spelling confirmed against config.rs's private `KNOWN_PANELS`, so
/// `Layout::from_shown_boxes` needs no translation table on main's side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Panel {
    Cpu,
    Npu,
    Encoder,
    MediaMem,
    Mem,
    Disks,
    Net,
    Proc,
    App,
}

const PANEL_COUNT: usize = 9;

impl Panel {
    pub const ALL: [Panel; PANEL_COUNT] =
        [Panel::Cpu, Panel::Npu, Panel::Encoder, Panel::MediaMem, Panel::Mem, Panel::Disks, Panel::Net, Panel::Proc, Panel::App];

    fn token(self) -> &'static str {
        match self {
            Panel::Cpu => "cpu",
            Panel::Npu => "npu",
            Panel::Encoder => "encoder",
            Panel::MediaMem => "mediamem",
            Panel::Mem => "mem",
            Panel::Disks => "disks",
            Panel::Net => "net",
            Panel::Proc => "proc",
            Panel::App => "app",
        }
    }

    /// Drop priority when the terminal cannot fit every requested panel: **lower drops
    /// first**. Cpu/Npu/Mem/Proc (5..=8) are the protected floor main asked for -- at an
    /// 80x24 fallback terminal those four fit and everything else drops before any of them
    /// does. Among the droppable five: App first (it is the one product-specific "bonus"
    /// panel and is already conditionally hidden whenever there's nothing to show), then Net
    /// and Disks (generic btop parity, least central to what makes this device's monitor
    /// different from btop), then MediaMem and Encoder last among the droppable set -- they
    /// are ntop's actual differentiators (the pitch: NPU + encoder + media memory), so they
    /// survive longer than Net/Disks/App even though they are not in the protected floor.
    fn priority(self) -> u8 {
        match self {
            Panel::App => 0,
            Panel::Net => 1,
            Panel::Disks => 2,
            Panel::MediaMem => 3,
            Panel::Encoder => 4,
            Panel::Proc => 5,
            Panel::Mem => 6,
            Panel::Npu => 7,
            Panel::Cpu => 8,
        }
    }
}

/// Which btop box colour borders a panel -- see this module's top-level doc comment for the
/// full mapping and rationale.
fn box_color(panel: Panel, theme: &Theme) -> Color {
    match panel {
        Panel::Cpu | Panel::Npu => theme.cpu_box,
        Panel::Mem | Panel::MediaMem | Panel::Disks => theme.mem_box,
        Panel::Net | Panel::Encoder => theme.net_box,
        Panel::Proc | Panel::App => theme.proc_box,
    }
}

/// Process panel sort column. Matches config.rs's `PROC_SORTINGS` choice strings
/// (`"cpu"`/`"memory"`/`"pid"`/`"name"`) verbatim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKey {
    Cpu,
    Memory,
    Pid,
    Name,
}

impl SortKey {
    pub fn parse(s: &str) -> SortKey {
        match s {
            "memory" => SortKey::Memory,
            "pid" => SortKey::Pid,
            "name" => SortKey::Name,
            _ => SortKey::Cpu,
        }
    }

    fn label(self) -> &'static str {
        match self {
            SortKey::Cpu => "cpu%",
            SortKey::Memory => "mem",
            SortKey::Pid => "pid",
            SortKey::Name => "name",
        }
    }
}

/// Process panel display state. **Sorting and selection are owned and mutated by main, never
/// by the renderer.** Contract: `Sample::processes` must already be sorted by `sort`/`reversed`
/// and truncated to whatever main is willing to show (`Sample::process_count` still carries the
/// true total for the header) *before* `render` is called -- this only *windows* the given
/// slice by `scroll` and highlights `selected` (an index into the full `Sample::processes`
/// slice, not the visible window); it never reorders anything itself. `per_core` mirrors
/// `Settings::proc_per_core`: false (the default) divides each row's `Process::cpu_pct` by
/// `Cpu::cores` to read relative to the whole machine; true shows it as given (relative to one
/// core, so a process pegging two cores reads 200%).
#[derive(Debug, Clone, Copy)]
pub struct ProcView {
    pub sort: SortKey,
    pub reversed: bool,
    pub selected: usize,
    pub scroll: usize,
    pub per_core: bool,
}

impl ProcView {
    pub const DEFAULT: ProcView = ProcView { sort: SortKey::Cpu, reversed: false, selected: 0, scroll: 0, per_core: false };
}

impl Default for ProcView {
    fn default() -> ProcView {
        ProcView::DEFAULT
    }
}

/// Sparkline history for the series `render` draws, owned by main across the process's
/// lifetime (one `Histories`, pushed once per sample) rather than derived fresh from a single
/// `Sample` -- a `Sample` is one instant, a sparkline is a trend. Tracks NPU per-core
/// utilisation, one [`History`] per `Sample::npu`'s core, same order; resizes itself (rare: a
/// platform's core count does not normally change at runtime) rather than requiring the caller
/// to know the core count up front.
///
/// Net's "sparkline per direction if there is room" from the original brief is deliberately
/// not tracked here -- see this module's top-level doc comment for why.
#[derive(Debug, Clone, Default)]
pub struct Histories {
    npu_cores: Vec<History>,
}

impl Histories {
    /// Records one sample. Only touches NPU history when `counters_enabled` -- pushing a
    /// meaningless `0.0` while the profiler is off would later draw as a real (if idle) reading
    /// instead of history that was simply not being collected.
    pub fn push(&mut self, sample: &Sample) {
        let Some(npu) = &sample.npu else { return };
        if !npu.counters_enabled {
            return;
        }
        if self.npu_cores.len() != npu.cores.len() {
            self.npu_cores.resize_with(npu.cores.len(), History::new);
        }
        for (h, core) in self.npu_cores.iter_mut().zip(npu.cores.iter()) {
            h.push(core.utilization_pct);
        }
    }
}

/// Everything main tells `render` about what to draw and how, for one frame. `Copy` and cheap
/// (no heap data): main rebuilds or mutates one of these from `Settings` and re-passes it every
/// call; the renderer holds no state of its own between frames.
#[derive(Debug, Clone, Copy)]
pub struct Layout {
    order: [Panel; PANEL_COUNT],
    count: u8,
    pub truecolor: bool,
    pub rounded: bool,
    /// Whether to paint `theme.main_bg` behind every row (see `widgets::Paint::bg`), or leave
    /// the terminal's own background alone. Wired from `Settings::theme_background`.
    pub paint_bg: bool,
    pub show_uptime: bool,
    pub graph_symbol: GraphSymbol,
}

impl Layout {
    /// Every panel, in `Panel::ALL` order, with every cosmetic flag at its most permissive.
    /// A reasonable starting point before the first `Settings` load, and what tests build on.
    pub const ALL: Layout = Layout {
        order: Panel::ALL,
        count: PANEL_COUNT as u8,
        truecolor: true,
        rounded: true,
        paint_bg: true,
        show_uptime: true,
        graph_symbol: GraphSymbol::Braille,
    };

    /// Parses `Settings::shown_boxes` -- btop's own mechanism verbatim: a space-separated,
    /// ordered list of panel tokens; a panel's absence from the list is how a user hides it.
    /// Unknown tokens and repeats are ignored rather than rejected (this module's usual "a bad
    /// entry costs itself, never the whole thing" rule). Cosmetic flags start at `Layout::ALL`'s
    /// defaults -- prefer `Layout::from_settings` unless you specifically want the panel set
    /// with default cosmetics.
    pub fn from_shown_boxes(spec: &str) -> Layout {
        let mut order = Panel::ALL;
        let mut count = 0usize;
        for tok in spec.split_whitespace() {
            let Some(p) = Panel::ALL.iter().copied().find(|p| p.token() == tok) else { continue };
            if order[..count].contains(&p) {
                continue;
            }
            order[count] = p;
            count += 1;
        }
        Layout { order, count: count as u8, ..Layout::ALL }
    }

    /// The single translation from a loaded `Settings` to a `Layout`: panel set and order via
    /// `from_shown_boxes`, plus every cosmetic flag `Settings` controls. This is the only
    /// `Layout` constructor main's draw step needs.
    pub fn from_settings(s: &Settings) -> Layout {
        Layout {
            rounded: s.rounded_corners,
            truecolor: s.truecolor,
            paint_bg: s.theme_background,
            show_uptime: s.show_uptime,
            graph_symbol: GraphSymbol::parse(&s.graph_symbol),
            ..Layout::from_shown_boxes(&s.shown_boxes)
        }
    }

    pub fn visible(&self) -> &[Panel] {
        &self.order[..self.count as usize]
    }
}

/// Settings-menu overlay state (Esc opens it). Selection/scroll/edit-mode are owned and
/// mutated by main; `render_menu` only draws.
#[derive(Debug, Clone, Copy, Default)]
pub struct MenuState {
    pub selected: usize,
    pub scroll: usize,
    pub editing: bool,
}

/// Renders one full frame into `buf` (already cleared by the caller) as ANSI escapes + text.
/// Never writes more than `w` visible columns on any line, at any `w`/`h` including zero;
/// panels drop out in [`Panel::priority`] order, lowest first, when they will not fit rather
/// than wrapping into garbage. `histories` supplies the NPU sparkline series (see
/// [`Histories`]); `proc_view` is the process panel's caller-owned sort/selection state (see
/// [`ProcView`]'s doc comment for the contract on `sample.processes`'s ordering).
pub fn render(buf: &mut String, sample: &Sample, layout: Layout, theme: &Theme, histories: &Histories, proc_view: &ProcView, w: u16, h: u16) {
    if w == 0 || h == 0 {
        return;
    }
    let bg = if layout.paint_bg { theme.main_bg } else { Color::None };
    let paint = Paint { truecolor: layout.truecolor, rounded: layout.rounded, bg };
    buf.push_str("\x1b[H");

    if h == 1 {
        header_line(buf, sample, &layout, theme, paint, w, true);
        return;
    }
    header_line(buf, sample, &layout, theme, paint, w, false);

    let budget = h.saturating_sub(2); // one row for the header, one reserved for the footer
    let (candidates, n) = candidate_panels(sample, &layout);
    let candidates = &candidates[..n];
    let heights = fit_panels(candidates, sample, w, budget);

    for (i, &panel) in candidates.iter().enumerate() {
        let ph = heights[i];
        if ph == 0 {
            continue;
        }
        draw_panel(buf, panel, sample, &layout, theme, paint, histories, proc_view, w, ph);
    }

    footer_line(buf, w, theme, paint);
}

fn candidate_panels(sample: &Sample, layout: &Layout) -> ([Panel; PANEL_COUNT], usize) {
    let mut out = Panel::ALL;
    let mut n = 0usize;
    for &p in layout.visible() {
        if panel_has_data(p, sample) {
            out[n] = p;
            n += 1;
        }
    }
    (out, n)
}

/// A panel with nothing to show is skipped outright, independent of `shown_boxes` -- an empty
/// box wastes the one thing this device does not have to spare: vertical space.
fn panel_has_data(p: Panel, sample: &Sample) -> bool {
    match p {
        Panel::Cpu | Panel::Mem | Panel::Proc => true,
        Panel::Npu => sample.npu.is_some(),
        Panel::Encoder => !sample.encoder.is_empty(),
        Panel::MediaMem => sample.media_memory.is_some(),
        Panel::Disks => !sample.disks.is_empty(),
        Panel::Net => !sample.net.is_empty(),
        Panel::App => sample.app.is_some(),
    }
}

fn panel_min_height(p: Panel) -> u16 {
    match p {
        Panel::Proc => 4, // top + bottom + header row + at least one process row
        _ => 3,           // top + bottom + at least one content row
    }
}

fn panel_want_height(p: Panel, sample: &Sample, w: u16) -> u16 {
    match p {
        Panel::Cpu => {
            let per_row = cores_per_row(w, 16);
            let core_rows = ceil_div(sample.cpu.per_core_pct.len(), per_row).max(1) as u16;
            2 + 1 + core_rows // borders + busy/load line + core gauge rows
        }
        Panel::Npu => match &sample.npu {
            Some(npu) if npu.counters_enabled => {
                let per_row = cores_per_row(w, 20);
                let core_rows = ceil_div(npu.cores.len(), per_row).max(1) as u16;
                let table_rows = npu.models.len().min(6) as u16;
                let task_rows = npu.recent_tasks.len().min(5) as u16;
                2 + core_rows + 1 /* sparkline */ + 1 /* clock/queue/window */ + table_rows + task_rows
            }
            _ => 3,
        },
        Panel::Encoder => 2 + sample.encoder.len().max(1) as u16,
        Panel::MediaMem => match &sample.media_memory {
            Some(mm) => 2 + 2 + mm.top_blocks.len().min(6) as u16,
            None => 3,
        },
        Panel::Mem => 4,
        Panel::Disks => 2 + sample.disks.len().max(1) as u16,
        Panel::Net => 2 + sample.net.len().max(1) as u16,
        Panel::Proc => 40, // "as much as it can get" -- round-robin growth caps it at budget
        Panel::App => match &sample.app {
            Some(app) => 2 + app.rows.len().max(1) as u16,
            None => 3,
        },
    }
}

/// Decides which of `candidates` (already user-ordered and data-filtered) survive `budget` rows
/// and how tall each gets. Panels below their `panel_min_height` do not survive at all; among
/// survivors, `panel_min_height` rows are guaranteed and any leftover budget grows each panel
/// toward its `panel_want_height`, round-robin in on-screen (user) order. Returns heights
/// aligned by index to `candidates`; `0` means "dropped, do not draw".
fn fit_panels(candidates: &[Panel], sample: &Sample, w: u16, budget: u16) -> [u16; PANEL_COUNT] {
    let n = candidates.len();
    let mut min_h = [0u16; PANEL_COUNT];
    let mut want_h = [0u16; PANEL_COUNT];
    let mut alive = [true; PANEL_COUNT];
    for i in 0..n {
        min_h[i] = panel_min_height(candidates[i]);
        want_h[i] = panel_want_height(candidates[i], sample, w).max(min_h[i]);
    }
    loop {
        let sum: u16 = (0..n).filter(|&i| alive[i]).map(|i| min_h[i]).sum();
        if sum <= budget {
            break;
        }
        let Some(drop_i) = (0..n).filter(|&i| alive[i]).min_by_key(|&i| candidates[i].priority()) else { break };
        alive[drop_i] = false;
    }
    let mut height = [0u16; PANEL_COUNT];
    for i in 0..n {
        if alive[i] {
            height[i] = min_h[i];
        }
    }
    let used: u16 = height[..n].iter().sum();
    let mut leftover = budget.saturating_sub(used);
    while leftover > 0 {
        let mut grew = false;
        for i in 0..n {
            if leftover == 0 {
                break;
            }
            if alive[i] && height[i] < want_h[i] {
                height[i] += 1;
                leftover -= 1;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    height
}

/// How many `cell_width`-column per-core cells fit across one `w`-wide row -- always at least
/// 1, so a panel too narrow for even one full cell still draws it (clipped by `LineWriter`)
/// rather than drawing nothing. Cpu and Npu pass different `cell_width`s: Cpu's synthetic "C0"
/// label is shorter than Npu's driver-supplied core name.
fn cores_per_row(w: u16, cell_width: u16) -> usize {
    (w.saturating_sub(2) / cell_width.max(1)).max(1) as usize
}

fn ceil_div(a: usize, b: usize) -> usize {
    if b == 0 {
        return a;
    }
    (a + b - 1) / b
}

fn header_line(buf: &mut String, sample: &Sample, layout: &Layout, theme: &Theme, paint: Paint, w: u16, last: bool) {
    let mut ln = LineWriter::new(buf, w, paint);
    ln.fg(theme.title).str("ntop").reset();
    if !sample.host.platform.is_empty() {
        ln.str("  ").fg(theme.main_fg).str(&sample.host.platform).reset();
    }
    if !sample.host.hostname.is_empty() {
        ln.str("  ").fg(theme.inactive_fg).str(&sample.host.hostname).reset();
    }
    if layout.show_uptime && sample.host.uptime_s > 0 {
        ln.str("  up ");
        ln.fg(theme.graph_text);
        write_duration(&mut ln, sample.host.uptime_s);
        ln.reset();
    }
    ln.pad();
    if last {
        ln.end_last();
    } else {
        ln.end();
    }
}

fn footer_line(buf: &mut String, w: u16, theme: &Theme, paint: Paint) {
    let mut ln = LineWriter::new(buf, w, paint);
    ln.fg(theme.inactive_fg);
    ln.str(" q quit  esc menu  \u{2191}\u{2193} select  1-9 panels  s sort  r reverse ");
    ln.reset();
    ln.pad();
    ln.end_last();
}

#[allow(clippy::too_many_arguments)]
fn draw_panel(
    buf: &mut String,
    panel: Panel,
    sample: &Sample,
    layout: &Layout,
    theme: &Theme,
    paint: Paint,
    histories: &Histories,
    proc_view: &ProcView,
    w: u16,
    height: u16,
) {
    let border = box_color(panel, theme);
    match panel {
        Panel::Cpu => draw_cpu_panel(buf, sample, theme, paint, border, w, height),
        Panel::Npu => {
            if let Some(npu) = &sample.npu {
                draw_npu_panel(buf, npu, layout.graph_symbol, theme, paint, border, histories, w, height);
            }
        }
        Panel::Encoder => draw_encoder_panel(buf, &sample.encoder, theme, paint, border, w, height),
        Panel::MediaMem => {
            if let Some(mm) = &sample.media_memory {
                draw_mediamem_panel(buf, mm, theme, paint, border, w, height);
            }
        }
        Panel::Mem => draw_mem_panel(buf, &sample.memory, theme, paint, border, w, height),
        Panel::Disks => draw_disks_panel(buf, &sample.disks, theme, paint, border, w, height),
        Panel::Net => draw_net_panel(buf, &sample.net, theme, paint, border, w, height),
        Panel::Proc => draw_proc_panel(buf, sample, proc_view, theme, paint, border, w, height),
        Panel::App => {
            if let Some(app) = &sample.app {
                draw_app_panel(buf, app, theme, paint, border, w, height);
            }
        }
    }
}

fn draw_cpu_panel(buf: &mut String, sample: &Sample, theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top(buf, w, "CPU", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    let mut drawn = 0u16;
    if content_rows > 0 {
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" busy ");
        let _ = write!(ln, "{:.0}%", sample.cpu.busy_pct);
        ln.str("  load ");
        let _ = write!(ln, "{:.2}", sample.cpu.load[0]);
        if sample.cpu.uninterruptible > 0 {
            let _ = write!(ln, " ({} in D-state)", sample.cpu.uninterruptible);
        }
        box_line_end(ln, border);
        drawn += 1;
    }
    if drawn < content_rows && !sample.cpu.per_core_pct.is_empty() {
        let per_row = cores_per_row(w, 16); // "C0[██████]100% " -- about 16 columns
        let mut it = sample.cpu.per_core_pct.iter().enumerate().peekable();
        while it.peek().is_some() && drawn < content_rows {
            let mut ln = box_line(buf, w, border, paint);
            ln.str(" ");
            for _ in 0..per_row {
                let Some((i, &pct)) = it.next() else { break };
                let _ = write!(ln, "C{i:<2}");
                gauge(&mut ln, 8, Some((pct / 100.0).clamp(0.0, 1.0)), theme.cpu, theme);
                let _ = write!(ln, "{pct:>3.0}% ");
            }
            box_line_end(ln, border);
            drawn += 1;
        }
    }
    box_bottom(buf, w, border, paint, false);
}

#[allow(clippy::too_many_arguments)]
fn draw_npu_panel(
    buf: &mut String,
    npu: &Npu,
    graph_symbol: GraphSymbol,
    theme: &Theme,
    paint: Paint,
    border: Color,
    histories: &Histories,
    w: u16,
    height: u16,
) {
    box_top(buf, w, "NPU", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    let mut drawn = 0u16;

    if !npu.counters_enabled {
        if drawn < content_rows {
            let mut ln = box_line(buf, w, border, paint);
            ln.fg(theme.inactive_fg);
            ln.str(" profiler disabled");
            ln.reset();
            box_line_end(ln, border);
            drawn += 1;
        }
    } else {
        if !npu.cores.is_empty() {
            let per_row = cores_per_row(w, 20); // "vnpu_1 [██████]100% " -- about 20 columns
            let mut it = npu.cores.iter().peekable();
            while it.peek().is_some() && drawn < content_rows {
                let mut ln = box_line(buf, w, border, paint);
                ln.str(" ");
                for _ in 0..per_row {
                    let Some(core) = it.next() else { break };
                    // The driver's own core name (e.g. "vnpu_1"), not a synthetic "C0" -- see
                    // `model::NpuCore::name`'s doc comment.
                    let name = truncate_chars(&core.name, 6);
                    let _ = write!(ln, "{name:<7}");
                    gauge(&mut ln, 8, Some((core.utilization_pct / 100.0).clamp(0.0, 1.0)), theme.cpu, theme);
                    let _ = write!(ln, "{:>3.0}% ", core.utilization_pct);
                }
                box_line_end(ln, border);
                drawn += 1;
            }
        }
        if drawn < content_rows {
            if let Some(hist) = histories.npu_cores.first() {
                let mut ln = box_line(buf, w, border, paint);
                ln.str(" util ");
                ln.fg(theme.graph_text);
                let cells = ln.remaining();
                sparkline(&mut ln, hist, cells, 100.0, theme.cpu.at(0.6), graph_symbol);
                ln.reset();
                box_line_end(ln, border);
                drawn += 1;
            }
        }
    }

    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" clock ");
        na_or(&mut ln, theme, npu.clock_hz, |ln, hz| {
            let _ = write!(ln, "{}MHz", hz / 1_000_000);
        });
        let _ = write!(ln, "  queued {}  done {}", npu.queued_tasks, npu.completed_tasks);
        if let Some(core) = npu.cores.first() {
            // The raw counters behind the gauge above: a utilisation percentage with no window
            // is not interpretable on its own (see `model::NpuCore::period_us`'s doc comment).
            let _ = write!(ln, "  {}ms/{:.1}s window", core.busy_us / 1000, core.period_us as f32 / 1_000_000.0);
        }
        box_line_end(ln, border);
        drawn += 1;
    }

    if npu.counters_enabled {
        for m in npu.models.iter() {
            if drawn >= content_rows {
                break;
            }
            let mut ln = box_line(buf, w, border, paint);
            let _ = write!(
                ln,
                " {} avg {:.1}ms max {:.1}ms min {:.1}ms",
                m.name,
                m.avg_us as f32 / 1000.0,
                m.max_us as f32 / 1000.0,
                m.min_us as f32 / 1000.0
            );
            ln.str("  runs ");
            na_or(&mut ln, theme, m.runs, |ln, v| {
                let _ = write!(ln, "{v}");
            });
            box_line_end(ln, border);
            drawn += 1;
        }
        // The per-task drill-down: empty unless `Settings::npu_detail` told the platform
        // backend to do its one expensive read (see `model::Npu::recent_tasks`'s doc
        // comment), so this draws nothing extra when the setting is off. Newest first --
        // `recent_tasks` itself is chronological, oldest first, exactly as read from the
        // platform.
        for t in npu.recent_tasks.iter().rev() {
            if drawn >= content_rows {
                break;
            }
            let mut ln = box_line(buf, w, border, paint);
            let _ = write!(ln, " {} #{} {} run {:.1}ms wait {}us", t.core, t.task_id, t.model, t.running_us as f32 / 1000.0, t.waiting_us);
            box_line_end(ln, border);
            drawn += 1;
        }
    }

    box_bottom(buf, w, border, paint, false);
}

fn draw_encoder_panel(buf: &mut String, channels: &[EncoderChannel], theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top(buf, w, "Encoder", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    for (i, ch) in channels.iter().enumerate() {
        if i as u16 >= content_rows {
            break;
        }
        let mut ln = box_line(buf, w, border, paint);
        let codec = if ch.codec.is_empty() { "?" } else { &ch.codec };
        let _ = write!(ln, " #{} {} {}x{}  ", ch.id, codec, ch.width, ch.height);
        na_or(&mut ln, theme, ch.fps, |ln, v| {
            let _ = write!(ln, "{v:.1}fps");
        });
        ln.str("  frames ");
        na_or(&mut ln, theme, ch.frames, |ln, v| {
            let _ = write!(ln, "{v}");
        });
        ln.str("  ");
        na_or(&mut ln, theme, ch.bitrate_bps, |ln, v| write_rate(ln, v / 8));
        ln.str("  buf ");
        na_or(&mut ln, theme, ch.buffer_bytes, |ln, v| write_bytes(ln, v));
        box_line_end(ln, border);
    }
    box_bottom(buf, w, border, paint, false);
}

fn draw_mediamem_panel(buf: &mut String, mm: &MediaMemory, theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top_with(buf, w, border, theme, paint, |ln| {
        ln.str("Media mem");
        let partition = mm.partition.trim();
        if !partition.is_empty() {
            ln.str(" [").str(partition).str("]");
        }
        ln.str(" (not in `free`)");
    });
    let content_rows = height.saturating_sub(2);
    let mut drawn = 0u16;
    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        let frac = if mm.total_bytes > 0 { Some(mm.used_bytes as f32 / mm.total_bytes as f32) } else { None };
        let gauge_w = ln.remaining().saturating_sub(20).max(10);
        gauge(&mut ln, gauge_w, frac, theme.used, theme);
        ln.str(" ");
        write_bytes(&mut ln, mm.used_bytes);
        ln.str("/");
        write_bytes(&mut ln, mm.total_bytes);
        box_line_end(ln, border);
        drawn += 1;
    }
    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        let _ = write!(ln, " blocks {}  peak ", mm.blocks_used);
        na_or(&mut ln, theme, mm.peak_bytes, |ln, v| write_bytes(ln, v));
        box_line_end(ln, border);
        drawn += 1;
    }
    for (name, bytes) in mm.top_blocks.iter() {
        if drawn >= content_rows {
            break;
        }
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        ln.str(name);
        ln.str(" ");
        write_bytes(&mut ln, *bytes);
        box_line_end(ln, border);
        drawn += 1;
    }
    box_bottom(buf, w, border, paint, false);
}

fn draw_mem_panel(buf: &mut String, mem: &Memory, theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top(buf, w, "Memory", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    let mut drawn = 0u16;
    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        let used = mem.total_bytes.saturating_sub(mem.available_bytes);
        let frac = if mem.total_bytes > 0 { Some(used as f32 / mem.total_bytes as f32) } else { None };
        let gauge_w = ln.remaining().saturating_sub(20).max(10);
        gauge(&mut ln, gauge_w, frac, theme.used, theme);
        ln.str(" ");
        write_bytes(&mut ln, used);
        ln.str("/");
        write_bytes(&mut ln, mem.total_bytes);
        box_line_end(ln, border);
        drawn += 1;
    }
    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" avail ");
        write_bytes(&mut ln, mem.available_bytes);
        ln.str("  cached ");
        write_bytes(&mut ln, mem.cached_bytes);
        ln.str("  free ");
        write_bytes(&mut ln, mem.free_bytes);
        box_line_end(ln, border);
    }
    box_bottom(buf, w, border, paint, false);
}

fn draw_disks_panel(buf: &mut String, disks: &[Disk], theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top(buf, w, "Disks", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    for (i, d) in disks.iter().enumerate() {
        if i as u16 >= content_rows {
            break;
        }
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        ln.str(if d.mount.is_empty() { "?" } else { &d.mount });
        if !d.fs.is_empty() {
            ln.str(" (").str(&d.fs).str(")");
        }
        ln.str(" ");
        let frac = if d.total_bytes > 0 { Some(d.used_bytes as f32 / d.total_bytes as f32) } else { None };
        let gauge_w = ln.remaining().saturating_sub(20).max(6);
        gauge(&mut ln, gauge_w, frac, theme.used, theme);
        ln.str(" ");
        write_bytes(&mut ln, d.used_bytes);
        ln.str("/");
        write_bytes(&mut ln, d.total_bytes);
        box_line_end(ln, border);
    }
    box_bottom(buf, w, border, paint, false);
}

fn draw_net_panel(buf: &mut String, net: &[NetInterface], theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top(buf, w, "Network", border, theme, paint);
    let content_rows = height.saturating_sub(2);
    for (i, n) in net.iter().enumerate() {
        if i as u16 >= content_rows {
            break;
        }
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        ln.str(if n.name.is_empty() { "?" } else { &n.name });
        ln.fg(theme.download.end).str(" \u{2193}").reset();
        write_rate(&mut ln, n.rx_bytes_per_s);
        ln.fg(theme.upload.end).str("  \u{2191}").reset();
        write_rate(&mut ln, n.tx_bytes_per_s);
        box_line_end(ln, border);
    }
    box_bottom(buf, w, border, paint, false);
}

fn draw_app_panel(buf: &mut String, app: &AppStatus, theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    let title = if app.title.is_empty() { "App" } else { &app.title };
    box_top(buf, w, title, border, theme, paint);
    let content_rows = height.saturating_sub(2);
    for (i, row) in app.rows.iter().enumerate() {
        if i as u16 >= content_rows {
            break;
        }
        let mut ln = box_line(buf, w, border, paint);
        ln.str(" ");
        ln.fg(severity_color(theme, row.severity));
        ln.str(&row.label);
        ln.str(": ");
        ln.str(&row.value);
        ln.reset();
        box_line_end(ln, border);
    }
    box_bottom(buf, w, border, paint, false);
}

fn state_severity(c: char) -> Severity {
    match c {
        'D' => Severity::Warn,
        'Z' => Severity::Bad,
        _ => Severity::Normal,
    }
}

/// Slices `s` to at most `n` `char`s, at a valid boundary -- for fitting a process name into a
/// fixed table column without ever panicking on a multi-byte UTF-8 split.
fn truncate_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn draw_proc_panel(buf: &mut String, sample: &Sample, view: &ProcView, theme: &Theme, paint: Paint, border: Color, w: u16, height: u16) {
    box_top_with(buf, w, border, theme, paint, |ln| {
        let _ = write!(ln, "Processes {}/{}", sample.processes.len(), sample.process_count);
        let _ = write!(ln, "  sort:{}{}", view.sort.label(), if view.reversed { "\u{2193}" } else { "\u{2191}" });
    });

    let content_rows = height.saturating_sub(2);
    let mut drawn = 0u16;
    if drawn < content_rows {
        let mut ln = box_line(buf, w, border, paint);
        ln.fg(theme.inactive_fg);
        let _ = write!(ln, " {:>5} {:<24} {:<6} {:>5} MEM", "PID", "NAME", "STATE", "CPU%");
        ln.reset();
        box_line_end(ln, border);
        drawn += 1;
    }

    let cores = sample.cpu.cores.max(1) as f32;
    for (idx, p) in sample.processes.iter().enumerate().skip(view.scroll) {
        if drawn >= content_rows {
            break;
        }
        let selected = idx == view.selected;
        let mut ln = box_line(buf, w, border, paint);
        if selected {
            ln.bg(theme.selected_bg);
            ln.fg(theme.selected_fg);
        }
        ln.str(if selected { ">" } else { " " });
        let _ = write!(ln, "{:>5} ", p.pid);
        let name = if !p.cmdline.is_empty() && p.cmdline != p.name { p.cmdline.as_str() } else { p.name.as_str() };
        let _ = write!(ln, "{:<24} ", truncate_chars(name, 24));
        if !selected {
            ln.fg(severity_color(theme, state_severity(p.state)));
        }
        let _ = write!(ln, "{:<6} ", p.state);
        if !selected {
            ln.fg(theme.main_fg);
        }
        let cpu_shown = if view.per_core { p.cpu_pct } else { p.cpu_pct / cores };
        let _ = write!(ln, "{cpu_shown:>5.1} ");
        write_bytes(&mut ln, p.rss_bytes);
        ln.reset();
        box_line_end(ln, border);
        drawn += 1;
    }

    box_bottom(buf, w, border, paint, false);
}

/// Draws the centred settings-menu overlay on top of an already-rendered dashboard: one row
/// per `config::metadata()` entry (label left, current value right, `<` `>` affordances for
/// adjustable kinds), the selected row highlighted, and the selected entry's help text plus key
/// hints in a footer inside the box. Rows generated purely from `metadata()` -- nothing here
/// hardcodes which settings exist, so adding one to `config.rs` needs no change here.
///
/// Unlike `render`, this writes each row at an explicit cursor position (`CUP`, `\x1b[r;cH`)
/// rather than sequential `\r\n`, and never clears to end-of-line: it is overwriting a small
/// centred region of an existing frame, and clearing past the box's right edge would erase
/// dashboard content that has nothing to do with the menu.
pub fn render_menu(buf: &mut String, settings: &Settings, menu: &MenuState, theme: &Theme, w: u16, h: u16) {
    if w < 12 || h < 6 {
        return;
    }
    let bg = if settings.theme_background { theme.main_bg } else { Color::None };
    let paint = Paint { truecolor: settings.truecolor, rounded: settings.rounded_corners, bg };
    let entries = config::metadata();
    let border = theme.div_line;

    let box_w = w.saturating_sub(4).clamp(20, 72);
    let footer_rows: u16 = 3; // divider + help text + key hints
    let max_box_h = h.saturating_sub(2).max(6);
    let wanted_h = entries.len() as u16 + 2 + footer_rows;
    let box_h = wanted_h.min(max_box_h).max(6);
    let list_rows = box_h.saturating_sub(2 + footer_rows) as usize;
    let start_row = (h.saturating_sub(box_h)) / 2;
    let start_col = (w.saturating_sub(box_w)) / 2;

    let selected = if entries.is_empty() { 0 } else { menu.selected.min(entries.len() - 1) };
    let max_scroll = entries.len().saturating_sub(list_rows);
    let scroll = menu.scroll.min(max_scroll);

    let mut row = start_row;
    cup(buf, row, start_col);
    {
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_top(&mut ln, border, theme, |ln| {
            ln.str("Settings");
        });
    }
    row += 1;

    for (i, meta) in entries.iter().enumerate().skip(scroll).take(list_rows) {
        cup(buf, row, start_col);
        let is_selected = i == selected;
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_left(&mut ln, border);
        if is_selected {
            ln.bg(theme.selected_bg);
            ln.fg(theme.selected_fg);
        }
        ln.str(if is_selected && menu.editing { "*" } else if is_selected { ">" } else { " " });
        ln.str(meta.label);
        let value_col = box_w.saturating_sub(19).max(ln.col());
        ln.pad_to(value_col);
        if is_selected && menu.editing {
            ln.fg(theme.hi_fg);
        }
        // One column is reserved for the right border. Without this a long free-text value
        // (`shown_boxes` is the whole panel list) fills the writer to its full width, the
        // border character is silently clamped away, and the dashboard behind the overlay
        // shows through the hole -- which is exactly what it looked like on the device.
        let room = ln.remaining().saturating_sub(1);
        write_setting_value(&mut ln, meta.kind, config::get(settings, meta.key), room);
        if is_selected {
            ln.fg(theme.selected_fg);
        } else {
            ln.reset();
        }
        write_box_right(&mut ln, border);
        row += 1;
    }
    for _ in entries.len().saturating_sub(scroll).min(list_rows)..list_rows {
        cup(buf, row, start_col);
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_left(&mut ln, border);
        write_box_right(&mut ln, border);
        row += 1;
    }

    cup(buf, row, start_col);
    {
        let mut ln = LineWriter::new(buf, box_w, paint);
        ln.fg(border).ch('\u{251c}');
        while ln.col() + 1 < box_w {
            ln.ch('\u{2500}');
        }
        ln.ch('\u{2524}');
        ln.reset();
    }
    row += 1;

    cup(buf, row, start_col);
    {
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_left(&mut ln, border);
        ln.str(" ");
        ln.fg(theme.inactive_fg);
        if let Some(m) = entries.get(selected) {
            // Same border-column reservation as the value column above: help strings are
            // full sentences and routinely longer than the overlay is wide.
            let room = ln.remaining().saturating_sub(1);
            if m.help.chars().count() > room as usize && room > 1 {
                for c in m.help.chars().take(room as usize - 1) {
                    ln.ch(c);
                }
                ln.ch('…');
            } else {
                ln.str(m.help);
            }
        }
        ln.reset();
        write_box_right(&mut ln, border);
    }
    row += 1;

    cup(buf, row, start_col);
    {
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_left(&mut ln, border);
        ln.str(" ");
        ln.fg(theme.inactive_fg);
        if menu.editing {
            ln.str("\u{2191}\u{2193}/\u{2190}\u{2192} change  enter confirm  esc cancel");
        } else {
            ln.str("\u{2191}\u{2193} navigate  enter/space edit  esc close");
        }
        ln.reset();
        write_box_right(&mut ln, border);
    }
    row += 1;

    cup(buf, row, start_col);
    {
        let mut ln = LineWriter::new(buf, box_w, paint);
        write_box_bottom(&mut ln, border);
    }
}

fn cup(buf: &mut String, row: u16, col: u16) {
    let _ = write!(buf, "\x1b[{};{}H", row + 1, col + 1);
}

fn write_setting_value(ln: &mut LineWriter, kind: Kind, value: Option<Value>, room: u16) {
    match kind {
        Kind::Bool => {
            let on = matches!(value, Some(Value::Bool(true)));
            ln.str(if on { "[x]" } else { "[ ]" });
        }
        Kind::Int { .. } => {
            ln.str("< ");
            match value {
                Some(Value::Int(n)) => {
                    let _ = write!(ln, "{n}");
                }
                _ => {
                    ln.str("n/a");
                }
            }
            ln.str(" >");
        }
        Kind::Choice(_) => {
            ln.str("< ");
            match value {
                Some(Value::Str(s)) => {
                    ln.str(&s);
                }
                _ => {
                    ln.str("n/a");
                }
            }
            ln.str(" >");
        }
        Kind::Text => match value {
            Some(Value::Str(s)) => {
                // Free text can be longer than the row (`shown_boxes` with every panel listed
                // is), and `LineWriter` clamps at the box width -- which silently eats the
                // right border and lets the dashboard behind the overlay show through. Clip to
                // the caller's `room`, which already excludes the border column.
                if s.chars().count() > room as usize && room > 1 {
                    for c in s.chars().take(room as usize - 1) {
                        ln.ch(c);
                    }
                    ln.ch('…');
                } else {
                    ln.str(&s);
                }
            }
            Some(Value::Bool(b)) => {
                ln.str(if b { "true" } else { "false" });
            }
            Some(Value::Int(n)) => {
                let _ = write!(ln, "{n}");
            }
            None => {
                ln.str("n/a");
            }
        },
    }
}

/// Loads every theme file next to `config_path` (i.e. in a `themes` sibling directory of
/// wherever `ntop.conf` lives) via [`theme::load_dir`]. Missing or unreadable yields an empty
/// list, same as `load_dir` itself -- no themes directory is a normal configuration.
pub fn load_themes(config_path: &Path) -> Vec<(String, Theme)> {
    let dir = config_path.parent().unwrap_or_else(|| Path::new(".")).join("themes");
    theme::load_dir(&dir)
}

/// Resolves `settings.color_theme` against `themes` (as loaded by [`load_themes`]) to the
/// `Theme` `render` should use. `NO_COLOR` or `TERM=dumb` forces [`theme::Theme::MONO`]
/// unconditionally -- a colourless terminal is an environment fact, not a theme preference, so
/// it overrides `color_theme` rather than requiring one more setting to keep in sync with it.
/// Otherwise: a built-in name (`"Default"`) first, then a case-insensitive match in `themes`,
/// then the built-in default if nothing matched (a `color_theme` naming a theme file that was
/// deleted or never existed is exactly the kind of one-field failure this codebase always
/// degrades gracefully from, never refuses to start over).
pub fn pick_theme<'a>(themes: &'a [(String, Theme)], settings: &Settings) -> &'a Theme {
    if mono_forced() {
        return &Theme::MONO;
    }
    if let Some(t) = Theme::builtin(&settings.color_theme) {
        return t;
    }
    if let Some((_, t)) = themes.iter().find(|(name, _)| name.eq_ignore_ascii_case(&settings.color_theme)) {
        return t;
    }
    &Theme::DEFAULT
}

fn mono_forced() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return true;
    }
    matches!(std::env::var("TERM"), Ok(t) if t == "dumb")
}

/// Sorts `sample.processes` per `settings.proc_sorting`/`proc_reversed` and records the
/// pre-truncation count in `sample.process_count`, matching the contract `Sample::processes`'s
/// own doc comment promises ("already sorted... and truncated for display"). The natural
/// (non-reversed) order is whichever direction is normally most useful: busiest first for
/// cpu/memory, lowest-first for pid, alphabetical for name; `proc_reversed` flips it.
/// `MAX_SHOWN` is generous relative to a real process count on this class of device -- it
/// exists to bound memory against a pathological case, not to limit ordinary scrolling.
pub fn sort_processes(sample: &mut Sample, settings: &Settings) {
    const MAX_SHOWN: usize = 200;
    sample.process_count = sample.processes.len();
    let key = SortKey::parse(&settings.proc_sorting);
    let reversed = settings.proc_reversed;
    sample.processes.sort_by(|a, b| {
        let natural = match key {
            SortKey::Cpu => b.cpu_pct.partial_cmp(&a.cpu_pct).unwrap_or(std::cmp::Ordering::Equal),
            SortKey::Memory => b.rss_bytes.cmp(&a.rss_bytes),
            SortKey::Pid => a.pid.cmp(&b.pid),
            SortKey::Name => a.name.cmp(&b.name),
        };
        if reversed { natural.reverse() } else { natural }
    });
    sample.processes.truncate(MAX_SHOWN);
}

/// Adjusts one setting by one step, given its `SettingMeta` (for its `Kind`) -- the menu's `<`
/// `>` affordance. `Bool` flips; `Int` steps by roughly 1% of its range (so its full span takes
/// about a hundred key presses, never a single press or a thousand) clamped to `min..=max`;
/// `Choice` cycles through its fixed option list, wrapping. `Text` has no step affordance (free
/// text is a different interaction this does not wire up) and is a no-op. Returns whether the
/// value actually changed, so main only marks its config dirty when something did.
pub fn step_setting(settings: &mut Settings, meta: &SettingMeta, forward: bool) -> bool {
    let Some(current) = config::get(settings, meta.key) else { return false };
    let next = match meta.kind {
        Kind::Bool => match &current {
            Value::Bool(b) => Value::Bool(!b),
            _ => return false,
        },
        Kind::Int { min, max } => match &current {
            Value::Int(n) => {
                let step = ((max - min) / 100).max(1);
                let stepped = if forward { n.saturating_add(step) } else { n.saturating_sub(step) };
                Value::Int(stepped.clamp(min, max))
            }
            _ => return false,
        },
        Kind::Choice(options) => match &current {
            Value::Str(s) if !options.is_empty() => {
                let idx = options.iter().position(|o| o == s).unwrap_or(0);
                let next_idx = if forward { (idx + 1) % options.len() } else { (idx + options.len() - 1) % options.len() };
                Value::Str(options[next_idx].to_string())
            }
            _ => return false,
        },
        Kind::Text => return false,
    };
    if next == current {
        return false;
    }
    config::set(settings, meta.key, next).is_ok()
}

/// Toggles panel index `index` (0-based, `Panel::ALL`'s order -- keys `1`-`9`) in a
/// `shown_boxes` string: removes it if present, appends it if absent. `None` for an
/// out-of-range index (defensive; the only real caller already bounds it to `0..9` via the key
/// it read) or a token that cannot round-trip. Pure string transform -- the caller applies it
/// through `config::set` so validation stays in one place.
pub fn toggle_panel(shown_boxes: &str, index: usize) -> Option<String> {
    let panel = Panel::ALL.get(index)?;
    let token = panel.token();
    let mut updated: Vec<&str> = Vec::new();
    let mut found = false;
    for tok in shown_boxes.split_whitespace() {
        if tok == token {
            found = true;
            continue;
        }
        updated.push(tok);
    }
    if !found {
        updated.push(token);
    }
    Some(updated.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Settings;
    use crate::model::{AppRow, AppStatus, Cpu, Disk, EncoderChannel, HostInfo, MediaMemory, NetInterface, Npu, NpuCore, NpuModel, NpuTask, Process, Sample};

    /// Splits rendered output into one string per *visual* row, understanding both of this
    /// module's row-termination schemes: `render`'s sequential `\r\n`, and `render_menu`'s
    /// cursor-position (`CUP`, `\x1b[r;cH`) overlay rows, which have no `\n` between them at
    /// all. Every other escape sequence (colour, clear-to-EOL) is stripped without splitting.
    fn ansi_rows(s: &str) -> Vec<String> {
        let mut rows = vec![String::new()];
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                let mut final_char = None;
                for c2 in chars.by_ref() {
                    if c2.is_ascii_alphabetic() {
                        final_char = Some(c2);
                        break;
                    }
                }
                if final_char == Some('H') && !rows.last().unwrap().is_empty() {
                    rows.push(String::new());
                }
            } else if c == '\n' || c == '\r' {
                if !rows.last().unwrap().is_empty() {
                    rows.push(String::new());
                }
            } else {
                rows.last_mut().unwrap().push(c);
            }
        }
        rows
    }

    fn assert_within_width(rendered: &str, w: u16) {
        for line in ansi_rows(rendered).iter().filter(|l| !l.is_empty()) {
            let cols = line.chars().count();
            assert!(cols <= w as usize, "line exceeds {w} columns ({cols}): {line:?}");
        }
    }

    fn strip_ansi(s: &str) -> String {
        ansi_rows(s).join("\n")
    }

    fn rich_sample() -> Sample {
        Sample {
            taken_unix: 1_726_700_000,
            host: HostInfo { hostname: "feeder".into(), platform: "Axera AX620 family".into(), kernel: "5.4.0".into(), uptime_s: 93_784 },
            cpu: Cpu { busy_pct: 24.5, per_core_pct: vec![12.0, 37.0], load: [4.81, 4.62, 4.50], uninterruptible: 3, cores: 2 },
            memory: Memory { total_bytes: 91 * 1024 * 1024, available_bytes: 33 * 1024 * 1024, cached_bytes: 10 * 1024 * 1024, free_bytes: 20 * 1024 * 1024 },
            npu: Some(Npu {
                clock_hz: Some(594_000_000),
                counters_enabled: true,
                cores: vec![
                    NpuCore { name: "vnpu_1".into(), utilization_pct: 12.0, period_us: 1_000_000, busy_us: 120_000 },
                    NpuCore { name: "vnpu_2".into(), utilization_pct: 0.0, period_us: 1_000_000, busy_us: 0 },
                ],
                models: vec![NpuModel { name: "subgraph_npu_0_b1/0".into(), max_us: 12463, avg_us: 9435, min_us: 8657, runs: Some(535) }],
                queued_tasks: 0,
                completed_tasks: 535,
                recent_tasks: vec![NpuTask {
                    core: "vnpu_1".into(),
                    model: "subgraph_npu_0_b1/1".into(),
                    task_id: 50752,
                    start_time_us: 14_787_363_224,
                    waiting_us: 31,
                    running_us: 616,
                }],
            }),
            encoder: vec![EncoderChannel { id: 0, codec: "h264".into(), width: 1920, height: 1080, frames: Some(29042), fps: Some(25.07), bitrate_bps: Some(3_032_700), buffer_bytes: Some(3101 * 1024) }],
            media_memory: Some(MediaMemory {
                partition: "anonymous".into(),
                total_bytes: 160 * 1024 * 1024,
                used_bytes: 88 * 1024 * 1024,
                peak_bytes: Some(92 * 1024 * 1024),
                blocks_used: 91,
                top_blocks: vec![("comm_pool_1".into(), 30_440_000), ("comm_pool_0".into(), 12_204_000)],
            }),
            processes: vec![
                Process { pid: 1, ppid: 0, name: "init".into(), cmdline: String::new(), state: 'S', cpu_pct: 0.2, rss_bytes: 512 * 1024 },
                Process { pid: 200, ppid: 1, name: "petkitd".into(), cmdline: "/usr/bin/petkitd --daemon".into(), state: 'R', cpu_pct: 150.0, rss_bytes: 8 * 1024 * 1024 },
            ],
            process_count: 42,
            disks: vec![Disk { mount: "/".into(), fs: "ubifs".into(), total_bytes: 80 * 1024 * 1024, used_bytes: 60 * 1024 * 1024 }],
            net: vec![NetInterface { name: "eth0".into(), rx_bytes_per_s: 1024, tx_bytes_per_s: 2048, rx_total: 1_000_000, tx_total: 2_000_000 }],
            app: Some(AppStatus {
                title: "LibreFeed".into(),
                rows: vec![
                    AppRow { label: "vision".into(), value: "ok".into(), severity: Severity::Normal },
                    AppRow { label: "feed jam".into(), value: "stuck".into(), severity: Severity::Bad },
                ],
            }),
        }
    }

    fn fixture_histories(sample: &Sample) -> Histories {
        let mut h = Histories::default();
        h.push(sample);
        h
    }

    #[test]
    fn render_80x24_never_exceeds_width() {
        let sample = rich_sample();
        let theme = Theme::DEFAULT;
        let histories = fixture_histories(&sample);
        let mut buf = String::new();
        render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), 80, 24);
        assert_within_width(&buf, 80);
        assert!(!buf.is_empty());
    }

    #[test]
    fn render_60x20_minimum_size_does_not_panic() {
        let sample = rich_sample();
        let theme = Theme::DEFAULT;
        let histories = fixture_histories(&sample);
        let mut buf = String::new();
        render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), 60, 20);
        assert_within_width(&buf, 60);
    }

    #[test]
    fn render_degenerate_sizes_never_panics() {
        // Below the documented 60x20 floor there is no promise of a *pretty* frame, only that
        // a resize transient through a tiny terminal (real: many terminal emulators briefly
        // report 0x0 or 1x1 mid-resize) never takes the whole monitor down.
        let sample = rich_sample();
        let theme = Theme::DEFAULT;
        let histories = fixture_histories(&sample);
        for (w, h) in [(0, 0), (1, 1), (5, 3), (0, 24), (80, 0), (2, 40)] {
            let mut buf = String::new();
            render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), w, h);
            assert_within_width(&buf, w);
        }
    }

    #[test]
    fn absent_encoder_fps_renders_na_not_zero() {
        let mut sample = rich_sample();
        sample.encoder[0].fps = None;
        sample.encoder[0].bitrate_bps = None;
        let theme = Theme::DEFAULT;
        let histories = Histories::default();
        let mut buf = String::new();
        render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), 80, 24);
        let plain = strip_ansi(&buf);
        assert!(plain.contains("n/a"), "expected n/a for absent encoder fields: {plain}");
        // Every remaining number in the encoder row must not be a lying zero: check the
        // adjacent literal "0fps"/"0bps" text does not appear (na_or never prints one).
        assert!(!plain.contains("0.0fps"));
    }

    #[test]
    fn npu_counters_disabled_shows_notice_and_no_gauge() {
        let mut sample = rich_sample();
        if let Some(npu) = sample.npu.as_mut() {
            npu.counters_enabled = false;
        }
        let theme = Theme::DEFAULT;
        let histories = Histories::default();
        let mut buf = String::new();
        render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), 80, 24);
        let plain = strip_ansi(&buf);
        assert!(plain.contains("profiler disabled"), "missing disabled notice: {plain}");
        // The NPU panel between its title and the next box's title must not draw a fill gauge.
        let npu_start = plain.find("NPU").expect("NPU panel present");
        let after = &plain[npu_start..];
        let npu_section_end = after[3..].find(['\u{256d}', '\u{250c}']).map(|i| i + 3).unwrap_or(after.len());
        assert!(!after[..npu_section_end].contains('\u{2588}'), "disabled NPU panel drew a filled gauge cell");
    }

    #[test]
    fn mono_theme_end_to_end_emits_no_color_escapes() {
        // `Theme::MONO` itself emitting zero escapes is covered directly in
        // `theme::tests::mono_emits_no_escapes`. This checks the same property survives the
        // full render pipeline: cursor-position (`H`) and clear-to-EOL (`K`) escapes are
        // structural, not colour, and are legitimately still present even for a colourless
        // theme (they are what makes this a full-screen redraw at all) -- only SGR colour-set
        // sequences (`\x1b[38...`/`\x1b[48...`) are the thing `Color::None` must suppress.
        let sample = rich_sample();
        let theme = Theme::MONO;
        let mut layout = Layout::ALL;
        layout.truecolor = true; // must not matter: every colour is None regardless
        let histories = fixture_histories(&sample);
        let mut buf = String::new();
        render(&mut buf, &sample, layout, &theme, &histories, &ProcView::default(), 80, 24);
        assert!(!buf.contains("\x1b[38"), "mono theme render set a foreground colour");
        assert!(!buf.contains("\x1b[48"), "mono theme render set a background colour");
    }

    #[test]
    fn theme_background_setting_controls_background_escape() {
        // `main_bg` is a real (non-`None`) colour, unlike the mono theme above, so this
        // actually exercises the escape-emitting path: `paint_bg`/`theme_background` gate
        // whether that colour reaches the frame buffer at all, in both `render` and
        // `render_menu`. `selected_bg` is forced to `None` because process/menu selection
        // highlighting is unrelated to this setting and paints its own background
        // regardless -- left at its real colour it would satisfy the assertions below for
        // the wrong reason.
        let sample = rich_sample();
        let theme = Theme { selected_bg: Color::None, ..Theme::DEFAULT };
        let histories = fixture_histories(&sample);
        let menu = MenuState::default();

        let mut layout = Layout::ALL;
        layout.paint_bg = true;
        let mut buf_on = String::new();
        render(&mut buf_on, &sample, layout, &theme, &histories, &ProcView::default(), 80, 24);
        assert!(buf_on.contains("\x1b[48"), "theme_background on must paint a background");

        layout.paint_bg = false;
        let mut buf_off = String::new();
        render(&mut buf_off, &sample, layout, &theme, &histories, &ProcView::default(), 80, 24);
        assert!(!buf_off.contains("\x1b[48"), "theme_background off must leave the terminal's own background alone");

        let mut settings_on = Settings::default();
        settings_on.theme_background = true;
        let mut menu_on = String::new();
        render_menu(&mut menu_on, &settings_on, &menu, &theme, 80, 30);
        assert!(menu_on.contains("\x1b[48"), "theme_background on must paint the menu's background too");

        let mut settings_off = Settings::default();
        settings_off.theme_background = false;
        let mut menu_off = String::new();
        render_menu(&mut menu_off, &settings_off, &menu, &theme, 80, 30);
        assert!(!menu_off.contains("\x1b[48"), "theme_background off must leave the menu's background alone too");
    }

    #[test]
    fn app_and_mediamem_panels_absent_when_sample_lacks_them() {
        let mut sample = rich_sample();
        sample.app = None;
        sample.media_memory = None;
        let theme = Theme::DEFAULT;
        let histories = Histories::default();
        let mut buf = String::new();
        render(&mut buf, &sample, Layout::ALL, &theme, &histories, &ProcView::default(), 80, 30);
        let plain = strip_ansi(&buf);
        assert!(!plain.contains("LibreFeed"));
        assert!(!plain.contains("Media mem"));
    }

    #[test]
    fn from_shown_boxes_orders_and_ignores_unknown_tokens() {
        let layout = Layout::from_shown_boxes("mem bogus cpu mem proc");
        assert_eq!(layout.visible(), &[Panel::Mem, Panel::Cpu, Panel::Proc]);
    }

    #[test]
    fn render_menu_has_one_row_per_metadata_entry_within_width() {
        let settings = Settings::default();
        let menu = MenuState::default();
        let theme = Theme::DEFAULT;
        let mut buf = String::new();
        // Tall enough that every metadata() entry fits without scrolling.
        render_menu(&mut buf, &settings, &menu, &theme, 80, 30);
        let plain = strip_ansi(&buf);
        for meta in config::metadata() {
            assert!(plain.contains(meta.label), "menu missing row for {}", meta.key);
        }
        assert_within_width(&buf, 80);
    }

    #[test]
    fn a_long_setting_value_never_eats_the_menu_border() {
        // Seen on the real device: `shown_boxes` with every panel listed filled the row to the
        // full box width, the right border was clamped away, and the dashboard behind the
        // overlay showed through the gap. Every rendered menu row must still end with its
        // border.
        let mut settings = Settings::default();
        settings.shown_boxes = "cpu npu encoder mediamem mem disks net proc app".to_string();
        let menu = MenuState::default();
        let mut buf = String::new();
        render_menu(&mut buf, &settings, &menu, &Theme::DEFAULT, 80, 30);
        let plain = strip_ansi(&buf);
        let rows: Vec<&str> = plain.lines().filter(|l| l.contains('\u{2502}')).collect();
        assert!(!rows.is_empty(), "no bordered rows rendered");
        for row in rows {
            let trimmed = row.trim_end();
            assert!(
                trimmed.ends_with('\u{2502}'),
                "menu row lost its right border: {trimmed:?}"
            );
        }
    }

    #[test]
    fn render_menu_scrolls_when_shorter_than_metadata() {
        let settings = Settings::default();
        let menu = MenuState::default();
        let theme = Theme::DEFAULT;
        let mut buf = String::new();
        render_menu(&mut buf, &settings, &menu, &theme, 80, 10);
        assert_within_width(&buf, 80);
        assert!(!buf.is_empty());
    }

    #[test]
    fn render_menu_selection_marked_by_text_not_only_colour() {
        // Matches the promise in `theme::Theme::MONO`'s doc comment: selection must survive a
        // colourless theme via a text marker. `MenuState::default().selected == 0`, so the
        // first metadata row must carry the `>` marker even with every colour absent.
        let settings = Settings::default();
        let menu = MenuState::default();
        let theme = Theme::MONO;
        let mut buf = String::new();
        render_menu(&mut buf, &settings, &menu, &theme, 80, 30);
        assert!(!buf.contains("\x1b[38") && !buf.contains("\x1b[48"), "mono menu set a colour");
        let first_label = config::metadata()[0].label;
        let marker_and_label = format!(">{first_label}");
        assert!(buf.contains(&marker_and_label), "selected row missing text marker: {marker_and_label:?}");
    }

    #[test]
    fn sort_processes_defaults_to_busiest_cpu_first() {
        let mut sample = rich_sample(); // init: 0.2%, petkitd: 150.0%
        let mut settings = Settings::default();
        settings.proc_sorting = "cpu".to_string();
        let total_before = sample.processes.len();
        sort_processes(&mut sample, &settings);
        assert_eq!(sample.process_count, total_before);
        assert_eq!(sample.processes[0].name, "petkitd");
        assert_eq!(sample.processes[1].name, "init");
    }

    #[test]
    fn sort_processes_reversed_flips_order() {
        let mut sample = rich_sample();
        let mut settings = Settings::default();
        settings.proc_sorting = "cpu".to_string();
        settings.proc_reversed = true;
        sort_processes(&mut sample, &settings);
        assert_eq!(sample.processes[0].name, "init");
    }

    #[test]
    fn step_setting_bool_flips_and_int_clamps_at_bounds() {
        let mut settings = Settings::default();
        let meta = config::metadata().iter().find(|m| m.key == "theme_background").unwrap();
        assert!(settings.theme_background);
        assert!(step_setting(&mut settings, meta, true));
        assert!(!settings.theme_background);

        let update_ms = config::metadata().iter().find(|m| m.key == "update_ms").unwrap();
        settings.update_ms = 10_000; // already at max
        assert!(!step_setting(&mut settings, update_ms, true), "stepping past max must not report a change");
        assert_eq!(settings.update_ms, 10_000);
    }

    #[test]
    fn step_setting_choice_wraps() {
        let mut settings = Settings::default();
        let meta = config::metadata().iter().find(|m| m.key == "graph_symbol").unwrap();
        assert_eq!(settings.graph_symbol, "braille");
        assert!(step_setting(&mut settings, meta, false)); // backward from first must wrap to last
        assert_eq!(settings.graph_symbol, "tty");
    }

    #[test]
    fn toggle_panel_adds_then_removes() {
        let shown = "cpu mem".to_string();
        // index 1 -> Panel::ALL[1] == Npu -> "npu"
        let added = toggle_panel(&shown, 1).unwrap();
        assert_eq!(added, "cpu mem npu");
        let removed = toggle_panel(&added, 1).unwrap();
        assert_eq!(removed, "cpu mem");
        assert!(toggle_panel(&shown, 99).is_none());
    }
}
