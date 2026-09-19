//! Reusable drawing primitives: a width-bounded line writer, btop-style rounded boxes, gauges,
//! sparklines and a handful of formatting helpers. Nothing in this file knows about a specific
//! panel -- `mod.rs` composes these into the CPU/NPU/Encoder/... boxes; this file only knows
//! how to put characters in a line without ever writing past the terminal's width.
//!
//! The one invariant every helper here is built around: **`LineWriter` counts visible columns,
//! not bytes**, and refuses to write past its configured width. That is the single point where
//! "never exceed `w` columns" is enforced, so every panel gets it for free by going through
//! this type rather than pushing straight into the frame buffer.

use std::fmt;
use std::fmt::Write as _;

use super::theme::{Color, Gradient, Theme};
use crate::model::Severity;

/// Per-frame rendering flags that do not belong to any one panel: `Settings::truecolor`
/// (24-bit colour vs. downsampled 256), `Settings::rounded_corners` (box corner glyphs), and
/// the background colour every row paints behind itself (`Settings::theme_background` gating
/// `Theme::main_bg`, or `Color::None` for "leave the terminal's own background alone"; see
/// `ui::Layout::paint_bg`). Bundled so panel code passes one small `Copy` value instead of
/// three loose parameters through every call.
#[derive(Debug, Clone, Copy)]
pub struct Paint {
    pub truecolor: bool,
    pub rounded: bool,
    pub bg: Color,
}

/// Writes one visual terminal row into a shared frame buffer, clipping every write to at most
/// `width` visible columns (counting `char`s, not bytes -- there is no double-width/combining
/// character support here, which is a deliberate, documented simplification: process names and
/// box-drawing glyphs are the only text this program ever emits, and none of those need it).
/// Colour escapes are written directly and never count against the column budget.
pub struct LineWriter<'a> {
    buf: &'a mut String,
    col: u16,
    width: u16,
    paint: Paint,
}

impl<'a> LineWriter<'a> {
    /// Immediately paints `paint.bg` (if set) so every column of this row, including padding
    /// added later, inherits it -- `reset()` re-applies it too, for exactly the same reason.
    pub fn new(buf: &'a mut String, width: u16, paint: Paint) -> LineWriter<'a> {
        if paint.bg != Color::None {
            paint.bg.write_bg(buf, paint.truecolor);
        }
        LineWriter { buf, col: 0, width, paint }
    }

    pub fn col(&self) -> u16 {
        self.col
    }

    pub fn width(&self) -> u16 {
        self.width
    }

    pub fn rounded(&self) -> bool {
        self.paint.rounded
    }

    pub fn remaining(&self) -> u16 {
        self.width.saturating_sub(self.col)
    }

    /// Writes as much of `s` as fits in the remaining width, character by character; the tail
    /// is silently dropped rather than overflowing.
    pub fn str(&mut self, s: &str) -> &mut Self {
        for c in s.chars() {
            if self.col >= self.width {
                break;
            }
            self.buf.push(c);
            self.col += 1;
        }
        self
    }

    pub fn ch(&mut self, c: char) -> &mut Self {
        if self.col < self.width {
            self.buf.push(c);
            self.col += 1;
        }
        self
    }

    /// Fills with spaces up to the full configured width.
    pub fn pad(&mut self) -> &mut Self {
        while self.col < self.width {
            self.buf.push(' ');
            self.col += 1;
        }
        self
    }

    /// Fills with spaces up to `target` columns (a no-op if already there or past it).
    pub fn pad_to(&mut self, target: u16) -> &mut Self {
        while self.col < target && self.col < self.width {
            self.buf.push(' ');
            self.col += 1;
        }
        self
    }

    pub fn fg(&mut self, c: Color) -> &mut Self {
        c.write_fg(self.buf, self.paint.truecolor);
        self
    }

    pub fn bg(&mut self, c: Color) -> &mut Self {
        c.write_bg(self.buf, self.paint.truecolor);
        self
    }

    /// Clears every SGR attribute (colour, bold, ...) back to the terminal default, then
    /// re-applies the row's background if `paint.bg` is set -- a bare `\x1b[0m` would
    /// otherwise drop back to the terminal's own background mid-row, leaving a visible seam
    /// once this row's painted background should resume.
    pub fn reset(&mut self) -> &mut Self {
        self.buf.push_str("\x1b[0m");
        if self.paint.bg != Color::None {
            self.paint.bg.write_bg(self.buf, self.paint.truecolor);
        }
        self
    }

    /// Ends the row: clears any leftover tail from a previous, longer frame, then moves to the
    /// next line. Raw mode disables the terminal's own `\n`-to-`\r\n` translation, so this
    /// writes `\r\n` explicitly.
    pub fn end(&mut self) {
        self.buf.push_str("\x1b[K\r\n");
    }

    /// Same as `end`, but without the trailing `\r\n` -- for the very last row of a frame, so a
    /// full-height draw never scrolls the terminal by one extra line.
    pub fn end_last(&mut self) {
        self.buf.push_str("\x1b[K");
    }
}

/// Lets panel code use `write!(ln, "{:.1}%", pct)` instead of manual number formatting;
/// `write!` may call `write_str` multiple times for one invocation, and each call is clipped
/// independently, so correctness holds regardless of how the formatter splits it up.
impl<'a> fmt::Write for LineWriter<'a> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.str(s);
        Ok(())
    }
}

struct BoxChars {
    tl: char,
    tr: char,
    bl: char,
    br: char,
    h: char,
    v: char,
}

const ROUNDED: BoxChars = BoxChars { tl: '╭', tr: '╮', bl: '╰', br: '╯', h: '─', v: '│' };
const SQUARE: BoxChars = BoxChars { tl: '┌', tr: '┐', bl: '└', br: '┘', h: '─', v: '│' };

fn corners(rounded: bool) -> &'static BoxChars {
    if rounded { &ROUNDED } else { &SQUARE }
}

/// Draws a box's top border with a titled top-left label: `╭─ CPU ────╮`. The title is clipped
/// to whatever fits so the closing corner is still drawn on any width `>= 5`. `border` is the
/// panel-family colour (`cpu_box`/`mem_box`/`net_box`/`proc_box` -- see `ui::box_color`); the
/// title text itself always uses `theme.title`, matching real btop.
pub fn box_top(buf: &mut String, w: u16, title: &str, border: Color, theme: &Theme, paint: Paint) {
    let mut ln = LineWriter::new(buf, w, paint);
    write_box_top(&mut ln, border, theme, |ln| {
        ln.str(title);
    });
    ln.end();
}

/// Same as `box_top`, but the title is written by a closure instead of a plain `&str` -- for a
/// title built from formatted numbers (e.g. "Processes 20/131"), which `write!` can do directly
/// into the row with no allocation, unlike building a `String` first.
pub fn box_top_with(buf: &mut String, w: u16, border: Color, theme: &Theme, paint: Paint, title: impl FnOnce(&mut LineWriter)) {
    let mut ln = LineWriter::new(buf, w, paint);
    write_box_top(&mut ln, border, theme, title);
    ln.end();
}

/// Content-only top border, written onto an existing row rather than a fresh one -- the piece
/// `box_top`/`box_top_with` share, and what `ui::render_menu` uses directly for its
/// CUP-positioned overlay rows (which must never call `LineWriter::end`: that would clear to
/// end of line and erase dashboard content past the menu's right edge).
pub fn write_box_top(ln: &mut LineWriter, border: Color, theme: &Theme, title: impl FnOnce(&mut LineWriter)) {
    let bc = corners(ln.rounded());
    let w = ln.width();
    ln.fg(border).ch(bc.tl).ch(bc.h).ch(' ');
    ln.fg(theme.title);
    title(ln);
    ln.fg(border).ch(' ');
    while ln.col() + 1 < w {
        ln.ch(bc.h);
    }
    ln.ch(bc.tr);
    ln.reset();
}

/// Draws a plain bottom border.
pub fn box_bottom(buf: &mut String, w: u16, border: Color, paint: Paint, last_row: bool) {
    let mut ln = LineWriter::new(buf, w, paint);
    write_box_bottom(&mut ln, border);
    if last_row {
        ln.end_last();
    } else {
        ln.end();
    }
}

pub fn write_box_bottom(ln: &mut LineWriter, border: Color) {
    let bc = corners(ln.rounded());
    let w = ln.width();
    ln.fg(border).ch(bc.bl);
    while ln.col() + 1 < w {
        ln.ch(bc.h);
    }
    ln.ch(bc.br);
    ln.reset();
}

/// Starts one content row inside a box: writes the left border and returns a writer positioned
/// just after it. The caller fills in content, then passes the writer to `box_line_end`.
pub fn box_line<'a>(buf: &'a mut String, w: u16, border: Color, paint: Paint) -> LineWriter<'a> {
    let mut ln = LineWriter::new(buf, w, paint);
    write_box_left(&mut ln, border);
    ln
}

/// Pads out to the box's right edge and closes a content row started by `box_line`.
pub fn box_line_end(mut ln: LineWriter, border: Color) {
    write_box_right(&mut ln, border);
    ln.end();
}

pub fn write_box_left(ln: &mut LineWriter, border: Color) {
    let v = corners(ln.rounded()).v;
    ln.fg(border).ch(v).reset();
}

/// Pads to one column short of the row's width, then draws the right border there -- content
/// written between `write_box_left` and this call is free to overflow into the padding; it
/// just gets clipped, same as anywhere else in a `LineWriter`.
pub fn write_box_right(ln: &mut LineWriter, border: Color) {
    let v = corners(ln.rounded()).v;
    ln.pad_to(ln.width().saturating_sub(1));
    ln.fg(border).ch(v).reset();
}

/// Draws a bracketed gauge of `width` visible columns: `[` + a coloured fill + `]`. `frac` is
/// the filled fraction, `0.0..=1.0`; `None` renders the literal text `n/a` centred in the
/// track rather than an empty (indistinguishable-from-0%) bar -- an absent measurement must
/// never look like a zero one. Filled cells are coloured by their position along `gradient`,
/// so a mostly-full gauge shows more of the gradient's hot end than a mostly-empty one.
pub fn gauge(ln: &mut LineWriter, width: u16, frac: Option<f32>, gradient: Gradient, theme: &Theme) {
    if width < 3 {
        return;
    }
    let inner = width - 2;
    ln.fg(theme.div_line).ch('[').reset();
    match frac {
        None => {
            let text = "n/a";
            let pad_left = ((inner as usize).saturating_sub(text.len())) / 2;
            let shown: usize = text.len().min(inner as usize);
            ln.fg(theme.inactive_fg);
            for _ in 0..pad_left.min(inner as usize) {
                ln.ch(' ');
            }
            ln.str(&text[..shown]);
            let written = pad_left.min(inner as usize) + shown;
            for _ in written..inner as usize {
                ln.ch(' ');
            }
            ln.reset();
        }
        Some(f) => {
            let f = f.clamp(0.0, 1.0);
            let filled = (f * inner as f32).round() as u16;
            for i in 0..inner {
                if i < filled {
                    let t = if inner <= 1 { f } else { i as f32 / (inner - 1) as f32 };
                    ln.fg(gradient.at(t)).ch('█');
                } else {
                    ln.ch(' ');
                }
            }
            ln.reset();
        }
    }
    ln.fg(theme.div_line).ch(']').reset();
}

/// Writes `value`, or the literal text `n/a` in the theme's dim colour when `value` is `None`.
/// Centralises the one rule every panel must follow: an absent measurement is never a zero.
pub fn na_or<T>(ln: &mut LineWriter, theme: &Theme, value: Option<T>, write_some: impl FnOnce(&mut LineWriter, T)) {
    match value {
        Some(v) => write_some(ln, v),
        None => {
            ln.fg(theme.inactive_fg);
            ln.str("n/a");
            ln.reset();
        }
    }
}

/// Maps a `Severity` onto a themed colour: normal text, a bright highlight for a warning, and
/// the hot end of the temperature ramp -- btop's own "this is a danger colour" gradient -- for
/// something actually wrong.
pub fn severity_color(theme: &Theme, sev: Severity) -> Color {
    match sev {
        Severity::Normal => theme.main_fg,
        Severity::Warn => theme.hi_fg,
        Severity::Bad => theme.temp.end,
    }
}

/// Which characters `sparkline` draws with. Mirrors `config.rs`'s `graph_symbol` setting
/// exactly (`"braille" | "block" | "tty"`); `parse` defaults unrecognised input to `Braille`,
/// same as that setting's own default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GraphSymbol {
    #[default]
    Braille,
    Block,
    Tty,
}

impl GraphSymbol {
    pub fn parse(s: &str) -> GraphSymbol {
        match s {
            "block" => GraphSymbol::Block,
            "tty" => GraphSymbol::Tty,
            _ => GraphSymbol::Braille,
        }
    }
}

/// Fixed capacity of one `History` series: `120 * 4` bytes = 480 bytes per series, known at
/// compile time. Generous relative to any realistic panel width so a wide terminal still gets
/// a full graph rather than one perpetually padded with "no data yet" on the left.
pub const HISTORY_CAP: usize = 120;

/// Fixed-capacity ring buffer backing one sparkline series (one NPU core's utilisation, for
/// example). Caller-owned: the main loop keeps one `History` per series, in the same order as
/// the `Sample` slice it tracks, and `push`es it once per refresh. No heap allocation, ever --
/// this is a plain array, so memory per series is fixed at compile time.
#[derive(Debug, Clone, Copy)]
pub struct History {
    buf: [f32; HISTORY_CAP],
    len: usize,
    pos: usize,
}

impl Default for History {
    fn default() -> History {
        History::new()
    }
}

impl History {
    pub const fn new() -> History {
        History { buf: [0.0; HISTORY_CAP], len: 0, pos: 0 }
    }

    /// Records the newest value, overwriting the oldest once the buffer is full.
    pub fn push(&mut self, v: f32) {
        self.buf[self.pos] = v;
        self.pos = (self.pos + 1) % HISTORY_CAP;
        if self.len < HISTORY_CAP {
            self.len += 1;
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Oldest-to-newest iterator over whatever is currently stored (fewer than `HISTORY_CAP`
    /// values until the buffer first wraps).
    pub fn iter(&self) -> impl Iterator<Item = f32> + '_ {
        let start = if self.len < HISTORY_CAP { 0 } else { self.pos };
        self.buf.iter().copied().cycle().skip(start).take(self.len)
    }
}

const BLOCK_LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const TTY_LEVELS: [char; 8] = ['.', ':', '-', '=', '+', '*', '#', '@'];

/// Draws `cells` columns of sparkline for `hist`, scaled against `max` (e.g. `100.0` for a
/// percentage series). Missing history (fewer samples than `cells` needs) pads with blank
/// columns on the left, so the graph visibly "grows in" from the right rather than starting
/// pre-filled with false zeros.
pub fn sparkline(ln: &mut LineWriter, hist: &History, cells: u16, max: f32, color: Color, symbol: GraphSymbol) {
    if cells == 0 {
        return;
    }
    match symbol {
        GraphSymbol::Block => level_sparkline(ln, hist, cells, max, color, &BLOCK_LEVELS),
        GraphSymbol::Tty => level_sparkline(ln, hist, cells, max, color, &TTY_LEVELS),
        GraphSymbol::Braille => braille_sparkline(ln, hist, cells, max, color),
    }
}

fn level_index(v: f32, max: f32) -> usize {
    if max <= 0.0 {
        return 0;
    }
    let frac = (v / max).clamp(0.0, 1.0);
    (frac * 7.0).round().clamp(0.0, 7.0) as usize
}

fn level_sparkline(ln: &mut LineWriter, hist: &History, cells: u16, max: f32, color: Color, table: &[char; 8]) {
    let need = cells as usize;
    let n = hist.len();
    let blanks = need.saturating_sub(n);
    let skip = n.saturating_sub(need);
    ln.fg(color);
    for _ in 0..blanks {
        ln.ch(' ');
    }
    for v in hist.iter().skip(skip) {
        ln.ch(table[level_index(v, max)]);
    }
    ln.reset();
}

// Unicode braille dot bit values (offsets from U+2800), bottom row to top row.
const BRAILLE_LEFT_ROWS: [u32; 4] = [0x40, 0x04, 0x02, 0x01]; // dot7, dot3, dot2, dot1
const BRAILLE_RIGHT_ROWS: [u32; 4] = [0x80, 0x20, 0x10, 0x08]; // dot8, dot6, dot5, dot4

/// 1..=4: how many dot-rows (from the bottom) represent `v`. Never 0 for a real sample -- an
/// entirely blank cell is reserved for "no data yet" (see `braille_sparkline`), so a literal
/// zero reading still lights the floor dot rather than looking identical to missing history.
fn braille_level(v: f32, max: f32) -> u32 {
    if max <= 0.0 {
        return 1;
    }
    let frac = (v / max).clamp(0.0, 1.0);
    1 + (frac * 3.0).round().clamp(0.0, 3.0) as u32
}

fn braille_dot_mask(level: u32, rows: &[u32; 4]) -> u32 {
    rows.iter().take(level.min(4) as usize).fold(0, |m, bit| m | bit)
}

/// Braille packs two data points per terminal column (left dot-column, right dot-column), each
/// with 4 vertical levels -- double the horizontal density of the block/tty ramps at the cost
/// of vertical resolution, which is the entire reason `graph_symbol` offers it as the default.
fn braille_sparkline(ln: &mut LineWriter, hist: &History, cells: u16, max: f32, color: Color) {
    let need_points = cells as usize * 2;
    let n = hist.len();
    let blanks = need_points.saturating_sub(n);
    let skip = n.saturating_sub(need_points);
    let mut points = std::iter::repeat(None::<f32>).take(blanks).chain(hist.iter().skip(skip).map(Some));
    ln.fg(color);
    for _ in 0..cells {
        let left = points.next().flatten();
        let right = points.next().flatten();
        let lm = left.map_or(0, |v| braille_dot_mask(braille_level(v, max), &BRAILLE_LEFT_ROWS));
        let rm = right.map_or(0, |v| braille_dot_mask(braille_level(v, max), &BRAILLE_RIGHT_ROWS));
        let glyph = char::from_u32(0x2800 + (lm | rm)).unwrap_or(' ');
        ln.ch(glyph);
    }
    ln.reset();
}

/// Writes a binary-scaled byte count: `"512B"`, `"83.2KB"`, `"1.4GB"` -- matching `free`/`df`'s
/// 1024-based convention, which is what every other number on these panels is already in.
pub fn write_bytes(ln: &mut LineWriter, bytes: u64) {
    const UNITS: [&str; 6] = ["B", "KB", "MB", "GB", "TB", "PB"];
    let mut v = bytes as f64;
    let mut unit = 0usize;
    while v >= 1024.0 && unit < UNITS.len() - 1 {
        v /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        let _ = write!(ln, "{bytes}{}", UNITS[0]);
    } else {
        let _ = write!(ln, "{v:.1}{}", UNITS[unit]);
    }
}

/// `write_bytes` plus a rate suffix, for network and encoder throughput.
pub fn write_rate(ln: &mut LineWriter, bytes_per_s: u64) {
    write_bytes(ln, bytes_per_s);
    ln.str("/s");
}

/// Writes a coarse duration for the header's uptime: days+hours, or hours+minutes once under a
/// day, or minutes+seconds once under an hour.
pub fn write_duration(ln: &mut LineWriter, secs: u64) {
    let d = secs / 86_400;
    let h = (secs % 86_400) / 3600;
    let m = (secs % 3600) / 60;
    if d > 0 {
        let _ = write!(ln, "{d}d {h}h");
    } else if h > 0 {
        let _ = write!(ln, "{h}h {m}m");
    } else {
        let _ = write!(ln, "{m}m {}s", secs % 60);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain_paint() -> Paint {
        Paint { truecolor: true, rounded: true, bg: Color::None }
    }

    fn strip_ansi(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for c2 in chars.by_ref() {
                    if c2.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn line_writer_never_exceeds_width() {
        let mut buf = String::new();
        let mut ln = LineWriter::new(&mut buf, 10, plain_paint());
        ln.str("this string is far too long for ten columns");
        ln.pad();
        assert_eq!(strip_ansi(&buf).chars().count(), 10);
    }

    #[test]
    fn history_never_exceeds_capacity_and_wraps() {
        let mut h = History::new();
        for i in 0..(HISTORY_CAP * 3) {
            h.push(i as f32);
        }
        assert_eq!(h.len(), HISTORY_CAP);
        let values: Vec<f32> = h.iter().collect();
        assert_eq!(values.len(), HISTORY_CAP);
        // Oldest-to-newest: the last value pushed must be last in iteration order, and the
        // window must be exactly the most recent `HISTORY_CAP` pushes.
        let expected_first = (HISTORY_CAP * 3 - HISTORY_CAP) as f32;
        assert_eq!(values.first().copied(), Some(expected_first));
        assert_eq!(values.last().copied(), Some((HISTORY_CAP * 3 - 1) as f32));
    }

    #[test]
    fn history_below_capacity_reports_exact_len() {
        let mut h = History::new();
        h.push(1.0);
        h.push(2.0);
        h.push(3.0);
        assert_eq!(h.len(), 3);
        assert_eq!(h.iter().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn gauge_none_renders_na_not_zero() {
        let theme = Theme::DEFAULT;
        let mut buf = String::new();
        let mut ln = LineWriter::new(&mut buf, 20, plain_paint());
        gauge(&mut ln, 20, None, theme.cpu, &theme);
        let plain = strip_ansi(&buf);
        assert!(plain.contains("n/a"), "expected n/a in {plain:?}");
        assert!(!plain.contains('█'), "None gauge must not draw a fill: {plain:?}");
    }

    #[test]
    fn na_or_none_writes_na() {
        let theme = Theme::DEFAULT;
        let mut buf = String::new();
        let mut ln = LineWriter::new(&mut buf, 20, plain_paint());
        na_or(&mut ln, &theme, None::<u32>, |ln, v| {
            let _ = write!(ln, "{v}");
        });
        assert_eq!(strip_ansi(&buf), "n/a");
    }

    #[test]
    fn write_bytes_scales() {
        let mut buf = String::new();
        let mut ln = LineWriter::new(&mut buf, 20, plain_paint());
        write_bytes(&mut ln, 1536);
        assert_eq!(strip_ansi(&buf), "1.5KB");
    }
}
