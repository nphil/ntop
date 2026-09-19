//! Colour palettes, parsed from btop's own `.theme` file format.
//!
//! The user's request, relayed twice: ntop looks like btop and *uses btop's own themes*, not a
//! bespoke palette. So this module does not invent a colour scheme -- it parses the file format
//! the 41 community themes already on the target device are written in, verified line-for-line
//! against btop's real `hex_to_color`/`dec_to_color`/`generateColors` (`src/btop_theme.cpp`):
//!
//! - A value is `#RRGGBB` (six hex digits), `#BW` (two hex digits, a single grey byte replicated
//!   to all three channels), or `"R G B"` (three space-separated decimals, each clamped to
//!   0..=255 rather than rejected -- real btop clamps here, so a hand-edited `999` is not a
//!   parse error).
//! - An empty `main_bg` means "paint no background" (a transparent terminal). Real btop also
//!   allows empty `_mid`/`_end` to collapse a three-stop gradient to two or one stops; none of
//!   the 41 measured themes' *required* gradients (`Main`'s own count) do this, so this module
//!   treats an empty `_mid`/`_end` the same as an absent one: fall back to the built-in default
//!   for that one key. Documented here rather than silently guessed.
//! - Two keys are optional across the corpus and fall back within the *same* file rather than
//!   to the built-in default: `graph_text` falls back to that file's own `inactive_fg`, and
//!   `process_start`/`_mid`/`_end` fall back to that file's own `cpu_start`/`_mid`/`_end`.
//! - Any other missing or malformed key -- including a line this parser cannot make sense of at
//!   all -- costs that one key, never the file: it is left at `Theme::DEFAULT`'s value, matching
//!   `config.rs`'s "a bad value costs one key, never the file" convention for the same reason.
//!
//! `Theme::DEFAULT` is not an invented palette either: it is btop's own compiled-in default
//! theme, transcribed from `Default_theme` in the same source file, so a device with no theme
//! files at all still looks like btop.
//!
//! Downsampling to a 256-colour palette happens at *emission* time, not parse time (again
//! matching real btop: `hex_to_color` takes a `t_to_256` bool at the point it writes the escape
//! sequence). A theme is always stored as full 24-bit colour; `truecolor: bool` -- read from
//! `Layout`, ultimately from `Settings::truecolor` -- decides how `Color::write_fg`/`write_bg`
//! spell it out.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// One colour: either nothing (mono theme, or a theme file's explicit "transparent" empty
/// value) or 24-bit RGB. There is no `Indexed` variant because the input format never
/// specifies a palette index directly -- only `write_fg`/`write_bg`'s `truecolor` flag decides
/// whether an `Rgb` gets downsampled on the way out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    None,
    Rgb(u8, u8, u8),
}

impl Color {
    /// Writes the SGR sequence that sets this colour as the foreground, or nothing at all for
    /// `Color::None` -- which is the entire mechanism behind `Theme::MONO` emitting zero
    /// escapes: every field is `None`, so every call here is a no-op.
    pub fn write_fg(self, buf: &mut String, truecolor: bool) {
        self.write(buf, 38, truecolor);
    }

    pub fn write_bg(self, buf: &mut String, truecolor: bool) {
        self.write(buf, 48, truecolor);
    }

    fn write(self, buf: &mut String, base: u8, truecolor: bool) {
        let Color::Rgb(r, g, b) = self else { return };
        if truecolor {
            let _ = write!(buf, "\x1b[{base};2;{r};{g};{b}m");
        } else {
            let _ = write!(buf, "\x1b[{base};5;{}m", to_256(r, g, b));
        }
    }

    /// Linear blend at `t` (0.0..=1.0). Mixed or absent endpoints (mono theme) propagate
    /// `None` rather than guessing a colour.
    fn lerp(a: Color, b: Color, t: f32) -> Color {
        match (a, b) {
            (Color::Rgb(ar, ag, ab), Color::Rgb(br, bg, bb)) => {
                let t = t.clamp(0.0, 1.0);
                let mix = |x: u8, y: u8| {
                    (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8
                };
                Color::Rgb(mix(ar, br), mix(ag, bg), mix(ab, bb))
            }
            _ => Color::None,
        }
    }
}

/// Exact port of btop's `truecolor_to_256`: the upper greyscale ramp (232-255) when all three
/// channels round to the same value on an 11-step downscale, otherwise the 6x6x6 colour cube
/// (16-231).
fn to_256(r: u8, g: u8, b: u8) -> u8 {
    let step = |c: u8| (c as f32 / 11.0).round() as i32;
    let (rs, gs, bs) = (step(r), step(g), step(b));
    if rs == gs && gs == bs {
        (232 + rs) as u8
    } else {
        let cube = |c: u8| (c as f32 / 51.0).round() as i32;
        (cube(r) * 36 + cube(g) * 6 + cube(b) + 16) as u8
    }
}

/// A three-stop colour ramp: btop's `_start`/`_mid`/`_end` convention, used for gauges,
/// sparklines and severity colouring alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gradient {
    pub start: Color,
    pub mid: Color,
    pub end: Color,
}

impl Gradient {
    pub const fn solid(c: Color) -> Gradient {
        Gradient { start: c, mid: c, end: c }
    }

    /// Colour at position `t` (0.0..=1.0): two linear segments, start-to-mid over the first
    /// half and mid-to-end over the second.
    pub fn at(&self, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        if t <= 0.5 {
            Color::lerp(self.start, self.mid, t / 0.5)
        } else {
            Color::lerp(self.mid, self.end, (t - 0.5) / 0.5)
        }
    }
}

/// One colour theme: every value btop's `.theme` format can set that ntop's panels use.
///
/// All-`Copy`, deliberately: a `Theme` is small (23 colours), read many times per frame and
/// written never once rendering starts, so passing it by value or `&` costs nothing and keeps
/// every render call free of theme-related allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Theme {
    pub main_bg: Color,
    pub main_fg: Color,
    pub title: Color,
    pub hi_fg: Color,
    pub selected_bg: Color,
    pub selected_fg: Color,
    pub inactive_fg: Color,
    /// Text drawn over graphs (sparkline scale labels). Optional in 22/41 theme files;
    /// falls back to that file's own `inactive_fg` when absent.
    pub graph_text: Color,
    pub proc_misc: Color,
    pub div_line: Color,
    /// Panel border colours. ntop has more panels than btop's four boxes; the mapping main
    /// draws each panel with is documented on `ui::Layout`, not here -- this module only
    /// carries the four values btop itself defines.
    pub cpu_box: Color,
    pub mem_box: Color,
    pub net_box: Color,
    pub proc_box: Color,
    pub cpu: Gradient,
    pub temp: Gradient,
    pub used: Gradient,
    pub free: Gradient,
    pub cached: Gradient,
    pub available: Gradient,
    pub download: Gradient,
    pub upload: Gradient,
    /// Optional in 25/41 theme files; falls back to that file's own `cpu` gradient when
    /// absent.
    pub process: Gradient,
}

impl Theme {
    /// btop's own compiled-in default theme (`Default_theme` in `btop_theme.cpp`), transcribed
    /// verbatim so a device with no theme files installed still looks like btop.
    pub const DEFAULT: Theme = Theme {
        main_bg: Color::Rgb(0x00, 0x00, 0x00),
        main_fg: Color::Rgb(0xcc, 0xcc, 0xcc),
        title: Color::Rgb(0xee, 0xee, 0xee),
        hi_fg: Color::Rgb(0xb5, 0x40, 0x40),
        selected_bg: Color::Rgb(0x6a, 0x2f, 0x2f),
        selected_fg: Color::Rgb(0xee, 0xee, 0xee),
        inactive_fg: Color::Rgb(0x40, 0x40, 0x40),
        graph_text: Color::Rgb(0x60, 0x60, 0x60),
        proc_misc: Color::Rgb(0x0d, 0xe7, 0x56),
        div_line: Color::Rgb(0x30, 0x30, 0x30),
        cpu_box: Color::Rgb(0x55, 0x6d, 0x59),
        mem_box: Color::Rgb(0x6c, 0x6c, 0x4b),
        net_box: Color::Rgb(0x5c, 0x58, 0x8d),
        proc_box: Color::Rgb(0x80, 0x52, 0x52),
        cpu: Gradient {
            start: Color::Rgb(0x77, 0xca, 0x9b),
            mid: Color::Rgb(0xcb, 0xc0, 0x6c),
            end: Color::Rgb(0xdc, 0x4c, 0x4c),
        },
        temp: Gradient {
            start: Color::Rgb(0x48, 0x97, 0xd4),
            mid: Color::Rgb(0x54, 0x74, 0xe8),
            end: Color::Rgb(0xff, 0x40, 0xb6),
        },
        free: Gradient {
            start: Color::Rgb(0x38, 0x4f, 0x21),
            mid: Color::Rgb(0xb5, 0xe6, 0x85),
            end: Color::Rgb(0xdc, 0xff, 0x85),
        },
        cached: Gradient {
            start: Color::Rgb(0x16, 0x33, 0x50),
            mid: Color::Rgb(0x74, 0xe6, 0xfc),
            end: Color::Rgb(0x26, 0xc5, 0xff),
        },
        available: Gradient {
            start: Color::Rgb(0x4e, 0x3f, 0x0e),
            mid: Color::Rgb(0xff, 0xd7, 0x7a),
            end: Color::Rgb(0xff, 0xb8, 0x14),
        },
        used: Gradient {
            start: Color::Rgb(0x59, 0x2b, 0x26),
            mid: Color::Rgb(0xd9, 0x62, 0x6d),
            end: Color::Rgb(0xff, 0x47, 0x69),
        },
        download: Gradient {
            start: Color::Rgb(0x29, 0x1f, 0x75),
            mid: Color::Rgb(0x4f, 0x43, 0xa3),
            end: Color::Rgb(0xb0, 0xa9, 0xde),
        },
        upload: Gradient {
            start: Color::Rgb(0x62, 0x06, 0x65),
            mid: Color::Rgb(0x7d, 0x41, 0x80),
            end: Color::Rgb(0xdc, 0xaf, 0xde),
        },
        process: Gradient {
            start: Color::Rgb(0x80, 0xd0, 0xa3),
            mid: Color::Rgb(0xdc, 0xd1, 0x79),
            end: Color::Rgb(0xd4, 0x54, 0x54),
        },
    };

    /// Every colour `None`, as a `'static` const so callers that need a `&'static Theme` (e.g.
    /// `ui::pick_theme` falling back with no owned `Theme` in scope) can take a reference to it
    /// directly. The renderer still draws every box, gauge and gradient with this theme
    /// active, but emits zero SGR escapes anywhere -- for `TERM=dumb`, `NO_COLOR`, or a user
    /// who just wants that. Selection and severity remain legible because the panels that
    /// colour-code them (see `ui::widgets`) also fall back to a text marker, not colour alone.
    pub const MONO: Theme = {
        const N: Color = Color::None;
        Theme {
            main_bg: N,
            main_fg: N,
            title: N,
            hi_fg: N,
            selected_bg: N,
            selected_fg: N,
            inactive_fg: N,
            graph_text: N,
            proc_misc: N,
            div_line: N,
            cpu_box: N,
            mem_box: N,
            net_box: N,
            proc_box: N,
            cpu: Gradient::solid(N),
            temp: Gradient::solid(N),
            used: Gradient::solid(N),
            free: Gradient::solid(N),
            cached: Gradient::solid(N),
            available: Gradient::solid(N),
            download: Gradient::solid(N),
            upload: Gradient::solid(N),
            process: Gradient::solid(N),
        }
    };

    /// Looks up a theme this module ships compiled in, by the name a user would type into
    /// `color_theme`. Currently just btop's own convention that the literal name `"Default"`
    /// means "the built-in palette, not a file" (case-insensitively, since a hand-edited config
    /// is not a place to be picky). Everything else is a file, found through `load_dir`.
    pub fn builtin(name: &str) -> Option<&'static Theme> {
        if name.eq_ignore_ascii_case("default") {
            Some(&Theme::DEFAULT)
        } else {
            None
        }
    }

    /// Parses one btop `.theme` file's text into a `Theme`. Pure -- no I/O, so it is what the
    /// tests exercise directly against the three real fixtures in `samples/themes/`.
    pub fn from_btop_str(src: &str) -> Theme {
        let mut t = Theme::DEFAULT;
        let mut graph_text_set = false;
        let mut process_set = false;

        for line in src.lines() {
            let Some((key, raw_value)) = parse_theme_line(line) else { continue };
            let color = match parse_color(raw_value) {
                ParsedColor::Rgb(r, g, b) => Color::Rgb(r, g, b),
                // Real btop's one use of an explicitly empty value: a transparent background.
                ParsedColor::Empty if key == "main_bg" => Color::None,
                // Empty mid/end (a deliberately shortened gradient) and anything unparseable
                // both leave that key untouched -- it keeps whatever `Theme::DEFAULT` gave it,
                // same as if the key were absent from the file entirely.
                ParsedColor::Empty | ParsedColor::Invalid => continue,
            };
            match key {
                "main_bg" => t.main_bg = color,
                "main_fg" => t.main_fg = color,
                "title" => t.title = color,
                "hi_fg" => t.hi_fg = color,
                "selected_bg" => t.selected_bg = color,
                "selected_fg" => t.selected_fg = color,
                "inactive_fg" => t.inactive_fg = color,
                "graph_text" => {
                    t.graph_text = color;
                    graph_text_set = true;
                }
                "proc_misc" => t.proc_misc = color,
                "div_line" => t.div_line = color,
                "cpu_box" => t.cpu_box = color,
                "mem_box" => t.mem_box = color,
                "net_box" => t.net_box = color,
                "proc_box" => t.proc_box = color,
                "cpu_start" => t.cpu.start = color,
                "cpu_mid" => t.cpu.mid = color,
                "cpu_end" => t.cpu.end = color,
                "temp_start" => t.temp.start = color,
                "temp_mid" => t.temp.mid = color,
                "temp_end" => t.temp.end = color,
                "used_start" => t.used.start = color,
                "used_mid" => t.used.mid = color,
                "used_end" => t.used.end = color,
                "free_start" => t.free.start = color,
                "free_mid" => t.free.mid = color,
                "free_end" => t.free.end = color,
                "cached_start" => t.cached.start = color,
                "cached_mid" => t.cached.mid = color,
                "cached_end" => t.cached.end = color,
                "available_start" => t.available.start = color,
                "available_mid" => t.available.mid = color,
                "available_end" => t.available.end = color,
                "download_start" => t.download.start = color,
                "download_mid" => t.download.mid = color,
                "download_end" => t.download.end = color,
                "upload_start" => t.upload.start = color,
                "upload_mid" => t.upload.mid = color,
                "upload_end" => t.upload.end = color,
                "process_start" => {
                    t.process.start = color;
                    process_set = true;
                }
                "process_mid" => {
                    t.process.mid = color;
                    process_set = true;
                }
                "process_end" => {
                    t.process.end = color;
                    process_set = true;
                }
                _ => {} // Unknown key: ignored, not an error.
            }
        }

        if !graph_text_set {
            t.graph_text = t.inactive_fg;
        }
        if !process_set {
            t.process = t.cpu;
        }
        t
    }
}

/// Loads every `*.theme` file directly inside `dir` (not recursive), pairing each with its file
/// stem as the theme's name -- `kanagawa-wave.theme` becomes `("kanagawa-wave", Theme)`. A
/// directory that does not exist, cannot be listed, or contains nothing readable yields an
/// empty list rather than an error: no theme directory is a normal, fully supported
/// configuration (see `Theme::DEFAULT`). Sorted by name for a stable, user-legible order in a
/// theme picker.
pub fn load_dir(dir: &Path) -> Vec<(String, Theme)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else { return out };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("theme") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
        let Ok(content) = fs::read_to_string(&path) else { continue };
        out.push((stem.to_string(), Theme::from_btop_str(&content)));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Splits one `theme[key]=value` line into `(key, value)`, trimming the value but leaving its
/// quoting for `parse_color` to strip -- or `None` for a blank line, a `#` comment, or a line
/// this format cannot make sense of. Never errors, matching `config.rs`'s `parse_line`: a line
/// that is not theme data is simply not theme data, the same way a blank line is not.
fn parse_theme_line(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let rest = line.strip_prefix("theme[")?;
    let close = rest.find(']')?;
    let key = &rest[..close];
    let value = rest[close + 1..].trim_start().strip_prefix('=')?;
    Some((key, value.trim()))
}

enum ParsedColor {
    Rgb(u8, u8, u8),
    /// The value was present and syntactically empty (`""`), which is meaningful input, not
    /// garbage -- see `Theme::from_btop_str`.
    Empty,
    Invalid,
}

/// Parses one colour value in btop's grammar -- verified against `hex_to_color`/`dec_to_color`
/// in `btop_theme.cpp`, not guessed: `#RRGGBB`, `#BW` (two hex digits, one grey byte replicated
/// to all three channels), or three space-separated decimals 0..=255, each *clamped* rather
/// than rejected (real btop clamps in `dec_to_color`). Quotes, if present, are stripped first.
fn parse_color(raw: &str) -> ParsedColor {
    let s = unquote(raw.trim()).trim();
    if s.is_empty() {
        return ParsedColor::Empty;
    }
    if let Some(hex) = s.strip_prefix('#') {
        if !hex.is_ascii() {
            return ParsedColor::Invalid;
        }
        return match hex.len() {
            2 => match u8::from_str_radix(hex, 16) {
                Ok(v) => ParsedColor::Rgb(v, v, v),
                Err(_) => ParsedColor::Invalid,
            },
            6 => {
                let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
                match (byte(0), byte(2), byte(4)) {
                    (Some(r), Some(g), Some(b)) => ParsedColor::Rgb(r, g, b),
                    _ => ParsedColor::Invalid,
                }
            }
            _ => ParsedColor::Invalid,
        };
    }
    let mut parts = s.split_whitespace();
    let (Some(r), Some(g), Some(b), None) = (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return ParsedColor::Invalid;
    };
    match (r.parse::<i32>(), g.parse::<i32>(), b.parse::<i32>()) {
        (Ok(r), Ok(g), Ok(b)) => {
            ParsedColor::Rgb(r.clamp(0, 255) as u8, g.clamp(0, 255) as u8, b.clamp(0, 255) as u8)
        }
        _ => ParsedColor::Invalid,
    }
}

/// Strips one matching pair of surrounding double quotes, if present -- btop always quotes on
/// write, but a hand-edited file might not (`config.rs` makes the identical concession for its
/// own format).
fn unquote(s: &str) -> &str {
    s.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_emits_no_escapes() {
        let t = Theme::MONO;
        let mut buf = String::new();
        t.main_fg.write_fg(&mut buf, true);
        t.cpu.at(0.5).write_fg(&mut buf, false);
        t.selected_bg.write_bg(&mut buf, true);
        assert!(!buf.contains("\x1b["), "mono theme wrote an escape: {buf:?}");
        assert!(buf.is_empty());
    }

    #[test]
    fn default_theme_matches_btop_source() {
        // Spot-check against `Default_theme` in btop_theme.cpp, transcribed independently of
        // the struct literal above (same values, different representation) so a transcription
        // slip in one does not silently match the other.
        assert_eq!(Theme::DEFAULT.main_bg, Color::Rgb(0, 0, 0));
        assert_eq!(Theme::DEFAULT.hi_fg, Color::Rgb(181, 64, 64));
        assert_eq!(Theme::DEFAULT.cpu.end, Color::Rgb(220, 76, 76));
        assert_eq!(Theme::DEFAULT.proc_misc, Color::Rgb(13, 231, 86));
    }

    #[test]
    fn parses_kanagawa_fixture_exact_hex() {
        let src = read_fixture("kanagawa-wave.theme");
        let t = Theme::from_btop_str(&src);
        assert_eq!(t.main_bg, Color::Rgb(0x16, 0x16, 0x1D));
        assert_eq!(t.hi_fg, Color::Rgb(0xC3, 0x40, 0x43));
        assert_eq!(t.cpu.end, Color::Rgb(0xE8, 0x24, 0x24));
        assert_eq!(t.used.start, Color::Rgb(0x65, 0x85, 0x94));
        assert_eq!(t.used.mid, Color::Rgb(0x7E, 0x9C, 0xDB));
        assert_eq!(t.used.end, Color::Rgb(0x7F, 0xB4, 0xCA));
        // kanagawa-wave sets process_* explicitly -- must NOT fall back to cpu_*.
        assert_eq!(t.process.end, Color::Rgb(0xC3, 0x40, 0x43));
        assert_ne!(t.process.end, t.cpu.end);
    }

    #[test]
    fn parses_adwaita_fixture_exact_hex() {
        let src = read_fixture("adwaita.theme");
        let t = Theme::from_btop_str(&src);
        assert_eq!(t.main_bg, Color::Rgb(0xf6, 0xf5, 0xf4));
        assert_eq!(t.selected_bg, Color::Rgb(0x1c, 0x71, 0xd8));
        assert_eq!(t.temp.end, Color::Rgb(0xc0, 0x1c, 0x28));
        // adwaita never sets graph_text or process_* -- must fall back within this theme.
        assert_eq!(t.graph_text, t.inactive_fg);
        assert_eq!(t.process, t.cpu);
    }

    #[test]
    fn parses_everforest_fixture_exact_hex() {
        let src = read_fixture("everforest-dark-hard.theme");
        let t = Theme::from_btop_str(&src);
        assert_eq!(t.main_bg, Color::Rgb(0x27, 0x2e, 0x33));
        assert_eq!(t.selected_fg, Color::Rgb(0xdb, 0xbc, 0x7f));
        // everforest is one of the 19/41 that DOES set graph_text -- must NOT fall back.
        assert_eq!(t.graph_text, Color::Rgb(0xd3, 0xc6, 0xaa));
        assert_ne!(t.graph_text, t.inactive_fg);
        // ...and one of the 16/41 that sets process_* explicitly.
        assert_eq!(t.process.end, Color::Rgb(0xCC, 0x24, 0x1D));
    }

    #[test]
    fn missing_optional_keys_fall_back_within_same_theme() {
        let src = r##"
            theme[main_bg]="#101010"
            theme[main_fg]="#eeeeee"
            theme[inactive_fg]="#333333"
            theme[cpu_start]="#111111"
            theme[cpu_mid]="#222222"
            theme[cpu_end]="#333333"
        "##;
        let t = Theme::from_btop_str(src);
        assert_eq!(t.graph_text, t.inactive_fg);
        assert_eq!(t.graph_text, Color::Rgb(0x33, 0x33, 0x33));
        assert_eq!(t.process, t.cpu);
    }

    #[test]
    fn missing_required_key_falls_back_to_builtin_default() {
        let src = r##"theme[main_fg]="#ffffff""##;
        let t = Theme::from_btop_str(src);
        assert_eq!(t.main_fg, Color::Rgb(0xff, 0xff, 0xff));
        // main_bg was never mentioned -- must be the compiled-in default, not black-from-empty
        // and not garbage.
        assert_eq!(t.main_bg, Theme::DEFAULT.main_bg);
    }

    #[test]
    fn garbage_lines_are_ignored_not_fatal() {
        let src = "\
            not a theme line at all\n\
            theme[incomplete\n\
            theme[main_fg]notanequals\"#ffffff\"\n\
            theme[cpu_start]=\"#zzzzzz\"\n\
            theme[cpu_mid] 0-255 0-255 999-oops\n\
            theme[main_fg]=\"#ffffff\"\n\
        ";
        let t = Theme::from_btop_str(src);
        assert_eq!(t.main_fg, Color::Rgb(0xff, 0xff, 0xff));
        // The malformed cpu_start line must not have panicked and must not have applied.
        assert_eq!(t.cpu.start, Theme::DEFAULT.cpu.start);
    }

    #[test]
    fn empty_main_bg_means_transparent() {
        let src = "theme[main_bg]=\"\"\n";
        let t = Theme::from_btop_str(src);
        assert_eq!(t.main_bg, Color::None);
    }

    #[test]
    fn decimal_triple_is_clamped_not_rejected() {
        let src = "theme[main_fg]=300 -10 128\n";
        let t = Theme::from_btop_str(src);
        assert_eq!(t.main_fg, Color::Rgb(255, 0, 128));
    }

    #[test]
    fn two_hex_digit_is_greyscale() {
        let src = "theme[main_fg]=\"#ff\"\n";
        let t = Theme::from_btop_str(src);
        assert_eq!(t.main_fg, Color::Rgb(255, 255, 255));
    }

    #[test]
    fn load_dir_missing_directory_yields_empty() {
        let themes = load_dir(Path::new("/nonexistent/path/for/ntop/tests"));
        assert!(themes.is_empty());
    }

    fn read_fixture(name: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples/themes").join(name);
        fs::read_to_string(&path).unwrap_or_else(|e| panic!("fixture {name}: {e}"))
    }

}
