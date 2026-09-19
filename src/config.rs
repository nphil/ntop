//! Settings persistence and metadata, modelled on btop's `btop.conf` so the file and the
//! editing workflow are familiar to anyone coming from btop.
//!
//! The file is line-oriented text: `#` starts a comment, blank lines are skipped, everything
//! else is `key = value`. Strings are double-quoted, bools are btop's own `True`/`False` -- we
//! WRITE that spelling so a file this program produces looks native to someone who knows
//! btop, but READ `true`/`false`/`1`/`0` too, because refusing a hand-edited or hand-ported
//! value over capitalisation would be a needless trap.
//!
//! Two rules keep loading honest:
//!
//! 1. **A bad value costs one key, never the file.** Each key is parsed and validated on its
//!    own; a key that is missing, malformed, out of range, or not a recognised choice is left
//!    at `Settings::default()`'s value for that one field while every other key in the same
//!    file still loads. A monitor that refuses to start because one line of its own config got
//!    mangled is worse than one that starts with a single setting reset.
//! 2. **A key this build does not recognise is kept, not dropped.** `ntop` runs on a fleet of
//!    devices that will not all upgrade at once; if an older build silently deleted a newer
//!    build's settings on the first save, downgrading one device would corrupt state for
//!    everyone who later re-upgrades it. Unrecognised `key = value` lines are stashed verbatim
//!    in `Settings::unknown` and rewritten unchanged.
//!
//! The other half of this module is `metadata()`: a description of every setting -- its key, a
//! menu label, help text, and its `Kind` (bool / bounded int / fixed choice / free text). The
//! settings menu is built by walking that list, not by hardcoding one widget per setting, so
//! adding a setting is a one-place change: add a `Settings` field and its default, add one
//! `SettingMeta`, add one arm each to `get`/`set`. `metadata_covers_every_gettable_setting`
//! below is what catches the day someone forgets the last two.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Persisted user settings. Every field is also reachable by its `key` string through
/// `get`/`set`, which is what lets the settings menu be generated from `metadata()` instead of
/// hand-built.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Space-separated, ordered list of visible panel ids. Exactly btop's `shown_boxes`
    /// mechanism: the way a user hides a panel is by leaving its id out, not a separate flag
    /// per panel. Valid ids are listed in `KNOWN_PANELS`.
    pub shown_boxes: String,
    /// Milliseconds between samples. Kept as `i64`, matching `Value::Int`, so it passes
    /// through `get`/`set` without a cast; the one caller that wants a `Duration` casts once.
    pub update_ms: i64,
    /// Theme name, resolved against the themes directory by the UI. Any string is accepted
    /// here -- config.rs has no way to know what themes exist on disk, so it does not try.
    pub color_theme: String,
    pub theme_background: bool,
    pub truecolor: bool,
    pub rounded_corners: bool,
    pub graph_symbol: String,
    pub proc_sorting: String,
    pub proc_reversed: bool,
    /// CPU% relative to one core (so a process pegging two cores reads 200) rather than to the
    /// whole machine.
    pub proc_per_core: bool,
    /// Show the NPU panel's per-task drill-down (recent inference tasks, per core). Off by
    /// default: unlike the always-on per-model summary table, this needs an extra, much
    /// larger `/proc` read every refresh that the summary view does not.
    pub npu_detail: bool,
    /// Space-separated mount point prefixes to exclude from the disks panel.
    pub disks_filter: String,
    /// Interface to show in the net panel; empty means "whichever is busiest".
    pub net_iface: String,
    pub show_uptime: bool,
    /// `(key, raw value text)` pairs for lines this build's `metadata()` does not list, kept so
    /// a resave does not erase them. Not reachable through `get`/`set` -- it is passthrough
    /// storage, not a setting.
    pub unknown: Vec<(String, String)>,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            shown_boxes: "cpu npu mediamem mem proc".to_string(),
            update_ms: 1500,
            color_theme: "Default".to_string(),
            theme_background: true,
            truecolor: true,
            rounded_corners: true,
            graph_symbol: "braille".to_string(),
            proc_sorting: "cpu".to_string(),
            proc_reversed: false,
            proc_per_core: false,
            npu_detail: false,
            disks_filter: String::new(),
            net_iface: String::new(),
            show_uptime: true,
            unknown: Vec::new(),
        }
    }
}

/// Panel ids `shown_boxes` accepts. Listing an id here says the UI knows how to draw that
/// panel, not that the running platform backend has data for it -- a platform with no NPU
/// still lets a user list `npu` and will simply show nothing there (see `model.rs`'s `Option`
/// convention).
const KNOWN_PANELS: &[&str] = &[
    "cpu", "npu", "encoder", "mediamem", "mem", "disks", "net", "proc", "app",
];
const GRAPH_SYMBOLS: &[&str] = &["braille", "block", "tty"];
const PROC_SORTINGS: &[&str] = &["cpu", "memory", "pid", "name"];

/// One typed setting value, as exchanged with `get`/`set`. There is no `Choice` case here: a
/// choice setting is still just a validated `Str` at the value level, so code that only reads
/// and writes values never needs to branch on `Kind`.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Str(String),
}

/// What shape of input a setting takes, so a menu can render it generically instead of one
/// hardcoded widget per setting.
///
/// Three of these are self-explanatory. The fourth, `Text`, covers the settings the spec calls
/// out as free-form strings (`shown_boxes`, `color_theme`, `disks_filter`, `net_iface`): there
/// is no fixed list to offer, either because the valid set is genuinely open (an interface
/// name, a filter prefix, a theme this file cannot see the themes directory to enumerate) or
/// because it is validated by structure rather than membership (`shown_boxes`, checked
/// token-by-token in `set` against `KNOWN_PANELS`). `Choice` stays reserved for a small,
/// fixed, compile-time-known set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Bool,
    Int { min: i64, max: i64 },
    Choice(&'static [&'static str]),
    Text,
}

/// One setting's menu-facing description. `metadata()` returns the full list; nothing else in
/// this module, and nothing outside it, should hardcode which settings exist.
#[derive(Debug, Clone, Copy)]
pub struct SettingMeta {
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
}

/// Every setting this build knows about, in the order a menu should present them. Adding a
/// setting touches four places, all in this file: a `Settings` field and default, one entry
/// here, and one arm each in `get` and `set`.
pub fn metadata() -> &'static [SettingMeta] {
    const META: &[SettingMeta] = &[
        SettingMeta {
            key: "shown_boxes",
            label: "Shown panels",
            help: "Space-separated, ordered list of visible panels: cpu npu encoder mediamem mem disks net proc app. Order sets layout order; leave an id out to hide it.",
            kind: Kind::Text,
        },
        SettingMeta {
            key: "update_ms",
            label: "Update interval (ms)",
            help: "Milliseconds between samples and redraws.",
            kind: Kind::Int { min: 100, max: 10_000 },
        },
        SettingMeta {
            key: "color_theme",
            label: "Color theme",
            help: "Theme name, looked up in the themes directory. \"Default\" is built in.",
            kind: Kind::Text,
        },
        SettingMeta {
            key: "theme_background",
            label: "Theme background",
            help: "Paint the theme's background color. Turn off for a transparent terminal.",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "truecolor",
            label: "24-bit color",
            help: "Use 24-bit truecolor output. When off, colors are downsampled for terminals that only do 256 colors.",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "rounded_corners",
            label: "Rounded corners",
            help: "Draw box corners rounded instead of square. Purely cosmetic.",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "graph_symbol",
            label: "Graph symbol",
            help: "Characters used to draw graphs. Braille is highest resolution but needs font support; block is coarser but universal; tty is one row tall for real consoles.",
            kind: Kind::Choice(GRAPH_SYMBOLS),
        },
        SettingMeta {
            key: "proc_sorting",
            label: "Process sort key",
            help: "Column the process list is sorted by.",
            kind: Kind::Choice(PROC_SORTINGS),
        },
        SettingMeta {
            key: "proc_reversed",
            label: "Reverse process sort",
            help: "Reverse the process list's sort order.",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "proc_per_core",
            label: "Per-core process %",
            help: "Show each process's CPU share relative to one core instead of the whole machine (so a process pegging two cores can read 200%).",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "npu_detail",
            label: "NPU per-task detail",
            help: "Show the NPU panel's per-task drill-down (recent inference tasks, per core). Off by default: it costs an extra, much larger /proc read every refresh that the always-on per-model summary does not need.",
            kind: Kind::Bool,
        },
        SettingMeta {
            key: "disks_filter",
            label: "Disk filter",
            help: "Space-separated mount point prefixes to hide from the disks panel, e.g. \"/boot /snap\".",
            kind: Kind::Text,
        },
        SettingMeta {
            key: "net_iface",
            label: "Network interface",
            help: "Interface to show in the net panel. Empty shows whichever interface is currently busiest.",
            kind: Kind::Text,
        },
        SettingMeta {
            key: "show_uptime",
            label: "Show uptime",
            help: "Show system uptime in the header.",
            kind: Kind::Bool,
        },
    ];
    META
}

/// Reads one setting by key. `None` only for a key `metadata()` does not list.
pub fn get(s: &Settings, key: &str) -> Option<Value> {
    Some(match key {
        "shown_boxes" => Value::Str(s.shown_boxes.clone()),
        "update_ms" => Value::Int(s.update_ms),
        "color_theme" => Value::Str(s.color_theme.clone()),
        "theme_background" => Value::Bool(s.theme_background),
        "truecolor" => Value::Bool(s.truecolor),
        "rounded_corners" => Value::Bool(s.rounded_corners),
        "graph_symbol" => Value::Str(s.graph_symbol.clone()),
        "proc_sorting" => Value::Str(s.proc_sorting.clone()),
        "proc_reversed" => Value::Bool(s.proc_reversed),
        "proc_per_core" => Value::Bool(s.proc_per_core),
        "npu_detail" => Value::Bool(s.npu_detail),
        "disks_filter" => Value::Str(s.disks_filter.clone()),
        "net_iface" => Value::Str(s.net_iface.clone()),
        "show_uptime" => Value::Bool(s.show_uptime),
        _ => return None,
    })
}

/// Sets one setting by key, validating `v` against that key's `Kind` (and, for `shown_boxes`,
/// against `KNOWN_PANELS` token by token). Rejects rather than panics -- this is reachable from
/// the interactive settings menu, where a bad keystroke is normal input, not a bug.
pub fn set(s: &mut Settings, key: &str, v: Value) -> Result<(), String> {
    match key {
        "shown_boxes" => match v {
            Value::Str(list) => {
                if let Some(bad) = list.split_whitespace().find(|id| !KNOWN_PANELS.contains(id)) {
                    return Err(format!("unknown panel \"{bad}\" in shown_boxes"));
                }
                s.shown_boxes = list;
                Ok(())
            }
            _ => Err("shown_boxes expects a string".to_string()),
        },
        "update_ms" => match v {
            Value::Int(n) if (100..=10_000).contains(&n) => {
                s.update_ms = n;
                Ok(())
            }
            Value::Int(n) => Err(format!("update_ms must be between 100 and 10000, got {n}")),
            _ => Err("update_ms expects an integer".to_string()),
        },
        "color_theme" => set_str(&mut s.color_theme, key, v),
        "theme_background" => set_bool(&mut s.theme_background, key, v),
        "truecolor" => set_bool(&mut s.truecolor, key, v),
        "rounded_corners" => set_bool(&mut s.rounded_corners, key, v),
        "graph_symbol" => set_choice(&mut s.graph_symbol, key, v, GRAPH_SYMBOLS),
        "proc_sorting" => set_choice(&mut s.proc_sorting, key, v, PROC_SORTINGS),
        "proc_reversed" => set_bool(&mut s.proc_reversed, key, v),
        "proc_per_core" => set_bool(&mut s.proc_per_core, key, v),
        "npu_detail" => set_bool(&mut s.npu_detail, key, v),
        "disks_filter" => set_str(&mut s.disks_filter, key, v),
        "net_iface" => set_str(&mut s.net_iface, key, v),
        "show_uptime" => set_bool(&mut s.show_uptime, key, v),
        _ => Err(format!("unknown setting \"{key}\"")),
    }
}

fn set_bool(field: &mut bool, key: &str, v: Value) -> Result<(), String> {
    match v {
        Value::Bool(b) => {
            *field = b;
            Ok(())
        }
        _ => Err(format!("{key} expects a boolean")),
    }
}

fn set_str(field: &mut String, key: &str, v: Value) -> Result<(), String> {
    match v {
        Value::Str(text) => {
            *field = text;
            Ok(())
        }
        _ => Err(format!("{key} expects a string")),
    }
}

fn set_choice(field: &mut String, key: &str, v: Value, allowed: &[&str]) -> Result<(), String> {
    match v {
        Value::Str(text) if allowed.contains(&text.as_str()) => {
            *field = text;
            Ok(())
        }
        Value::Str(text) => Err(format!("{key} must be one of {allowed:?}, got \"{text}\"")),
        _ => Err(format!("{key} expects a string")),
    }
}

/// `$XDG_CONFIG_HOME/ntop/ntop.conf`, falling back to `$HOME/.config/ntop/ntop.conf`.
///
/// On the reference device `$HOME` is a RAMDISK wiped every boot, so the launcher sets
/// `XDG_CONFIG_HOME` to a path on the persistent flash partition before starting `ntop`; this
/// function just honours whichever is actually set, the same precedence every other XDG-aware
/// tool uses. If neither is set, falls back to a relative path instead of panicking -- a
/// monitor should still run, on in-process defaults, in a stripped-down environment.
pub fn default_path() -> PathBuf {
    if let Some(dir) = non_empty_env("XDG_CONFIG_HOME") {
        return PathBuf::from(dir).join("ntop").join("ntop.conf");
    }
    if let Some(home) = non_empty_env("HOME") {
        return PathBuf::from(home).join(".config").join("ntop").join("ntop.conf");
    }
    PathBuf::from(".config/ntop/ntop.conf")
}

fn non_empty_env(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

/// Loads settings from `path`. A missing or unreadable file yields `Settings::default()`
/// outright. An existing file is parsed and validated key by key: a key that is present but
/// invalid (wrong type, out of range, not a known choice or panel id) is left at that one
/// field's default while every other key in the same file still loads normally -- see the
/// module doc comment for why. Keys `metadata()` does not list are preserved in
/// `Settings::unknown` rather than dropped.
pub fn load(path: &Path) -> Settings {
    let mut s = Settings::default();
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return s,
    };
    for line in text.lines() {
        let Some((key, raw)) = parse_line(line) else {
            continue;
        };
        if !apply(&mut s, key, raw) {
            s.unknown.push((key.to_string(), raw.to_string()));
        }
    }
    s
}

/// Splits one line into `(key, raw value)`, or `None` for a blank line, a `#` comment, or a
/// line with no `=`. Never errors -- a line this cannot make sense of is simply not settings
/// data, the same way a blank line is not.
fn parse_line(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let eq = line.find('=')?;
    let key = line[..eq].trim();
    let raw = line[eq + 1..].trim();
    if key.is_empty() {
        return None;
    }
    Some((key, raw))
}

/// Parses `raw` per `key`'s `Kind` and applies it through `set` (so loading and the settings
/// menu enforce exactly one set of rules), unless `key` is unrecognised. Returns whether `key`
/// was recognised at all -- true even when `raw` was garbage and the field was left at its
/// default, since a recognised-but-invalid key is exactly what must NOT be stashed in
/// `unknown` (that would silently resurrect the garbage value on the next save).
fn apply(s: &mut Settings, key: &str, raw: &str) -> bool {
    let Some(meta) = metadata().iter().find(|m| m.key == key) else {
        return false;
    };
    let parsed = match meta.kind {
        Kind::Bool => parse_bool(raw).map(Value::Bool),
        Kind::Int { .. } => parse_int(raw).map(Value::Int),
        Kind::Choice(_) | Kind::Text => Some(Value::Str(unquote(raw).to_string())),
    };
    if let Some(v) = parsed {
        let _ = set(s, key, v);
    }
    true
}

/// Strips one matching pair of surrounding double quotes, if present. btop always quotes
/// strings on write; a hand-edited or corrupt file might not, and refusing to read
/// `color_theme = Default` just because it is missing quotes would be a needless trap.
fn unquote(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"' {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match unquote(raw).trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

fn parse_int(raw: &str) -> Option<i64> {
    unquote(raw).trim().parse::<i64>().ok()
}

/// Writes `s` to `path` in btop.conf's shape: each setting as its help text in a `#` comment
/// followed by `key = value`, then any preserved-but-unrecognised settings at the end.
///
/// The write is atomic: content goes to a temp file beside `path` first, then [`fs::rename`]
/// moves it into place. POSIX rename is a single filesystem operation, so a reader never
/// observes a half-written file the way writing `path` in place could leave behind after a
/// crash mid-write. Creates `path`'s parent directory if missing, since that is the common
/// case on first run.
pub fn save(s: &Settings, path: &Path) -> std::io::Result<()> {
    let mut out = String::new();
    out.push_str("# ntop configuration file -- https://github.com/nphil/ntop\n");
    out.push_str("# Generated by ntop. Hand edits survive a resave, including settings this\n");
    out.push_str("# particular build does not recognise.\n\n");
    for meta in metadata() {
        out.push_str("# ");
        out.push_str(meta.help);
        out.push('\n');
        out.push_str(meta.key);
        out.push_str(" = ");
        let value = get(s, meta.key).expect("metadata() and get() cover the same key set");
        write_value(&mut out, &value);
        out.push_str("\n\n");
    }
    if !s.unknown.is_empty() {
        out.push_str("# Settings from a newer ntop build that this one does not recognise.\n");
        out.push_str("# Left untouched so upgrading and downgrading does not lose them.\n");
        for (k, v) in &s.unknown {
            out.push_str(k);
            out.push_str(" = ");
            out.push_str(v);
            out.push('\n');
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = tmp_path_for(path);
    fs::write(&tmp_path, out.as_bytes())?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Int(n) => out.push_str(&n.to_string()),
        Value::Str(text) => {
            out.push('"');
            out.push_str(text);
            out.push('"');
        }
    }
}

/// A sibling path in the same directory as `path`, so the rename in `save` stays on one
/// filesystem (required for the rename to be atomic). Includes the pid so two processes never
/// race on the same temp file.
fn tmp_path_for(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!(".tmp.{}", std::process::id()));
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A fresh, unique path per test so the test binary's parallel test runner never has two
    /// tests racing on the same file.
    fn temp_config_path() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("ntop-config-test-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir.join("ntop.conf")
    }

    #[test]
    fn round_trip_reproduces_every_field() {
        // Push every field away from its default first -- a round trip that silently kept
        // defaults instead of actually reading the file back could otherwise pass by accident.
        let s = Settings {
            shown_boxes: "npu encoder app".to_string(),
            update_ms: 4321,
            color_theme: "Nord".to_string(),
            theme_background: false,
            truecolor: false,
            rounded_corners: false,
            graph_symbol: "block".to_string(),
            proc_sorting: "memory".to_string(),
            proc_reversed: true,
            proc_per_core: true,
            npu_detail: true,
            disks_filter: "/boot /snap".to_string(),
            net_iface: "eth0".to_string(),
            show_uptime: false,
            unknown: Vec::new(),
        };

        let path = temp_config_path();
        save(&s, &path).expect("save");
        let loaded = load(&path);
        assert_eq!(loaded, s);
    }

    #[test]
    fn parses_real_btop_style_file() {
        let path = temp_config_path();
        fs::write(
            &path,
            "\
#? Config file for ntop, modelled on btop.conf

# Color theme
color_theme = \"Nord\"

# Background and color depth
theme_background = True
truecolor = False

shown_boxes = \"cpu mem proc\"
update_ms = 2000

proc_sorting = \"memory\"
proc_reversed = False

# A setting from some other or future ntop build -- must survive, not error.
vim_keys = True
",
        )
        .expect("write fixture");

        let s = load(&path);
        assert_eq!(s.color_theme, "Nord");
        assert!(s.theme_background);
        assert!(!s.truecolor);
        assert_eq!(s.shown_boxes, "cpu mem proc");
        assert_eq!(s.update_ms, 2000);
        assert_eq!(s.proc_sorting, "memory");
        assert!(!s.proc_reversed);
        assert_eq!(
            s.unknown,
            vec![("vim_keys".to_string(), "True".to_string())]
        );
    }

    #[test]
    fn corrupt_value_falls_back_to_default_without_taking_down_other_keys() {
        let path = temp_config_path();
        fs::write(
            &path,
            "\
update_ms = \"not a number\"
truecolor = banana
graph_symbol = \"hexagon\"
shown_boxes = \"cpu tv\"
color_theme = \"Nord\"
proc_sorting = \"memory\"
",
        )
        .expect("write fixture");

        let s = load(&path);
        let d = Settings::default();
        assert_eq!(s.update_ms, d.update_ms);
        assert_eq!(s.truecolor, d.truecolor);
        assert_eq!(s.graph_symbol, d.graph_symbol);
        assert_eq!(s.shown_boxes, d.shown_boxes);
        // Valid keys in the same file are unaffected by their corrupt neighbours.
        assert_eq!(s.color_theme, "Nord");
        assert_eq!(s.proc_sorting, "memory");
    }

    #[test]
    fn missing_file_yields_defaults() {
        let path = env::temp_dir().join("ntop-config-test-definitely-missing-file.conf");
        let _ = fs::remove_file(&path);
        assert_eq!(load(&path), Settings::default());
    }

    #[test]
    fn set_rejects_invalid_values_without_panicking_or_mutating() {
        let mut s = Settings::default();
        assert!(set(&mut s, "update_ms", Value::Int(50)).is_err(), "below min");
        assert!(set(&mut s, "update_ms", Value::Int(20_000)).is_err(), "above max");
        assert!(
            set(&mut s, "graph_symbol", Value::Str("hexagon".to_string())).is_err(),
            "not a valid choice"
        );
        assert!(
            set(&mut s, "shown_boxes", Value::Str("cpu tv".to_string())).is_err(),
            "tv is not a known panel id"
        );
        assert!(
            set(&mut s, "truecolor", Value::Int(1)).is_err(),
            "wrong value type"
        );
        assert!(
            set(&mut s, "not_a_real_setting", Value::Bool(true)).is_err(),
            "unknown key"
        );
        // None of the rejected calls above may have mutated anything.
        assert_eq!(s, Settings::default());

        // Boundary values, and an explicitly empty shown_boxes, are accepted.
        assert!(set(&mut s, "update_ms", Value::Int(100)).is_ok());
        assert!(set(&mut s, "update_ms", Value::Int(10_000)).is_ok());
        assert!(set(&mut s, "shown_boxes", Value::Str(String::new())).is_ok());
    }

    #[test]
    fn metadata_covers_every_gettable_setting() {
        let s = Settings::default();
        for m in metadata() {
            assert!(get(&s, m.key).is_some(), "metadata key \"{}\" has no get() arm", m.key);
        }
    }
}
