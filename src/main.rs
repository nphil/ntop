//! `ntop` -- a terminal monitor for the parts of a small Linux device that `top` cannot see.
//!
//! On an embedded SoC the interesting load is rarely the CPU. It is the neural accelerator,
//! the hardware video encoder, and the carved-out media-memory pool that never appears in
//! `/proc/meminfo` -- a board can look idle and healthy in `free` while the media stack is out
//! of memory and the NPU is saturated. `ntop` shows those next to the usual CPU, RAM,
//! processes, disks and network, so one screen answers "what is this thing actually doing".
//!
//! ## Shape of the program
//!
//! ```text
//!   platform::detect()  ->  [Box<dyn Platform>]      one per backend that recognises this box
//!            |                       |
//!            |                       v
//!            |                  Sample (model.rs)    fixed units, Option means absent
//!            v                       |
//!        main loop  ------------->  ui::render(&Sample)  ->  one String  ->  stdout
//! ```
//!
//! Nothing above `model.rs` knows which `/proc` file a number came from, which is what makes a
//! second SoC an implementation rather than a rewrite.
//!
//! ## Why it is built the way it is
//!
//! Every design choice here answers the same constraint: the target device has 91 MB of RAM
//! with about 33 MB free, and a monitor that competes with the workload it measures is
//! pointless. So: no external crates, one reused render buffer, no background threads, and the
//! expensive reads (per-task NPU detail, disk sizes) happen on demand or on a slow cadence
//! rather than every tick. btop, the inspiration for the interface, costs 2.5 MB RSS on this
//! same device; beating that is a requirement, not a nicety.

mod config;
mod model;
mod platform;
mod term;
mod ui;

use std::io::Write;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cli = Cli::default();
    if let Err(msg) = cli.parse(&args) {
        eprintln!("ntop: {msg}");
        eprintln!("try `ntop --help`");
        std::process::exit(2);
    }
    if cli.help {
        print_help();
        return;
    }
    if cli.version {
        println!("ntop {VERSION}");
        return;
    }

    let config_path = cli.config.clone().unwrap_or_else(config::default_path);
    let mut settings = config::load(&config_path);
    if let Some(theme) = cli.theme.take() {
        settings.color_theme = theme;
    }
    if let Some(ms) = cli.update_ms {
        settings.update_ms = ms;
    }

    let mut app = App::new(settings, config_path);
    if cli.once {
        // One frame to stdout, no raw mode, no alternate screen: this is the mode that makes
        // ntop usable from a script, a log, or an ssh command with no tty -- exactly how the
        // first useful measurements of this device were taken.
        //
        // Two samples, not one. Everything rate-shaped here (CPU busy, per-process CPU,
        // network throughput) is a delta against the previous reading, so a single sample can
        // only ever print 0% -- which looks like an idle machine rather than like "no
        // measurement yet", and is exactly the sort of confident-but-wrong number this
        // project keeps refusing to emit. A quarter second is long enough to be meaningful
        // and short enough that nobody notices it in a script.
        app.sample();
        std::thread::sleep(Duration::from_millis(250));
        app.sample();
        let (w, h) = term::size();
        app.draw(w, h);
        let mut out = std::io::stdout();
        let _ = out.write_all(app.frame.as_bytes());
        let _ = out.write_all(b"\n");
        return;
    }
    app.run();
}

#[derive(Default)]
struct Cli {
    help: bool,
    version: bool,
    once: bool,
    theme: Option<String>,
    update_ms: Option<i64>,
    config: Option<std::path::PathBuf>,
}

impl Cli {
    fn parse(&mut self, args: &[String]) -> Result<(), String> {
        let mut i = 0;
        while i < args.len() {
            let arg = args[i].as_str();
            let mut value = |i: &mut usize| -> Result<String, String> {
                *i += 1;
                args.get(*i).cloned().ok_or_else(|| format!("{arg} needs a value"))
            };
            match arg {
                "-h" | "--help" => self.help = true,
                "-v" | "--version" => self.version = true,
                "-1" | "--once" => self.once = true,
                "-t" | "--theme" => self.theme = Some(value(&mut i)?),
                "-r" | "--refresh" => {
                    let raw = value(&mut i)?;
                    self.update_ms = Some(raw.parse().map_err(|_| format!("--refresh wants milliseconds, got {raw:?}"))?);
                }
                "-c" | "--config" => self.config = Some(std::path::PathBuf::from(value(&mut i)?)),
                other => return Err(format!("unknown argument {other:?}")),
            }
            i += 1;
        }
        Ok(())
    }
}

fn print_help() {
    println!(
        "\
ntop {VERSION} -- NPU, encoder and media-memory monitor for small Linux devices

USAGE:
    ntop [options]

OPTIONS:
    -t, --theme <name>     theme name (btop .theme files are read from the themes directory)
    -r, --refresh <ms>     refresh interval in milliseconds
    -c, --config <path>    config file (default: $XDG_CONFIG_HOME/ntop/ntop.conf)
    -1, --once             render one frame to stdout and exit (no tty needed)
    -h, --help             this text
    -v, --version          version

KEYS:
    q, Ctrl-C     quit                 Esc, o     options menu
    1 - 9         toggle a panel       +  -       faster / slower refresh
    arrows        move selection       Enter      edit the selected setting
"
    );
}

struct App {
    settings: config::Settings,
    config_path: std::path::PathBuf,
    backends: Vec<Box<dyn model::Platform>>,
    sample: model::Sample,
    frame: String,
    themes: Vec<(String, ui::Theme)>,
    menu: Option<ui::MenuState>,
    proc_view: ui::ProcView,
    history: ui::Histories,
    dirty_config: bool,
}

impl App {
    fn new(settings: config::Settings, config_path: std::path::PathBuf) -> App {
        let themes = ui::load_themes(&config_path);
        App {
            backends: platform::detect(),
            sample: model::Sample::default(),
            // Sized once for a large terminal and then reused for every frame: the render path
            // must not allocate, and a 200x60 frame of escapes fits comfortably here.
            frame: String::with_capacity(64 * 1024),
            themes,
            menu: None,
            proc_view: ui::ProcView::default(),
            history: ui::Histories::default(),
            dirty_config: false,
            settings,
            config_path,
        }
    }

    fn sample(&mut self) {
        self.sample.taken_unix = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        for backend in &mut self.backends {
            // Told once per tick, before the read it gates, so a backend can skip its own
            // expensive path entirely instead of doing the work and discarding the result.
            backend.set_npu_detail(self.settings.npu_detail);
            backend.sample(&mut self.sample);
        }
        ui::sort_processes(&mut self.sample, &self.settings);
        self.history.push(&self.sample);
    }

    fn draw(&mut self, w: u16, h: u16) {
        self.frame.clear();
        let layout = ui::Layout::from_settings(&self.settings);
        // Resolved as a direct field borrow rather than through `self.theme()`: a method
        // borrows ALL of `self`, which collides with `&mut self.frame` in the same call. Field
        // borrows are disjoint, so the compiler can see that the theme and the frame buffer
        // are different things.
        let theme = ui::pick_theme(&self.themes, &self.settings);
        ui::render(&mut self.frame, &self.sample, layout, theme, &self.history, &self.proc_view, w, h);
        if let Some(menu) = &self.menu {
            ui::render_menu(&mut self.frame, &self.settings, menu, theme, w, h);
        }
    }

    fn run(&mut self) {
        let terminal = term::Terminal::enter();
        let mut keys = [0u8; 64];
        let mut out = std::io::stdout();
        loop {
            let started = Instant::now();
            self.sample();
            let (w, h) = term::size();
            self.draw(w, h);
            // Home the cursor and repaint rather than clearing first: clearing produces a
            // visible flash on a slow serial-ish link, which every one of these devices is.
            let _ = out.write_all(b"\x1b[H");
            let _ = out.write_all(self.frame.as_bytes());
            let _ = out.flush();

            let interval = Duration::from_millis(self.settings.update_ms.clamp(100, 10_000) as u64);
            while started.elapsed() < interval {
                let n = terminal.poll_keys(&mut keys);
                if n > 0 && self.handle_keys(&keys[..n]) {
                    if self.dirty_config {
                        let _ = config::save(&self.settings, &self.config_path);
                    }
                    return;
                }
                if n > 0 {
                    break; // redraw immediately so the UI feels responsive
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            if !terminal.interactive() {
                // No tty: one frame is all anyone can see. Do not spin forever repainting.
                return;
            }
        }
    }

    /// Returns true when the program should exit.
    fn handle_keys(&mut self, bytes: &[u8]) -> bool {
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            // Escape sequences: Esc alone opens the menu, Esc [ X is an arrow key.
            if b == 0x1b {
                if bytes.len() > i + 2 && bytes[i + 1] == b'[' {
                    let code = bytes[i + 2];
                    self.arrow(code);
                    i += 3;
                    continue;
                }
                self.toggle_menu();
                i += 1;
                continue;
            }
            match b {
                b'q' | 0x03 => return true, // q, Ctrl-C
                b'o' => self.toggle_menu(),
                b'\r' | b'\n' => {
                    if let Some(menu) = &mut self.menu {
                        menu.editing = !menu.editing;
                    }
                }
                b'+' | b'=' => self.nudge_refresh(-250),
                b'-' | b'_' => self.nudge_refresh(250),
                b'1'..=b'9' => self.toggle_panel((b - b'1') as usize),
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn arrow(&mut self, code: u8) {
        let Some(menu) = &mut self.menu else {
            // Outside the menu the arrows move the process selection.
            match code {
                b'A' => self.proc_view.selected = self.proc_view.selected.saturating_sub(1),
                b'B' => self.proc_view.selected = self.proc_view.selected.saturating_add(1),
                _ => {}
            }
            return;
        };
        let count = config::metadata().len();
        match (code, menu.editing) {
            (b'A', false) => menu.selected = menu.selected.saturating_sub(1),
            (b'B', false) => menu.selected = (menu.selected + 1).min(count.saturating_sub(1)),
            (b'C', true) | (b'D', true) => {
                let forward = code == b'C';
                if let Some(meta) = config::metadata().get(menu.selected) {
                    if ui::step_setting(&mut self.settings, meta, forward) {
                        self.dirty_config = true;
                    }
                }
            }
            _ => {}
        }
    }

    fn toggle_menu(&mut self) {
        self.menu = match self.menu {
            Some(_) => {
                // Closing the menu is the commit point: settings are written once here rather
                // than on every keystroke, so holding an arrow key does not rewrite flash
                // (this device runs on UBIFS) dozens of times.
                if self.dirty_config {
                    let _ = config::save(&self.settings, &self.config_path);
                    self.dirty_config = false;
                }
                None
            }
            None => Some(ui::MenuState::default()),
        };
    }

    fn nudge_refresh(&mut self, delta: i64) {
        let next = (self.settings.update_ms + delta).clamp(100, 10_000);
        if next != self.settings.update_ms {
            self.settings.update_ms = next;
            self.dirty_config = true;
        }
    }

    fn toggle_panel(&mut self, index: usize) {
        if let Some(updated) = ui::toggle_panel(&self.settings.shown_boxes, index) {
            if config::set(&mut self.settings, "shown_boxes", config::Value::Str(updated)).is_ok() {
                self.dirty_config = true;
            }
        }
    }
}
