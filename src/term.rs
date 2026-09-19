//! Terminal control, without a crate and without FFI.
//!
//! Raw mode is delegated to `stty`, which every target here already ships (busybox on the
//! feeder, coreutils everywhere else). That is a deliberate trade: the alternative is binding
//! `tcsetattr`, which means either the `libc` crate or hand-rolled `extern "C"` declarations
//! plus a hardcoded `termios` layout that differs across libc and architecture. One
//! subprocess at startup and one at exit costs nothing measurable and cannot be wrong about a
//! struct layout.

use std::io::{Read, Write};
use std::process::Command;

/// Restores the terminal no matter how we leave -- normal exit, `?` propagation, or panic.
///
/// This is the whole reason it is a guard type: a monitor that leaves the shell in raw mode
/// with a hidden cursor and the alternate screen still active is a genuinely hostile bug, and
/// it is exactly what happens if cleanup is written as the last statement of `main`.
pub struct Terminal {
    saved: Option<String>,
}

impl Terminal {
    /// Puts the terminal in raw mode on the alternate screen with the cursor hidden.
    /// Failing to save/restore is not fatal: `ntop` still renders, it just cannot capture
    /// single keypresses, so it reports the degradation rather than refusing to run.
    pub fn enter() -> Terminal {
        let saved = Command::new("stty")
            .arg("-g")
            .stdin(std::process::Stdio::inherit())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        if saved.is_some() {
            // -icanon: deliver keys immediately. -echo: do not print them. min 0/time 0: a
            // read never blocks, which is what lets one thread do both input and redraw
            // without a timer or a second thread.
            let _ = Command::new("stty")
                .args(["-icanon", "-echo", "min", "0", "time", "0"])
                .stdin(std::process::Stdio::inherit())
                .status();
        }
        let mut out = std::io::stdout();
        // Alternate screen, hide cursor.
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l");
        let _ = out.flush();
        Terminal { saved }
    }

    /// Whether raw mode is actually in effect, i.e. whether keypresses will arrive.
    pub fn interactive(&self) -> bool {
        self.saved.is_some()
    }

    /// Reads whatever keys are pending, without blocking. Returns the raw bytes; the caller
    /// maps them to actions. Escape sequences arrive as-is (`\x1b[A` for Up, ...).
    pub fn poll_keys(&self, buf: &mut [u8]) -> usize {
        if self.saved.is_none() {
            return 0;
        }
        match std::io::stdin().read(buf) {
            Ok(n) => n,
            Err(_) => 0,
        }
    }
}

impl Drop for Terminal {
    fn drop(&mut self) {
        let mut out = std::io::stdout();
        // Show cursor, leave the alternate screen (which restores the user's scrollback).
        let _ = out.write_all(b"\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
        if let Some(saved) = &self.saved {
            let _ = Command::new("stty")
                .arg(saved)
                .stdin(std::process::Stdio::inherit())
                .status();
        }
    }
}

/// The terminal's size, or a conservative default when it cannot be determined (piped output,
/// a terminal that does not answer). 80x24 is the honest fallback: too small to be pretty,
/// large enough that every panel has a documented drop order to follow.
pub fn size() -> (u16, u16) {
    if let Ok(out) = Command::new("stty")
        .arg("size")
        .stdin(std::process::Stdio::inherit())
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut parts = text.split_whitespace();
            if let (Some(rows), Some(cols)) = (parts.next(), parts.next()) {
                if let (Ok(r), Ok(c)) = (rows.parse::<u16>(), cols.parse::<u16>()) {
                    if r > 0 && c > 0 {
                        return (c, r);
                    }
                }
            }
        }
    }
    (80, 24)
}
