//! The portable backend: everything `/proc` gives you on any Linux box, no accelerator required.
//!
//! `ntop` replaces `btop` on these devices rather than sitting next to it, so this backend
//! covers what a general-purpose monitor needs: CPU, memory, processes, mounted filesystems,
//! and network interfaces. Every parser here takes `&str` (or, for the two cheap subprocess
//! cases, plain text captured from one) and is unit-tested below without touching a real
//! `/proc` -- `Portable::with_root` points the whole backend at a fixture directory instead.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use crate::model::{Disk, Memory, NetInterface, Platform, Process, Sample};

/// `/proc/<pid>/stat`'s time fields are in clock ticks at this rate. `std` has no portable way
/// to query `sysconf(_SC_CLK_TCK)` without linking `libc`, which this project doesn't do; 100 Hz
/// is the USER_HZ value on effectively every Linux system (x86 and ARM alike), so it's used as a
/// documented constant rather than an FFI call.
const USER_HZ: u64 = 100;

/// `/proc/<pid>/stat`'s `rss` field is a page count, not a byte count. 4 KiB pages are likewise
/// the universal case on the architectures this project targets.
const PAGE_SIZE: u64 = 4096;

/// How often `/proc/mounts` and `df -k` are re-read. `df` is a subprocess spawn, which is far
/// too expensive to pay on every tick for numbers that essentially never change.
const DISK_REFRESH_INTERVAL: Duration = Duration::from_secs(10);

/// The portable `/proc` backend. Holds cross-tick state needed to turn cumulative counters
/// (CPU jiffies, per-process jiffies, network byte counts) into the rates the UI actually wants.
pub struct Portable {
    proc_root: PathBuf,
    prev_at: Option<Instant>,
    prev_cpu: Option<CpuSnapshot>,
    prev_proc_ticks: HashMap<u32, u64>,
    prev_net: HashMap<String, (u64, u64)>,
    disks_cache: Vec<Disk>,
    disks_checked_at: Option<Instant>,
}

impl Portable {
    /// The production constructor: reads from the real `/proc`.
    pub fn new() -> Self {
        Self::with_root("/proc")
    }

    /// Points the backend at `root` instead of `/proc` -- a fixture directory laid out the same
    /// way (flat files like `stat`/`meminfo`/`mounts` plus numeric subdirectories for processes).
    pub fn with_root(root: impl AsRef<Path>) -> Self {
        Self {
            proc_root: root.as_ref().to_path_buf(),
            prev_at: None,
            prev_cpu: None,
            prev_proc_ticks: HashMap::new(),
            prev_net: HashMap::new(),
            disks_cache: Vec::new(),
            disks_checked_at: None,
        }
    }

    fn read(&self, relative: &str) -> Option<String> {
        fs::read_to_string(self.proc_root.join(relative)).ok()
    }

    fn refresh_disks_if_stale(&mut self, now: Instant) {
        if !disks_are_stale(self.disks_checked_at, now, DISK_REFRESH_INTERVAL) {
            return;
        }
        let mounts_text = self.read("mounts").unwrap_or_default();
        let df_text = run_df_k();
        self.disks_cache = build_disks(&mounts_text, &df_text);
        self.disks_checked_at = Some(now);
    }
}

impl Default for Portable {
    fn default() -> Self {
        Self::new()
    }
}

impl Platform for Portable {
    fn name(&self) -> &str {
        "Generic Linux"
    }

    fn sample(&mut self, out: &mut Sample) {
        out.host.platform = self.name().to_string();

        let now = Instant::now();
        let elapsed = self
            .prev_at
            .map(|prev| now.duration_since(prev).as_secs_f64())
            .filter(|secs| *secs > 0.0);

        let (busy_pct, per_core_pct, cores, cpu_snapshot) =
            compute_cpu(&self.read("stat").unwrap_or_default(), self.prev_cpu.take());
        out.cpu.busy_pct = busy_pct;
        out.cpu.per_core_pct = per_core_pct;
        out.cpu.cores = cores;
        self.prev_cpu = Some(cpu_snapshot);

        out.memory = parse_meminfo(&self.read("meminfo").unwrap_or_default());
        out.cpu.load = parse_loadavg(&self.read("loadavg").unwrap_or_default());

        out.host.uptime_s = parse_uptime_s(&self.read("uptime").unwrap_or_default());
        out.host.hostname = parse_hostname(&self.read("sys/kernel/hostname").unwrap_or_default());
        out.host.kernel = parse_kernel_version(&self.read("version").unwrap_or_default());

        // One pass over /proc/<pid> produces both the D-state count and the full process list;
        // scanning it twice would double the single most expensive part of a tick.
        let scan = scan_processes(&self.proc_root, &self.prev_proc_ticks, elapsed);
        out.cpu.uninterruptible = scan.uninterruptible;
        out.process_count = scan.processes.len();
        out.processes = scan.processes;
        self.prev_proc_ticks = scan.ticks;

        self.refresh_disks_if_stale(now);
        out.disks = self.disks_cache.clone();

        let net_list = compute_net(&self.read("net/dev").unwrap_or_default(), &self.prev_net, elapsed);
        self.prev_net = net_list.iter().map(|n| (n.name.clone(), (n.rx_total, n.tx_total))).collect();
        out.net = net_list;

        self.prev_at = Some(now);
    }
}

// ---------------------------------------------------------------------------------------------
// /proc/meminfo, /proc/loadavg, /proc/uptime, hostname, kernel version
// ---------------------------------------------------------------------------------------------

fn parse_meminfo(text: &str) -> Memory {
    let mut mem = Memory::default();
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else { continue };
        let Some(value_str) = rest.trim().split_whitespace().next() else { continue };
        let Ok(kb) = value_str.parse::<u64>() else { continue };
        let bytes = kb.saturating_mul(1024);
        match key.trim() {
            "MemTotal" => mem.total_bytes = bytes,
            "MemAvailable" => mem.available_bytes = bytes,
            "Cached" => mem.cached_bytes = bytes,
            "MemFree" => mem.free_bytes = bytes,
            _ => {}
        }
    }
    mem
}

fn parse_loadavg(text: &str) -> [f32; 3] {
    let mut fields = text.split_whitespace();
    let one = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let five = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let fifteen = fields.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
    [one, five, fifteen]
}

fn parse_uptime_s(text: &str) -> u64 {
    text.split_whitespace()
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .map(|secs| secs as u64)
        .unwrap_or(0)
}

fn parse_hostname(text: &str) -> String {
    text.trim().to_string()
}

fn parse_kernel_version(text: &str) -> String {
    text.lines().next().unwrap_or("").trim().to_string()
}

// ---------------------------------------------------------------------------------------------
// /proc/stat -> Cpu::busy_pct / per_core_pct, as a delta against the previous sample
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct CpuTimes {
    idle: u64,
    total: u64,
}

#[derive(Clone, Default)]
struct CpuSnapshot {
    aggregate: CpuTimes,
    per_core: Vec<CpuTimes>,
}

/// Sums a `/proc/stat` cpu line's numeric fields into a total and an idle figure (`idle +
/// iowait`, the standard definition), tolerating missing or malformed fields by treating them
/// as `0` rather than failing the whole line.
fn sum_cpu_fields<'a>(fields: impl Iterator<Item = &'a str>) -> CpuTimes {
    let mut total = 0u64;
    let mut idle = 0u64;
    for (i, tok) in fields.enumerate() {
        let v: u64 = tok.parse().unwrap_or(0);
        total = total.saturating_add(v);
        if i == 3 || i == 4 {
            idle = idle.saturating_add(v);
        }
    }
    CpuTimes { idle, total }
}

fn busy_ratio(prev: &CpuTimes, cur: &CpuTimes) -> f32 {
    let total_delta = cur.total.saturating_sub(prev.total);
    if total_delta == 0 {
        return 0.0;
    }
    let idle_delta = cur.idle.saturating_sub(prev.idle);
    let busy_delta = total_delta.saturating_sub(idle_delta);
    ((busy_delta as f64 / total_delta as f64) * 100.0) as f32
}

/// Parses `/proc/stat`'s `cpu`/`cpuN` lines and reduces them to busy percentages as a delta
/// against `prev`. `prev == None` -- the first sample after start has no baseline -- reports
/// `0.0` everywhere rather than fabricating a rate.
fn compute_cpu(text: &str, prev: Option<CpuSnapshot>) -> (f32, Vec<f32>, usize, CpuSnapshot) {
    let mut aggregate = CpuTimes::default();
    let mut per_core = Vec::new();

    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(label) = fields.next() else { continue };
        if label == "cpu" {
            aggregate = sum_cpu_fields(fields);
        } else if let Some(rest) = label.strip_prefix("cpu") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                per_core.push(sum_cpu_fields(fields));
            }
        }
    }

    let cores = per_core.len();
    let busy_pct = prev.as_ref().map(|p| busy_ratio(&p.aggregate, &aggregate)).unwrap_or(0.0);
    let per_core_pct = match &prev {
        Some(p) => per_core
            .iter()
            .enumerate()
            .map(|(i, cur)| p.per_core.get(i).map(|prev_c| busy_ratio(prev_c, cur)).unwrap_or(0.0))
            .collect(),
        None => vec![0.0; cores],
    };

    (busy_pct, per_core_pct, cores, CpuSnapshot { aggregate, per_core })
}

// ---------------------------------------------------------------------------------------------
// /proc/<pid> -> Process rows and the D-state count, in one directory walk
// ---------------------------------------------------------------------------------------------

struct StatFields<'a> {
    comm: &'a str,
    state: char,
    ppid: u32,
    utime: u64,
    stime: u64,
    vsize: u64,
    rss_pages: u64,
}

/// Parses one `/proc/<pid>/stat` line. Scans from the FIRST `(` to the LAST `)` to correctly
/// recover `comm` even when it embeds its own parens or spaces -- `kworker/1:2`, and the
/// classic systemd session helper that is genuinely named `(sd-pam)` and so appears in this
/// file as `((sd-pam))`.
fn parse_stat_fields(text: &str) -> Option<StatFields<'_>> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    if close <= open {
        return None;
    }
    let comm = &text[open + 1..close];
    let tokens: Vec<&str> = text[close + 1..].split_whitespace().collect();
    // Indices below are field-number-minus-3: field 3 (state) is tokens[0], field 24 (rss) is
    // tokens[21], and so on -- see proc(5).
    let state = tokens.first()?.chars().next()?;
    let ppid = tokens.get(1).and_then(|s| s.parse().ok())?;
    let utime = tokens.get(11).and_then(|s| s.parse().ok()).unwrap_or(0);
    let stime = tokens.get(12).and_then(|s| s.parse().ok()).unwrap_or(0);
    let vsize = tokens.get(20).and_then(|s| s.parse().ok()).unwrap_or(0);
    let rss_pages = tokens.get(21).and_then(|s| s.parse().ok()).unwrap_or(0);
    Some(StatFields { comm, state, ppid, utime, stime, vsize, rss_pages })
}

/// Joins a NUL-separated `/proc/<pid>/cmdline` into a space-separated command line. Missing or
/// unreadable files, and genuinely empty ones (some processes -- notably `(sd-pam)` -- have an
/// empty `cmdline` despite not being kernel threads), both become `""`.
fn read_cmdline(path: &Path) -> String {
    let Ok(bytes) = fs::read(path) else { return String::new() };
    let text = String::from_utf8_lossy(&bytes);
    let mut result = String::new();
    for part in text.split('\0') {
        if part.is_empty() {
            continue;
        }
        if !result.is_empty() {
            result.push(' ');
        }
        result.push_str(part);
    }
    result
}

struct ProcessScan {
    uninterruptible: u32,
    processes: Vec<Process>,
    ticks: HashMap<u32, u64>,
}

/// Walks every numeric entry directly under `root` exactly once, producing the D-state count and
/// the full, sorted process list from the same reads. `prev_ticks` is this same pid-to-jiffies
/// map from the previous call; `elapsed_secs` is the wall-clock time since then. Evicting a pid
/// that no longer exists happens for free: the returned `ticks` map is built fresh from whatever
/// pids exist right now, and the caller swaps it in wholesale.
fn scan_processes(root: &Path, prev_ticks: &HashMap<u32, u64>, elapsed_secs: Option<f64>) -> ProcessScan {
    let mut scan = ProcessScan { uninterruptible: 0, processes: Vec::new(), ticks: HashMap::new() };
    let Ok(entries) = fs::read_dir(root) else { return scan };

    // One buffer, cleared and reused for every pid: avoids a fresh heap allocation per process
    // per tick for what is otherwise identical, short-lived text.
    let mut stat_buf = String::new();

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = name.parse::<u32>() else { continue };

        stat_buf.clear();
        let Ok(mut stat_file) = fs::File::open(entry.path().join("stat")) else { continue };
        if stat_file.read_to_string(&mut stat_buf).is_err() {
            continue;
        }
        let Some(fields) = parse_stat_fields(&stat_buf) else { continue };

        if fields.state == 'D' {
            scan.uninterruptible += 1;
        }

        let total_ticks = fields.utime.saturating_add(fields.stime);
        scan.ticks.insert(pid, total_ticks);

        let cpu_pct = match (prev_ticks.get(&pid), elapsed_secs) {
            (Some(&prev), Some(secs)) if secs > 0.0 => {
                let delta_ticks = total_ticks.saturating_sub(prev);
                ((delta_ticks as f64 / USER_HZ as f64) / secs * 100.0) as f32
            }
            _ => 0.0,
        };

        // Kernel threads have no user address space, so `vsize == 0` -- already in hand from
        // this same `stat` read, and the cheapest possible signal that reading `cmdline` would
        // be a wasted syscall: it is always empty for them.
        let is_kernel_thread = fields.vsize == 0;
        let name = if is_kernel_thread { format!("[{}]", fields.comm) } else { fields.comm.to_string() };
        let cmdline = if is_kernel_thread { String::new() } else { read_cmdline(&entry.path().join("cmdline")) };

        scan.processes.push(Process {
            pid,
            ppid: fields.ppid,
            name,
            cmdline,
            state: fields.state,
            cpu_pct,
            rss_bytes: fields.rss_pages.saturating_mul(PAGE_SIZE),
        });
    }

    // Default sort key: heaviest CPU consumer first, since "what's eating the CPU" is the
    // question this panel exists to answer. `main` truncates for display and may re-sort in
    // place if it grows an interactive sort toggle; this ordering is just the sane default.
    scan.processes.sort_by(|a, b| {
        b.cpu_pct
            .total_cmp(&a.cpu_pct)
            .then_with(|| b.rss_bytes.cmp(&a.rss_bytes))
            .then_with(|| a.pid.cmp(&b.pid))
    });

    scan
}

// ---------------------------------------------------------------------------------------------
// /proc/mounts + `df -k` -> Disk rows, refreshed on a slow cadence
// ---------------------------------------------------------------------------------------------

fn is_noise_fs(fs: &str) -> bool {
    matches!(fs, "proc" | "sysfs" | "devtmpfs" | "debugfs") || fs.starts_with("cgroup")
}

/// Parses `/proc/mounts` into `mount -> filesystem type`, keeping only the LAST entry for a
/// given mount point -- a later mount shadows an earlier one, e.g. tmpfs mounted over the
/// initial rootfs at `/` -- and dropping the virtual filesystems nobody wants a disk panel for.
fn parse_mounts(text: &str) -> BTreeMap<String, String> {
    let mut mounts = BTreeMap::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(_device), Some(mount), Some(fs)) = (fields.next(), fields.next(), fields.next()) else {
            continue;
        };
        if is_noise_fs(fs) {
            continue;
        }
        mounts.insert(mount.to_string(), fs.to_string());
    }
    mounts
}

/// Parses busybox/coreutils-compatible `df -k` output into `mount -> (total_bytes, used_bytes)`.
fn parse_df_output(text: &str) -> BTreeMap<String, (u64, u64)> {
    let mut sizes = BTreeMap::new();
    for line in text.lines() {
        if line.starts_with("Filesystem") {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 6 {
            continue;
        }
        let (Ok(total_kb), Ok(used_kb)) = (tokens[1].parse::<u64>(), tokens[2].parse::<u64>()) else {
            continue;
        };
        sizes.insert(tokens[5].to_string(), (total_kb.saturating_mul(1024), used_kb.saturating_mul(1024)));
    }
    sizes
}

/// Combines a mount list with `df` sizes into the disks worth showing. Anything `df` didn't
/// report a size for, or reported as zero-sized, is dropped -- on top of the noise filesystems
/// `parse_mounts` already removed.
fn build_disks(mounts_text: &str, df_text: &str) -> Vec<Disk> {
    let sizes = parse_df_output(df_text);
    let mut disks = Vec::new();
    for (mount, fs) in parse_mounts(mounts_text) {
        let Some(&(total_bytes, used_bytes)) = sizes.get(&mount) else { continue };
        if total_bytes == 0 {
            continue;
        }
        disks.push(Disk { mount, fs, total_bytes, used_bytes });
    }
    disks
}

fn run_df_k() -> String {
    match Command::new("df").arg("-k").output() {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout).into_owned(),
        _ => String::new(),
    }
}

fn disks_are_stale(checked_at: Option<Instant>, now: Instant, interval: Duration) -> bool {
    match checked_at {
        Some(last) => now.duration_since(last) >= interval,
        None => true,
    }
}

// ---------------------------------------------------------------------------------------------
// /proc/net/dev -> NetInterface rows, with per-second deltas
// ---------------------------------------------------------------------------------------------

/// Parses `/proc/net/dev` into `(name, rx_total, tx_total)`, skipping the two header lines
/// (neither contains a `:`) and the loopback interface.
fn parse_net_dev(text: &str) -> Vec<(String, u64, u64)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let Some((name, rest)) = line.split_once(':') else { continue };
        let name = name.trim();
        if name.is_empty() || name == "lo" {
            continue;
        }
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        let (Some(rx), Some(tx)) = (
            tokens.first().and_then(|s| s.parse::<u64>().ok()),
            tokens.get(8).and_then(|s| s.parse::<u64>().ok()),
        ) else {
            continue;
        };
        out.push((name.to_string(), rx, tx));
    }
    out
}

/// Turns cumulative `/proc/net/dev` byte counters into per-second rates, as a delta against
/// `prev`. An interface with no prior reading (new, or the first sample after start) reports
/// `0` for the rate rather than a fabricated one.
fn compute_net(text: &str, prev: &HashMap<String, (u64, u64)>, elapsed_secs: Option<f64>) -> Vec<NetInterface> {
    parse_net_dev(text)
        .into_iter()
        .map(|(name, rx_total, tx_total)| {
            let (rx_bytes_per_s, tx_bytes_per_s) = match (prev.get(&name), elapsed_secs) {
                (Some(&(prx, ptx)), Some(secs)) if secs > 0.0 => (
                    (rx_total.saturating_sub(prx) as f64 / secs).round() as u64,
                    (tx_total.saturating_sub(ptx) as f64 / secs).round() as u64,
                ),
                _ => (0, 0),
            };
            NetInterface { name, rx_bytes_per_s, tx_bytes_per_s, rx_total, tx_total }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Real captures. `proc_stat.txt`/`proc_meminfo.txt` live under `samples/axera/` because
    // they were captured from the reference device -- but they are plain, generic Linux `/proc`
    // files, exactly as portable as any other Linux box's, so they double as this backend's
    // real-value fixtures. `proc_load.txt` bundles `/proc/loadavg` (line 1) and `/proc/uptime`
    // (line 2) from the same capture session.
    const MEMINFO: &str = include_str!("../../samples/axera/proc_meminfo.txt");
    const STAT: &str = include_str!("../../samples/axera/proc_stat.txt");
    const LOAD_AND_UPTIME: &str = include_str!("../../samples/axera/proc_load.txt");
    const MOUNTS: &str = include_str!("../../samples/portable/proc_mounts.txt");
    const DF_K: &str = include_str!("../../samples/portable/df_k.txt");
    const NET_DEV_T0: &str = include_str!("../../samples/portable/proc_net_dev_t0.txt");
    const NET_DEV_T1: &str = include_str!("../../samples/portable/proc_net_dev_t1.txt");

    fn loadavg_line() -> &'static str {
        LOAD_AND_UPTIME.lines().next().unwrap()
    }

    fn uptime_line() -> &'static str {
        LOAD_AND_UPTIME.lines().nth(1).unwrap()
    }

    #[test]
    fn name_is_generic_linux() {
        assert_eq!(Portable::new().name(), "Generic Linux");
    }

    #[test]
    fn meminfo_parses_real_values() {
        let mem = parse_meminfo(MEMINFO);
        assert_eq!(mem.total_bytes, 92_924 * 1024);
        assert_eq!(mem.free_bytes, 2_476 * 1024);
        assert_eq!(mem.available_bytes, 34_064 * 1024);
        assert_eq!(mem.cached_bytes, 34_612 * 1024);
    }

    #[test]
    fn meminfo_empty_and_garbage_degrade_to_zero() {
        let mem = parse_meminfo("");
        assert_eq!(mem.total_bytes, 0);
        let mem = parse_meminfo("not a meminfo file\nat all");
        assert_eq!(mem.total_bytes, 0);
    }

    #[test]
    fn loadavg_parses_real_line() {
        let load = parse_loadavg(loadavg_line());
        assert_eq!(load, [5.12, 4.82, 4.83]);
    }

    #[test]
    fn loadavg_garbage_degrades_to_zero() {
        assert_eq!(parse_loadavg(""), [0.0, 0.0, 0.0]);
        assert_eq!(parse_loadavg("not numbers"), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn uptime_parses_real_line_and_matches_daemon_state() {
        // The daemon's own `uptime_s: 14843` in samples/axera/daemon_state.json was captured in
        // the same session as this line, confirming the units line up.
        assert_eq!(parse_uptime_s(uptime_line()), 14843);
    }

    #[test]
    fn uptime_garbage_degrades_to_zero() {
        assert_eq!(parse_uptime_s(""), 0);
        assert_eq!(parse_uptime_s("not-a-number"), 0);
    }

    #[test]
    fn hostname_and_kernel_parse_typical_content() {
        assert_eq!(parse_hostname("catfeeder\n"), "catfeeder");
        assert_eq!(parse_hostname(""), "");
        let version = "Linux version 4.9.170 (build@host) (gcc 8.3.0) #1 SMP PREEMPT\nextra\n";
        assert_eq!(parse_kernel_version(version), "Linux version 4.9.170 (build@host) (gcc 8.3.0) #1 SMP PREEMPT");
        assert_eq!(parse_kernel_version(""), "");
    }

    #[test]
    fn compute_cpu_first_sample_reports_zero_with_real_core_count() {
        let (busy, per_core, cores, _snapshot) = compute_cpu(STAT, None);
        assert_eq!(busy, 0.0);
        assert_eq!(per_core, vec![0.0, 0.0]);
        assert_eq!(cores, 2);
    }

    #[test]
    fn compute_cpu_garbage_degrades_without_panic() {
        let (busy, per_core, cores, _snapshot) = compute_cpu("not a stat file\nat all", None);
        assert_eq!(busy, 0.0);
        assert!(per_core.is_empty());
        assert_eq!(cores, 0);
    }

    #[test]
    fn compute_cpu_reports_delta_percentages_on_second_sample() {
        let sample_a = "cpu  200 0 0 800 0 0 0 0 0 0\ncpu0 100 0 0 400 0 0 0 0 0 0\ncpu1 100 0 0 400 0 0 0 0 0 0\n";
        let sample_b = "cpu  700 0 0 1300 0 0 0 0 0 0\ncpu0 500 0 0 500 0 0 0 0 0 0\ncpu1 200 0 0 800 0 0 0 0 0 0\n";

        let (busy_a, per_core_a, cores_a, snapshot) = compute_cpu(sample_a, None);
        assert_eq!(busy_a, 0.0);
        assert_eq!(per_core_a, vec![0.0, 0.0]);
        assert_eq!(cores_a, 2);

        let (busy_b, per_core_b, cores_b, _snapshot) = compute_cpu(sample_b, Some(snapshot));
        assert_eq!(busy_b, 50.0);
        assert_eq!(per_core_b, vec![80.0, 20.0]);
        assert_eq!(cores_b, 2);
    }

    #[test]
    fn parse_stat_fields_handles_simple_process() {
        let line = "1 (sh) S 0 1 1 0 -1 4194560 100 0 2 0 120 45 0 0 20 0 1 0 500 1863680 350 0 0 0 0 0 0";
        let fields = parse_stat_fields(line).unwrap();
        assert_eq!(fields.comm, "sh");
        assert_eq!(fields.state, 'S');
        assert_eq!(fields.ppid, 0);
        assert_eq!(fields.utime, 120);
        assert_eq!(fields.stime, 45);
        assert_eq!(fields.vsize, 1863680);
        assert_eq!(fields.rss_pages, 350);
    }

    #[test]
    fn parse_stat_fields_handles_comm_with_colon_and_slash() {
        let line = "100 (kworker/1:2) I 2 0 0 0 -1 2129984 0 0 0 0 5 3 0 0 20 0 1 0 50 0 0 0 0 0 0 0 0";
        let fields = parse_stat_fields(line).unwrap();
        assert_eq!(fields.comm, "kworker/1:2");
        assert_eq!(fields.state, 'I');
        assert_eq!(fields.vsize, 0);
    }

    #[test]
    fn parse_stat_fields_handles_the_classic_sd_pam_double_parens() {
        // The real systemd session helper is genuinely named "(sd-pam)", including its own
        // literal parens, so proc(5)'s wrapping parens make this "((sd-pam))" on disk. Only
        // scanning from the LAST ')' recovers the correct comm and state.
        let line = "200 ((sd-pam)) S 150 200 200 0 -1 1077936128 300 0 1 0 200 80 0 0 20 0 1 0 900 22000000 1200 0 0 0 0 0 0";
        let fields = parse_stat_fields(line).unwrap();
        assert_eq!(fields.comm, "(sd-pam)");
        assert_eq!(fields.state, 'S');
        assert_eq!(fields.ppid, 150);
        assert_eq!(fields.utime, 200);
        assert_eq!(fields.stime, 80);
        assert_eq!(fields.vsize, 22000000);
    }

    #[test]
    fn parse_stat_fields_garbage_returns_none_without_panic() {
        assert!(parse_stat_fields("").is_none());
        assert!(parse_stat_fields("no parens here at all").is_none());
        assert!(parse_stat_fields("123 )( backwards parens").is_none());
        assert!(parse_stat_fields("123 (comm) ").is_none()); // no state token after the comm
    }

    #[test]
    fn read_cmdline_joins_nul_separated_args() {
        let dir = std::env::temp_dir().join(format!("ntop-cmdline-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cmdline");
        fs::write(&path, b"/bin/sh\0-c\0/etc/init.d/rcS\0").unwrap();
        assert_eq!(read_cmdline(&path), "/bin/sh -c /etc/init.d/rcS");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_cmdline_missing_or_empty_file_returns_empty_string() {
        let dir = std::env::temp_dir().join(format!("ntop-cmdline-missing-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_cmdline(&dir.join("does-not-exist")), "");
        let empty = dir.join("empty");
        fs::write(&empty, b"").unwrap();
        assert_eq!(read_cmdline(&empty), "");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn scan_processes_one_pass_builds_processes_and_dstate_count() {
        let root = Path::new("samples/portable/proc");
        let mut prev_ticks = HashMap::new();
        prev_ticks.insert(1u32, 145u64); // pid 1 will show 165 now: +20 ticks
        prev_ticks.insert(200u32, 230u64); // pid 200 will show 280 now: +50 ticks
        prev_ticks.insert(100u32, 8u64); // pid 100 will show 8 now: +0 ticks

        let scan = scan_processes(root, &prev_ticks, Some(1.0));

        // "self" (non-numeric) and "42" (numeric name, but a plain file) must both be excluded;
        // only pids 1, 100, 200, 300 remain.
        assert_eq!(scan.processes.len(), 4);
        assert_eq!(scan.uninterruptible, 1); // only pid 300 is in state D

        let by_pid = |pid: u32| scan.processes.iter().find(|p| p.pid == pid).unwrap();

        let sh = by_pid(1);
        assert_eq!(sh.name, "sh");
        assert_eq!(sh.cmdline, "/bin/sh -c /etc/init.d/rcS");
        assert_eq!(sh.state, 'S');
        assert_eq!(sh.cpu_pct, 20.0);
        assert_eq!(sh.rss_bytes, 350 * 4096);

        let kworker = by_pid(100);
        assert_eq!(kworker.name, "[kworker/1:2]");
        // Kernel threads (vsize == 0) must never have cmdline read, even though the fixture's
        // cmdline file for this pid is deliberately non-empty -- reading it would be a bug.
        assert_eq!(kworker.cmdline, "");
        assert_eq!(kworker.cpu_pct, 0.0);

        let sd_pam = by_pid(200);
        assert_eq!(sd_pam.name, "(sd-pam)");
        assert_eq!(sd_pam.cmdline, ""); // genuinely empty on disk, not a kernel thread
        assert_eq!(sd_pam.cpu_pct, 50.0);

        let npu_wait = by_pid(300);
        assert_eq!(npu_wait.name, "[npu_wait]");
        assert_eq!(npu_wait.state, 'D');
        assert_eq!(npu_wait.cpu_pct, 0.0); // no previous tick recorded for this pid

        // Default sort: heaviest CPU first, ties broken by rss then pid.
        let pids: Vec<u32> = scan.processes.iter().map(|p| p.pid).collect();
        assert_eq!(pids, vec![200, 1, 100, 300]);
    }

    #[test]
    fn scan_processes_missing_root_degrades_to_empty_without_panic() {
        let scan = scan_processes(Path::new("samples/portable/does-not-exist"), &HashMap::new(), None);
        assert!(scan.processes.is_empty());
        assert_eq!(scan.uninterruptible, 0);
    }

    #[test]
    fn is_noise_fs_filters_expected_types() {
        assert!(is_noise_fs("proc"));
        assert!(is_noise_fs("sysfs"));
        assert!(is_noise_fs("devtmpfs"));
        assert!(is_noise_fs("debugfs"));
        assert!(is_noise_fs("cgroup"));
        assert!(is_noise_fs("cgroup2"));
        assert!(!is_noise_fs("tmpfs"));
        assert!(!is_noise_fs("ubifs"));
    }

    #[test]
    fn parse_mounts_dedupes_last_wins_and_filters_noise() {
        let mounts = parse_mounts(MOUNTS);
        assert_eq!(mounts.get("/").map(String::as_str), Some("tmpfs")); // tmpfs shadows rootfs
        assert_eq!(mounts.get("/opt").map(String::as_str), Some("ubifs"));
        assert_eq!(mounts.get("/tmp").map(String::as_str), Some("tmpfs"));
        assert!(!mounts.contains_key("/proc"));
        assert!(!mounts.contains_key("/sys"));
        assert!(!mounts.contains_key("/dev"));
        assert!(!mounts.contains_key("/sys/kernel/debug"));
        assert!(!mounts.contains_key("/sys/fs/cgroup"));
        // usbfs isn't a noise fs type, so it survives this stage; build_disks drops it later
        // because `df` never reports a size for it.
        assert_eq!(mounts.get("/proc/bus/usb").map(String::as_str), Some("usbfs"));
    }

    #[test]
    fn parse_df_output_parses_busybox_style_rows() {
        let sizes = parse_df_output(DF_K);
        assert_eq!(sizes.get("/"), Some(&(45_056 * 1024, 18_420 * 1024)));
        assert_eq!(sizes.get("/tmp"), Some(&(8_192 * 1024, 124 * 1024)));
        assert_eq!(sizes.get("/opt"), Some(&(81_920 * 1024, 45_824 * 1024)));
    }

    #[test]
    fn build_disks_combines_real_fixtures() {
        let disks = build_disks(MOUNTS, DF_K);
        assert_eq!(disks.len(), 3); // /proc/bus/usb has no df entry and is dropped
        assert_eq!(disks[0].mount, "/");
        assert_eq!(disks[0].fs, "tmpfs");
        assert_eq!(disks[0].total_bytes, 45_056 * 1024);
        assert_eq!(disks[0].total_bytes / 1024 / 1024, 44);
        assert_eq!(disks[0].used_bytes, 18_420 * 1024);
        assert_eq!(disks[1].mount, "/opt");
        assert_eq!(disks[1].total_bytes / 1024 / 1024, 80);
        assert_eq!(disks[1].fs, "ubifs");
        assert_eq!(disks[2].mount, "/tmp");
    }

    #[test]
    fn build_disks_empty_and_garbage_degrade_to_empty() {
        assert!(build_disks("", "").is_empty());
        assert!(build_disks("garbage", "also garbage").is_empty());
    }

    #[test]
    fn disks_are_stale_respects_interval() {
        let t0 = Instant::now();
        assert!(disks_are_stale(None, t0, Duration::from_secs(10)));
        assert!(!disks_are_stale(Some(t0), t0 + Duration::from_secs(5), Duration::from_secs(10)));
        assert!(disks_are_stale(Some(t0), t0 + Duration::from_secs(11), Duration::from_secs(10)));
        assert!(disks_are_stale(Some(t0), t0 + Duration::from_secs(10), Duration::from_secs(10)));
    }

    #[test]
    fn parse_net_dev_skips_lo_and_headers() {
        let ifaces = parse_net_dev(NET_DEV_T0);
        assert_eq!(ifaces.len(), 1);
        assert_eq!(ifaces[0], ("wlan0".to_string(), 48_213_556, 6_217_345));
    }

    #[test]
    fn parse_net_dev_empty_and_garbage_degrade_to_empty() {
        assert!(parse_net_dev("").is_empty());
        assert!(parse_net_dev("garbage\nnot a net dev file").is_empty());
    }

    #[test]
    fn compute_net_first_sample_reports_zero_rate() {
        let ifaces = compute_net(NET_DEV_T0, &HashMap::new(), None);
        assert_eq!(ifaces.len(), 1);
        assert_eq!(ifaces[0].name, "wlan0");
        assert_eq!(ifaces[0].rx_bytes_per_s, 0);
        assert_eq!(ifaces[0].tx_bytes_per_s, 0);
        assert_eq!(ifaces[0].rx_total, 48_213_556);
        assert_eq!(ifaces[0].tx_total, 6_217_345);
    }

    #[test]
    fn compute_net_reports_delta_after_one_second() {
        let baseline = compute_net(NET_DEV_T0, &HashMap::new(), None);
        let prev: HashMap<String, (u64, u64)> =
            baseline.iter().map(|n| (n.name.clone(), (n.rx_total, n.tx_total))).collect();

        let after = compute_net(NET_DEV_T1, &prev, Some(1.0));
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].rx_bytes_per_s, 102_400);
        assert_eq!(after[0].tx_bytes_per_s, 20_480);
        assert_eq!(after[0].rx_total, 48_315_956);
        assert_eq!(after[0].tx_total, 6_237_825);
    }

    /// End-to-end wiring test: builds a fake `/proc`-shaped directory from real and synthetic
    /// fixtures and drives `Portable` through the `Platform` trait exactly as `main` will. Disk
    /// content isn't asserted here -- `run_df_k` genuinely shells out to the host's real `df`,
    /// which this test doesn't control -- but the call must not panic. Delta-producing paths
    /// (CPU, per-process CPU, network) are covered precisely by the dedicated tests above; this
    /// one only proves the wiring.
    #[test]
    fn portable_sample_end_to_end_against_fake_proc() {
        let root = std::env::temp_dir().join(format!("ntop-portable-e2e-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("sys/kernel")).unwrap();
        fs::create_dir_all(root.join("net")).unwrap();
        fs::create_dir_all(root.join("1")).unwrap();

        fs::write(root.join("stat"), STAT).unwrap();
        fs::write(root.join("meminfo"), MEMINFO).unwrap();
        fs::write(root.join("loadavg"), loadavg_line()).unwrap();
        fs::write(root.join("uptime"), uptime_line()).unwrap();
        fs::write(root.join("version"), "Linux version 4.9.170 (build@host) (gcc 8.3.0) #1 SMP PREEMPT\n").unwrap();
        fs::write(root.join("sys/kernel/hostname"), "catfeeder\n").unwrap();
        fs::write(root.join("mounts"), MOUNTS).unwrap();
        fs::write(root.join("net/dev"), NET_DEV_T0).unwrap();
        fs::write(
            root.join("1/stat"),
            "1 (sh) S 0 1 1 0 -1 4194560 100 0 2 0 120 45 0 0 20 0 1 0 500 1863680 350 0 0 0 0 0 0\n",
        )
        .unwrap();
        fs::write(root.join("1/cmdline"), b"/bin/sh\0".as_slice()).unwrap();

        let mut portable = Portable::with_root(&root);
        let mut sample = Sample::default();
        portable.sample(&mut sample);

        assert_eq!(sample.host.platform, "Generic Linux");
        assert_eq!(sample.host.hostname, "catfeeder");
        assert!(sample.host.kernel.starts_with("Linux version 4.9.170"));
        assert_eq!(sample.host.uptime_s, 14843);
        assert_eq!(sample.memory.total_bytes, 92_924 * 1024);
        assert_eq!(sample.cpu.cores, 2);
        assert_eq!(sample.cpu.busy_pct, 0.0); // first sample, no baseline yet
        assert_eq!(sample.cpu.load, [5.12, 4.82, 4.83]);
        assert_eq!(sample.cpu.uninterruptible, 0);
        assert_eq!(sample.process_count, 1);
        assert_eq!(sample.processes.len(), 1);
        assert_eq!(sample.processes[0].name, "sh");
        assert_eq!(sample.net.len(), 1);
        assert_eq!(sample.net[0].name, "wlan0");
        assert_eq!(sample.net[0].rx_bytes_per_s, 0); // first sample, no baseline yet
        assert!(sample.disks.len() <= usize::MAX); // must not panic; content depends on host `df`

        fs::remove_dir_all(&root).unwrap();
    }
}
