//! The shape of one sample, and the trait a platform implements to produce it.
//!
//! Everything above this module is rendering; everything below it is parsing one machine's
//! peculiar `/proc` files. The split is the point: `ntop` began as a monitor for one Axera
//! SoC in a cat feeder, and the only way a second board (Rockchip's RKNN, Amlogic's NPU,
//! Jetson's `tegrastats`, ...) becomes a contribution rather than a rewrite is if the UI
//! never learns where a number came from.
//!
//! Two rules keep that honest:
//!
//! 1. **Every field is optional, and absent means absent.** A platform that cannot measure
//!    encoder bitrate reports `None`, and the UI draws "n/a" rather than a confident zero. A
//!    monitor that invents numbers is worse than no monitor.
//! 2. **Units are fixed here, not per platform.** Microseconds, bytes, hertz, percent. A
//!    platform converts on the way out; the UI never guesses a scale.

/// One complete reading of the machine, taken at one instant.
#[derive(Debug, Clone, Default)]
pub struct Sample {
    /// Wall-clock seconds since the epoch when this sample was taken.
    pub taken_unix: u64,
    pub host: HostInfo,
    pub cpu: Cpu,
    pub memory: Memory,
    /// The neural accelerator, if this platform has one it can see.
    pub npu: Option<Npu>,
    /// Hardware video encoder channels; empty when the platform has none or cannot read them.
    pub encoder: Vec<EncoderChannel>,
    /// Carved-out media memory (Axera's CMM, Rockchip's CMA, ...) -- the pool that does NOT
    /// appear in `/proc/meminfo`, which is exactly why it deserves its own panel: a device can
    /// look healthy in `free` while the media stack is out of memory.
    pub media_memory: Option<MediaMemory>,
    /// Running processes, already sorted by the active sort key and truncated for display.
    pub processes: Vec<Process>,
    /// Total process count, which is NOT `processes.len()`: the list above is truncated to
    /// what the panel can show, and the header still has to report the real number.
    pub process_count: usize,
    /// Mounted filesystems worth showing.
    pub disks: Vec<Disk>,
    /// Network interfaces, with per-second deltas.
    pub net: Vec<NetInterface>,
    /// Whatever application this build knows how to ask about, already reduced to rows.
    /// `None` when nothing answered.
    pub app: Option<AppStatus>,
}

/// One process. `ntop` replaces btop on these devices, so it carries a process panel too --
/// but deliberately not btop's full column set: on a 91 MB box the only questions that matter
/// are "what is eating the CPU" and "what is holding the RAM", and every extra per-process
/// field is another `/proc/<pid>` file read on every tick.
#[derive(Debug, Clone, Default)]
pub struct Process {
    pub pid: u32,
    /// Not shown as its own column today: the process row's five columns (PID/NAME/STATE/
    /// CPU%/MEM) already fill what a narrow console can spare, with nothing free for a
    /// sixth. Kept for the process **tree** view this panel doesn't have yet -- indenting
    /// children under parents needs parent/child links, and there is no way to recover them
    /// from `/proc` after the fact once this field is gone.
    #[allow(dead_code)]
    pub ppid: u32,
    /// `comm`, the short name. Kernel threads keep their brackets.
    pub name: String,
    /// Full command line where readable; empty for kernel threads.
    pub cmdline: String,
    /// Single state character: `R`, `S`, `D`, `Z`, ...
    pub state: char,
    /// Share of ONE core, so a process saturating two cores reads 200.
    pub cpu_pct: f32,
    pub rss_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Disk {
    pub mount: String,
    pub fs: String,
    pub total_bytes: u64,
    pub used_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct NetInterface {
    pub name: String,
    pub rx_bytes_per_s: u64,
    pub tx_bytes_per_s: u64,
    pub rx_total: u64,
    pub tx_total: u64,
}

#[derive(Debug, Clone, Default)]
pub struct HostInfo {
    pub hostname: String,
    /// Human name for the detected platform backend, e.g. "Axera AX620 family".
    pub platform: String,
    pub kernel: String,
    pub uptime_s: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Cpu {
    /// Busy fraction 0..=100 across all cores, since the previous sample.
    pub busy_pct: f32,
    /// Per-core busy fraction 0..=100, in core order.
    pub per_core_pct: Vec<f32>,
    /// 1/5/15-minute load averages, verbatim from the OS.
    pub load: [f32; 3],
    /// Tasks in uninterruptible sleep right now.
    ///
    /// Carried as its own field because of a real trap: this SoC parks NPU kernel threads in
    /// D state permanently, which pins the load average near 4.8 on a two-core box that is 75%
    /// idle. The UI annotates the load figure with this count so the number stops being
    /// alarming.
    pub uninterruptible: u32,
    pub cores: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Memory {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub cached_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Npu {
    /// Core clock in hertz, `None` if the platform does not expose it.
    pub clock_hz: Option<u64>,
    /// False when the platform's profiling counters are switched off, which is the difference
    /// between "0% because idle" and "0% because nobody is counting" -- the UI must say which.
    pub counters_enabled: bool,
    pub cores: Vec<NpuCore>,
    /// Per-model timing, newest window first. Empty if unavailable.
    pub models: Vec<NpuModel>,
    /// Inference tasks waiting to start across all cores.
    pub queued_tasks: u32,
    /// Tasks completed since boot, across all cores.
    pub completed_tasks: u64,
    /// Per-task drill-down rows, gathered only when `Settings::npu_detail` is on: see
    /// `NpuTask`'s own doc comment for why this one field is opt-in while the rest of `Npu`
    /// is sampled every tick. Empty when the setting is off, or the platform has no per-task
    /// view to offer.
    pub recent_tasks: Vec<NpuTask>,
}

/// One row of a platform's optional per-task NPU drill-down (see `Npu::recent_tasks`): a
/// single inference task observed on a single NPU core. Unlike the rest of `Npu`, these rows
/// come from a read the platform only makes when `Settings::npu_detail` is on -- Axera's
/// `npu/top_detail` alone is 6+ KB of per-task text, big enough that reading it every tick
/// would work against the entire point of a lightweight monitor.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NpuTask {
    pub core: String,
    pub model: String,
    pub task_id: u64,
    /// Task start time, microseconds, on the device's own monotonic clock (matches the
    /// magnitude of the daemon's own uptime accounting -- not wall-clock unix time).
    pub start_time_us: u64,
    pub waiting_us: u64,
    pub running_us: u64,
}

#[derive(Debug, Clone, Default)]
pub struct NpuCore {
    pub name: String,
    pub utilization_pct: f32,
    /// The window the utilisation was measured over, in microseconds.
    pub period_us: u64,
    /// Busy time within that window, microseconds.
    pub busy_us: u64,
}

/// One loaded model's run-time statistics. On a feeder these are the body detector, the face
/// detector and the embedding model, and their separate latencies are the single most useful
/// number here: a body pass costing 9 ms against a face pass costing 0.6 ms is what makes the
/// vision cadence explicable.
#[derive(Debug, Clone, Default)]
pub struct NpuModel {
    pub name: String,
    pub max_us: u64,
    pub avg_us: u64,
    pub min_us: u64,
    /// Inferences observed for this model in the platform's own accounting window, when the
    /// platform's own file exposes a per-model count. `None` on backends whose accounting
    /// only aggregates per core (Axera's `top_sum` does this: see `parse_top_sum`'s doc
    /// comment) rather than guessing one.
    pub runs: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct EncoderChannel {
    pub id: u32,
    /// "h264", "h265", "jpeg", ...
    pub codec: String,
    pub width: u32,
    pub height: u32,
    /// Frames encoded since boot, when the platform counts them.
    pub frames: Option<u64>,
    pub fps: Option<f32>,
    pub bitrate_bps: Option<u64>,
    /// Stream buffer size in bytes, when known.
    pub buffer_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct MediaMemory {
    pub partition: String,
    pub total_bytes: u64,
    pub used_bytes: u64,
    /// Peak usage since boot, when the platform tracks it.
    pub peak_bytes: Option<u64>,
    pub blocks_used: u32,
    /// Largest consumers, biggest first, already aggregated by name.
    pub top_blocks: Vec<(String, u64)>,
}

/// Application-level rows. Deliberately unstructured: this is the one place a build is allowed
/// to be about a specific product, and forcing a schema on it would make every future
/// integration fight the model. Each row is a label, a value, and whether it reads as a
/// problem.
#[derive(Debug, Clone, Default)]
pub struct AppStatus {
    pub title: String,
    pub rows: Vec<AppRow>,
}

#[derive(Debug, Clone)]
pub struct AppRow {
    pub label: String,
    pub value: String,
    pub severity: Severity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Severity {
    #[default]
    Normal,
    Warn,
    Bad,
}

/// One machine's telemetry source.
///
/// Implementations live in `platform::<name>`. `detect` is what makes `ntop` runnable on a
/// board it was not written for: each backend reports whether it recognises the running system,
/// and the first that does wins. A build with no matching backend still runs -- CPU and memory
/// come from portable `/proc` files -- it simply has no accelerator panels to draw.
pub trait Platform {
    /// Human name for this backend, shown in the header.
    fn name(&self) -> &str;
    /// Fill in everything this platform can measure. Called once per refresh; must not block
    /// for longer than a refresh interval, and must never panic on malformed input -- a kernel
    /// changing a `/proc` format between firmware versions is expected, not exceptional.
    fn sample(&mut self, out: &mut Sample);
    /// Enables or disables this platform's optional, more expensive data paths --
    /// `Settings::npu_detail` today. Called once per refresh, before `sample`, so a backend
    /// can decide there whether the extra work `sample` is about to be asked for is worth
    /// doing. Default no-op: most backends (and all of `Sample` besides `Npu::recent_tasks`)
    /// have nothing this applies to, so only a backend with a genuinely opt-in expensive read
    /// needs to override it.
    fn set_npu_detail(&mut self, _enabled: bool) {}
}
