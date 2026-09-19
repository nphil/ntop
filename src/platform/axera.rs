//! The Axera backend: NPU utilisation, per-model inference latency, hardware video encoder
//! channels, and the CMM media-memory pool, all read from `/proc/ax_proc` and its `npu`
//! subdirectory.
//!
//! Every parser here takes `&str` and is unit-tested below against the real captures under
//! `samples/axera/`. Nothing panics on malformed input: a value that doesn't parse becomes
//! `0`, `None`, or an empty collection, matching the "absent means absent" rule in `model.rs`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::model::{EncoderChannel, MediaMemory, Npu, NpuCore, NpuModel, NpuTask, Platform, Sample};

/// The Axera NPU / encoder / media-memory backend.
pub struct Axera {
    root: PathBuf,
    /// Mirrors `Settings::npu_detail`, set once per tick by `Platform::set_npu_detail` before
    /// `sample` runs -- whether `sample` should also do the extra `npu/top_detail` read.
    /// Starts `false`, so a freshly constructed backend never does that read before anything
    /// has told it to.
    detail_enabled: bool,
}

impl Axera {
    /// `root` is `/proc/ax_proc` on the reference device; tests point it at a directory laid out
    /// the same way (an `npu/` subdirectory alongside top-level `mem_cmm_info` and `venc`).
    ///
    /// Constructing this also switches the kernel's NPU utilisation counters ON
    /// (`npu/enable`), which is the one side effect in this whole backend and is deliberate:
    /// the flag reads 0 after every boot, and with it off `npu/top` returns the single line
    /// `nputop info is not enabled!` -- so a monitor whose entire pitch is NPU visibility
    /// would open showing nothing, forever, on a fresh device. The counters are a sampling
    /// window the driver maintains; leaving them on costs a timer, not inference throughput.
    ///
    /// Failure is ignored on purpose: a read-only `/proc`, a non-root user, or a kernel
    /// without the knob all just mean the NPU panel honestly reports "profiler disabled"
    /// instead of `ntop` refusing to start.
    pub fn new(root: impl AsRef<Path>) -> Self {
        let backend = Self { root: root.as_ref().to_path_buf(), detail_enabled: false };
        // The trailing newline is not cosmetic: this driver rejects a write without one.
        // Measured on the device -- `echo 1 > npu/enable` works, `printf 1 > npu/enable`
        // fails, and so did this line until it stopped writing a bare "1".
        let _ = fs::write(backend.root.join("npu/enable"), b"1\n");
        backend
    }

    /// Whether `root` looks like an Axera `/proc/ax_proc`: it has an `npu` subdirectory. Cheap
    /// enough to call once at startup; never called per-tick.
    pub fn is_present(root: &Path) -> bool {
        root.join("npu").is_dir()
    }

    fn read(&self, relative: &str) -> Option<String> {
        fs::read_to_string(self.root.join(relative)).ok()
    }

    /// Per-task NPU rows for the drill-down view. Reads `npu/top_detail`, which is large
    /// enough (6+ KB of per-task rows) that `sample` only calls this when `set_npu_detail` has
    /// told this backend `Settings::npu_detail` is actually on.
    pub fn task_detail(&self) -> Vec<NpuTask> {
        match self.read("npu/top_detail") {
            Some(text) => parse_task_detail(&text),
            None => Vec::new(),
        }
    }
}

impl Platform for Axera {
    fn name(&self) -> &str {
        "Axera"
    }

    /// Mirrors `Settings::npu_detail` into `detail_enabled`, so the next `sample` call knows
    /// whether to do the extra `npu/top_detail` read.
    fn set_npu_detail(&mut self, enabled: bool) {
        self.detail_enabled = enabled;
    }

    fn sample(&mut self, out: &mut Sample) {
        out.host.platform = self.name().to_string();

        let enable_bit = self.read("npu/enable").map(|s| parse_enable(&s)).unwrap_or(false);
        let clock_hz = self.read("npu/clk").and_then(|s| parse_clock_hz(&s));
        let default_period_us = self
            .read("npu/top_period_ms")
            .and_then(|s| parse_period_ms(&s))
            .map(|ms| ms.saturating_mul(1000));

        let top_text = self.read("npu/top").unwrap_or_default();
        let (top_enabled, cores) = parse_top(&top_text, default_period_us);

        let sum_text = self.read("npu/top_sum").unwrap_or_default();
        let (queued_tasks, completed_tasks, models) = parse_top_sum(&sum_text);

        // The one opt-in expensive read in this backend: `npu/top_detail` is 6+ KB of
        // per-task text against a few hundred bytes for everything else `sample` reads, so it
        // only happens when `set_npu_detail` has told this backend the drill-down is actually
        // being shown.
        let recent_tasks = if self.detail_enabled { self.task_detail() } else { Vec::new() };

        // Both the control file and the live counters must agree the profiler is on. Either one
        // saying "off" (including "file unreadable", which defaults to `false`) means the UI
        // should show "not enabled", never a confident zero.
        out.npu = Some(Npu {
            clock_hz,
            counters_enabled: enable_bit && top_enabled,
            cores,
            models,
            queued_tasks,
            completed_tasks,
            recent_tasks,
        });

        out.media_memory = self.read("mem_cmm_info").and_then(|s| parse_media_memory(&s));
        out.encoder = self.read("venc").map(|s| parse_encoder_channels(&s)).unwrap_or_default();
    }
}

// -------------------------------------------------------------------------------------------
// npu/enable, npu/clk, npu/top_period_ms
// -------------------------------------------------------------------------------------------

fn parse_enable(text: &str) -> bool {
    text.trim() == "1"
}

/// Parses a clock figure like `594M` (hertz, optionally suffixed `K`/`M`/`G`) into hertz.
fn parse_clock_hz(text: &str) -> Option<u64> {
    let s = text.trim();
    if s.is_empty() {
        return None;
    }
    let (digits, multiplier) = if let Some(rest) = s.strip_suffix(['M', 'm']) {
        (rest, 1_000_000.0)
    } else if let Some(rest) = s.strip_suffix(['G', 'g']) {
        (rest, 1_000_000_000.0)
    } else if let Some(rest) = s.strip_suffix(['K', 'k']) {
        (rest, 1_000.0)
    } else {
        (s, 1.0)
    };
    digits.trim().parse::<f64>().ok().map(|v| (v * multiplier).round() as u64)
}

/// Parses `1000 ms` into whole milliseconds. Used as a fallback for `NpuCore::period_us` when a
/// `npu/top` stanza omits its own `period:` line.
fn parse_period_ms(text: &str) -> Option<u64> {
    text.split_whitespace().next()?.parse().ok()
}

// -------------------------------------------------------------------------------------------
// npu/top -> NpuCore rows
// -------------------------------------------------------------------------------------------

/// Parses `npu/top`. Returns `(counters_enabled, cores)`.
///
/// The real disabled state is the single line `nputop info is not enabled!`, which this treats
/// identically to "no `core:` stanza was found at all": whenever zero cores are recovered from
/// the text, the profiler is reported as off rather than as a genuine zero-core reading, since a
/// device with an NPU always has at least one core.
fn parse_top(text: &str, default_period_us: Option<u64>) -> (bool, Vec<NpuCore>) {
    #[derive(Default)]
    struct Stanza {
        name: Option<String>,
        busy_us: Option<u64>,
        period_us: Option<u64>,
        utilization_pct: Option<f32>,
    }

    let mut cores = Vec::new();
    let mut current = Stanza::default();

    let flush = |stanza: Stanza, cores: &mut Vec<NpuCore>| {
        if let Some(name) = stanza.name {
            cores.push(NpuCore {
                name,
                utilization_pct: stanza.utilization_pct.unwrap_or(0.0),
                period_us: stanza.period_us.or(default_period_us).unwrap_or(0),
                busy_us: stanza.busy_us.unwrap_or(0),
            });
        }
    };

    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("core:") {
            flush(std::mem::take(&mut current), &mut cores);
            current.name = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("time:") {
            current.busy_us = rest.trim().parse().ok();
        } else if let Some(rest) = line.strip_prefix("period:") {
            current.period_us = rest.trim().parse().ok();
        } else if let Some(rest) = line.strip_prefix("utilization:") {
            current.utilization_pct = rest.trim().trim_end_matches('%').trim().parse().ok();
        }
    }
    flush(current, &mut cores);

    let enabled = !cores.is_empty();
    (enabled, cores)
}

// -------------------------------------------------------------------------------------------
// npu/top_sum -> queued/completed task counts, and per-model timing
// -------------------------------------------------------------------------------------------

/// Finds `key` as a standalone token in `tokens` and returns the digits of the value that
/// follows it, skipping a lone `:` separator token if present. Tolerates trailing punctuation
/// glued to the number (`535]`, `8657] us`) by keeping only ASCII digits.
fn token_after(tokens: &[&str], key: &str) -> Option<u64> {
    let pos = tokens.iter().position(|&t| t == key)?;
    let mut idx = pos + 1;
    if tokens.get(idx) == Some(&":") {
        idx += 1;
    }
    let raw = tokens.get(idx)?;
    let digits: String = raw.chars().filter(char::is_ascii_digit).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

/// Extracts the handle name from a `[model_handle : subgraph_npu_0_b1/0` line.
fn extract_model_handle(trimmed: &str) -> Option<String> {
    let rest = trimmed.strip_prefix('[')?;
    let rest = rest.trim_start().strip_prefix("model_handle")?;
    let rest = rest.trim_start().strip_prefix(':')?;
    Some(rest.trim().to_string())
}

/// Parses `npu/top_sum`. Returns `(queued_tasks, completed_tasks, models)`.
///
/// `queued_tasks`/`completed_tasks` sum every `buffered`/`runned` figure in section 1, across
/// both cores and both the `model` and `cv` rows. `models` comes from section 2's per-handle
/// max/avg/min block. The device does not expose a per-handle run count anywhere in this file
/// (section 1's `runned` figures are aggregated per core, not per handle), so `NpuModel::runs`
/// stays `None` here rather than guessing -- see `model.rs`'s "absent means absent" rule.
fn parse_top_sum(text: &str) -> (u32, u64, Vec<NpuModel>) {
    let mut queued: u64 = 0;
    let mut completed: u64 = 0;
    for line in text.lines() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if let Some(v) = token_after(&tokens, "buffered") {
            queued += v;
        }
        if let Some(v) = token_after(&tokens, "runned") {
            completed += v;
        }
    }

    let mut models = Vec::new();
    let mut pending_name: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(name) = extract_model_handle(trimmed) {
            pending_name = Some(name);
            continue;
        }
        if let Some(name) = pending_name.take() {
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            models.push(NpuModel {
                name,
                max_us: token_after(&tokens, "max").unwrap_or(0),
                avg_us: token_after(&tokens, "avg").unwrap_or(0),
                min_us: token_after(&tokens, "min").unwrap_or(0),
                runs: None,
            });
        }
    }

    (queued.min(u64::from(u32::MAX)) as u32, completed, models)
}

// -------------------------------------------------------------------------------------------
// mem_cmm_info -> MediaMemory
// -------------------------------------------------------------------------------------------

/// Returns the text strictly between `open_marker` (which must end in `(`) and its matching
/// close paren, correctly skipping nested parens -- needed because `nbytes(...)` contains
/// nested groups like `92909568B(90732KB,88MB)`.
fn extract_group<'a>(s: &'a str, open_marker: &str) -> Option<&'a str> {
    let start = s.find(open_marker)? + open_marker.len();
    let bytes = s.as_bytes();
    let mut depth: i32 = 1;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Returns the run of ASCII digits immediately following `key`, e.g. `uint_after("Cur=91,
/// ...", "Cur=")` is `Some(91)`. Naturally stops at a unit suffix like `B` or `KB`.
fn uint_after(s: &str, key: &str) -> Option<u64> {
    let idx = s.find(key)?;
    let rest = &s[idx + key.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

/// Returns the content of a `key"..."` quoted value, e.g. `quoted_after(line, "name=")` for
/// `name="comm_pool_0 "` is `Some("comm_pool_0 ")` -- including any embedded whitespace, since
/// these are opaque device-assigned identifiers.
fn quoted_after<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let idx = s.find(key)?;
    let rest = &s[idx + key.len()..];
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Parses `mem_cmm_info`. `None` when even the partition header can't be found (empty file,
/// garbage, or a firmware format this doesn't recognise); a partial match still yields `Some`
/// with best-effort zeros for whichever figures the corruption swallowed.
fn parse_media_memory(text: &str) -> Option<MediaMemory> {
    let partition_line = text.lines().find(|l| l.contains("+---PARTITION"))?;
    let partition = quoted_after(partition_line, "NAME=").unwrap_or_default().to_string();
    let total_bytes = uint_after(partition_line, "Size=")?.saturating_mul(1024);

    let (used_bytes, peak_bytes, blocks_used) = match text.lines().find(|l| l.contains("nbytes(")) {
        Some(nbytes_line) => {
            let nblock_group = extract_group(nbytes_line, "nBlock(");
            let nbytes_group = extract_group(nbytes_line, "nbytes(");
            let used = nbytes_group.and_then(|g| uint_after(g, "Cur=")).unwrap_or(0);
            let peak = nbytes_group.and_then(|g| uint_after(g, "Max="));
            let blocks = nblock_group.and_then(|g| uint_after(g, "Cur=")).unwrap_or(0) as u32;
            (used, peak, blocks)
        }
        None => (0, None, 0),
    };

    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("|-Block:") {
            continue;
        }
        let (Some(name), Some(length_kb)) = (quoted_after(line, "name="), uint_after(line, "length=")) else {
            continue;
        };
        *totals.entry(name.to_string()).or_insert(0) += length_kb.saturating_mul(1024);
    }
    let mut top_blocks: Vec<(String, u64)> = totals.into_iter().collect();
    top_blocks.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_blocks.truncate(8);

    Some(MediaMemory {
        partition,
        total_bytes,
        used_bytes,
        peak_bytes,
        blocks_used,
        top_blocks,
    })
}

// -------------------------------------------------------------------------------------------
// venc -> EncoderChannel rows
// -------------------------------------------------------------------------------------------

/// Finds the first table introduced by a line containing `banner`, then collects its header
/// tokens and every following whitespace-split data row up to the next blank line or `---`
/// banner.
fn parse_table<'a>(text: &'a str, banner: &str) -> Option<(Vec<&'a str>, Vec<Vec<&'a str>>)> {
    let mut lines = text.lines();
    for line in lines.by_ref() {
        if line.contains(banner) {
            break;
        }
    }
    let header_line = lines.find(|l| !l.trim().is_empty())?;
    let header: Vec<&str> = header_line.split_whitespace().collect();

    let mut rows = Vec::new();
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("--------") {
            break;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if !tokens.is_empty() {
            rows.push(tokens);
        }
    }
    Some((header, rows))
}

/// Looks up `name` in `row` by matching its position in `header`.
fn column<'a>(header: &[&str], row: &[&'a str], name: &str) -> Option<&'a str> {
    let idx = header.iter().position(|&h| h == name)?;
    row.get(idx).copied()
}

/// Parses `venc`'s channel attribute and status tables into `EncoderChannel` rows. `frames`,
/// `fps`, and `bitrate_bps` come directly from the device's own `VENC STATUS 2` counters when
/// that table and a matching channel id are present; otherwise they stay `None` rather than
/// being estimated from a single sample.
fn parse_encoder_channels(text: &str) -> Vec<EncoderChannel> {
    let Some((attr_header, attr_rows)) = parse_table(text, "VENC CHN ATTR 1") else {
        return Vec::new();
    };
    let status = parse_table(text, "VENC STATUS 2");

    let mut channels = Vec::new();
    for row in &attr_rows {
        let Some(id) = column(&attr_header, row, "ID").and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let codec = column(&attr_header, row, "Type").unwrap_or("").to_string();
        let width = column(&attr_header, row, "wSrc").and_then(|s| s.parse().ok()).unwrap_or(0);
        let height = column(&attr_header, row, "hSrc").and_then(|s| s.parse().ok()).unwrap_or(0);
        let buffer_bytes = column(&attr_header, row, "StrmBufSize(KB)")
            .and_then(|s| s.parse::<u64>().ok())
            .map(|kb| kb * 1024);

        let mut frames = None;
        let mut fps = None;
        let mut bitrate_bps = None;
        if let Some((status_header, status_rows)) = &status {
            let matching = status_rows.iter().find(|r| {
                column(status_header, r, "ID").and_then(|s| s.parse::<u32>().ok()) == Some(id)
            });
            if let Some(srow) = matching {
                frames = column(status_header, srow, "FrmEnc").and_then(|s| s.parse().ok());
                fps = column(status_header, srow, "OutFps").and_then(|s| s.parse().ok());
                bitrate_bps = column(status_header, srow, "RealBr")
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|kbps| (kbps * 1000.0).round() as u64);
            }
        }

        channels.push(EncoderChannel {
            id,
            codec,
            width,
            height,
            frames,
            fps,
            bitrate_bps,
            buffer_bytes,
        });
    }
    channels
}

// -------------------------------------------------------------------------------------------
// npu/top_detail -> NpuTask rows (drill-down only)
// -------------------------------------------------------------------------------------------

fn parse_task_detail(text: &str) -> Vec<NpuTask> {
    let mut tasks = Vec::new();
    let mut current_core = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("npu core") {
            if let Some(colon) = rest.find(':') {
                let after_colon = &rest[colon + 1..];
                let name = after_colon.split('\t').next().unwrap_or("").trim();
                current_core = name.to_string();
            }
            continue;
        }

        let mut fields = trimmed.split_whitespace();
        let task_id = fields.next().and_then(|s| s.parse::<u64>().ok());
        let start_time_us = fields.next().and_then(|s| s.parse::<u64>().ok());
        let waiting_us = fields.next().and_then(|s| s.parse::<u64>().ok());
        let running_us = fields.next().and_then(|s| s.parse::<u64>().ok());
        let model = fields.next();

        if let (Some(task_id), Some(start_time_us), Some(waiting_us), Some(running_us), Some(model)) =
            (task_id, start_time_us, waiting_us, running_us, model)
        {
            tasks.push(NpuTask {
                core: current_core.clone(),
                model: model.to_string(),
                task_id,
                start_time_us,
                waiting_us,
                running_us,
            });
        }
    }
    tasks
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLK: &str = include_str!("../../samples/axera/ax_npu_clk.txt");
    const ENABLE: &str = include_str!("../../samples/axera/ax_npu_enable.txt");
    const PERIOD_MS: &str = include_str!("../../samples/axera/ax_npu_top_period_ms.txt");
    const TOP: &str = include_str!("../../samples/axera/ax_npu_top.txt");
    const TOP_SUM: &str = include_str!("../../samples/axera/ax_npu_top_sum.txt");
    const TOP_DETAIL: &str = include_str!("../../samples/axera/ax_npu_top_detail.txt");
    const MEM_CMM_INFO: &str = include_str!("../../samples/axera/ax_mem_cmm_info.txt");
    const VENC: &str = include_str!("../../samples/axera/ax_venc.txt");
    const EMPTY_FIXTURE: &str = include_str!("../../samples/axera/ax_isp.txt");

    #[test]
    fn clock_parses_594_mhz() {
        assert_eq!(parse_clock_hz(CLK), Some(594_000_000));
    }

    #[test]
    fn clock_handles_garbage() {
        assert_eq!(parse_clock_hz(""), None);
        assert_eq!(parse_clock_hz("not-a-clock"), None);
        assert_eq!(parse_clock_hz(EMPTY_FIXTURE), None);
    }

    #[test]
    fn enable_file_parses_real_value() {
        assert!(parse_enable(ENABLE));
        assert!(!parse_enable("0"));
        assert!(!parse_enable(""));
        assert!(!parse_enable("garbage"));
    }

    #[test]
    fn period_ms_parses_real_value() {
        assert_eq!(parse_period_ms(PERIOD_MS), Some(1000));
    }

    #[test]
    fn top_parses_both_real_cores() {
        let (enabled, cores) = parse_top(TOP, Some(1_000_000));
        assert!(enabled);
        assert_eq!(cores.len(), 2);
        assert_eq!(cores[0].name, "vnpu_1");
        assert_eq!(cores[1].name, "vnpu_2");
        for core in &cores {
            assert_eq!(core.period_us, 1_000_000);
            assert_eq!(core.busy_us, 0);
            assert_eq!(core.utilization_pct, 0.0);
        }
    }

    #[test]
    fn top_disabled_sentinel_yields_no_cores_and_no_panic() {
        let (enabled, cores) = parse_top("nputop info is not enabled!\n", Some(1_000_000));
        assert!(!enabled);
        assert!(cores.is_empty());
    }

    #[test]
    fn top_empty_and_garbage_degrade_without_panic() {
        let (enabled, cores) = parse_top(EMPTY_FIXTURE, None);
        assert!(!enabled);
        assert!(cores.is_empty());

        let (enabled, cores) = parse_top("\x00\x01{{{ not a real proc file", None);
        assert!(!enabled);
        assert!(cores.is_empty());
    }

    #[test]
    fn top_fills_missing_period_from_default() {
        let text = "core:vnpu_1\ntime:42\nutilization:5%\n";
        let (enabled, cores) = parse_top(text, Some(2_000_000));
        assert!(enabled);
        assert_eq!(cores.len(), 1);
        assert_eq!(cores[0].busy_us, 42);
        assert_eq!(cores[0].period_us, 2_000_000);
        assert_eq!(cores[0].utilization_pct, 5.0);
    }

    #[test]
    fn top_sum_parses_real_counts_and_models() {
        let (queued, completed, models) = parse_top_sum(TOP_SUM);
        assert_eq!(queued, 0);
        assert_eq!(completed, 535);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].name, "subgraph_npu_0_b1/0");
        assert_eq!(models[0].max_us, 12463);
        assert_eq!(models[0].avg_us, 9435);
        assert_eq!(models[0].min_us, 8657);
        assert_eq!(models[0].runs, None);
        assert_eq!(models[1].name, "subgraph_npu_0_b1/1");
        assert_eq!(models[1].max_us, 1270);
        assert_eq!(models[1].avg_us, 636);
        assert_eq!(models[1].min_us, 611);
        assert_eq!(models[2].name, "subgraph_npu_0_b1/3");
        assert_eq!(models[2].max_us, 2027);
        assert_eq!(models[2].avg_us, 1553);
        assert_eq!(models[2].min_us, 1464);
    }

    #[test]
    fn top_sum_empty_and_garbage_degrade_without_panic() {
        let (queued, completed, models) = parse_top_sum(EMPTY_FIXTURE);
        assert_eq!(queued, 0);
        assert_eq!(completed, 0);
        assert!(models.is_empty());

        let (queued, completed, models) = parse_top_sum("not[a valid ] file : at : all");
        assert_eq!(queued, 0);
        assert_eq!(completed, 0);
        assert!(models.is_empty());
    }

    #[test]
    fn media_memory_parses_real_partition() {
        let mem = parse_media_memory(MEM_CMM_INFO).expect("partition should parse");
        assert_eq!(mem.partition, "anonymous");
        assert_eq!(mem.total_bytes, 163_840 * 1024);
        assert_eq!(mem.total_bytes, 167_772_160);
        assert_eq!(mem.used_bytes, 85_086_208);
        assert_eq!(mem.peak_bytes, Some(92_909_568));
        assert_eq!(mem.blocks_used, 91);
        // Roughly 160 MB total, ~81 MB used, per the acceptance figures.
        assert_eq!(mem.total_bytes / 1024 / 1024, 160);
        assert_eq!(mem.used_bytes / 1024 / 1024, 81);

        assert!(mem.top_blocks.len() <= 8);
        assert_eq!(mem.top_blocks[0], ("comm_pool_1 ".to_string(), 31_170_560));
        assert_eq!(mem.top_blocks[1], ("comm_pool_0 ".to_string(), 12_496_896));
        // Biggest-first ordering must actually hold, not just for the first pair.
        for pair in mem.top_blocks.windows(2) {
            assert!(pair[0].1 >= pair[1].1);
        }
    }

    #[test]
    fn media_memory_empty_and_garbage_degrade_to_none() {
        assert!(parse_media_memory(EMPTY_FIXTURE).is_none());
        assert!(parse_media_memory("").is_none());
        assert!(parse_media_memory("this is not a cmm dump\nat all").is_none());
    }

    #[test]
    fn encoder_channels_parse_real_venc() {
        let channels = parse_encoder_channels(VENC);
        assert_eq!(channels.len(), 1);
        let chn = &channels[0];
        assert_eq!(chn.id, 0);
        assert_eq!(chn.codec, "h264");
        assert_eq!(chn.width, 1920);
        assert_eq!(chn.height, 1080);
        assert_eq!(chn.buffer_bytes, Some(3101 * 1024));
        assert_eq!(chn.frames, Some(29042));
        assert_eq!(chn.bitrate_bps, Some(3_032_700));
        let fps = chn.fps.expect("fps should be read from OutFps");
        assert!((fps - 25.07).abs() < 0.01);
    }

    #[test]
    fn encoder_channels_empty_and_garbage_degrade_to_empty() {
        assert!(parse_encoder_channels(EMPTY_FIXTURE).is_empty());
        assert!(parse_encoder_channels("garbage\nnot a venc dump").is_empty());
    }

    #[test]
    fn task_detail_parses_real_rows() {
        let tasks = parse_task_detail(TOP_DETAIL);
        assert_eq!(tasks.len(), 100);
        let first = &tasks[0];
        assert_eq!(first.core, "vnpu_1");
        assert_eq!(first.model, "subgraph_npu_0_b1/1");
        assert_eq!(first.task_id, 50752);
        assert_eq!(first.start_time_us, 14_787_363_224);
        assert_eq!(first.waiting_us, 31);
        assert_eq!(first.running_us, 616);
        // Every row must have picked up the one core header in this capture.
        assert!(tasks.iter().all(|t| t.core == "vnpu_1"));
    }

    #[test]
    fn task_detail_empty_and_garbage_degrade_to_empty() {
        assert!(parse_task_detail(EMPTY_FIXTURE).is_empty());
        assert!(parse_task_detail("garbage\t\tnot numbers\there").is_empty());
    }

    /// End-to-end wiring test: constructs a real `Axera` pointed at a temp directory laid out
    /// like `/proc/ax_proc` (an `npu/` subdirectory plus top-level `mem_cmm_info`/`venc`), with
    /// content copied verbatim from the real fixtures, and drives it through the `Platform`
    /// trait exactly as `main` will.
    #[test]
    fn axera_sample_end_to_end_against_real_fixtures() {
        let root = std::env::temp_dir().join(format!("ntop-axera-e2e-{}", std::process::id()));
        let npu = root.join("npu");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&npu).unwrap();
        fs::write(npu.join("enable"), ENABLE).unwrap();
        fs::write(npu.join("clk"), CLK).unwrap();
        fs::write(npu.join("top_period_ms"), PERIOD_MS).unwrap();
        fs::write(npu.join("top"), TOP).unwrap();
        fs::write(npu.join("top_sum"), TOP_SUM).unwrap();
        fs::write(npu.join("top_detail"), TOP_DETAIL).unwrap();
        fs::write(root.join("mem_cmm_info"), MEM_CMM_INFO).unwrap();
        fs::write(root.join("venc"), VENC).unwrap();

        assert!(Axera::is_present(&root));

        let mut axera = Axera::new(&root);
        let mut sample = Sample::default();
        axera.sample(&mut sample);

        assert_eq!(sample.host.platform, "Axera");
        let npu = sample.npu.expect("npu should be populated");
        assert!(npu.counters_enabled, "enable=1 and live stanzas must combine to enabled");
        assert_eq!(npu.clock_hz, Some(594_000_000));
        assert_eq!(npu.cores.len(), 2);
        assert_eq!(npu.completed_tasks, 535);
        assert_eq!(npu.models.len(), 3);

        let media = sample.media_memory.expect("media memory should be populated");
        assert_eq!(media.partition, "anonymous");
        assert_eq!(media.used_bytes, 85_086_208);

        assert_eq!(sample.encoder.len(), 1);
        assert_eq!(sample.encoder[0].width, 1920);

        let tasks = axera.task_detail();
        assert_eq!(tasks.len(), 100);

        let _ = fs::remove_dir_all(&root);
    }

    /// `npu_detail` (mirrored into `detail_enabled` via `set_npu_detail`) must gate whether
    /// `sample` populates `Npu::recent_tasks` at all -- not just whether the UI shows it.
    /// Proven end to end, through the same `Platform` trait entry point `main` uses, against
    /// the same real `npu/top_detail` fixture the direct-call test above already validated the
    /// parse of.
    #[test]
    fn npu_detail_gates_recent_tasks() {
        let root = std::env::temp_dir().join(format!("ntop-axera-detail-{}", std::process::id()));
        let npu = root.join("npu");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&npu).unwrap();
        fs::write(npu.join("enable"), ENABLE).unwrap();
        fs::write(npu.join("clk"), CLK).unwrap();
        fs::write(npu.join("top_period_ms"), PERIOD_MS).unwrap();
        fs::write(npu.join("top"), TOP).unwrap();
        fs::write(npu.join("top_sum"), TOP_SUM).unwrap();
        fs::write(npu.join("top_detail"), TOP_DETAIL).unwrap();
        fs::write(root.join("mem_cmm_info"), MEM_CMM_INFO).unwrap();
        fs::write(root.join("venc"), VENC).unwrap();

        let mut axera = Axera::new(&root);

        // Off (the default): the real 100-row fixture sits right there on disk, but nothing
        // must come through.
        let mut off = Sample::default();
        axera.sample(&mut off);
        assert!(off.npu.unwrap().recent_tasks.is_empty(), "recent_tasks must stay empty while npu_detail is off");

        // On: the same backend, the same fixture, now populated -- proves the setting gates
        // the read/parse, not just the display.
        axera.set_npu_detail(true);
        let mut on = Sample::default();
        axera.sample(&mut on);
        let tasks = on.npu.unwrap().recent_tasks;
        assert_eq!(tasks.len(), 100);
        assert_eq!(tasks[0].task_id, 50752);

        // Off again: must revert, not latch on once enabled.
        axera.set_npu_detail(false);
        let mut off_again = Sample::default();
        axera.sample(&mut off_again);
        assert!(off_again.npu.unwrap().recent_tasks.is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
