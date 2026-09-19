<p align="center">
  <img src="brand/ntop-logo.svg" alt="ntop" width="300">
</p>

# ntop

`ntop` is a terminal monitor for the parts of an embedded SoC that `top` and `btop` cannot
see: NPU utilisation and per-model inference latency, hardware video encoder channels, and the
carved-out media-memory pool that never appears in `/proc/meminfo`. CPU and RAM ride along
because you still need them on the same screen, but they are not the point.

## Screenshot

Captured from the reference device (a Petkit feeder, ARMv7, 91 MB RAM) — this is real output,
not a mockup. Colour is stripped here because the frame is reproduced as text; the full
captured frame lives in [`docs/screenshot.txt`](docs/screenshot.txt).

```
ntop  Axera  petkit  up 33m 58s
╭─ CPU ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ busy 30%  load 4.78 (3 in D-state)                                                                                               │
│ C0 [██    ] 32% C1 [██    ] 29%                                                                                                  │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ NPU ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ C0 [      ]  1% C1 [      ]  0%                                                                                                  │
│ util ⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⣀⣀⣀⣀
│ clock 594MHz  queued 0  done 812                                                                                                 │
│ subgraph_npu_0_b1/0 avg 9.4ms max 13.6ms min 8.7ms                                                                               │
│ subgraph_npu_0_b1/1 avg 0.6ms max 1.3ms min 0.6ms                                                                                │
│ subgraph_npu_0_b1/3 avg 1.6ms max 1.9ms min 1.5ms                                                                                │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Media mem (not in `free`) ──────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ [█████████████████████████████████████████████████████████                                                   ] 84.1MB/160.0MB    │
│ blocks 93  peak 88.6MB                                                                                                           │
│ comm_pool_1  29.7MB                                                                                                              │
│ comm_pool_0  11.9MB                                                                                                              │
│ ife_frame 7.5MB                                                                                                                  │
│ venc_ewl_chn0 6.4MB                                                                                                              │
│ engine 6.1MB                                                                                                                     │
│ ife_plus_ref_frame 5.0MB                                                                                                         │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Memory ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
```

The three model rows under the NPU panel are the feeder's own vision pipeline: a body detector
at ~9.4 ms per inference, a face detector at ~0.6 ms, and a face-embedding model at ~1.6 ms.
No other tool on this device can show you that.

## Supported hardware

- **Axera-based devices**, via `/proc/ax_proc`. Developed and tested against a Petkit
  YumShare cat feeder: an Axera SoC, ARMv7, 2 cores, 91 MB of RAM total with roughly 33 MB
  free, running from an 80 MB UBIFS flash partition. This is the reference device — every
  fixture under `samples/axera/` was captured from it.
- **Portable CPU/RAM backend**, built from `/proc/stat` and `/proc/meminfo`. Works on any
  Linux box and is what runs when no accelerator backend recognises the machine; it draws no
  NPU, encoder, or media-memory panels because it has nothing to show there.

No other SoC (Rockchip's RKNN, Amlogic's NPU, Jetson) is supported today. Adding one is a
platform backend, not a fork.

### Adding a platform

The extension point is the `Platform` trait in `src/model.rs`:

```rust
pub trait Platform {
    fn name(&self) -> &str;
    fn sample(&mut self, out: &mut Sample);
}
```

A backend lives in `src/platform::<name>`, is picked by a `detect`-style check against the
running system (first match wins, and a build with no match still runs on the portable
CPU/RAM backend), and fills in a `Sample` each refresh. Two rules the model enforces, and
every backend must respect:

- **Every accelerator field is `Option`, and absent means absent.** If a platform cannot read
  encoder bitrate, it reports `None` and the UI draws `n/a`. It never substitutes `0` for "I
  could not measure this" — a monitor that invents numbers is worse than no monitor.
- **Units are fixed by the model, not chosen per platform.** Microseconds, bytes, hertz,
  percent (0..=100). A backend converts on the way out; the UI never guesses a scale.
- `sample()` runs once per refresh, must not block longer than a refresh interval, and must
  never panic on a malformed `/proc` file — firmware changing a format between versions is
  expected, not exceptional.

## Design constraints

These are the product, not trivia — `ntop` monitors a device with roughly 33 MB of free RAM,
and a monitor that costs a meaningful fraction of that is worthless:

- **Zero external crates.** `std` only. No `libc`, no TUI framework, no serializer.
- **Release binary well under 1 MB** (`opt-level = "z"`, LTO, `panic = "abort"`, stripped).
- **Target resident memory below btop's measured 2.5 MB** on the same device — btop is the
  bar this project set out to beat, not just resemble.

## Build

```sh
cargo build --release
```

Cross build for the reference device (ARMv7, musl libc, hard-float):

```sh
rustup target add armv7-unknown-linux-musleabihf
cargo build --release --target armv7-unknown-linux-musleabihf
```

## What the numbers mean

Two traps this tool exists specifically to explain:

1. **The load average sits near 4.8 while the CPU is 75% idle.** On this SoC, NPU kernel
   threads park in uninterruptible sleep (D state) as their normal resting state, and Linux
   counts every D-state task toward the load average whether or not it is consuming CPU.
   `ntop` reports the uninterruptible-task count next to the load figure so a permanently
   elevated load average stops looking like a runaway process and reads as what it is.
2. **Media memory is invisible to `free`.** The carved-out media-memory pool (Axera's CMM,
   and the equivalent CMA-style reservation on other SoCs) is set aside from the kernel's
   general-purpose heap at boot and never shows up in `/proc/meminfo`. A device can report
   comfortable headroom in every portable memory tool while its media stack — the thing
   actually pointed at the camera — is out of room. `ntop` reads the platform's own
   accounting for that pool because nothing else will.

## Brand

- Accent: `#8fe3c7` (mint/teal)
- Background: `#12161c`
- Foreground: `#e8ecef`

`brand/ntop-icon.svg` (square, works from favicon size up to 512px) and
`brand/ntop-logo.svg` (horizontal lockup with the monospace wordmark) are hand-authored SVG,
no embedded raster, no editor cruft. Match a terminal theme to the same three hex values.

## License

MIT — see [`LICENSE`](LICENSE).

UI design is inspired by [btop](https://github.com/aristocratos/btop). No btop code is used;
credit is for the layout ideas, not the implementation.
