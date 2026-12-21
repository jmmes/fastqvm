<div align="center">

<img src="ui/icons/fastqvm.svg" width="116" height="116" alt="FastQVM" />

# FastQVM

**A high-performance standalone AArch64 & iOS virtual machine engine based on QEMU**

Powering [ReimV](https://github.com/Kuddev/reimv) · Native Windows x64 & Linux x64 · QEMU `10.2.2` Upstream Base

<p>
  <a href="https://github.com/Kuddev/reimv"><img src="https://img.shields.io/badge/Launcher-ReimV-0023FB?style=for-the-badge" alt="ReimV Launcher" /></a>
  <img src="https://img.shields.io/badge/Engine-v0.1.0-11BCAC?style=for-the-badge" alt="Engine Version 0.1.0" />
  <img src="https://img.shields.io/badge/Target-Windows%20x64%20%7C%20Linux%20x64-193952?style=for-the-badge" alt="Targets" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--2.0-071623?style=for-the-badge" alt="License GPL-2.0" /></a>
  <a href="https://linux.do"><img src="https://img.shields.io/badge/Community-linux.do-FFB003?style=for-the-badge&logo=discourse&logoColor=white" alt="Linux.do community" /></a>
</p>

<p>
  <a href="https://github.com/Kuddev/fastqvm/stargazers"><img src="https://img.shields.io/github/stars/Kuddev/fastqvm?style=flat-square&logo=github&color=193952" alt="GitHub Stars" /></a>
  <a href="https://github.com/Kuddev/fastqvm/commits/main"><img src="https://img.shields.io/github/last-commit/Kuddev/fastqvm?style=flat-square&color=11BCAC" alt="Last Commit" /></a>
  <a href="UPSTREAM.md"><img src="https://img.shields.io/badge/QEMU%20Compat-10.2.2-193952?style=flat-square" alt="QEMU Compat 10.2.2" /></a>
</p>

**English** · [简体中文](README.zh-CN.md)

</div>

---

## Overview

FastQVM is a QEMU-based standalone virtual machine engine built for [ReimV](https://github.com/Kuddev/reimv), targeting native **Windows x64** and **Linux x64** hosts. It maintains its own AArch64 TCG translator optimizations, Apple Silicon / `vresearch101` device models, input handling, shared-memory frame transport, and translation cache management directly in this repository.

- **Binaries:** `fastqvm` / `fastqvm.exe` (disk tooling retains `qemu-img` / `qemu-img.exe`)
- **Control & Display:** VM lifecycle via QMP; low-latency frame transport via shared memory (`frames_shm`)
- **Versioning:** Engine version is read from [`VERSION`](VERSION) (`0.1.0`); QMP compatibility version is read from [`QEMU_VERSION`](QEMU_VERSION) (`10.2.2`)

---

## Building from Source

Configure in a separate build directory with `--target-list=aarch64-softmmu`, then build `fastqvm` and `qemu-img` with Ninja (append `.exe` on Windows):

```sh
git submodule update --init --depth 1 util/mlib
mkdir -p build && cd build
../configure --target-list=aarch64-softmmu
ninja fastqvm qemu-img
```

### Dependencies & Integration

- Full graphics builds additionally require `reims-vgpu`, Nettle, LZFSE, Pixman, `libslirp`, and `zstd`.
- Companion renderer scripts, dependency recipes, and smoke tests live under `scripts/ios-engine` in the [ReimV](https://github.com/Kuddev/reimv) repository. Because that script applies patches to a pinned upstream commit by default, build this repository directly via `configure` and Ninja as shown above.

---

## Architecture & Engine Capabilities

### 1. AArch64 TCG & Translation Cache Optimizations

- **5-Exit Long Translation Blocks & Compact 192 B Layout (`SINAPIS_TCG_LONG_TB=3`, set `=0` to disable):** Preserves Line-0 read-only hot fields (0–63 B) and 32-bit `TBLink`, extends 3 forward conditional branch side exits, and merges same-page forward `B` instructions by default—reducing `TranslationBlock` size by **40%** compared to upstream's non-compact 5-exit layout (320 B).
- **Decoupled `tb_arena` & Flush-Time Decommit (`SINAPIS_TCG_TB_ARENA=1`, set `=0` to disable):** Moves `TranslationBlock` metadata out of the code generation buffer and integrates with `SINAPIS_TCG_FLUSH_POLICY` page decommit so Windows hosts reclaim memory promptly on cache flush.
- **ARM64 TCG / MMU / Vector / I/O Turbo Suite:** Detailed wave-by-wave engineering reports covering JIT hot paths, PTW/PWC, CPUTLB, NEON/SVE/SME, PAuth, GVEC, VirtIO, NVMe, and `qcow2` I/O are documented in [`docs/`](docs/).

### 2. x64 Vector Narrowing (`SINAPIS_TCG_NEON`)

Setting `SINAPIS_TCG_NEON=narrow` before launch enables AVX2-accelerated narrowing on x64 hosts:

- Reuses the `pixels` load/store fast path and lowers AArch64 integer vector `16 -> 8` and `32 -> 16` narrowing operations into grouped shifts and packs.
- Handles truncation, rounding, and signed/unsigned saturation while preserving cumulative `FPSR.QC` state.
- `64 -> 32`, scalar, and floating-point conversions retain existing lowering paths.
- To compare against baseline, set `SINAPIS_TCG_NEON=pixels` and restart the engine. Result equivalence is checked with `tcg-compare.py neon-narrow`; end-to-end application latency is measured separately with `SinapisBench`.

### 3. Windows Multi-Threaded TCG Profiling (`FASTQVM_CPU_PROFILE`)

Set `FASTQVM_CPU_PROFILE=1` on a dedicated test host daemon before launching FastQVM:

- Each active vCPU requests a TB-chain exit roughly every `23 ms` and samples the guest PC at a safe point. Idle cores are not woken for sampling; when disabled, no timer is created and no profiling lines are emitted.
- Samples are written to `stderr` (`engine.log`) with the prefix `fqcpu`, followed by: host Unix microsecond timestamp, PID, vCPU index, hex guest PC, cumulative thread CPU microseconds, completed translation call count, cumulative translation wall-clock nanoseconds, generated host code bytes, global TB flushes, global TB invalidations, concurrent duplicate insertions, rebuilds after local invalidation, and one-shot translations.
- Translation wall time includes lock wait and OS scheduling preemption and may overlap across threads; calls aborted by exceptions are excluded.
- When enabled, a separate diagnostic table tracks invalidation history between full flushes using the engine's existing cache key (physical page + execution context) without affecting execution target selection.
- **Note:** Guest PC samples cover all guest processes and kernel code and may contain guest virtual addresses—keep diagnostic logs local. Disable profiling during speed benchmarks to avoid exit/logging overhead.

### 4. Windows Desktop Devices

- The companion launcher reads `capabilities` from the engine manifest.
- `input_keyboard`: exposes the USB keyboard device for `vresearch101`. RTC runs in host UTC while the guest agent syncs timezone independently (guest-stored clock offsets may still produce time differences).
- `virtio_sound`: exposes a VirtIO audio device backed by a single DirectSound output stream on Windows. Audio playback requires a matching guest HAL component; device enumeration alone does not guarantee sound output. In isolated tests, setting `FASTQVM_AUDIO_CHECK=1` logs buffer continuity metrics for `SinapisBench` reference audio (numeric metrics only; physical speaker output is not verified).

---

## Windows Same-Host Benchmarks (vs. QEMU / `qemu-vphone`)

Measured on Windows 11 x64 (**AMD Ryzen 9 8940HX**, 16 cores / 32 threads) using `scripts/ios-engine/tests/tcg-compare.py` from [ReimV](https://github.com/Kuddev/reimv) with identical bare-metal AArch64 (`apple-gxf`) workloads, `64 MiB` TB buffer, 8 alternating pairs per workload, and verified operation counts and checksums.

Compared against `qemu-vphone` (`43f3f0a`, bundled with `vphone-windows v0.5.43` using its launch arguments) and the prior FastQVM baseline (`12280ec`). Values are median execution times in **milliseconds (lower is better)**:

| Workload | `qemu-vphone` (`43f3f0a`) | FastQVM Baseline (`12280ec`) | FastQVM Current (`2ee6f5a`) | vs. `qemu-vphone` | Pair Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold translation (`cold`) | 97.878 | 67.852 | **59.813** (58.547 vs. baseline) | **-38.89%** | 8/8 |
| Indirect branch (`branch`) | 72.385 | 56.326 | **56.237** | **-22.31%** | 8/8 |
| Direct jump (`direct`, default) | 2.197 | 5.932 | **2.127** | **-3.23%** | 8/8 |
| Switch dispatch (`switches`) | 133.162 | 90.442 | **91.756** | **-31.09%** | 8/8 |
| 2-CPU direct remap (`direct-remap`) | 126.340 | 44.063 | **45.225** | **-64.20%** | 8/8 |
| 2-CPU return remap (`return-remap`) | 175.966 | 133.407 | **132.642** | **-24.62%** | 8/8 |

- **iOS 26.6.2 Cold Boot & Memory Decommit:** On the same host (3 GiB RAM, 4 vCPUs), a `1536 MiB` pure code buffer holds ~3.01–3.04M translated blocks with zero full flushes before readiness and decommits ~551–584 MiB back to Windows on flush (111–120 ms). Three consecutive cold boots to `health_ok` completed in **`134.98–151.62 s`** (down from `185.10 s` previously).
- **Measurement Boundary:** Bare-metal microbenchmarks exclude GPU rendering and disk I/O; end-to-end UI responsiveness also depends on host memory headroom, Vulkan drivers, and guest background services.

---

## Provenance & Licensing

FastQVM is based on a pinned commit of [qemu-vphone](https://github.com/YahiaAngelo/qemu-vphone/tree/74a7cda52b41843da77fc1091c439c03dd56104d), incorporating 94 patches, device models, and shared frame definitions (`13bf1d3`) as well as Linux snapshot batch-read improvements (`4a203a5`).

- Upstream lineage for QEMU, QEMUAppleSilicon, and `vphone-linux` is documented in [`UPSTREAM.md`](UPSTREAM.md).
- [`LICENSE`](LICENSE), `COPYING*` files, and per-file license headers are preserved in full. Redistributions must provide corresponding source code, dependency provenance, and build instructions in accordance with applicable GPL/AGPL terms.
- Device images, Apple firmware, and user data are not included and must be supplied separately by the runtime environment.
