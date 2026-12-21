<div align="center">

<img src="ui/icons/fastqvm.svg" width="116" height="116" alt="FastQVM" />

# FastQVM

**基于 QEMU 的高性能独立 AArch64 与 iOS 虚拟机引擎**

驱动 [ReimV](https://github.com/Kuddev/reimv) · 原生 Windows x64 与 Linux x64 · QEMU `10.2.2` 上游基线

<p>
  <a href="https://github.com/Kuddev/reimv"><img src="https://img.shields.io/badge/Launcher-ReimV-0023FB?style=for-the-badge" alt="ReimV Launcher" /></a>
  <img src="https://img.shields.io/badge/Engine-v0.1.0-11BCAC?style=for-the-badge" alt="Engine Version 0.1.0" />
  <img src="https://img.shields.io/badge/Target-Windows%20x64%20%7C%20Linux%20x64-193952?style=for-the-badge" alt="Targets" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--2.0-071623?style=for-the-badge" alt="License GPL-2.0" /></a>
  <a href="https://linux.do"><img src="https://img.shields.io/badge/%E5%8F%8B%E9%93%BE-linux.do-FFB003?style=for-the-badge&logo=discourse&logoColor=white" alt="Linux.do 社区" /></a>
</p>

<p>
  <a href="https://github.com/Kuddev/fastqvm/stargazers"><img src="https://img.shields.io/github/stars/Kuddev/fastqvm?style=flat-square&logo=github&color=193952" alt="GitHub Stars" /></a>
  <a href="https://github.com/Kuddev/fastqvm/commits/main"><img src="https://img.shields.io/github/last-commit/Kuddev/fastqvm?style=flat-square&color=11BCAC" alt="Last Commit" /></a>
  <a href="UPSTREAM.md"><img src="https://img.shields.io/badge/QEMU%20Compat-10.2.2-193952?style=flat-square" alt="QEMU Compat 10.2.2" /></a>
</p>

[English](README.md) · **简体中文**

</div>

---

## 简介

FastQVM 基于 QEMU，作为 [ReimV](https://github.com/Kuddev/reimv) 的独立 iOS / AArch64 虚拟机引擎，面向原生 **Windows x64** 与 **Linux x64** 宿主平台。本仓库直接维护 CPU 翻译器、设备模型、输入、共享内存帧传输与翻译缓存管理。

- **可执行程序**：`fastqvm` / `fastqvm.exe`（磁盘工具保留 `qemu-img` / `qemu-img.exe`）
- **控制与显示**：通过 QMP 控制虚拟机生命周期，通过共享内存（`frames_shm`）低延迟传输画面
- **版本规则**：引擎版本取自 [`VERSION`](VERSION)（`0.1.0`），QMP 兼容版本取自 [`QEMU_VERSION`](QEMU_VERSION)（`10.2.2`）

---

## 源码与构建

在独立构建目录配置 `--target-list=aarch64-softmmu`，使用 Ninja 构建 `fastqvm` 与 `qemu-img`（Windows 目标加 `.exe`）：

```sh
git submodule update --init --depth 1 util/mlib
mkdir -p build && cd build
../configure --target-list=aarch64-softmmu
ninja fastqvm qemu-img
```

- 完整图形引擎还依赖 `reims-vgpu`、Nettle、LZFSE、Pixman、`libslirp` 和 `zstd`。
- [ReimV](https://github.com/Kuddev/reimv) 仓库的 `scripts/ios-engine` 提供配套渲染器、依赖配方与冒烟测试。该目录默认构建脚本会向固定上游提交打补丁，构建本仓库时请直接使用这里的 `configure` 与 Ninja 目标。

---

## 核心特性与引擎能力

### 1. AArch64 TCG 与翻译缓存优化

- **5 出口长翻译块与 192 B 紧凑布局（`SINAPIS_TCG_LONG_TB=3`，`=0` 关闭）**：在保留 Line 0 只读热字段（0–63 B）和 32 位 `TBLink` 的前提下扩展 3 个前向条件分支侧出口，并默认合并同页前向 `B`，结构体尺寸较上游非紧凑 5 出口布局（320 B）减少 **40%**。
- **独立 `tb_arena` 与退页联动（`SINAPIS_TCG_TB_ARENA=1`，`=0` 关闭）**：将 `TranslationBlock` 移出代码缓冲区，并与 `SINAPIS_TCG_FLUSH_POLICY` 退页联动，使 Windows 宿主在缓存 flush 时快速回收内存。
- **ARM64 全栈加速报告**：覆盖 JIT 热路径、PTW/PWC、CPUTLB、NEON/SVE/SME、PAuth、GVEC、VirtIO、NVMe 与 `qcow2` I/O 的各阶段实测报告均归档在 [`docs/`](docs/) 目录。

### 2. x64 向量窄化（`SINAPIS_TCG_NEON`）

启动进程前设置 `SINAPIS_TCG_NEON=narrow`，可在支持 AVX2 的 x64 宿主上复用 `pixels` 像素读写优化，并将 A64 整数向量的 `16 -> 8`、`32 -> 16` 窄化操作翻译为成组移位和打包。该路径处理截断、舍入、有符号与无符号饱和，保留 `FPSR.QC` 累积状态；`64 -> 32`、标量及浮点转换沿用既有实现。

对照时将变量设为 `pixels` 并重启引擎；可通过 `tcg-compare.py neon-narrow` 核对结果一致性，真实应用耗时使用 `SinapisBench` 单独采集。

### 3. Windows 多线程 TCG 采样（`FASTQVM_CPU_PROFILE`）

在专用测试机的 daemon 设置 `FASTQVM_CPU_PROFILE=1` 后启动 FastQVM：

- 每个运行中的 vCPU 约每隔 `23 ms` 请求退出当前翻译块链，在安全点采样一次客体 PC。空闲核不会被唤醒；关闭时不创建定时器且不输出采样行。
- 采样通过 `stderr` 写入 `engine.log`，每行以 `fqcpu` 开头，依次为：宿主 Unix 微秒时间戳、进程号、vCPU 编号、十六进制客体 PC、线程累计 CPU 微秒、已返回翻译调用次数、翻译累计墙钟纳秒、宿主代码字节数、全局 TB 清空次数、全局 TB 失效次数、并发重复插入次数、局部失效后重建次数、一次性翻译次数。
- 翻译耗时包含等锁与系统调度时间，多线程时间可重叠；因异常跳出未返回的调用不计入累计量。独立诊断表在两次全量清空之间记录失效历史，不参与执行目标选择。
- **注意**：诊断日志含客体虚拟地址，请保留在本机；性能对比测试请确保两轮均关闭该开关。

### 4. Windows 日用设备

- 配套启动器读取引擎清单中的 `capabilities`。
- `input_keyboard` 对应 `vresearch101` 的 USB 键盘；RTC 使用宿主 UTC，客体代理单独同步时区（客体自身时间偏移仍可能造成时间差）。
- `virtio_sound` 提供 VirtIO 音频设备，Windows 端基于 DirectSound 单输出流播放，需配合匹配的客体 HAL 组件。隔离测试中设置 `FASTQVM_AUDIO_CHECK=1` 可统计 `SinapisBench` 参考音缓冲连续性（仅记录数字，不验证实体扬声器输出）。

---

## Windows 同机性能对照（对比 QEMU / `qemu-vphone`）

在 Windows 11 x64 测试机（**AMD Ryzen 9 8940HX**，16 核 32 线程）上，使用 [ReimV](https://github.com/Kuddev/reimv) 的 `scripts/ios-engine/tests/tcg-compare.py` 运行相同裸机 AArch64（`apple-gxf`）工作负载，`64 MiB` 翻译缓存，每项交替执行 8 对并校验相同操作次数与校验和。对照 `qemu-vphone`（`43f3f0a`，`vphone-windows v0.5.43` 附带）及此前基线版 FastQVM（`12280ec`），耗时中位数（单位 **ms，越低越好**）：

| 测试项目 | `qemu-vphone` (`43f3f0a`) | FastQVM 基线 (`12280ec`) | FastQVM 当前 (`2ee6f5a`) | 当前较 `qemu-vphone` | 当前胜出对数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冷翻译 (`cold`) | 97.878 | 67.852 | **59.813** (对照旧版 58.547) | **-38.89%** | 8/8 |
| 间接分支 (`branch`) | 72.385 | 56.326 | **56.237** | **-22.31%** | 8/8 |
| 直接跳转 (`direct`，默认配置) | 2.197 | 5.932 | **2.127** | **-3.23%** | 8/8 |
| 分支切换 (`switches`) | 133.162 | 90.442 | **91.756** | **-31.09%** | 8/8 |
| 2 核直接重映射 (`direct-remap`) | 126.340 | 44.063 | **45.225** | **-64.20%** | 8/8 |
| 2 核返回重映射 (`return-remap`) | 175.966 | 133.407 | **132.642** | **-24.62%** | 8/8 |

- **iOS 26.6.2 冷启与退页**：同机 3 GiB / 4 vCPU 实测中，`1536 MiB` 纯代码区容纳约 301–304 万个翻译块，就绪前 0 次缓存全清，flush 退页归还约 551–584 MiB 宿主机内存（耗时 111–120 ms）；三次冷启至 `health_ok` 耗时 **`134.98–151.62 s`**（此前同规格为 `185.10 s`）。
- **测试边界**：以上微基准不含 GPU 渲染与磁盘 I/O；端到端流畅度仍受宿主机内存余量、Vulkan 驱动及 iOS 后台任务影响。

---

## 来源与许可

基线为 [qemu-vphone](https://github.com/YahiaAngelo/qemu-vphone/tree/74a7cda52b41843da77fc1091c439c03dd56104d) 固定提交，合入 `13bf1d3` 的 94 个补丁、设备源码和共享帧定义，以及 `4a203a5` 的 Linux 快照批量读取改动。

- QEMU、QEMUAppleSilicon 与 `vphone-linux` 的上游来源记录于 [`UPSTREAM.md`](UPSTREAM.md)。
- 保留 [`LICENSE`](LICENSE)、`COPYING` 系列文件及单文件授权声明；分发须按各部分 GPL/AGPL 许可提供完整源码、依赖来源与构建说明。
- 设备镜像、Apple 固件及用户数据由运行环境单独提供，本仓库不包含任何客体镜像。
