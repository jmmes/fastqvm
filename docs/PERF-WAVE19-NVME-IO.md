# Wave 19A NVMe PRP/SGL 映射与连续 DMA 合并优化报告

- **基线提交**：`365cbe5`（`perf/arm64-tcg-turbo-1219`）
- **修改范围**：`hw/nvme/nvme.h`、`hw/nvme/ctrl.c`（净变更 `+84 / -16` 行）
- **验证宿主**：Linux AArch64（4 核 Neoverse N1）+ x86-64 Clang 交叉编译（`-O2 -Wall -Werror`）

## 核心优化点

1. **`NvmeSg` 内联 2 段 `ScatterGatherEntry`（零堆分配快路径）**：
   - 在 `NvmeSg` 中内嵌 `ScatterGatherEntry inline_sg[2]`，`nvme_sg_init(n, sg, dma, max_segs)` 对 1–2 页 PRP（常见 4 KiB / 8 KiB I/O）、单数据块 SGL（`NVME_SGL_DESCR_TYPE_DATA_BLOCK`）与 MPTR 直接绑定 `inline_sg`，省去每次请求的 `g_new`/`g_free`；
   - 对超过 2 段的多页传输按精确页数上界 `MIN(pages, IOV_MAX)` 预留容量，避免反复 `g_realloc`；
   - `nvme_sg_unmap()` 在释放前先剥离 `inline_sg` 指针并仅清零 `sg->flags = 0`，消去整结构体 `memset`。
2. **`nvme_map_prp()` 栈上 4 KiB `QEMU_UNINITIALIZED` PRP 列表缓存**：
   - 常规 4 KiB 页（`max_prp_ents <= 512`）使用 `QEMU_UNINITIALIZED uint64_t prp_list_stack[512]`，既彻底消除每笔 >8 KiB 传输的 `g_new`/`g_free`，又避免默认 `-ftrivial-auto-var-init=zero` 引入的 4 KiB 栈清零；
   - 超大页（`max_prp_ents > 512`）保持 `g_autofree` 堆分配回退。
3. **`nvme_merge_prps()` 连续直通 RAM 页合并**：
   - 对非元数据（`!ns->lbaf.ms`）、PRP 传输且 `qsg->nsg >= 4` 的 DMA 列表，检查物理段连续性与 `UINT64_MAX` 防回绕后，通过 `memory_region_find(qsg->as->root, ...)` 校验整段落在单一可写直通 RAM `MemoryRegionSection`（不绕过 IOMMU / 只读区 / MMIO），满足全部条件时折叠为单段 DMA，大幅减少下游 `dma_blk_io` 逐页分片与 bounce/iov 构造开销。

## 9-Pair 交替微基准实测（ns/op，中位数 & 配对比）

每轮交替执行 `base` 与 `join`（9 对，单核绑核 `taskset -c 3`）：

| 场景 | 基线 (ns) | 优化后 (ns) | 配对加速比 | 优化胜出 |
|---|---:|---:|---:|---:|
| `PRP4`（4 KiB 单页 PRP 映射） | 54.84 | 38.40 | **1.427×** | 9/9 |
| `PRP8`（8 KiB 双页 PRP 映射） | 113.21 | 47.65 | **2.385×** | 9/9 |
| `PRP16`（16 KiB PRP List） | 463.53 | 210.37 | **2.211×** | 9/9 |
| `PRP64`（64 KiB PRP List） | 630.53 | 333.13 | **1.897×** | 9/9 |
| `PRP256`（256 KiB PRP List） | 1191.60 | 790.56 | **1.506×** | 9/9 |
| `SGL4`（4 KiB 单块 SGL） | 64.75 | 45.95 | **1.409×** | 9/9 |
| `DMA4`（4 KiB 完整 DMA 提交） | 149.02 | 137.58 | **1.089×** | 9/9 |
| `DMA8`（8 KiB 完整 DMA 提交） | 266.03 | 205.41 | **1.301×** | 9/9 |
| `DMA16`（16 KiB 连续 DMA 合并） | 760.00 | 364.15 | **2.096×** | 9/9 |
| `DMA64`（64 KiB 连续 DMA 合并） | 1761.29 | 495.17 | **3.565×** | 9/9 |
| `DMA256`（256 KiB 连续 DMA 合并） | 5378.29 | 987.63 | **5.440×** | 9/9 |
| `SG0` / `DB0` / `DB1` / `QUEUE1/16/64` | 持平（0.986–1.005×） | 持平 | 无退化 | — |

## 正确性与安全验证

1. **双架构严格编译**：AArch64 GCC 与 x86-64 Clang（`-O2 -Wall -Werror`）编译 `hw/nvme/ctrl.c`、`hw/nvme/ns.c` 等全部 NVMe 目标文件均零警告、零错误，完整 `fastqvm` 链接通过。
2. **500,000 轮 ASan + UBSan + LSan 流式逐字节差分**：
   - `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:quarantine_size_mb=16`、`UBSAN_OPTIONS=halt_on_error=1`；
   - 覆盖 `450,000` 次 PRP/SGL/MPTR 映射、`1,310,807` 条 NVMe 命令、`1,310,807` 条 CQ 完成、`349,826` 次 DMA 传输、`873,975` 次错误/非法边界路径、`37,461` 次满队列与 `24,863` 次 shadow doorbell；
   - 基线与优化版全量输出流 SHA-256 精确一致：`f93a983ed67979e62e98c4c54d9505b1ced6a1708aecc18af08e6d6ff510fb32`，零 ASan/UBSan/LSan 报错。
3. **完整 FastQVM ARM64 裸机 NVMe 端到端回归**：
   - 真实 PCIe NVMe 控制器上执行 4 KiB / 8 KiB / 16 KiB / 64 KiB 读写全套测试（`guest.elf`），基线与优化版均 `PASS NVME`；
   - 16 MiB 磁盘镜像 `disk.raw` SHA-256 逐比特一致：`226568d52ab424560a8bc8d290e5f93144a52f74cb4461ce373f5aacef8b67c9`。
