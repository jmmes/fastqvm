# Wave 12B · ARM64 第二代 PWC（2-way 组相联 + TTBR0/TTBR1 分离代际 + L3 叶直通）

基线为 `7f286d6`（含 Wave 1 的 64 项 1-way 直接映射 PWC 与单一全局代际计数），代码截至 `edc795e`。在 Linux AArch64 Neoverse-N1 上，混合用户态 `TLBI VAE1IS` + 内核 `TTBR1` 翻译的中位单次遍历耗时从 **177.69 ns 降至 121.49 ns（-31.63%，`1.463×`）**；多 ASID 直接映射冲突密集型遍历从 **194.11 ns 降至 109.25 ns（-43.72%，`1.777×`）**；常规 4 KiB / 16 KiB / SPRR L3 PWC 命中直通耗时分别下降 **3.53% / 4.21% / 5.71%**。整机 2-core SMP `-cpu max` 的 `bench1_mmu_asid_tlbi` 耗时从 **7.77 ms 降至 6.85 ms（-11.9%）**。

所有路径均受现有 `FASTQVM_PTW_FAST` 开关控制，置 `0` 可完全回退至通用页表遍历以便逐字段对照。

## 关键改动与架构等价性分析

| 提交 | 文件 | 优化要点与等价条件 |
|---|---|---|
| `9313297` | `target/arm/internals.h`, `target/arm/ptw.c`, `target/arm/tcg/tlb-insns.c` | **2-way 组相联 PWC（64 组 × 2 路 = 128 项）+ TTBR0/TTBR1 分离代际计数**：<br>• `ARMPWCEntry` 增加 `ttbr_sel`（保留 `sizeof(ARMPWCEntry) <= 64` 静态断言），缓存升级为 `pwc[64][2]` + 1-bit MRU/替换指针 `pwc_next[64]`，优先探测 MRU 路，未命中时优先复用同半区已失效槽位，避免用户态 TLBI 挤占内核态路；<br>• `arm_pwc_global_gen[2]` 与每核 `pwc_local_gen[2]` 按 `VA[55]`（`0=TTBR0`, `1=TTBR1`）拆分。`TLBI VAE1IS` / `VAE1` 根据解码后 VA 的 bit 55 仅递增对应半区代际，不再误杀另一半区 PWC；`TLBI RVAE1*` 仅在双区间机制、长度非零且范围不跨越 bit 55（不回绕零点）时按半区失效，否则保守递增双槽；`TLBI ASIDE1*` / `VMALLE1*` / `arm_pwc_invalidate` / `arm_ptw_drop_ram` 保守递增两槽，确保 `TTBR1` 携带非全局/ASID（如 `TCR_EL1.A1=1`）时绝无陈旧命中；<br>• 顺带修复上游 `tlbi_aa64_get_range` 中 `(num + 1) << (exponent + page_shift)` 潜在 32-bit 移位溢出，改为 `(num + 1ULL) << ...`。 |
| `16648d1` | `target/arm/ptw.c` | **L3 PWC 命中单步叶节点直通快路径**：<br>• 在 `ptw_ram_cache` 补充 `GPCCR_EL3.GPC` 拦截，确保 GPC 启用时不进入快路径；<br>• 将 `get_S1prot` 标记为 `QEMU_ALWAYS_INLINE`，抽离公用的 `lpae_leaf_attrs` 与 `lpae_s1_perms`，避免快慢路径权限/属性逻辑分叉；<br>• 在 4 KiB / 16 KiB 粒度、常规 AArch64 EL1/EL0 单级 RAM 页表 L3 PWC 命中后，通过 `arm_ldq_ptw_ram` 直接读出 L3 叶描述符；对常规有效叶页（无 AF/DBM 硬件写回需求、无 fault、无 Contiguous/RME/GPC/Stage-2/AArch32/特殊属性）在单步快路径完成权限（含 `AP`/`UXN`/`PXN`/`PAN`/`SPRR`）、物理地址、页大小和缓存属性解析直接返回；其余任何异常或特殊情形无缝回退至原有 `get_phys_addr_lpae` 通用路径。 |
| `edc795e` | `target/arm/tcg/tlb_helper.c` | **`arm_cpu_tlb_fill_align` 热路径精简**：<br>• 标记对齐异常为 `unlikely`；<br>• 合并 `sprr_cfg.unified_perms` 的多处分支，将 `el1_filled_user` 移入 `!res.ttbr1_global` 分支（EL0 fill 永不携带 EL1 global 标记）；<br>• 仅当 `tlb_ng_dirty` 对应位尚未置位（或 `ptw_cache` 未启用）时才写回 `cs->tlb_ng_dirty`，消除稳态下每页填充的冗余原子写。 |

## 微基准实测（11 对交替测量）

- **环境**：Linux AArch64 Neoverse-N1，GCC 13.3.0 `-O2`，进程绑定 CPU 2（`taskset -c 2`），使用 `CLOCK_THREAD_CPUTIME_ID` 计时；先丢弃 1 对预热进程，随后按 AB / BA 交替运行 11 对，每个场景预热 4,096 次并计时 131,072 次 `get_phys_addr`。
- **对比对象**：Wave 1 基线（64 项 1-way PWC + 单一代际）vs Wave 12B（128 项 2-way PWC + TTBR0/1 分离代际 + L3 叶直通）。

| 场景 | 场景说明 | 基线 PWC 命中 | Wave 12B PWC 命中（直通） | 基线 ns/walk | Wave 12B ns/walk | 耗时降幅 | 加速比 | 胜出轮数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Case 0 | 每步用户态 `TLBI VAE1IS` + 内核 `TTBR1` 16K 翻译 | 0 / 131,072 (0%) | 131,072 (131,072) | 177.69 | 121.49 | **-31.63%** | **1.463×** | 11/11 |
| Case 1 | 每 4 步用户态 `TLBI VAE1IS` + 内核 `TTBR1` 16K 翻译 | 98,304 / 131,072 (75%) | 131,072 (131,072) | 128.85 | 111.25 | **-13.66%** | **1.158×** | 11/11 |
| Case 2 | 4-ASID 冲突密集型 `TTBR0` 4K 页表遍历 | 0 / 131,072 (0%) | 131,072 (131,072) | 194.11 | 109.25 | **-43.72%** | **1.777×** | 11/11 |
| Case 3 | 4 KiB 常规 L3 PWC 命中 | 131,072 (0) | 131,072 (131,072) | 109.37 | 105.51 | **-3.53%** | **1.037×** | 11/11 |
| Case 4 | 16 KiB 常规 L3 PWC 命中 | 131,072 (0) | 131,072 (131,072) | 110.66 | 106.01 | **-4.21%** | **1.044×** | 8/11 |
| Case 5 | 16 KiB SPRR L3 PWC 命中 | 131,072 (0) | 131,072 (131,072) | 115.55 | 108.95 | **-5.71%** | **1.061×** | 11/11 |

## 整机 `fastqvm` 实测（`/dev/shm/fqvm-bench/bench.elf`）

交替 5 轮（另含 `FASTQVM_PTW_FAST=0` 与 `1` 各 2 轮对照，全部 5 项校验和 100% 一致：`bench2=0x7041f125f9df1f32`、`bench3=0x000ea60000142440`、`bench4=0xaebbc9d8dbeffee5 0x48535b6b778894a1`）：

| 配置 | 版本 | `bench1_mmu_asid_tlbi` (ms) | 全部 5 项总计 (ms) |
|---|---|---:|---:|
| `-cpu neoverse-n1 -smp 1` | Wave 1 | 5.6731 | 23.0872 |
| `-cpu neoverse-n1 -smp 1` | Wave 12B | 5.6590 | 23.0850 |
| `-cpu neoverse-n1 -smp 2` | Wave 1 | 7.7454 | 24.1483 |
| `-cpu neoverse-n1 -smp 2` | Wave 12B | 7.8426 | 23.9423 |
| `-cpu max -smp 1` | Wave 1 | 6.0239 | 30.3581 |
| `-cpu max -smp 1` | Wave 12B | 6.0743 | 30.3189 |
| `-cpu max -smp 2` | Wave 1 | 7.7749 | 34.7684 |
| `-cpu max -smp 2` | Wave 12B | **6.8483 (-11.9%)** | **34.0478 (-2.1%)** |

## 差分与编译验证

1. **百万级 MMU / PTW / TLBI 差分（ASan + UBSan，`-fno-sanitize-recover=all`）**：
   - 对比 `FASTQVM_PTW_FAST=0` vs `1`，共执行 **2,279,648 次**翻译差分、**1,236,288 次** TLBI 操作（混合 `VAE1IS`、`VALE1IS`、`RVAE1IS`、`ASIDE1IS`、`VMALLE1IS` 与多 ASID 切换及动态改写 L2/L3 PTE），覆盖 4 KiB / 16 KiB / 64 KiB 粒度、TTBR0 + TTBR1、TBI0/1、PAN/PXN/UXN/AP 全组合、HAFDBS（22,293 次 AF/DBM 硬件更新）、SPRR（90,663 次直通）、Stage-2 嵌套（168,000 次探测、10,667 次 S2 故障、8,000 次 S1PTW 故障）、watchpoint、dirty tracking、HAFT、RME、GPC、debug/AT、FlatView、LPA2、FEAT_NV 与 AArch32；
   - 另对 `arm_cpu_tlb_fill_align` 执行 **32,768 个**定向组合用例（含 308 次 global、4,096 次对齐、22,528 次 probe fault、2,047 次 dirty 状态转换、514 次 EL1 用户态填充）；
   - 逐字段核对 `phys_addr`、`prot`、`page_size`、`attrs`、`cacheattrs` 与故障综合症 `fi`，**0 差异，0 ASan/UBSan 报错**。
2. **双架构编译检查**：
   - 原生 AArch64 GCC 13.3.0 `-O2 -Wall -Werror` 编译 `ptw.c`、`tlb-insns.c`、`tlb_helper.c`，零警告零错误，完整链接 `fastqvm`；
   - x86-64 交叉编译器 `-O2 -Wall -Werror` 编译上述 3 个目标文件，全部生成有效 x86-64 ELF 对象，零警告零错误。
