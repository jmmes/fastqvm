# FastQVM Fastmem 性能倒退根因分析与 ARM64→x86-64 持续提速路线图（2026-12-19）

## 1. 为何此前 Windows Fastmem（`SINAPIS_TCG_SHADOW`）启用后反而更卡更慢

通过对 `accel/tcg/sinapis-shadow.c.inc`、`accel/tcg/sinapis-fault.c.inc`、`backends/hostmem-sinapis-windows.c`、`include/exec/tlb-common.h` 与 `tcg/i386/tcg-target.c.inc:2657-2750` 的完整源码审计，定位出 4 个叠加的架构性负优化：

1. **Windows 默认 `auto_layout` 退化为 `indexed` 模式，实为“更慢的二次 SoftMMU 查表”**：
   - 常规 SoftMMU 一次访存生成 6 条 x86-64 指令，访问紧凑的 32 字节 `CPUTLBEntry`（同缓存行，动态扩容至 1024–4096 项）。
   - `indexed` 模式在常规 SoftMMU 之前插入了 8 条 shadow tag 检查指令（`mov + shr + and 511 + mov + and + cmp shadow_read_tag[idx] + jne + ld shadow_page_addend[idx]`）。
   - 更致命的是，`shadow_read_tag[512]` / `shadow_write_tag[512]` / `shadow_page_addend[512]` 共 **12 KiB/mmu_idx** 直接内嵌在 `CPUTLBDescFast`（`CPUNegativeOffsetState`）内，使每个 vCPU 负偏移区膨胀至 ~150 KiB，远超 32–48 KiB L1 D-Cache。
   - 窗口容量被锁死在 **512 槽 × 16 KiB = 8 MiB**；iOS 的 `dyld_shared_cache` + 堆 + 栈 + `IOSurface` 跨越数百 MiB 虚拟地址，绝大多数访存必然 miss 8 MiB 窗口，被迫走完“8 条 shadow 指令 miss → 跳转冷路径 → 再走 6 条 SoftMMU 指令”的双倍开销路径。
2. **Windows 64 KiB 映射粒度与 16 KiB iOS 页错配 + VEH 缺页停顿**：
   - 在 `fault` / `fault64` 模式下，Windows `MapViewOfFileEx` 最小粒度为 64 KiB（`dwAllocationGranularity`），4 个连续 16 KiB 客体页才可组成一个视图；一次 `VEH`（`AddVectoredExceptionHandler`）内核往返消耗 3,000–10,000 周期，且 `sinapis-fault.c.inc:83` 在 `group64` 下单次缺页即关闭整个 `shadow_range` 门控并触发高昂的 `UnmapViewOfFile`/`MapViewOfFileEx` 跨核 TLB shootdown。
3. **`CF_SINAPIS_WINDOW` 动态翻转导致 TB 缓存分裂翻倍**：
   - `sinapis-shadow.c.inc:80-84` 通过开关 `cpu->tcg_cflags` 中的 `CF_SINAPIS_WINDOW` 控制窗口启用，导致同一份热代码在 TB 缓存中被翻译两套，有效 I-Cache 与 TB 缓存容量减半。
4. **每次 TLB Refill 叠加投票采样与批量清空**：
   - `sinapis_shadow_sample()` 在每次 SoftMMU refill 路径上维护投票、反复 `sinapis_drop_aliases()` 并大块 `memset(shadow_read_tag, -1, 4096)`，进一步放大 TLB miss 惩罚。

---

## 2. 正确的 Fastmem 与 ARM64→x86-64 提速演进路线

### Wave 1（已展开，直击 2026-12-19 实机采样热点）
1. **Track 3 — 修复 `e5063bc` ASID Bank 9.2× 误杀 Bug + 跨核无 STW 屏障 + TLB 下限扩容（`accel/tcg/cputlb.c`、`include/exec/cputlb.h`）**：
   - 修复 `tlb_range_hits_large_page()` 在 iOS TBI（`bits == 56 < 64`）时无条件返回 `true` 的缺陷，改为精确低 `bits` 位掩码区间重叠判定；
   - 新增按 ASID 过滤的 `tlb_flush_range_asid_by_mmuidx*` / `tlb_flush_page_bits_asid_by_mmuidx*`；
   - 新增 `tlb_asid_try_remote_elide_*`：对远端未运行目标 ASID 的 vCPU，持锁原地清休眠 Bank + 延迟 Jump Cache 失效，直接消除跨核 STW `tlb_barrier_broadcast`；
   - 新增 `FASTQVM_TLB_MIN_BITS`（`vphone_tcg_defaults()` 默认 `10` = 1024 项），消除 256 项小表冲突与 5.0% `victim_tlb_lookup` 热点。
2. **Track 1 — Stage-1 页表遍历与 VA 参数加速（`perf/wave1-ptw-pwc`）**：
   - `S1_ptw_translate` 主 RAM Host 指针直读快路径（绕开每级 `probe_access_full_mmu` → `mmu_lookup1`）；
   - Per-CPU L1/L2 Page Walk Cache（PWC，将 3–4 级页表遍历压缩为 1 级查表）；
   - Per-MMU-Idx `aa64_va_parameters` 缓存（消除 2.0% 重复寄存器解析）。
3. **Track 2 — JIT 热路径与向量直译（`perf/wave1-jit-hotpaths`）**：
   - 2-Way Inline IBC / Return Address Stack 预测（直击 6.6% `vphone_lookup_fast` + `ibc_miss` + `tb_lookup_ptr`）；
   - 消除 EL0 高频系统寄存器 `helper_access_check_cp_reg`（1.6%）；
   - 扩展 `tcg/sinapis-neon.c.inc` + `tcg/i386/tcg-target.c.inc` 的位精确 x86-64 SSE/AVX2 NEON 直译。

### Wave 2（Wave 1 集成编译验收后立刻启动）
1. **AArch64 `LDP`/`STP` 同页合并单次 SoftMMU TLB 查表**（将占 ARM64 访存指令 30%+ 的成对访存从 2 次查表压成 1 次，零系统调用、全地址空间生效）；
2. **全新“零系统调用、零 VEH”的内核线性直映区 Fastmem（Linear Physmap Fastmem）**：
   - 针对 XNU `TTBR1` 连续物理直映区（整块 3 GiB RAM 在宿主上连续映射），在生成代码中仅需 2 条指令（`sub va, physmap_base; cmp ram_size; jae softmmu`）即可直达 `[va + const_addend]`，零 tag 表、零 L1D 膨胀、零 64 KiB 粒度冲突、零 `CF_SINAPIS_WINDOW` TB 分裂；
3. **ARM64e PAC（`PACIA`/`AUTIA`/`XPACI`）与高频 `rebuild_hflags_a64` 优化**；
4. **`vphoned` P2 CPU 占用排查**（确认 `processes.list` 与高频 `input.swipe` 占核原因，避免触控注入抢占 `SpringBoard` vCPU）。
