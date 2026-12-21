# iOS 26.6.2 UI 流畅度排障记录与后续优化计划（2026-12-18）

本文档记录在 Windows x64 宿主（`PhoneC-Media`，iOS 26.6.2 `vresearch101`，6 vCPUs，3 GiB RAM，`786x1704@60`，NVIDIA RTX 5060 Laptop + `reims_vgpu_c.dll`）上针对桌面左右滑动卡顿（原始 `02-左右滑动.gif` 约 2–3 FPS，基线复测 `4.29 FPS` / 最大帧间隔 `522.8 ms`）与控制中心下拉发涩（基线 `10.07 FPS` / 最大帧间隔 `163.8 ms`）的实测定位、已完成修复，以及交由服务器端继续推进的后续优化方案。

---

## 1. 本次提交已完成并实机验证的修复

已落地在当前分支 `sni/vphone-port-1217`：

1. **`chardev/char-win-stdio.c`：消除 `win_stdio_thread` 100% 占核空转与跨线程竞态**
   - 根因：Windows 上 `stdin` 重定向到 `NUL` 或已关闭管道时，同步 `ReadFile` 返回 `TRUE` 且 `dwSize == 0`，原代码 `continue` 导致空转吃满 1 整个宿主核；同时线程退出时直接在子线程调用了无锁的 `qemu_del_wait_object()`。
   - 修复：`if (!ret || !dwSize) break;` 直接退出读线程，并将 `qemu_del_wait_object(stdio->hInputReadyEvent, ...)` 移至主线程 `char_win_stdio_finalize()`（先回收 `hInputThread` 再删事件与关句柄）。
   - 实机验证：`QueryThreadCycleTime` 确认原 100% 空转线程彻底消失，VM 静置总负载降至 `0.36 Gcyc/s`。

2. **`include/qemu/timer.h`（`get_clock()`）与 `target/arm/cpu.c`（`gt_ticks_to_ns()`）：消除热点 128 位软件除法 `__udivti3`**
   - 根因：原版桌面滑动期间 Windows RIP 采样显示 `__udivti3` / `__udivmodti4` 是 `fastqvm.exe` 头号 C 热点，来自 Windows 10 MHz QPC 的 `muldiv64(ti.QuadPart, 1e9, clock_freq)` 与 ARM 24 MHz Generic Timer 的 `muldiv64_round_up(ticks, 1e9, hz)` 运行时除数。
   - 修复：
     - `get_clock()` 对 `clock_freq == 10000000` 走 `ti.QuadPart * 100` 快路径；
     - `gt_ticks_to_ns()` 对 `hz == 24000000` 走常量除数 `muldiv64_round_up(ticks, 125, 3)`。
   - 实机验证：`llvm-objdump` 确认两者分别生成 `imulq $0x64` 与 `mulxq` 魔数乘（0 `__udivti3`）；实机滑动期间 15,828 次 RIP 采样中 `__udivti3` / `__udivmodti4` 命中次数已降为 **0**。

3. **`hw/display/apple-gfx-mmio.c`：为 `iomem_iosfc` 启用无锁 MMIO**
   - 根因：`apple-gfx.c` 已对 `iomem_gfx` 开启 `memory_region_enable_lockless_io`，但 `apple-gfx-mmio.c` 的 `iomem_iosfc` 未开启，导致 IOSurface MMIO 访问争抢 BQL。
   - 修复：初始化后调用 `memory_region_enable_lockless_io(&s->iomem_iosfc)`，并将 `s->common.mapper_used = true` 改为 `qatomic_set(&s->common.mapper_used, true)`。

4. **运行时配置确认**：关闭 `FASTQVM_CPU_PROFILE=1`（消除每 23 ms 强制出链采样及 >100 MB `engine.log` 写入开销）。

### 实机 A/B 对比（Windows 11，Ryzen 9 8940HX 绑 CCD1 `0xffff0000`）

| 场景 | 基线（旧引擎 PID 30996，静置，`CPU_PROFILE=1`） | 本次修复后（新引擎 PID 26148，刚启动后台负载 `9.56 Gcyc/s` 时） | 变化 |
| --- | --- | --- | --- |
| `win_stdio_thread` 占核 | `1.00 核` | `0.00 核`（完全静置整机 `0.36 Gcyc/s`） | 消除 |
| 桌面左右滑动 (`avg_fps`) | `4.29 FPS` | `5.26 -> 6.44 FPS`（r2/r3） | `+50%` |
| 桌面左右滑动 (`max_gap`) | `522.8 ms` | `301.1 ms`（r3） | `-42%` |
| 控制中心下拉 (`avg_fps`) | `10.07 FPS` | `12.26 FPS` | `+22%` |
| 控制中心下拉 (`max_gap`) | `163.8 ms` | `121.7 ms` | `-26%` |

注：新引擎完全静置（`0.36 Gcyc/s`）下的 QMP 滑动复测因验收机关机中断，待下次开机补齐。另记录宿主机当前 Windows 平衡电源计划 `PROCTHROTTLEMAX=95%`（插电）会禁用 AMD 睿频、锁频 ~2.15–2.28 GHz；该设置未改动，后续 A/B 验收需保持同一电源策略以免混入外部变量。

---

## 2. 最新桌面滑动 RIP 采样定位（下一号主瓶颈）

在完全静置（`0.36 Gcyc/s`）的 PID `26148` 上连续执行 QMP 桌面左右滑动（窗口 `4.02 s`），对 6 个 vCPU 进行 RIP 采样：

- 模块分布（总采样 `15,828`，非等待态 `2,839`）：`ntdll.dll` 82.1%、`<TCG>` 11.8%、`fastqvm.exe` 6.1%（`965` 次）。
- 客体进程 CPU 消耗（`4.02 s` 内合计 `6.14 s`）：
  - `SpringBoard`: `2.59 s`
  - `vphoned`: `1.81 s`（另注：5.0 s 静置前后各调一次 `processes.list` 也消耗了 `1.815 s`，详见 P2）
  - `backboardd`: `0.84 s`
  - `com.apple.AppleU`: `0.31 s`
  - `kernel_task`: `0.19 s`
- **`fastqvm.exe` C 符号 Top 20（`n=965`，SoftMMU TLB 未命中 + 页表遍历合计 >65%）**：
  - `get_phys_addr_nogpc`: `148 (15.3%)`
  - `tlb_set_page_full`: `71 (7.4%)`
  - `probe_access_internal`: `57 (5.9%)`
  - `mmu_lookup1`: `56 (5.8%)`
  - `victim_tlb_lookup`: `48 (5.0%)`
  - `do_ld_8`: `31 (3.2%)`
  - `S1_ptw_translate`: `28 (2.9%)`
  - `helper_vphone_lookup_fast`: `22 (2.3%)`
  - `tb_lookup_ptr`: `21 (2.2%)`
  - `helper_vphone_ibc_miss`: `20 (2.1%)`
  - `arm_cpu_tlb_fill_align`: `20 (2.1%)`
  - `aa64_va_parameters`: `19 (2.0%)`
  - `address_space_translate_internal`: `19 (2.0%)`
  - `cpu_physical_memory_get_dirty_flag`: `18 (1.9%)`
  - `find_next_bit`: `18 (1.9%)`
  - `helper_access_check_cp_reg`: `15 (1.6%)`
  - `do_ld4_mmu`: `14 (1.5%)`
  - `rebuild_hflags_a64`: `14 (1.5%)`
  - `get_phys_addr`: `13 (1.3%)`
  - `mmu_lookup`: `12 (1.2%)`
  - `address_space_translate_for_iotlb`: `11 (1.1%)`
  - `get_S1prot`: `10 (1.0%)`
  - `pte_to_sprr_prot_is_guarded`: `9 (0.9%)`

### 根因剖析

1. **ASID 切换直接清空全部 EL0 TLB**：
   - 现有 `target/arm/helper.c:2952-2963`（`vmsa_ttbr_write`）和 `accel/tcg/cputlb.c:456-472`（`tlb_flush_asid_switch`）已经为 Jump Cache 做了按 ASID 分代（`tcg_switch_jmp_cache`），且对 EL1 内核态（`E10_1` / `E10_1_PAN` / `GE10_1` / `GE10_1_PAN`）做了全局保留；
   - **但 SoftMMU TLB 没有 ASID 维度**，每次 `TTBR0_EL1` 切换 ASID 时仍把 EL0 模式（`ARMMMUIdx_E10_0` / `ARMMMUIdx_GE10_0`）整表清空（此前监控 `tlb_part` 约 `5,576 次/s`）。
   - 桌面滑动动画期间 `SpringBoard` 与 `backboardd` 在 6 个 vCPU 上高频交替运行，导致每切一次进程就彻底丢弃对方刚刚填热的 EL0 TLB，触发雪崩式 4 级页表重走（`get_phys_addr_nogpc` + `S1_ptw_translate` + `tlb_set_page_full`）。
2. **`TLBI_ASIDE1IS` / `TLBI_ASIDE1` 过宽全刷**：
   - `target/arm/tcg/tlb-insns.c:642-647` 与 `683` 将 `TLBI_ASIDE1IS` / `TLBI_ASIDE1` 直接挂到 `tlbi_aa64_vmalle1is_write` / `tlbi_aa64_vmalle1_write`，忽略寄存器值中的 `ASID = value[63:48]`，每次回收/刷新单个 ASID 都会把所有 vCPU 的 EL1+EL0 TLB 全部刷空。
3. **注**：Windows 构建未启用 `SINAPIS_TCG_SHADOW`（`config-host.h` 无定义），因此优化重心应放在原生 SoftMMU TLB 与页表填充路径，而非 Linux 专用 shadow alias。

---

## 3. 后续开发计划（服务器端执行，按优先级 P0 → P3）

### P0（最高收益）：Per-ASID EL0 SoftMMU TLB 银行化（O(1) 指针切换）+ 精准 `TLBI ASIDE1`

**目标**：消除 `SpringBoard` / `backboardd` 等高频进程切换导致的 EL0 SoftMMU TLB 清空风暴，把 `get_phys_addr_nogpc` + `tlb_set_page_full` + `S1_ptw_translate` 的总占比压下来。

#### 设计方案

1. **数据结构（`include/hw/core/cpu.h`、`accel/tcg/cputlb.c`）**
   - 为每个 `CPUState`（仅对目标需要的非全局用户模式，至少覆盖 `ARMMMUIdx_E10_0` 与 `ARMMMUIdx_GE10_0`，也可通过 `mmu_idx` 掩码通用化）增加小型 Per-ASID TLB Bank 缓存（建议默认 `N = 8` 槽，可通过环境变量 `FASTQVM_ASID_TLB_BANKS=0|4|8|16` 配置，设为 `0` 完全退回现有逻辑，方便 A/B 对照）。
   - 每个 bank 槽保存一个完整 `CPUTLBDesc` 快照 + `CPUTLBDescFast` 指针/掩码：
     - `uint32_t asid;`
     - `bool valid;`（标记槽内翻译是否仍有效；失效时仅置 `valid = false`，把 `memset` 延迟到真正复用该槽时）
     - `bool dirty;`（是否含非空条目，用于快判 `tlb_reset_dirty` / 页失效跳过）
     - `uint64_t lru_seq;`（淘汰最久未用槽）
     - `uintptr_t mask;`、`CPUTLBEntry *table;`、`CPUTLBEntryFull *fulltlb;`
     - `CPUTLBEntry vtable[CPU_VTLB_SIZE];`、`CPUTLBEntryFull vfulltlb[CPU_VTLB_SIZE];`
     - `vaddr large_page_addr, large_page_mask;`、`size_t n_used_entries, vindex;`、`unsigned int filled_count, filled[16];`、`uint16_t split_hits[3];`
   - 内存预算：每个 bank 固定或动态上限 2048 项（`CPU_TLB_DYN_MAX_BITS` 若更大需对休眠 bank 限制或直接按需分配）：`8 banks × 2 EL0 modes × 2048 entries × (32 + 48) B ≈ 2.5 MiB / vCPU`，6 vCPU 约 `15 MiB`，完全可控。
   - **重要约束**：不要改变 `CPUTLBDescFast` / `CPUTLB` 中 JIT 依赖的负偏移布局（`CPUNegativeOffsetState` 里 `f[mmu_idx].mask` 和 `f[mmu_idx].table` 位置保持原样），Bank 数组放到 `CPUState` 普通正偏移字段中。切换时仅在 `cpu->neg.tlb.c.lock` 下做 O(1) 结构/指针交换，TCG 生成代码零改动。

2. **切换路径（`tlb_flush_asid_switch`）**
   - 在 `target/arm/helper.c:2961` 调用 `tlb_flush_asid_switch(CPU(cpu), new_asid, keep)` 时：
     - 对属于可 bank 化集合且不在 `keep` 中的 `mmu_idx`（即 `E10_0`、`GE10_0`）：
       1. 若 `new_asid == cur_asid`（同 ASID 复用），不刷不换；
       2. 将当前活动 `(fast, desc)` 存入对应 `cur_asid` 的 bank 槽（若 `cur_asid` 有效且当前 `mmu_idx` 有内容）；
       3. 在 bank 中查找 `new_asid`：
          - **命中且 `valid == true`**：O(1) 交换该槽的 `table/mask/fulltlb/vtable/...` 到活动 `(fast, desc)`，同步维护 `cpu->neg.tlb.c.dirty` 位，**跳过 `tlb_mmu_flush_locked`**；
          - **未命中或 `valid == false`**：挑一个空闲/无效/LRU 槽作为目标承载，将原槽内存清空（`tlb_mmu_flush_locked`）并切入为活动表；
     - 对其余不在 `keep` 且未 bank 化的 `mmu_idx`，沿用原有 `tlb_flush_one_mmuidx_locked`。
     - `tcg_switch_jmp_cache(cpu, new_asid)` 保持不变。

3. **严格正确性不变式（必须逐条实现并代码审查，防止静默访存错乱）**
   - **不变式 A（全刷与非 ASID 切换刷）**：
     - 除 `tlb_flush_asid_switch()` 外的任何 `tlb_flush`、`tlb_flush_by_mmuidx*`、`tlb_flush_all_cpus*`、`vmsa_tcr_ttbr_el2_write`、`vttbr_write`、`SCTLR/TCR/MAIR` 改写触发的刷新，对受影响的 `mmu_idx` 必须将 **全部 bank 槽置 `valid = false`**（在 `tlb_c.lock` 下仅 O(N) 置位，不需要立刻 `memset`）。
     - `target/arm/helper.c:2928-2931` 若 `TTBR0_EL1` 基址变化但 **ASID 未变化**（`changed && !asid_changed`），当前 QEMU 依赖 guest 发 `TLBI`；注意若 `vmsa_ttbr_write` 在某情形下换了 `TTBR0` 且带旧 ASID，不可误留旧 bank（按架构规范，换同 ASID 页表前 OS 必须 `TLBI ASIDE1`，对应不变式 B）。
   - **不变式 B（按页 / 按范围失效：`TLBI VAE1*` / `VAAE1*` / `VALE1*` / `VAALE1*`）**：
     - `tlb_flush_page_by_mmuidx_work` / `tlb_flush_range_by_mmuidx_work` 除刷当前活动表外，**必须同步清理所有 `valid && dirty` 的休眠 bank 中对应 VA/range 的条目**（若命中该 bank 的 `large_page` 区域，直接置该 bank `valid = false`；否则直接定位 `table[idx]` + 8 项 `vtable` 清除匹配项——8 槽探测成本极低且对带 ASID 与不带 ASID 的 `VAAE1`/`VAALE1` 全部 100% 安全）。
     - 进阶：若将 `TLBI VAE1*` / `VALE1*` 的 `asid` 传下去，可只清匹配该 `asid` 的 bank（先做全有效 bank 单页清确保零风险，确认性能后再按需细化）。
   - **不变式 C（拆分 `TLBI_ASIDE1IS` / `TLBI_ASIDE1`）**：
     - 修改 `target/arm/tcg/tlb-insns.c:642-647` 与 `683`（及对应的 `NXS` / `OS` 变体，检查所有 `TLBI_ASIDE1*` 定义）：
       - 提取 `uint32_t asid = extract64(value, 48, 16);`；
       - 新增 `tlb_flush_asid_by_mmuidx_all_cpus_synced(cs, el0_and_ng_mask, asid)`（本地非广播版同理）；
       - 各 vCPU 执行时：若当前活动 ASID == `asid`，刷当前 EL0 表（且若 `env->tlb_ng_dirty` 非 0 则也刷对应脏 EL1 表，或保守对 `tlb_ng_dirty` 清零）并使 Jump Cache 失效；若休眠 bank 中存在 `bank->asid == asid`，仅将该 bank 置 `valid = false`；**不刷新 EL1 全局 TLB，也不波及其他进程的休眠 bank**。
   - **不变式 D（跨核 `tlb_reset_dirty` / 自修改代码写保护）**：
     - `accel/tcg/cputlb.c:1389-1419` 的 `tlb_reset_dirty(CPUState *cpu, uintptr_t start, uintptr_t length)` 在 `cpu->neg.tlb.c.lock` 下运行。
     - 必须同样遍历所有 `valid && dirty` 的休眠 bank，对其 `table`（利用 `filled_count` 快速路径）与 `vtable` 调用 `tlb_reset_dirty_range_locked()`，避免休眠 bank 切回后携带过期可写权限、漏触发 `TLB_NOTDIRTY` 导致 JIT 代码页未失效。
   - **不变式 E（生命周期与资源释放）**：
     - `tlb_init()` 初始化 bank 状态（可惰性分配，仅在首次切换时分配 `table`/`fulltlb`，避免未用模式浪费内存）；
     - `tlb_destroy()` 在释放主表同时释放全部已分配的 bank `table` 和 `fulltlb`。
   - **不变式 F（动态表大小与 `tlb_mmu_resize_locked`）**：
     - 避免每次切出/切入触发 resize 抖动；休眠 bank 保留各自的 `mask` 与 `window_*`，仅在发生真实 flush（非 bank 命中切换）时调用 `tlb_mmu_resize_locked`。
   - **可观测性**：
     - 在 `CPUTLBCommon` 或按环境开关统计 `asid_bank_hit` / `asid_bank_miss` / `asid_bank_evict` / `asid_bank_inval`，方便确认桌面滑动时 bank 命中率是否达到预期（目标 >85%）。

---

### P1（次高收益）：ARM64 页表遍历与 SoftMMU 填充热路径优化

在 P0 落地后，冷未命中与首次填充路径仍会走 `get_phys_addr_nogpc` + `S1_ptw_translate` + `victim_tlb_lookup` + `tlb_set_page_full`：

1. **检查 `victim_tlb_lookup`（当前占 C 采样 5.0%）与 `CPU_TLB_DYN_MIN_BITS` / `CPU_TLB_DYN_DEFAULT_BITS`**：
   - 检查 EL0 TLB 在桌面滑动期间的实际表大小（是否被动态缩表压回较小尺寸导致大量哈希冲突进 victim TLB）。
   - 在 `cputlb.c` 中核对 `tlb_mmu_resize_locked` 的缩表阈值与 `split_hits` 扩容触发条件，评估提高 `vphone_tcg_defaults()` 下 EL0/EL1 初始与最小 TLB 尺寸（如 256 -> 1024 或 2048 项）的收益与内存代价。
2. **检查 `target/arm/ptw.c` 与 `target/arm/helper.c` 中的热路径冗余**：
   - `get_phys_addr_nogpc` (15.3%)、`aa64_va_parameters` (2.0%)、`get_S1prot` (1.0%)、`pte_to_sprr_prot_is_guarded` (0.9%)、`rebuild_hflags_a64` (1.5%)。
   - 检查 `vresearch101`（单一 Stage-1、16 KiB 页、无 EL2/EL3、无 RME/GPC）路径上是否可以减少重复寄存器解析或分支预测失败；检查 `S1_ptw_translate` 读页表描述符时是否每次都走完整 `address_space_ldq_le` 翻译链（可评估对 RAM 物理页表基址做 fast host pointer 缓存或减少重复 `address_space_translate_internal` 调用，须严格检查内存区域代数 `flatview` 有效性）。

---

### P2（客体侧排查，需配合 `sinapis` 仓库）

- 实测 5.0 s 静置窗口内（仅头尾各调用一次 `processes.list`）`vphoned` 消耗 `1.815 s` CPU；4.02 s 滑动窗口内（含头尾 `processes.list`）消耗 `1.81 s` CPU。
- 服务器端需检查 `vphoned` 源码：
  1. 确认 `1.8 s` 是 `processes.list` 本身单次调用开销（~0.9 s/次），还是 `vphoned` 后台常驻循环持续占核；
  2. 检查 `input.touch` / `input.swipe` 在高频触控注入时的 CPU 开销与事件节流，确认不会在滑动手势期间抢占 `SpringBoard` / `backboardd` 的 vCPU。

---

### P3：编译自检与回 Windows 真机验收清单

#### 服务器端完成后必过自检
1. Linux x64 与 Windows x64（MinGW/clang64 或 CI 交叉编）均无新增告警/编译错误。
2. 静态核查：确认 `CPUNegativeOffsetState` 偏移约束（`QEMU_BUILD_BUG_ON`）全部通过，无跨架构（非 ARM / 非 MTTCG）编译破坏。
3. 单元测试/冒烟（若服务器有 Linux KVM/TCG 冒烟环境）：重点覆盖多线程进程切换、频繁 `mmap/munmap/mprotect`（验证 `TLBI VAE1IS` / `ASIDE1IS` 正确性）、JIT 自修改代码（验证 `tlb_reset_dirty` 跨核正确性）。

#### 回到 Windows 验收机后执行（统一电源计划与静置条件）
1. 确认 VM 完全静置（`Host idle < 1.0 Gcyc/s`）后，按相同脚本运行：
   - 对照组：`FASTQVM_ASID_TLB_BANKS=0`
   - 实验组：`FASTQVM_ASID_TLB_BANKS=8`（及按需测 `16`）
2. 必测指标：
   - QMP 桌面左右滑动 3 轮：`avg_fps`、`med`、`p90`、`max_gap`；
   - 控制中心下拉：`avg_fps`、`max_gap`；
   - Active swipe RIP 采样：验证 `get_phys_addr_nogpc` / `tlb_set_page_full` / `S1_ptw_translate` 占比显著下降，且 bank 命中率符合预期；
   - 稳定性验证：连续切换 设置 / 照片 / Pebrel / 主屏、解锁锁屏、安装/启动 App 无客体 panic、花屏或进程崩溃。
