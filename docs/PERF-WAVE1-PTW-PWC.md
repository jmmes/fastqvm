# Wave 1 · ARM Stage-1 页表遍历缓存

[桌面滑动采样](PLAN-IOS-UI-FLUIDITY-1218.md)显示，SoftMMU 未命中后，页表遍历、物理页探测和地址参数解码占用较多 CPU 时间。此改动让同一张 L3 页表覆盖的地址共享上层遍历结果。对符合条件的 RAM，4 KiB 四级表和 16 KiB 三级表命中 PWC 后均只读取一次 L3 描述符，调用 `probe_access_full_mmu()` 零次。原子写回发生竞争时仍会重试。

## 启用与对照

`FASTQVM_PTW_FAST` 在 vCPU realize 时读取。未设置或值为 `1` 时启用三项缓存。精确值 `0` 关闭全部缓存，保留原参数解码、逐级探测、系统寄存器直接写入方式和 TLBI 行为。切换后需重新启动虚拟机进程。

Windows PowerShell 中，先设置 `$env:FASTQVM_PTW_FAST = "0"` 并按原命令启动对照组。退出后设置 `$env:FASTQVM_PTW_FAST = "1"`，用相同镜像和参数启动实验组。两组保持 vCPU 数、CPU 亲和性、电源策略、ASID TLB 分槽配置和采样方式一致。待后台负载稳定后，重复相同的桌面滑动与控制中心下拉操作，比较平均 FPS、最大帧间隔和 PTW 相关符号的采样次数。

## 缓存与查找顺序

64 位宿主的 ARM 系统模式 TCG 在非 M-profile vCPU 上分配 `ARMPTWCache`。只有指针位于 `ARMCPU` 普通字段末尾，缓存不进入迁移状态。Linux arm64 单测中每个缓存占 5,232 字节。`CPUARMState`、`CPUState` 和 `CPUNegativeOffsetState` 布局保持原样。仅当 `CONFIG_TCG`、`CONFIG_SOFTMMU` 和 64 位指针条件同时成立时编译快路径。

### 1. AArch64 地址参数

`ptw_va_parameters()` 为每个完整的 `ARMMMUIdx` 保存两组 `ARMVAParameters`。索引保留 GXF 和 Stage-1 专用索引位，避免与低位相同的 SoftMMU 索引混用。首次访问调用原解码器，双地址范围按 VA[55] 选槽，单范围固定用槽 0。

每个索引共用一个有效位，并核对 `regime_tcr()` 和 EL1 是否为 AArch32。前者包含 Secure Stage-2 从 VTCR/VSTCR 合成的字段。EL、是否为用户访问和 E0PD 的适用性由索引决定，CPU 特性由已实现的 ID 寄存器决定。数据访问保存 TBI，取指按所选范围的 TBID 修正副本。SCTLR 的 EE 在遍历时单独读取。调试访问直接调用原解码器。开启 `CONFIG_DEBUG_TCG` 且保留断言时，每次使用缓存都与原函数逐字段比较 12 个结果字段。

### 2. 两槽 RAM 区间表

`ptw_ram_cache()` 只接受非调试、非安全空间、单阶段 LPAE 遍历，要求页表访问索引为 `ARMMMUIdx_Phys_NS`。Stage-2 自身、RME、无地址空间、有 watchpoint 或全局脏页跟踪开启时跳过。该分支用 `cpu_isar_feature(aa64_rme, cpu)` 检测 RME。

- 未命中时，`S1_ptw_translate()` 正常调用 `probe_access_full_mmu()`。只有返回标志为零、物理地址恒等映射、页大小和 `PAGE_RWX` 符合 Phys_NS、地址空间和主机指针匹配时才考虑填充。
- 区间取自 `full->section` 的页对齐边界。排除 MMIO、ROMD、RAM device、IOMMU、子页、受保护 RAM、guest_memfd、可丢弃内存及附加脏页记录。允许 TCG 为普通 RAM 默认设置的 `DIRTY_MEMORY_CODE`。每个描述符按 8 字节对齐，区间尾部不会跨界。
- 命中时直接计算 `host = ram->ptr + (addr - base)`，返回原物理地址、NonSecure 和当前字节序。Phys_NS 的写权限来自 `full->prot`。只读区间仅供无需硬件写回的遍历使用，可能更新 AF/DBM 时回到原探测路径。
- 每次遍历在 RCU 读锁下比较非安全地址空间 `cs->as` 的当前 FlatView。槽 0 先填，两槽共用同一视图。`address_space_cache_init()` 持有 FlatView 和 MemoryRegion 引用，填充时复核视图、完整区间长度、`MemoryRegionSection_eq()` 和主机地址。强引用防止旧指针地址被复用。视图切换或淘汰时，先使引用这些地址的 PWC 失效，再用 `address_space_cache_destroy()` 释放引用。
- 某一级探测结果不合格时，本次遍历剩余各级继续使用原路径，避免跳过有副作用的读操作。

### 3. Stage-1 Page Walk Cache

PWC 有 64 个直接映射槽。仅在上述 RAM 路径可用、AArch64、4 KiB 或 16 KiB、起始层级低于 3 且非 AT 指令时查询。对 `ID_AA64MMFR1_EL1.HAFDBS >= 3` 的 CPU 禁用 PWC，以免跳过 FEAT_HAFT 可能要求的上层表项 AF 更新。

查询前照常检查 TxSZ、地址高位、EPD0/1、E0PD0/1、起始层级和 TTBR 地址范围。哈希只选择槽，命中要求下列字段全部相等。

| 键 | 取值 |
| --- | --- |
| 上下文 | 完整 MMU 索引、选中的完整 TTBR、有效 TCR、表项字节序 |
| ASID | 双范围按 TCR.A1 确定来源，按 AS 取 8 或 16 位。单范围使用 0 |
| 表范围 | 取 VA 低 56 位后右移 `2 * stride + 3`。4 KiB 对应 2 MiB，16 KiB 对应 32 MiB |
| 遍历参数 | 起始层级、`stride = log2(granule) - 3` |
| 有效性 | 本地和全局各一个 64 位版本号 |

只有原路径成功到达 L3、各级均通过 RAM 检查、整张 L3 表落在同一个持有引用的区间内，才写入表基址、主机指针和累积的 `tableattrs`。块映射、无效描述符和失败的遍历不会填充。命中后以当前 VA 的 L3 索引定位表项，从原 `arm_ldq_ptw()` 继续。每次都重新读取叶项并执行权限、属性、地址大小、异常、AF/DBM 原子更新和重试逻辑。最终的 nG 和 `ttbr1_global` 取自本次遍历。

上层 64 位表描述符的 [63:59] 在原循环中逐级按位或，PWC 原样保留这 5 位。表中列出常用 EL1&0 语义。

| 位 | 作用 |
| --- | --- |
| 59 | PXNTable，限制特权执行 |
| 60 | UXNTable，限制非特权执行。单特权范围使用 XNTable 语义 |
| 61 | APTable[0]，禁止 EL0 访问 |
| 62 | APTable[1]，强制只读 |
| 63 | NSTable，控制 Secure 遍历向 NonSecure 转换。Secure 遍历始终走原流程 |

HPD 禁用层次权限时，原叶项逻辑忽略低四个属性位。FEAT_NV、PAN、WXN、SPRR 等检查也在原流程中执行。FEAT_HAFDBS 的叶项 AF[10]、DBM[51] 与 AP 更新保留原 CAS 路径。FEAT_HAFT 对表描述符位 10 的扩展由上述特性门槛隔离。

## 失效矩阵

| 事件 | PWC | VA 参数 | RAM 区间 |
| --- | --- | --- | --- |
| TCR、SCTLR、MAIR、HCR、SCR、VTCR、VSTCR 及对应写入别名 | 本地失效 | 清空有效位 | 保留 |
| TTBR0/1_EL1、TTBR0/1_EL2、VTTBR 及对应写入别名 | 本地失效，含同 ASID 换根 | 保留 | 保留 |
| TTBR0_EL3、HTTBR、VSTTBR | 本地失效 | 清空有效位 | 保留 |
| 本地 TLBI，含按地址、ASID、范围、末级和全部失效 | 本地失效 | 保留 | 保留 |
| IS、OS、HCR.FB 强制广播 | 全局失效 | 保留 | 保留 |
| RAM 槽替换或 FlatView 改变 | 本地失效 | 保留 | 替换对应槽或清空两槽 |
| 从寄存器列表恢复 CPU 状态 | 本地失效 | 清空有效位 | 下次遍历复核视图 |
| CPU 复位或销毁 | 本地失效 | 清空或释放 | 释放引用 |
| 调试翻译 | 跳过 | 跳过 | 跳过 |

本地失效递增当前 vCPU 的 `pwc_local_gen`。广播在分派原 SoftMMU 同步刷新前，先用 `qatomic_inc()` 递增 `arm_pwc_global_gen`。每个 vCPU 只写自己的缓存，查询以 acquire 读取全局版本号。遍历在读取上层表项前记录两个版本号，回填前再次核对。即使广播发生在最后一次核对与写入之间，写入的仍是旧版本号，后续查找会拒绝该条目。正在执行的翻译与 SoftMMU 刷新之间的同步仍由原跨核工作队列处理。

PWC 在各自作用域内整体失效，保留 SoftMMU 的精准 ASID 刷新和分槽逻辑。本地 VMALLS12E1 与广播版本共用 SoftMMU 回调，PWC 按 CRm 区分本地和广播。原先只做空操作的四个 IPA OS 编码在启用缓存时仅广播 PWC 失效。NXS 变体继承对应回调。修改已缓存的上层映射时，客体应按架构执行相应的页表维护和 TLBI 序列。

## 验证记录

独立 C 测试直接使用本分支的遍历代码，以 `e5063bc` 的 `get_phys_addr()` 为对照。SoftMMU 探测、内存映射和跨核工作队列使用测试桩。计数来自合成用例，Windows 滑动场景的命中率和性能收益需由整机 A/B 测量。

- 786,432 次参数逐字段对比，覆盖 12 个 MMU 索引、VA[55]、取指与数据访问、EL1 执行状态。RAM 测试检查了 2,048 个偏移及区间淘汰、视图切换、只读限制和 RCU 嵌套。
- 50,688 次遍历差分覆盖两种页大小、TTBR0/1、大小端、32 种上层属性、HPD、读写和取指。50,176 次命中只读取一次 L3，19,904 次 AF/DBM 变化与基线一致。另有 164 次边界比对，覆盖块映射、无效项、换根、调试、回填中途广播和开关回退等。
- 16 KiB 页的 SPRR/GXF 测试覆盖 EL0、EL1、受保护和普通执行状态。动态切换权限并改变叶项后，196,864 次翻译与基线一致，其中 196,608 次命中 PWC。
- 双线程测试中，一个线程切换 L3 表并执行 12,000 次 VAE1IS、ASIDE1IS、VMALLE1IS 广播，另一个线程的 24,001 次翻译与基线一致。上述遍历、边界和双线程测试通过 ASan、UBSan 检查。
- 60 次寄存器写入验证失效。执行 112 个 TLBI 注册项，67 个广播、45 个本地。模拟关闭开关，保留 108 个回调和 4 个空操作。
- Linux arm64 GCC、Linux x64 Clang 和 Windows x64 Clang/MinGW 单文件目标编译通过。另检查了无 TCG、模拟的 `CONFIG_USER_ONLY` 配置、调试断言及 CPU 布局。整机链接、MSVC 和 Windows 真机运行待集成验证。

## 架构参考

- [Arm AArch64 伪代码镜像 · S1ApplyTablePerms](https://arm.jonpalmisc.com/latest_aarch64/shared_pseudocode#aarch64.translation.vmsa_ttentry.AArch64_S1ApplyTablePerms)、[S1NextWalkStateTable](https://arm.jonpalmisc.com/latest_aarch64/shared_pseudocode#aarch64.translation.vmsa_walk.AArch64_S1NextWalkStateTable)、[S1Walk](https://arm.jonpalmisc.com/latest_aarch64/shared_pseudocode#aarch64.translation.vmsa_walk.AArch64_S1Walk)
- [ID_AA64MMFR1_EL1 的 HAFDBS 编码](https://arm.jonpalmisc.com/latest_sysreg/AArch64-id_aa64mmfr1_el1)
- Linux arm64 [页表描述符定义](https://github.com/torvalds/linux/blob/master/arch/arm64/include/asm/pgtable-hwdef.h)和[系统寄存器字段](https://github.com/torvalds/linux/blob/master/arch/arm64/tools/sysreg)
