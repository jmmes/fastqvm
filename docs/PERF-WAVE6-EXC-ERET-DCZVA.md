# Wave 6 · AArch64 异常入口、ERET、DC ZVA 与等待指令

对比 `4861bfd` 与 `a237429`。在 EL1 为最高异常级、GXF 已启用但 GL0/GL1 均未激活、无 EL 切换回调、关闭 SVE/SME、BTI 和内存标记的配置下，`SVC #0x80` 进入 EL1 再经 ERET 返回 EL0，原生 AArch64 的每次往返周期下降 56.1%，吞吐为基线的 2.27 倍。用 `qemu-x86_64 -cpu max` 执行 x86-64 构建时，往返动态指令从 1,269 降到 769 条 x86-64 指令。64 字节 DC ZVA 命中普通写 TLB 时，原生 AArch64 和模拟执行 x86-64 的耗时分别下降 12.0% 和 20.6%。

这些数字测量 C helper 和异常分发。没有在原生 x86-64 主机或 iOS 桌面整机上计时。

## 哪些调用可以受益

[vresearch101](../hw/vmapple/vresearch101.c) 关闭 EL2 和 EL3，启用统一 SPRR 权限并注册 M1 风格的 GXF 寄存器。[apple-gxf](../target/arm/cpu64.c) 继承 [TCG max](../target/arm/tcg/cpu64.c)，显式关闭 BTI。TCG max 初始化时启用 SVE 和 SME，机器初始化没有显式关闭这两项。若启动配置保留它们，异常入口和 ERET 都走完整路径。[CPU 初始化](../target/arm/cpu.c) 在 PMU 存在时会安装两个 EL 切换回调，在没有标签内存时会把 MTE 降到仅指令支持。这里按 `aa64_mte` 判断内存标记及 TCO，和 [hflags](../target/arm/tcg/hflags.c) 一致。

- 快路径依据运行时 CPU 状态选择。下表分别测量空回调表、只安装未计数的 PMU 回调、再开启 SVE/SME 三种配置。机器名本身无法确定命中率。
- [A64 译码器](../target/arm/tcg/translate-a64.c) 默认启用 `VPHONE_INLINE_ZVA`。符合条件的 x86-64 译码会在写 TLB 标签完全匹配时直接清零，慢分支才调用 `helper_dc_zva`。关闭内联或使用其他调用该 helper 的指令也能走本次优化。
- 同一译码器在 `CF_PARALLEL` 下不会为 WFE 或 WFET 生成让出调用。串行 TCG 的 WFE 走 `EXCP_YIELD`，没有可直接消费的事件寄存器，保持原实现。

## 异常状态的处理

### EL1 → EL0t、EL1t、EL1h

[exception_return](../target/arm/tcg/helper-a64.c) 在写入状态之前检查 CPU 扩展、回调、当前 EL、SPSR、GXF、调试和日志。任一回调表非空、MDSCR_EL1 中的 SS、KDE 或 MDE 置位、单步、断点、观察点、`CPU_LOG_INT`、`LOG_GUEST_ERROR`、EL2/EL3、RME、SVE、SME、MTE、BTI 或 GCS 均走原函数。提前检查扩展与回调能让这类配置少读一组状态。

- 对 `SPSR & (PSTATE_M | PSTATE_nRW | PSTATE_IL)` 只接受 0、4、5。IL 置位会回退，是否属于非法返回仍由原逻辑判定。没有 EL2 时有效 HCR 为零，EL1 作为最高 EL 使用 AArch64。
- 当前 EL1t 保存 `SP_EL0`，EL1h 保存 `SP_EL1`。清除独占监视器后，复用 [aarch64_pstate_valid_mask](../target/arm/internals.h) 和 [pstate_write](../target/arm/cpu.h)。后者还会更新 NF、ZF、CF、VF、DAIF、BTYPE 的分离存储。NF 保存整个传入值，因此和基线一样，写完再清 `env->pstate` 中的 SS。PAN、UAO、DIT、SSBS、ALLINT 等都按 CPU 实现的位掩码恢复。
- 目标为 EL0t 或 EL1t 时取 `SP_EL0`，EL1h 取 `SP_EL1`。调用一次 `helper_rebuild_hflags_a64` 后读取 TBII。用新 PC 的第 55 位选择相应的 TBI/TBID 组合。启用时从第 55 位符号扩展，否则保留传入值。两种情况都保留低位，和 AArch64 原路径相同。

### EL0 或 EL1 → EL1

[arm_cpu_do_interrupt](../target/arm/helper.c) 在通用分发之前筛选目标为 EL1 的 TCG 异常。只接受 AArch64 来源和目标，排除 EL2/EL3、guarded 状态、SVE、SME、MTE、BTI、GCS、异常日志和需要执行的 EL 回调。调用 [现有回调判定](../target/arm/internals.h) 时，只有单独安装且未计数的 [PMU 回调](../target/arm/cpregs-pmu.c) 可以按空操作处理。入口保留 BQL 断言，完成后与通用路径共用 `CPU_INTERRUPT_EXITTB` 设置。

向量以 `VBAR_EL1` 为基址。EL0 来源加 `0x400`，同级 SP0 加 `0x000`，同级 SPx 加 `0x200`。再按异常类型叠加下表偏移。

| 异常 | 偏移 | ESR 与 FAR |
| --- | ---: | --- |
| SVC，EC 为 AArch64 SVC | 0x000 | 写 ESR，保留 FAR |
| 取指或数据中止，EC 为同级或低级来源的指令或数据中止 | 0x000 | 写 ESR 和 FAR |
| IRQ | 0x080 | 均保留 |
| FIQ | 0x100 | 均保留 |
| 虚拟 SError，通用路径 | 0x180 | 由 VSESR_EL2 构造综合征 |

入口只读取一次旧 PSTATE，按原 SPSel 保存栈指针，写 ELR_EL1 和 SPSR_EL1。两条路径共用 `aarch64_exception_pstate`，把目标模式设为 EL1h 并屏蔽 DAIF。实现 PAN 时保留原值，并在 SPAN 为零时置位。SSBS 取决于 DSSBS，ALLINT 取决于 SPINTMASK。DIT、UAO 和 BTYPE 清零，支持内存标记时由通用路径设置 TCO。恢复 SP_EL1 后重建一次 hflags，再写向量 PC。

PSCI、半主机、UDEF、需要转换协处理器寄存器号或 FP 综合征的异常、虚拟中断、EL3 双重故障等沿用通用分发。半主机调用仍在目标 EL 宽度分派之前处理，AArch64 调用返回时 PC 增加 4。

### GXF 与 PPL

[arm_is_guarded](../target/arm/internals.h) 按当前 EL 读状态，在统一权限布局下还会识别 GL0。入口选择 VBAR、FAR 和 ESR 时看到的是来源状态，切换 PSTATE 后恢复栈指针时看到的是目标状态。两处快路径都要求 `gxf_status_el[0]` 和 `[1]` 的位 0 同时为零，其他状态位保持原值。

- `EXCP_GENTER` 和 `EXCP_GXF_ABORT` 即使起源于普通 EL 也走完整分发，保留专用向量以及 ELR_GL、SPSR_GL、ESR、FAR 和 SP 的分组规则。
- 从 GL1 返回、GL0 活跃以及普通 EL1 返回 EL0 需要清除 GL0 的情况都走完整 ERET。统一权限布局下 GL0 和 EL0 共用 MMU 索引，位 0 发生变化时仍刷新 `ARMMMUIdxBit_E10_0`。

## 清零与等待

[dc_zva_block](../target/arm/tcg/helper-a64.c) 用同一份代码处理固定和动态长度。先按块长向下对齐，再调用 `tlb_vaddr_to_host`，沿用 [线性映射和写 TLB 的检查](../accel/tcg/cputlb.c)。未命中时先探测原地址的一个字节以报告正确的故障地址，再探测对齐的整个块以检查观察点。仍无 RAM 指针时按地址递增逐字节写入 I/O。

仅在末尾区分两种 `memset` 会被 Clang 18 重新合并成动态长度调用。将块长选择放在内联函数外后，64 字节分支使用常量掩码。Clang 默认 x86-64 生成四条 `movups`，加 `-mavx2` 生成两条 `vmovups`，GCC AArch64 生成两条 `stp q0, q0`。其他长度保留动态 `memset`。

[WFI 和 WFIT](../target/arm/tcg/op_helper.c) 原来已在有待处理工作时直接返回。本轮把只读的 `check_wfx_trap` 移到提前返回条件之后。WFIT 仍按原顺序读取虚拟时间、直接访问偏移和待处理工作，超时比较、陷入前的 PC 回退、截止时间饱和、定时器设置、停机和退出行为保持一致。

## 构建与差分

以 `aarch64-softmmu` 为目标，把生成头复制到独立临时目录。交叉构建使用 Linux x86-64 sysroot、对应的宿主头和 TCG i386 后端头，关闭 KVM。两种宿主各编译普通和 `CONFIG_DEBUG_TCG` 两套完整翻译单元。每套均包含 `target/arm/helper.c`、`target/arm/tcg/helper-a64.c` 和 `target/arm/tcg/op_helper.c`。

| 环境 | 改后对象 | 相对基线的新增警告 |
| --- | ---: | ---: |
| Linux AArch64，GCC 13.3.0 | 6/6 成功 | 0 |
| Linux x86-64，Clang 18.1.3 | 6/6 成功 | 0 |

主要选项为 `-O2 -std=gnu11 -fwrapv -fno-strict-aliasing -fno-omit-frame-pointer -Wall -Werror`。仅对 `helper.c` 的格式警告和 Clang 重复初始化警告取消错误升级，按文件、行号和内容与基线比较。GCC 原有两条 64 位格式警告，Clang 原有一条格式警告和一条 ID_PFR1 的重复初始化警告。

从基线提取三个源文件，以相同参数编译并重命名待测入口。通过 `-ffunction-sections -fdata-sections`、`--gc-sections` 和同进程链接进行成对调用。执行仓库的 hflags、调试判定、异常等级、MMU 索引、SVE 和 PSCI 判定代码。异常和等待指令每例比较两份 `CPUARMState` 的全部 79,616 字节，包括缓存的标志位、向量寄存器和 GXF 数据，另查 `CPUState` 的异常号、中断请求和停机标志。用测试替身记录 BQL 调用、TLB 刷新掩码、回调、日志、半主机调用、时钟读取、定时器和退出。DC ZVA 单独比较内存及访问序列。

四套构建的差分结果相同。下表为每套的用例数，合计 1,667,012 例，全部一致。异常与等待指令的伪随机输入使用 xorshift64*，种子为 `0xd1342543de82ef95`。

| 对象 | 每套用例 | 覆盖和观察到的行为 |
| --- | ---: | --- |
| ERET | 1,179,648 | 对低 5 位 0–31（含 nRW）、NZCV、DAIF、IL、SS、PAN、UAO、DIT、TCO、SSBS 做 2²⁰ 个组合。另加 131,072 组，变化 EL1/2/3、EL2/3 实现、GXF 与统一权限、AArch32 支持、调试、单步、回调、扩展、日志和随机 SPSR。随机 TCR 和 PC 覆盖上下区间、标签和低位。共记录 1,769 次 EL0 TLB 刷新。 |
| 异常入口 | 327,680 | 20 类各 16,384 例。覆盖 EL0/1、SP0/SPx、SPAN、GXF、AArch32 来源、EL2/3 目标、不同 PSTATE、SCTLR、VBAR、ESR、FAR、64 个 EC 编码和日志。包括 SVC、IRQ、FIQ、两类中止、UDEF、半主机、GENTER、GXF_ABORT、VSERR、BKPT、NMI、VIRQ、VFIQ、VINMI、VFNMI、HVC、SMC、HYP_TRAP 和 GPC。 |
| DC ZVA | 61,380 | 块长 4 到 2,048 字节的 10 个二次幂，遍历每个块内偏移和三组地址。模拟直接命中、补探测命中、I/O、原地址故障、整块观察点退出。核对地址、长度、MMU 索引、字节写顺序和 32 KiB 缓冲区内的全部哨兵。 |
| WFI、WFIT、WFE | 98,304 | 各 32,768 例。变化 EL、AArch32 WFI 指令长度、工作与电源状态、陷入位、24 MHz 和 62.5 MHz、虚拟偏移、超时前后及溢出。WFI 直接返回 10,240 次、陷入 10,928 次、停机 11,600 次。WFIT 对应 18,688、6,787、7,293 次，设置定时器 7,293 次。WFE 全部让出。 |

## 周期、指令和吞吐

普通构建的测试进程固定到 AArch64 主机逻辑 CPU 2。每个进程先预热 4,096 次，基线和优化版交替先后顺序，各测 9 轮，按列取中位数。每次耗时使用 `CLOCK_MONOTONIC_RAW`。预热结束后用 `perf stat` 附加到测试进程，通过 FIFO 启停 `cycles:u,instructions:u`，每轮总数除以操作数。计数包含循环、函数调用和每轮少量计时及同步开销。吞吐按每次耗时折算，单位为百万次/秒。各列箭头从基线指向优化版。

- 往返以 EL0t、统一权限、GXF 已实现且两级状态位清零为起点，设置 `EXCP_SWI` 和 `syn_aa64_svc(0x80)`。每次循环调用 `arm_cpu_do_interrupt`，再把 ELR_EL1 传给 `helper_exception_return`。包含两次 hflags 重建，不包含来宾内核处理程序、TB 查找或主循环重新调度。
- PMU 回调行使用空闲 PMU 条件。异常入口可跳过空操作，ERET 走完整路径。再开启 SVE/SME 时两处均回退，用于观察额外检查的成本。
- DC ZVA 使用仓库 `tlb_vaddr_to_host` 和 `probe_access_internal`，预置可写 TLB 项或可写线性映射。在同一张 16 KiB RAM 页上以 64 字节步长循环，传入地址带 29 字节偏移。线性映射组特意令普通写标签不匹配。128 字节组沿用该步长，每块写两次。
- 等待指令以 EL1h 调用，使用仓库的 `cpu_has_work` 分派和 ARM 工作掩码，测试时钟固定为 0.5 秒。WFIT 的有 IRQ 组给远期截止值，到期组令截止值恰等于虚拟计数器。这里测量提前返回的开销。

### Linux AArch64 原生

| 操作 | 每轮次数 | ns/次 | 周期/次 | 指令/次 | 百万次/秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVC + ERET，空回调表 | 500,000 | 151.68 → 66.86 | 450.63 → 197.96 | 1202 → 705 | 6.59 → 14.96 |
| SVC + ERET，PMU 回调 | 500,000 | 156.75 → 96.57 | 465.23 → 286.28 | 1253 → 930 | 6.38 → 10.36 |
| SVC + ERET，PMU 回调及 SVE/SME | 300,000 | 280.84 → 280.63 | 832.93 → 832.89 | 1910 → 1942 | 3.56 → 3.56 |
| DC ZVA，64 B，TLB | 4,000,000 | 14.20 → 12.50 | 42.12 → 37.13 | 151 → 133 | 70.40 → 80.02 |
| DC ZVA，64 B，线性映射 | 3,000,000 | 15.05 → 13.81 | 44.65 → 40.98 | 168 → 150 | 66.44 → 72.41 |
| DC ZVA，128 B，TLB | 4,000,000 | 15.57 → 15.78 | 46.26 → 46.89 | 159 → 161 | 64.22 → 63.38 |
| WFI，有 IRQ | 7,000,000 | 7.09 → 3.38 | 21.01 → 10.03 | 60 → 36 | 141.02 → 296.28 |
| WFIT，有 IRQ | 2,000,000 | 21.27 → 17.47 | 63.21 → 51.68 | 168 → 143 | 47.01 → 57.24 |
| WFIT，已到期 | 2,000,000 | 21.28 → 17.43 | 63.20 → 51.70 | 168 → 143 | 46.99 → 57.37 |

### Linux x86-64 机器码经 QEMU user 8.2.2 执行

`qemu-x86_64 -cpu max` 在同一台 AArch64 主机运行。周期和宿主指令由主机 PMU 记录，包含用户态模拟成本。另用 `-one-insn-per-tb -d exec,nochain` 关闭块链接并按指令跟踪，统计连续两次进入同一入口之间执行的 x86-64 指令，包括循环和被调函数。每组 256 次调用得到 255 个间隔，组内计数完全相同。计时时关闭跟踪。

| 操作 | 每轮次数 | ns/次 | 宿主周期/次 | 宿主指令/次 | x86-64 指令/次 | 百万次/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVC + ERET，空回调表 | 60,000 | 1132.66 → 597.27 | 3538.37 → 1946.66 | 10484 → 5870 | 1269 → 769 | 0.88 → 1.67 |
| SVC + ERET，PMU 回调 | 50,000 | 1199.60 → 884.01 | 3769.29 → 2839.61 | 11219 → 8432 | 1318 → 1036 | 0.83 → 1.13 |
| SVC + ERET，PMU 回调及 SVE/SME | 30,000 | 2587.04 → 2624.26 | 7988.16 → 8161.34 | 23376 → 24008 | 2190 → 2253 | 0.39 → 0.38 |
| DC ZVA，64 B，TLB | 300,000 | 159.47 → 126.65 | 510.62 → 411.10 | 1422 → 1125 | 153 → 140 | 6.27 → 7.90 |
| DC ZVA，64 B，线性映射 | 300,000 | 203.27 → 170.96 | 638.14 → 538.69 | 1781 → 1486 | 198 → 185 | 4.92 → 5.85 |
| DC ZVA，128 B，TLB | 300,000 | 165.00 → 166.56 | 524.70 → 528.58 | 1475 → 1478 | 160 → 162 | 6.06 → 6.00 |
| WFI，有 IRQ | 400,000 | 130.56 → 72.85 | 411.39 → 239.77 | 1327 → 764 | 89 → 39 | 7.66 → 13.73 |
| WFIT，有 IRQ | 200,000 | 264.22 → 190.94 | 833.46 → 621.70 | 2738 → 1972 | 171 → 122 | 3.78 → 5.24 |
| WFIT，已到期 | 200,000 | 266.33 → 193.88 | 841.22 → 626.13 | 2756 → 1990 | 174 → 125 | 3.75 → 5.16 |

128 字节的 TLB 命中组在两种构建中分别多执行两条 AArch64 和两条 x86-64 指令，原生耗时增加 1.3%，模拟执行增加约 1%。开启 SVE/SME 且安装 PMU 回调时，原生往返耗时基本持平，模拟执行多 1.4%。评估实际 iOS 收益时，应先核对来宾启动时的 CPU 特性、回调和内联 DC ZVA 命中情况。
