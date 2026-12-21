# Wave 1 · AArch64 TCG 热路径

## 基线与判断

[滑动采样记录](PLAN-IOS-UI-FLUIDITY-1218.md) 中，Windows 的 965 个 `fastqvm.exe` C 代码样本里，`helper_vphone_lookup_fast`、`tb_lookup_ptr`、`helper_vphone_ibc_miss` 分别占 22、21、20 个，`helper_access_check_cp_reg` 占 15 个。前 3 项合计 63 个，占 6.53%。按单项显示值求和为 6.6%。这些是指令指针样本，无法直接推算各调用点的未命中率、逐寄存器频次或整机提速。

`vresearch101` 在 [机器初始化](../hw/vmapple/vresearch101.c) 中关闭 EL2 和 EL3。默认 `apple-gxf` 关闭 BTI，TCG 默认启用 `pauth-noop`。这组配置可直接使用双槽预测和 EL0 权限特化。

## 间接分支与返回

### 哪些访问会进入 C

原先 BR、BLR 和认证变体共用每个源 TB 的单个目标预测。若同一分发点交替调用 A 和 B，单槽只能保留一个目标。即使每次都替换，严格交替仍可让单槽连续失配。原有 `VPHONE_IBC_REPLACE` 默认每 8 次异目标事件采样替换一次，计数由同一执行线程的站点共享。它限制写入开销，也会延长新目标进入缓存的时间。

`objc_msgSend` 的尾跳和 Swift 动态调用都可能出现多目标。主槽失配后，已开启的跳转缓存预测仍可能命中。`tb-hash.h` 在页内把 `(pc >> 2) ^ (pc >> 6)` 折叠到 256 个槽，16 KiB 页可有 4096 个指令地址。不同 PC 可能冲突，x64 的 victim 候选能保留一次被覆盖的预测。缺失取指 TLB、页标记、映射变化、两页 TB 或键不匹配也会引发回退。`helper_vphone_lookup_fast` 还服务于跨页直跳等路径。

RET、RETAA、RETAB 默认先查每个 CPU 已有的 128 项返回栈。非局部返回、栈清空、首次返回以及跨页返回地址均可触发 `helper_vphone_ras_miss`。区分单槽抖动和跳表冲突需要逐调用点的目标分布。

### 预测、回退与训练

- 在 [A64 翻译器](../target/arm/tcg/translate-a64.c) 中，BR、BLR、BRAA/B、BLRAA/B 和零修饰符形式优先探测两个目标。关闭 RAS 后 RET 系列也可使用双槽。启用 BTI、单步、断点页、一次性执行标志或禁用 `goto_ptr` 时走通用查找。
- 第一个预测用 `vphone_ibr_tb`。第二个预测复用 `vphone_jmp_host[TB_JMP_SLOTS - 1]`。x64 紧凑 TB 的槽 0 存首个预测，槽 1 留给返回预测，长 TB 的侧出口依次占用槽 2、3、4。三个侧出口全用时保留单槽。翻译器和 `helper_vphone_ibc_miss2` 使用同一布局，调试断言检查槽位。紧凑 TB 步长仍为 192 字节，`CPUNegativeOffsetState` 布局不变。
- 两槽共用一次当前 MMU 的取指 TLB 查询。`addr_code` 必须等于目标页且无附加标志，`addend + pc` 必须等于候选的 `vphone_host`。这样能识别同一 VA 改映射，也允许 `CF_PCREL` 的物理代码别名。每条命中路径都比较实时 `flags`、`cflags` 和完整 64 位 `cs_base`，通过后才取 `tc.ptr` 并 `goto_ptr`。两槽都有预测且地址均不匹配时，可再用同样的条件验证跳转缓存候选。
- [C 回退路径](../accel/tcg/cpu-exec.c) 将首次探测的索引和查得的 TB 传给后续步骤。运行时 PC 改变时重算哈希并放弃该次训练。空槽和失效槽立即补入，同一 TB 失配只补取指 TLB。满槽才按原采样间隔轮换替换。用 release 写入 TB 指针。训练只接受单页、有效且与源 TB 转译键相符的目标。
- 栈顶 PC 不匹配时再看下一个有效帧，命中后一次弹出两帧。空栈哨兵和仅一帧的情况不会下溢。PC 匹配后若 TB 为空或键失效，保留原游标交给 helper。通用 TCG 与 [x64 发射器](../tcg/i386/tcg-target.c.inc) 使用相同规则。关闭诊断时，两种预测命中均无 C 调用。

### 失效与存储期

| 事件 | 处理 |
| --- | --- |
| 代码页修改、单 TB 失效 | [tb-maint.c](../accel/tcg/tb-maint.c) 设置 `CF_INVALID` 再通知跳转缓存。失效描述符在全量清空前保留。IBC 两槽、跳表候选和 RAS 都检查实时 `cflags`。C 查找检查延迟失效及缓存与桶的代际。 |
| ASID 切换、当前 ASID 失效、页或范围 TLBI | [translate-all.c](../accel/tcg/translate-all.c) 和 [cputlb.c](../accel/tcg/cputlb.c) 将受影响 CPU 的 `ras_top` 归零。非当前 ASID 的定向失效撤销其缓存代际。共享 IBC 只保留候选，每次都按当前取指映射验证。 |
| 返回预测训练 | 仅同页返回地址有训练槽。检查查找前后栈游标、调用方和目标键、单页宿主地址及 `caller->vphone_host + caller->size`。新调用重新写入活跃栈项。 |
| 全量 TB flush | 独占或停机阶段先清所有 CPU 的主缓存和 victim 指针并清空有效返回栈，再回收 TB 和重置代码区。新 TB 发布前清零预测及所有直跳槽。 |

## EL0 系统寄存器

[寄存器定义和访问回调](../target/arm/helper.c) 与 [异常处理](../target/arm/tcg/op_helper.c) 决定了哪些读写需要动态权限检查。`cp_access_ok` 仍先执行。仅对无 EL2、无活动 FGT 且不带重定向回调或私有上下文的白名单访问省去权限检查。EL1 在该配置下也可省去表中允许的读或 DC ZVA 操作。权限不足时保留 `gen_a64_update_pc`、原 syndrome 和 `helper_access_check_cp_reg`。

[translate.h](../target/arm/tcg/translate.h) 在 64 位 `flags2` 的 `FIZ` 位 44 后定义 45–46 位 `EL0_CNT`、47 位 `EL0_DZE`、48 位 `EL0_UCT`。编译期检查起点和上界。[hflags.c](../target/arm/tcg/hflags.c) 只在无 EL2 的 EL0 从 `CNTKCTL_EL1`、`SCTLR_EL1` 提取权限。控制寄存器写入结束 TB 并重建 hflags，返回 EL0 时重新生成键。翻译时只读 TB 键，避免跨 CPU 复用先前的权限。

| 操作 | EL0 允许条件及实际路径 |
| --- | --- |
| `TPIDR_EL0`、`TPIDRRO_EL0` 读 | 原定义只有字段偏移，无 `accessfn` 或 `readfn`。无活动 FGT 时已是一个 `tcg_gen_ld_i64`。 |
| `CNTVCT_EL0`、`CNTVCTSS_EL0` 读 | `EL0VCTEN` 为 1。 |
| `CNTPCT_EL0`、`CNTPCTSS_EL0` 读 | `EL0PCTEN` 为 1。 |
| `CNTFRQ_EL0` 读 | 上述两位任一为 1，直接从字段读取。 |
| `CTR_EL0` 读 | `UCT` 为 1，读取 CPU 模型常量。 |
| `DC ZVA` | `DZE` 为 1。保留 MTE 检查、访存故障处理和原有清零实现。 |
| `DCZID_EL0` 读 | 原定义只有读回调和 FGT 标识。特化为 `dcz_blocksize \| (DZP << 4)`，EL0 的 DZP 为 DZE 取反。DZE 关闭时仍可读取该寄存器。 |

`VPHONE_FAST_CNT` 开启、非 icount 且无需动态权限检查时，直接调用 `vphone_is_counter_read` 已限定的两个计数器读函数。两者只使用 env，按原 ABI 传入空的第二参数，不嵌入某个 CPU 的寄存器描述符。读数仍取当前虚拟时钟及对应偏移。需要动态检查时复用其返回的描述符。关闭快速计数器或启用 icount 时沿用通用 I/O 路径。

## x86-64 NEON

新路径沿用 `SINAPIS_X64_NEON` 和 `SINAPIS_NEON_PERMUTE`。要求原生 x86-64 TCG 且可用 AVX 和 AVX2。其他宿主以及未覆盖的宽度继续走 [gvec](../target/arm/tcg/gengvec.c)。保留解码限制、FP 访问检查和 `clear_vec_high`，源操作数读完再写目的寄存器。五组指令均不修改 QC。

| 指令组 | 原路径 | [直译实现](../tcg/sinapis-neon.c.inc) |
| --- | --- | --- |
| URHADD.B/H | 多条 gvec 算术 | `VPAVGB`、`VPAVGW` 按加宽后的 `(a + b + 1) >> 1` 舍入。`x86_blend_vec` 的 0–255 仍为立即数，专用控制值 `0x100` 选择平均操作。 |
| REV16、REV32、REV64 | 旋转或标量交换 | 合法元素宽度均用 `VPSHUFB`。每个字节索引异或“块字节数减元素字节数”，只反转元素次序。 |
| CNT.B | `gvec_cnt_b` | 两次半字节查表后逐字节相加。 |
| RBIT.B | `gvec_rbit_b` | GFNI 可用时用 `VGF2P8AFFINEQB`。其他情况查两个半字节的反转表再交换高低位置。 |
| CLZ.B | `neon_clz_u8` | 两次半字节查表后逐字节取无符号最小值。高半字节为零时查表结果为 8，整字节为零时结果仍为 8。 |

## 成对访存与 PAC

整数 LDP/STP 继续发出一次 64 或 128 位访存，保留 `finalize_memop_pair` 的 LSE2 `MO_ATOM_WITHIN16_PAIR` 和普通 `MO_ATOM_IFALIGN_PAIR` 选择。x64 后端根据原子性及对齐条件决定整数或向量访问。FP 寄存器对仍分两次访问，第二个地址独立计算。

无偏移时可直接使用基址，非零前偏移一次生成地址。无需 MTE 时共享只读地址，写回与加载目标重叠时保留原始基址。所有写回都在访问之后。负偏移先转无符号再移位。原有 SP 对齐钩子 `gen_check_sp_alignment` 为空，合并回归时应把这项既有行为与普通数据对齐检查分开。

BLR 和认证调用共享链接寄存器更新。只有目标直接引用 X30 时需要先复制，已经认证到临时寄存器的目标可直接复用。启用 PAC 时认证仍先于写 LR、压栈和预测。[pauth_helper.c](../target/arm/tcg/pauth_helper.c) 处理各密钥使能、AppleMode、内核密钥选择、EL2/EL3 陷入、地址参数和 combined 认证失败。默认模型已在翻译阶段消去非活动认证，本轮保留现有 QARMA 实现。

## 验证记录

- Linux AArch64 使用 GCC，Linux x86-64 与 Windows x64 MinGW 目标使用 Clang。复用已有生成头，按宿主调整临时配置头并重生成 A64 解码表。三种配置各定向编译 `cpu-exec.c`、`tcg-runtime.c`、`hflags.c`、`translate-a64.c`、`tcg.c`、`tcg-op.c`、`tcg-op-vec.c`，共 21 个目标文件。另通过同组 `CONFIG_DEBUG_TCG` 语法检查。`tcg/tcg.c:3088` 已有未使用的 `func`，严格检查触发 `-Wunused-variable`，该文件关闭此项后编译通过。
- AArch64 原生和 x86-64 用户态模拟各通过 10,250 项 IBC/RAS 检查。微测试解释实际生成的 TCG IR，以模拟取指表和退出标记覆盖映射变化、页标志、双槽、三侧出口、跳表、无效 TB、键变化和栈边界。另测替换采样、ASID 切换与失效、全量清空及代际回绕。x64 原生 RAS 发射器生成的代码在模拟器中通过 24 项检查。
- 两种 Linux 配置各对照原访问回调检查 896 个权限决定。覆盖 EL0/EL1、16 种权限组合、7 类访问以及 EL2/FGT 回退选择。成对地址与写回对照通过 92,160 组，模拟认证结果的 BLR 系列寄存器顺序测试通过 24,576 组。
- x64 微测试用项目 NEON 生成器和后端、测试用寄存器分配，模拟执行 800,256 组差分。覆盖 Q=0/1、源目标重叠、字节穷举和半字样本。尾部清零由翻译器调用，已做静态核查。模拟器未提供 GFNI，反转矩阵独立穷举 256 个输入通过。

## 合并验收与 Wave 2

1. 在同一台 Windows 主机固定 CPU 亲和性、镜像和预热条件，分别重启测试 `FASTQVM_IBC_2WAY=0` 与 `1`（默认）。记录相同滑动及启动场景的帧时间 P50/P95/P99、vCPU 周期、TB 代码量和每百万分支的慢路径调用。`0` 恢复单槽与仅栈顶探测。`VPHONE_IBC=0` 和 `VPHONE_RAS=0` 可独立关闭对应预测。`VPHONE_INLINE_LOOKUP=0` 走通用查找，1 和 2 保留 C 快查。
2. 诊断轮单独启用 `VPHONE_IBC_STATS=16`、`VPHONE_RAS_STATS=16` 和 `-d guest_errors`。`ibcstat` 中首槽命中为 `hit - way2 - jcache`，`fill` 是训练次数。其他分类由慢路径查找和替换决策推断。`VPHONE_IBC_JCACHE`、`VPHONE_IBC_VICTIM`、`VPHONE_IBC_REPLACE` 和 `SINAPIS_TCG_RAS` 保持可调。用 `VPHONE_LOOKUP_STATS=1` 对照分支类型，用 `VPHONE_SYSREG_STATS=1` 及标记区间定位高频寄存器。其 `accessfn` 标志反映寄存器定义，实际 helper 次数需另查 TCG 输出或采样。性能轮关闭诊断。
3. 回归双 vCPU 自修改代码、同 VA 不同物理页、ASID 重用、页及范围 TLBI、强制 TB flush、嵌套返回与栈溢出。反复切换 CNTKCTL、UCT、DZE 并执行同一 EL0 PC，对照 ELR、ESR、目标 EL、DZP 及计数器单调性。开启 EL2、FGT 和 icount 分别验证回退。
4. `SINAPIS_TCG_NEON=0` 或 `table` 可关闭新增路径。用具备 GFNI 的实机验证 RBIT、FP 禁用异常、Q=0 和 SVE 高位清零。成对访存补测跨页、第二次 FP 访问故障、MMIO、端序、MTE 和 LSE2 并发可见性。仅在测得后端开销后考虑改变 128 位寄存器打包。PAC 活动配置另测密钥切换、认证失败和精确异常，再评估按密钥特化的 TB 数量与收益。

本轮限于定向编译和临时微测试。全量链接、Windows 真机和 iOS 来宾性能数据留给合并验收。
