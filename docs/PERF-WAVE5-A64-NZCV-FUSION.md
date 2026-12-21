# Wave 5 · AArch64 TB 内延迟 NZCV 与条件融合

## 启用与回退

`FASTQVM_A64_NZCV_FUSION` 默认开启。设为 `1` 显式开启，设为 `0` 回到逐指令生成 NZCV、再从全局标志判断条件的路径。翻译线程在首次翻译 TB 时读取开关，切换时启动新进程。两种模式都沿用现有 `SINAPIS_TCG_ADDSUB_CV` 和 `SINAPIS_TCG_ADCS_CV` 配置。

收益集中在同一条直线执行路径中先使用条件、再覆盖全部标志的序列。实测 `CMP → CSEL.LT → CMP → B.LT` 的 x86-64 代码从 38 条降至 32 条。只有一次算术和一次跳转时，出口仍需完整 NZCV。实测 `SUBS → B.NE` 多了一条寄存器复制。以下记录衡量生成代码，未测 iOS 整机耗时。

## 状态与操作数

[DisasContext](../target/arm/tcg/translate.h) 保存一个 `A64NZCV`，生命周期限定在当前 TB。[翻译器](../target/arm/tcg/translate-a64.c) 中的 `a64_defer_nzcv`、`a64_nzcv_result` 和 `a64_flush_nzcv` 分别负责记录、按需计算结果和写回。

| 状态 | 产生者 | 保存的计算 |
| --- | --- | --- |
| `NONE` | TB 入口或已物化 | 从全局标志读取 |
| `SUB` | SUBS、CMP、CCMP 的减法 | `lhs - rhs` |
| `ADD` | ADDS、CMN、CCMN 的加法 | `lhs + rhs` |
| `LOGIC` | ANDS、TST、BICS | `lhs & rhs`，BICS 在移位后取反 rhs |

- 立即数用 TCG 常量。寄存器由 `read_cpu_reg` 或 `read_cpu_reg_sp` 读入独立的 TB 临时值。记录的是移位或扩展后的第二操作数。即使目的与源重叠，或中间另有指令改写源，比较仍使用产生者执行时的值。
- 当 Rd 为普通寄存器时，先计算独立的 `res` 并写入 Rd。W 写回清零高 32 位。Rd 为 ZR 时，直到条件或物化需要结果才生成运算。后续全量写入直接替换旧记录，已写回的通用寄存器结果仍然有效。
- 需要结果时，支持 `addsub_cv` 的 x86 后端可同时产生临时 C 和 V。若标志被覆盖，活跃性分析会使发射器跳过无用的 SETcc。没有预先计算的算术结果时，物化复用原有 `gen_sub_CC` 或 `gen_add_CC`。
- 通用路径复用已有结果。减法 C 表示无借位，即 `lhs >=u rhs`，加法 C 为 `res <u lhs`。V 取 `(res ^ lhs) & (lhs ^ rhs)` 的符号位，加法将第二个异或值取反。所有运算按产生者宽度解释。逻辑运算清零 C 和 V。
- QEMU 用 NF、VF 的第 31 位表示 N、V，CF 为 0 或 1，ZF 等于零表示 Z 成立。64 位结果的高低两半按位或得到 ZF。测试比较架构可见的四位 NZCV。

## 条件映射

`a64_compare_operands` 给出比较条件和操作数。下表的 a、b 分别为 lhs、rhs，r 为按位宽截断的结果。比较符后的 u 和 s 分别表示无符号和有符号比较。每格按左列顺序列出成对条件。全局表示先物化，再交给 [arm_test_cc](../target/arm/tcg/translate.c)。

| 编码与条件 | SUB | ADD | LOGIC |
| --- | --- | --- | --- |
| 0/1 EQ/NE | a == b，a != b | r == 0，r != 0 | r == 0，r != 0 |
| 2/3 CS/CC | a >=u b，a <u b | 全局 | 假，真 |
| 4/5 MI/PL | r <s 0，r >=s 0 | r <s 0，r >=s 0 | r <s 0，r >=s 0 |
| 6/7 VS/VC | 全局 | 全局 | 假，真 |
| 8/9 HI/LS | a >u b，a <=u b | 全局 | 假，真 |
| A/B GE/LT | a >=s b，a <s b | 全局 | r >=s 0，r <s 0 |
| C/D GT/LE | a >s b，a <=s b | 全局 | r >s 0，r <=s 0 |
| E/F AL/NV | 真，真 | 真，真 | 真，真 |

`B.cond` 和条件比较对 W 产生者截取低 32 位，使用 i32 比较。`CSEL` 家族使用 i64 选值，W 产生者按比较类型做符号扩展或零扩展。消费者自己的 sf 决定目的寄存器的写回宽度。尚无结果的 TST 以 `TSTEQ/TSTNE` 测试两个操作数，已有结果的 ANDS 直接与零比较。

`CSINC/CSINV/CSNEG` 共用 `trans_CSEL`。两源均为 ZR 的 CSET、CSETM 沿用反转条件的 `setcond`、`negsetcond` 路径，直接传入比较对。EQ/NE、MI/PL 以外的加法条件保留 ARM 加法语义，包括加零和最小负数。

### CCMP 与 CCMN

先消费旧条件，再保存新运算、四位立即数和旧条件失败时为全 1 的掩码。AL/NV 无需掩码。连续比较时，翻译器在编译期对上一步的备用立即数求当前条件。设上一步失败掩码为 p，新算术条件的失败掩码为 q。

- 备用立即数满足新条件时，合成 `q & ~p`。
- 备用立即数不满足新条件时，合成 `q | p`。

这样中间的比较可只保留一个掩码。CSEL 也可消费合成条件。需要架构标志时，`gen_ccmp_fallback` 按掩码选择算术标志或立即数。带掩码的条件比较接分支时，先合并标志，再判断分支。

## 物化边界

`aarch64_tr_translate_insn` 在解码当前指令前检查 `a64_can_defer_nzcv`，没有读取后继指令。用 [decodetree](../scripts/decodetree.py) 解析 [a64.decode](../target/arm/tcg/a64.decode)，将每个模式的固定位与放行掩码求交。1,128 个模式中有 55 个相交，对应 40 个翻译函数。新加编码时可用 `((pattern_bits ^ bits) & pattern_mask & mask) == 0` 检查交集。

- 放行 ADR/ADRP、普通加减、逻辑、宽立即数移动、位域、EXTR、可变移位、MADD/MSUB、条件选值、条件比较和 B.cond 族。EXTR 的匹配排除了 AUTIASPPC 和 AUTIBSPPC。若主解码器拒绝编码，在进入 SME、SVE 和旧解码器前先物化。
- 其余指令进入翻译函数前统一物化并清空，包括访存、原子操作、除法、系统寄存器访问、异常指令、ERET、FP/SIMD、helper 路径和其他分支。由此覆盖 ADC/SBC 族、NGC/NGCS、RMIF、SETF8/16、CFINV、AXFLAG/XAFLAG、MRS/MSR NZCV、浮点条件与比较、SUBPS 和 SVE 标志写入。
- B.cond 先取得比较对，再在条件跳转前物化。普通 taken 和 fall-through 出口及长 TB 延后生成的侧出口共享同一次写回。即使直落路径继续覆盖标志，taken 路径仍看到分支当时的值。其他含标签的路径在进入前已经完成物化。
- `aarch64_tr_tb_stop` 在单步处理、顺序结束和出口分派前统一物化。调试构建在指令终止、普通跳转、长 TB 侧出口和 TB 结束处断言无挂起状态。TB 继续沿用页边界和单步限制。

## x86-64 机器码实测

基线为同一构建的 `FASTQVM_A64_NZCV_FUSION=0`。测量使用 `qemu-x86_64 -cpu max`，打开原有 `addsub_cv`，以 `SINAPIS_TCG_LONG_TB=0` 固定两个普通出口。分支目标为分支 PC 加 12。Capstone 4.0.2 从首条来宾指令对应的宿主代码开始反汇编。前段计至条件跳转并包含该跳转。全块静态条数包含两套跳转、PC 写回与退出，排除对齐 NOP。字节数包含对齐。测试块由翻译钩子和 TCG 直接生成，不含外层调度循环的记账代码。

| 来宾序列 | 前段关 → 开 | 全块关 → 开 | 字节关 → 开 |
| --- | ---: | ---: | ---: |
| CMP X0,X1 → CSET X2,LT → CMP X5,X6 → B.NE | 26 → 23 | 34 → 31 | 165 → 153 |
| CMP X0,X1 → CSEL X2,X3,X4,LT → CMP X5,X6 → B.LT | 30 → 24 | 38 → 32 | 181 → 157 |
| TST X0,X1 → CSEL X2,X3,X4,EQ → CMP X5,X6 → B.EQ | 28 → 24 | 36 → 32 | 173 → 157 |
| CMP X0,#0 → CCMP X1,#0,#4,NE → B.EQ | 22 → 18 | 30 → 26 | 153 → 141 |
| SUBS X0,X0,#1 → B.NE | 16 → 17 | 24 → 25 | 129 → 133 |

前三行第一个产生者均无 NZCV 写回。去掉通用寄存器加载和写回，依次可见 `cmp / setl / movzx`、`cmp / cmovl`、`test / cmove`。第二行末尾直接执行 `cmp / jl`。另测 `CMP X0,X1 → CCMP X3,X4,#4,NE → CCMP X5,X6,#4,EQ → B.EQ` 从 49 条降到 43 条。

SUBS 样本保留原 X0 供 `cmp old_x0,1 / jne` 使用，新增一条 MOV，分支不再依赖高低半合并的 ZF。改为直接测试差值时，高半提取仍需复制差值，实测同为 25 条。单独的 `CMP W0,W1 → B.LT` 包含两次低位截取，全块从 23 条增至 25 条。

### 跨访存保留比较对的试验

另用临时版本在 LDR 前写回，同时保留只读比较对。按包含慢路径的全块静态条数比较，清空与保留两种策略在 `CMP → LDR → B.LT` 上均为 44 条。LDR 覆盖 X0 时也均为 44 条。连续三次加载后分别为 71 和 72 条，`CMP → LDR → CSEL.LT → CMP → B.LT` 分别为 63 和 62 条。这些样本均未出现以 RSP 为基址的寄存器溢出存取。收益随序列变化，当前在访存前清空记录，缩短临时值的存活期。

## 验证记录

开发基线为 `23a771e`，实现提交为 `56df061`、`ad94132` 和 `450bd2c`。在独立目录中复制生成头，按宿主配置并重生成 A64、SME FA64 解码表。Linux AArch64 用 GCC 13.3，Linux x86-64 用 Clang 18.1.3 与 amd64 sysroot。两种宿主分别以普通和 `CONFIG_DEBUG_TCG` 配置编译 `translate-a64.c`、`tcg.c`，8 个目标文件全部通过。相对基线没有新增警告。既有警告来自 mlib 的格式属性、TCG 未使用变量和 x86 条件表重复初始化。

### JIT 差分

临时驱动将真实指令字交给 A64 的 TB 起始、指令翻译和结束钩子，走项目的 TCG 优化、活跃性分析、寄存器分配和 i386 发射器。用 QEMU 8.2.2 的 `qemu-x86_64 -cpu max` 执行 JIT。比较每个样本的 X0 至 X9、四位 NZCV 和出口方向或异常标记。长 TB 样本记录退出 PC。

| 测试组 | 翻译块数 | 每种模式的样本数 |
| --- | ---: | ---: |
| 全条件、产生者和消费者矩阵 | 48,000 | 10,944,000 |
| 源与目的别名、中间改写、覆盖和直接结束 | 3,200 | 729,600 |
| CCMP/CCMN 连续链与备用立即数 | 8,192 | 1,867,776 |
| 位域、移位、乘加等中间改写 | 704 | 160,512 |
| 反汇编及分支样本 | 13 | 2,964 |
| 访存、部分标志写入、除法、长 TB 侧出口 | 163 | 37,164 |
| 合计 | 60,272 | 13,742,016 |

每块使用 14 × 14 对边界值及 32 组伪随机输入。边界包括 0、1、全 1、32/64 位有符号最小值和最大值、UINT32_MAX、符号扩展的 INT32_MIN，以及高半为 `0xdeadbeef` 的五种低 32 位边界。初始 NZCV 循环遍历 16 种组合。

- 主矩阵包含 100 种产生者编码，每种配 16 个条件和 30 种消费者序列。产生者覆盖 W/X、普通目的和 ZR、加减立即数及 LSL/LSR/ASR、UXTW/SXTW 扩展、逻辑立即数、移位、旋转和反相。消费者包括 B.cond、MRS NZCV、两种宽度的 CSEL/CSINC/CSINV/CSNEG、CSET/CSETM、寄存器和立即数 CCMP/CCMN、ADC/ADCS/SBC/SBCS。另测 MSR NZCV、NGC/NGCS 和写入源寄存器后再判断旧条件。
- 普通和调试构建中，开关两侧的 JIT 执行结果逐字节相同。普通构建还分别按默认配置和 `FASTQVM_A64_NZCV_FUSION=1 SINAPIS_TCG_ADDSUB_CV=0` 复测，全部样本通过。前五组的 13,704,852 个样本还与本机 AArch64 直接执行相同指令字的结果一致。最后一组单独验证 CFINV、XAFLAG、AXFLAG、SETF8/16、RMIF、UDIV、加载和 B.cond/CBZ/TBZ 侧出口。
- x86-64 驱动使用测试 TLB，故障加载在慢路径访问 PROT_NONE 页，捕获 SIGSEGV 后检查来宾标志。下面的 EL1 测试使用完整系统模拟器验证真实来宾异常入口。

### EL1 异常与跨页

在 AArch64 上重新编译使用共享翻译上下文的目标文件，链接独立的 FastQVM。用 `-machine virt -cpu max -accel tcg` 运行裸机 ELF。EL1 开启 MMU，映射代码和栈，保留地址 `0x10000000` 未映射。

- 每种开关状态各触发 10 次 LDR 数据中止。异常处理程序核对 ESR_EL1 的 EC 为 0x25、DFSC 为 5、FAR_EL1 为故障地址，并检查 SPSR_EL1 的 NZCV。依次得到十六进制 `3 8 6 9 4 3 4 2 0 6`，覆盖溢出、借位、相等、逻辑结果、W 比较、条件比较的两个分支和连续比较。故障目标寄存器保持原值。
- 另测两条被解码器拒绝的编码、禁用 FP 时的 FADD、BRK 和 SVC。五次异常的 SPSR_EL1.NZCV 依次为 `3 6 8 3 2`。在 16 KiB 对齐地址前 4 字节执行 CMP，跨过 4 KiB 来宾页边界后首条 MRS 读到预期 NZCV。两组 `-d int` 日志在开关两侧分别逐字节一致。
