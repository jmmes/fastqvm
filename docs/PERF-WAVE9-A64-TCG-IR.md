# Wave 9 · AArch64 标量译码与 TCG 条件折叠

以 `29a5981` 为基线，在 19,502 个去重的 AArch64 基本块上，AArch64 后端的优化后 op 数减少 **4.82%**，机器码减少 **2.80%**，原生翻译 CPU 时间减少 **4.02%**。x86-64 后端的 op 数减少 **2.66%**，机器码减少 **1.42%**。每个后端、每个开关值各与 AArch64 硬件比对 15,771,904 次，差异为 0。

Neoverse-N1 上，`SUBS W0, W0, #1` 接 `B.NE` 的循环吞吐提升 2.10%，X 版本提升 13.12%。在 W 循环体内先执行 `ADD` 和 `EOR` 时吞吐下降 2.45%。静态体积和单条执行路径的指令数都缩小了，实际吞吐仍取决于循环体。

## 开关和基线

`FASTQVM_A64_IR_OPT` 默认开启。设为字符串 `0` 同时关闭本轮前端与中端改写。前端在线程首次翻译 A64 TB 时读取，中端在进程首次进入 `tcg_optimize` 时读取。对照实验每次启动新进程，使用同一二进制，保留 Wave 5A、5B 和 7A 的默认行为。

```sh
FASTQVM_A64_IR_OPT=0 ./fastqvm "$@"
FASTQVM_A64_IR_OPT=1 ./fastqvm "$@"
```

- [前端](../target/arm/tcg/translate-a64.c) 的 `7d5839f` 精简分支、立即数设标志和移位输入，`7a7b553` 将 W 零扩展移到寄存器写回。关闭 `FASTQVM_A64_NZCV_FUSION` 后，普通算术和移位仍能独立受益。
- [中端](../tcg/optimize.c) 的 `cbbabe9` 复用低字并合并位测试，`a3f01ba` 调整低位提取的折叠顺序。它们是通用标量规则，要求 `FASTQVM_TCG_OPT_EXTRA` 也开启。
- 分别重编基线前端和中端，两后端的 OFF 结果与基线逐块核对，原始 op 数、优化后 op 数、发射长度全部相同。跨二进制比较时，Capstone 和符号表定位到的差异是 AArch64 的 helper 地址及 x86-64 的慢路径表地址。同一二进制下，未设置开关与显式设为 `1` 的 19,502 条记录在两个后端均逐字节相同。

## 从现有融合中消除重复工作

### 条件分支与 NZCV

[Wave 5A](PERF-WAVE5-A64-NZCV-FUSION.md) 已把带写回的 ADDS、SUBS、ANDS 及其丢弃结果的别名 CMN、CMP、TST 纳入延迟计算。CSEL 系列经 `a64_test_cc` 使用原操作数或结果。SUB 的 EQ/NE、CS/CC、HI/LS 及有符号关系可以直接比较原操作数。MI/PL 检查结果符号。逻辑运算的 C、V 为零，TST 接 EQ/NE 可以直接测试掩码。需要实际溢出位等信息时仍会物化。

关键冗余在 TB 出口。两个出口都要能读到 NZCV，旧的 `SUBS W0, W0, #1` 接 `B.NE` 在写回后又对旧 W0 比较一次。现在对 EQ/NE、CS/CC 和 MI/PL 先完成必需的物化，再分别测试 ZF、CF 或 NF。ZF 采用 TCG 的零值表示，等于零时客体 Z 置位。其余条件沿用原有的操作数比较和回退路径。CCMP/CCMN 先合并失败时的立即数标志。块内完整覆盖旧标志时仍可省去旧写回。

没有可用的 `addsub_cv` 且右操作数是 0 至 `INT32_MAX` 的常量时，`a64_flush_imm` 利用操作数符号固定的性质。设左操作数为 `a`，运算结果为 `r`，按 W 或 X 宽度计算。

| 运算 | C | V 取表达式的符号位 |
| --- | --- | --- |
| 加非负常量 k | 无符号 `r < a` | `r & ~a` |
| 减非负常量 k | 无符号 `a >= k` | `a & ~r` |

加法溢出只能从非负变为负数，减法相反。VF 只读取符号位，AArch64 可用一条 BIC 生成表达式。k 为零时 N、Z 直接来自 a，V 清零，加法 C 为 0、减法 C 为 1。W 结果尚未生成时只做 i32 算术。先算 C、V，最后从 NF 复制 ZF，使分支有机会复用同一宿主寄存器。x86-64 能用 `addsub_cv` 时保留单次算术取 C/V 的路径。

### W 输入和写回

- `a64_nzcv_result` 的 W 临时结果允许高半部未清零。W 标志和有符号、无符号比较各自按低 32 位解释。仅在写入实际 W 目的寄存器时生成 `ext32u`，已有零扩展结果的 `addsub_cv` 直接写回。目的为 ZR 时省去写回。
- 普通寄存器 ADD/SUB 可以直接用 Rn，设标志时仍快照源值，防止 Rd 覆盖 Rn。W 逻辑和加减移位源只在非零 LSR 前需要预先零扩展。LSL 不会把高位移入低字，ASR 自行按 W 符号扩展，ROR 使用 i32。CBZ/CBNZ X 直接读寄存器。
- W 写回本身仍须保证 X 读者看到高 32 位全零。连续 W 读写中的一部分扩展已由已知位分析消除。按操作数语义省去输入扩展，可以同时减少前端分配和中端扫描。

### 中端规则与失效条件

[Wave 5B](PERF-WAVE5-TCG-OPTIMIZE.md) 已有常量与副本传播、`z_mask`、`o_mask`、`s_mask` 推导、同源 `movcond` 和 AND 判零转位测试。新增三处处理。

1. 一个 `OptContext` 保存最近两个仍生成指令的 `extrl_i64_i32`，覆盖常见双操作数比较。先沿用原有常量折叠。命中时要求源是原生 i64、结果是原生 i32，排除固定寄存器和间接全局。源的最后写入必须早于提取，旧结果版本必须完全匹配且晚于屏障。命中后转成 i32 副本，由副本传播和活跃性分析处理。
2. `fold_compare_def` 将 `extract(x, pos, len) == 0` 或 `!= 0` 改成对原 x 与相应连续位掩码的 TSTEQ/TSTNE。这也覆盖已被规范化为低位提取的 AND。使用 Wave 5B 的定义可用性检查，只在支持 TST 且有临时变量空间时构造掩码，供分支、条件选择和条件置值共用。
3. `fold_extract` 先算可能被清除的位。低位提取的 `a_mask` 为零时直接进入既有副本折叠，避免先把上游仍有其他读者的 AND 再生成一次。对最后一版单独比较，两后端各再少 3 个 op，分别少 124 B 和 223 B。

helper、带副作用的操作、宿主存储和基本块结束沿用中端的版本屏障。前端沿用非陷阱整数白名单，访存、系统调用、可能抛异常的 helper 和解码回退前物化。条件分支在分流前完成物化，`aarch64_tr_tb_stop` 在出口处理前清空待写状态。未扩展允许跨越的指令类别。

### 候选取舍

- 在同一批语料的候选版本上，将 `add(x, c) == 0` 转成 `x == -c`（含已规范化的立即数减法）在 AArch64 只少 3 个 op、8 B，x86-64 增加 4 B。强制将 CBZ W 改成 i32 分支在 x86-64 增加 4,064 B，直接改写 TBZ 增加 40 B。均未保留。
- CSET/CSETM 已走 `setcond` 和 `negsetcond`。CINC/CINV/CNEG 走假值变换和 `movcond`。位域已有 extract、sextract、deposit，EXTR 同源已有 ROR。清理 UBFM/BFM 重复取源的试验主要影响原始 IR。没有为这些别名或通用 NEG/NOT 组合增加未经收益验证的规则。

## 真实基本块与发射量

从本机 ELF 的 `.text` 用 Capstone 5.0.9 解码，按直接分支目标和控制流指令后的地址切块。保留 2 至 28 条、以 B.cond、CBZ/CBNZ 或 TBZ/TBNZ 结束的完整块，主体限定为标量整数、地址计算和普通访存。按指令字节跨文件去重，以 Python 随机种子 91219 打乱，每个文件至多取 3,000 块。共 73,041 条客体指令，含 5,934 个后向分支块。统计按静态块等权，偏向以条件转移结束的代码。

| ELF，按抽样顺序 | 块数 | .text SHA-256 前 16 位 |
| --- | ---: | --- |
| bench.elf | 47 | `40c5d5a3021e31da` |
| libc.so.6 | 3,000 | `eb1cdc6bd65887da` |
| libglib-2.0.so.0 | 3,000 | `22b66e9549f1dfca` |
| libsqlite3.so.0 | 3,000 | `6c502dcdcee8ab97` |
| libpcre2-8.so.0 | 3,000 | `f90ca63fd012fa59` |
| libz.so.1 | 1,455 | `33e16cbeeab5c1d5` |
| /usr/bin/bash | 3,000 | `388c5369bfbc08f4` |
| /usr/bin/python3.12 | 3,000 | `248c7c878e6c6987` |

每条记录为小端 `<I124s`，指令条数后接原始字节并补零，整份语料 SHA-256 为 `7a595ea3d2e8070f8d6a03f3d6c89feb59591e611f98d5a4fb41efd684f477f5`。

### 同一开关的 A/B 与分阶段重编

独立夹具通过 `aarch64_translator_ops` 运行 TB 起始、逐指令译码和 TB 结束。通过 `translator_ldl_end` 提供原始指令，固定客体起始 PC 为 `0x10000`、EL1、16 KiB 页、允许直接链接，`SINAPIS_TCG_LONG_TB=0`。调用真实 `tcg_gen_code`，发射前后各读取一次 `nb_ops`。优化后计数包含可达性与活跃性处理结果、指令边界和出口。字节数取完整 TB 返回长度，含慢路径、对齐与常量池。夹具省略调度器记账，静态访存样本只用于出码。

| 宿主后端 | 版本 | 原始 op | 优化后 op | 机器码 B |
| --- | --- | ---: | ---: | ---: |
| AArch64 | OFF | 510,137 | 418,252 | 4,001,132 |
| AArch64 | 新前端 + 基线中端 | 470,171 | 399,546 | 3,906,424 |
| AArch64 | ON | 470,171 | 398,081 | 3,889,088 |
| AArch64 | 总降幅 | 7.83% | 4.82% | 2.80% |
| x86-64 | OFF | 447,786 | 368,369 | 4,200,713 |
| x86-64 | 新前端 + 基线中端 | 427,396 | 359,762 | 4,145,971 |
| x86-64 | ON | 427,396 | 358,563 | 4,141,264 |
| x86-64 | 总降幅 | 4.55% | 2.66% | 1.42% |

AArch64 有 11,017 个 TB 缩短、3 个变长，净省 112,044 B。x86-64 有 7,793 个缩短、22 个变长，净省 59,449 B。新前端分别节省 94,708 B、54,742 B，中端在其上再节省 17,336 B、4,707 B。

| 块内特征，可重叠 | 块数 | AArch64 少发射 B | x86-64 少发射 B |
| --- | ---: | ---: | ---: |
| 普通访存 | 12,929 | 56,056 | 31,705 |
| W 加减、逻辑或比较 | 8,072 | 93,424 | 46,616 |
| CMP | 9,783 | 92,576 | 49,017 |
| 位域、移位或扩展 | 1,992 | 12,124 | 6,234 |
| CSEL 系列含别名 | 458 | 3,664 | 2,035 |
| CBZ/CBNZ | 6,745 | 4,108 | 2,732 |
| TBZ/TBNZ | 1,478 | 1,268 | 144 |
| SUBS 减 1 后接 B.NE | 30 | 504 | 156 |

SQLite 的 `0xae934` 块先取 W1 的低 3 位，再做多次 CMP、CSET 和字节存储。AArch64 从 456 B 降至 420 B，x86-64 从 464 B 降至 433 B。反例是 GLib 的 `0x4d7b4` 块，复制 SP 后与 SP 比较并跳转，x86-64 从 107 B 增至 143 B。原操作数相等的条件在改读物化标志后较难折叠。

### 翻译时间

每轮遍历全部 19,502 块，从创建 TB、译码、优化到发射和指令缓存同步。排除读文件、打印、执行及进程启动。计时用 `CLOCK_THREAD_CPUTIME_ID`，绑 CPU 1，成对进程交替 OFF/ON 与 ON/OFF。各进程丢弃首轮后取中位数，再对各模式的进程中位数取中位数。

| 运行方式 | 进程对 × 每进程轮数 | OFF，ms | ON，ms | 时间降幅 |
| --- | ---: | ---: | ---: | ---: |
| 原生 AArch64 | 9 × 6 | 118.727 | 113.960 | 4.02% |
| x86-64 经 qemu-user | 5 × 3 | 647.202 | 624.154 | 3.56% |

x86-64 使用 Clang 18.1.3、amd64 sysroot 和 `qemu-x86_64 -cpu max` 8.2.2 执行。该行包含仿真开销。AArch64 使用本机 GCC 13.3.0，宿主为四核 Neoverse-N1。

## 热循环与 Capstone 反汇编

四个客体循环均以 `SUBS R0, R0, #1`、`B.NE loop` 结束。W 和 X 表示循环中的寄存器宽度。混合 W 在前面执行 `ADD W1, W1, W2`、`EOR W2, W2, W3`，混合 X 执行 `ADD X1, X1, X2`。把实际 JIT 的跳转槽 1 链回 TB 入口，入口计数 10,000,000，返回后断言计数为零。每次计时只包围 `tcg_qemu_tb_exec`，沿用 9 对进程、每进程 6 轮的取样方式。

下表的指令数按 Capstone 解码的实际回跳路径计数，包括条件转移和链接跳转，排除最后一次落空和公共进出桩。字节数包括两个出口。系统限制了 PMU 访问（`perf_event_paranoid=4`），吞吐按固定迭代数除以原生线程 CPU 时间计算，变化率为 `OFF 时间 / ON 时间 - 1`。

| 循环 | AArch64 指令 | AArch64 B | x86-64 指令 | x86-64 B | 原生 AArch64 每千万次，ms | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W | 19 → 14 | 124 → 104 | 17 → 15 | 127 → 119 | 21.21680 → 20.78108 | +2.10% |
| X | 20 → 17 | 128 → 116 | 18 → 17 | 135 → 131 | 22.15804 → 19.58832 | +13.12% |
| 混合 W | 31 → 23 | 172 → 140 | 29 → 24 | 163 → 151 | 33.16996 → 34.00132 | −2.45% |
| 混合 X | 24 → 21 | 144 → 132 | 22 → 21 | 151 → 147 | 23.97796 → 23.68840 | +1.22% |

AArch64 上 W 计数循环的优化后 IR 从 23 个 op 降至 18 个。以下为两版回跳路径到条件转移为止的反汇编，标签代替跳转地址。ON 中写回 X0 的掩码放在 X22，标志直接用 W20。

```asm
// OFF
ldr  x20, [x19, #0x40]
mov  x21, x20
sub  x20, x20, #1
and  x20, x20, #0xffffffff
str  x20, [x19, #0x40]
mov  w22, w20
str  w22, [x19, #0x21c]
str  w22, [x19, #0x218]
eor  x20, x20, x21
eor  x22, x21, #1
mov  w23, w21
cmp  w23, #1
cset w23, hs
str  w23, [x19, #0x210]
and  x20, x20, x22
str  w20, [x19, #0x214]
cmp  w21, #1
b.ne taken

// ON
ldr  x20, [x19, #0x40]
mov  x21, x20
sub  x20, x20, #1
and  x22, x20, #0xffffffff
str  x22, [x19, #0x40]
str  w20, [x19, #0x218]
cmp  w21, #1
cset w22, hs
str  w22, [x19, #0x210]
bic  w21, w21, w20
str  w21, [x19, #0x214]
str  w20, [x19, #0x21c]
cbnz w20, taken
```

x86-64 的 W 循环保留 SUB、SETAE、SETO 和写回。下列节选显示旧值快照与末尾比较的变化。

```asm
# OFF
mov  rbx, qword ptr [rbp + 0x40]
mov  r12, rbx
# ... sub ebx, 1 和标志写回 ...
mov  ebx, r12d
cmp  ebx, 1
jne  taken

# ON
mov  rbx, qword ptr [rbp + 0x40]
# ... sub ebx, 1 和标志写回 ...
test ebx, ebx
jne  taken
```

另一个例子是单条 `CBZ W0`。AArch64 从 `and x20, x20, #0xffffffff` 加 `cbz x20` 变为 `cbz w20`，68 B 降到 64 B。x86-64 从 `mov ebx, ebx` 加 `test rbx, rbx` 变为 `test ebx, ebx`，含对齐的整块仍为 71 B。

## 执行差分与精确异常

本机原生执行同一批 A64 指令字，汇编桩装入 X0–X30 和 NZCV，记录执行后的寄存器、NZCV 和出口。两套 JIT 各自用 OFF 和 ON 调用 `tcg_qemu_tb_exec`，与同一份硬件结果逐项比对。每次核对 31 个 GPR、四个 NZCV 位，检查 JIT 的 SP 哨兵。普通执行还比较出口 PC。故障执行通过硬件 SIGSEGV 的 ucontext 和 JIT 已同步的 CPU 状态比较寄存器与标志，异常地址和返回行为另用整机检查。

| 样本 | 序列数 | 每序列输入数 | 每后端每模式比对次数 | 差异 |
| --- | ---: | ---: | ---: | ---: |
| 设标志、条件消费、随机组合 | 24,576 | 256 | 6,291,456 | 0 |
| 同一矩阵在首条后强制切 TB | 24,576 | 256 | 6,291,456 | 0 |
| 位提取、判零、覆盖原输入 | 5,856 | 256 | 1,499,136 | 0 |
| 设标志后立即故障的 LDR | 126 | 256 | 32,256 | 0 |
| 真实纯整数块，重定位末尾分支 | 6,475 | 256 | 1,657,600 | 0 |
| 合计 | 61,609 | 256 | 15,771,904 | 0 |

两后端乘两种模式共 **63,087,616** 次结果比对。切块会复用主矩阵的输入和硬件结果。以下额外的调试和兼容性运行另计。

- 主矩阵有 126 种生产者，覆盖 W/X、Rd 与 Rn 重叠、独立目的和 ZR，ADDS/SUBS 的立即数 0、1、`0xfff000`、寄存器与移位形式，以及 ANDS/TST、BICS。与全部 16 个条件编码（含 AL 和 NV）和 11 个消费序列组合，包括 B.cond、W/X CSEL、CSINC、CSINV、CSNEG、同源与零寄存器别名、CCMP 和覆盖旧值。再加 2,400 组随机算术、位域、EXTR、移位及条件跳转，指令种子 1219。
- 每个序列先用 12 × 12 边界输入覆盖 0、1、−1、32/64 位有符号极值、全 1 低字，以及高字为 `0xdeadbeef` 的四组 W 输入。余下 112 组用 xorshift(13, 7, 17)，初值 `0x91801face`。初始 NZCV 遍历 16 种取值。位域定向样本覆盖各起始位、不同长度、覆盖原值、CBZ/CBNZ、CSEL、CSET 与 CSETM。
- 真实整数子集排除访存、SP、ADR/ADRP。只将末条转移的位移统一改为 +12 字节，使硬件和 JIT 都从可识别的两个出口返回。AArch64 夹具为其中一条 RBIT 链接项目的 `helper_rbit64`。其余未用的外部 helper 使用遇调用即中止的桩。
- 故障矩阵用测试 TLB 将 `LDR X9, [X8]` 指向未映射的 `0x4000`，在 126 种生产者之后检查先前指令是否已提交。整机另测 guest Data Abort。
- `CONFIG_DEBUG_TCG` 版本在两后端、两种模式下重跑主矩阵、位域定向和故障用例。TB 结束断言 `nzcv.kind == A64_NZCV_NONE`。在链接时包装 `gen_set_label`，每次放置标签时检查同一条件。每个后端每个模式的两遍真实语料检查 39,004 次标签，主矩阵检查 12,289 次，位域组检查 3,660 次，均通过。
- 另在原生端分别以 `FASTQVM_TCG_OPT_EXTRA=0`、`FASTQVM_A64_NZCV_FUSION=0`，在 x86-64 端以 `SINAPIS_TCG_ADDSUB_CV=0` 运行主矩阵，每组 6,291,456 次通过。

## 整机回归和复测命令

临时源码镜像配置 `aarch64-softmmu`、virt 设备集和 TCG，使用 GCC 13.3.0 编译完整 `fastqvm`。初次构建完成 1,985 步，随后分别重编两个变更的 C 文件并重链，核对临时镜像与提交源码相同。独立 JIT、语料生成器和故障 ELF 属于本次临时测试夹具。

复测时在 `$TMPDIR/src` 准备包含 `util/mlib`（`d0fd65a`）、dtc 和 keycodemapdb 的源码镜像。以下配置将设备清单放在镜像之外。

```bash
set -eu
export TMPDIR=/dev/shm/codex-wt-a64ir-tmp
export XDG_CACHE_HOME="$TMPDIR/cache"
cd "$TMPDIR"
printf '%s\n' CONFIG_ARM_VIRT=y CONFIG_APPLE_SOC=n CONFIG_VMAPPLE=n \
    CONFIG_VRESEARCH101=n > virt-only.mak
mkdir -p build
(
    cd build
    ../src/configure --target-list=aarch64-softmmu \
        --with-devices-aarch64=../../../../virt-only \
        --disable-tools --disable-guest-agent --disable-vnc --disable-gtk \
        --disable-sdl --disable-spice --disable-curl --disable-slirp \
        --disable-werror -Dpixman=enabled -Dpng=enabled
)
ninja -C build -j2 fastqvm
for threads in multi single; do
    opts=(-accel "tcg,thread=$threads")
    if [ "$threads" = single ]; then
        opts+=(-icount shift=0,sleep=off)
    fi
    for cores in 1 2; do
        for mode in 0 1; do
            FASTQVM_A64_IR_OPT="$mode" ./build/fastqvm \
                -M virt,gic-version=3 -cpu max -m 512M -smp "$cores" \
                "${opts[@]}" -display none -nic none -serial stdio -monitor none \
                -semihosting-config enable=on,target=native \
                -kernel /dev/shm/fqvm-bench/bench.elf
        done
    done
done
```

1 vCPU 和 2 vCPU 配置，MTTCG 与单线程 icount，OFF 与 ON 共 8 轮，每轮 5/5 通过。该 ELF 的基准主体运行在主核。bench1 检查 MMU、ASID 与 TLBI。其余结果如下。

| 项目 | 比对结果 |
| --- | --- |
| bench2 IBC/RAS | 全部为 `0x7041f125f9df1f32` |
| bench3 LD/ST | 全部为 `0x000ea60000142440` |
| bench4 NEON | 全部为 `0xaebbc9d8dbeffee5 0x48535b6b778894a1` |
| bench5 EL0 | icount 四轮均为 `0x00000001003bc240` |

bench5 将 40,000 次 CNTVCT_EL0 读数参与异或，MTTCG 实时值随运行时刻变化。用 icount 固定计时后，四份完整输出逐字节一致，`total_ticks=6357855`，输出 SHA-256 为 `c16353b1f37e03de6fe37b01ddb5d1b1a94ebadb5375ca73c36b5e8f61834a0b`。

另用 EL1 裸机程序打开 SCTLR.A，分别在 SUBS W、ADDS X、TST X、ANDS W 后对 `0x40080001` 执行非对齐 LDR。四次同步 Data Abort 的 ESR.EC 为 `0x25`，DFSC 为 `0x21`，FAR 与地址相同，SPSR.NZCV 依次为 3、9、8、4。异常处理程序跳过故障指令并 ERET，X9 保持 77。16 KiB 页末跨块和条件跳转的目标均读到 NZCV=6。`SINAPIS_TCG_LONG_TB` 分别设为 0 和 3，OFF/ON 共四轮通过，同一长块配置的 `-d int` 日志逐字节一致。
