# Wave 11 · AArch64 TCG 的 AES 轮融合与 NEON helper

基线为 `454d1f0`。在 AArch64 上运行完整 `fastqvm`，两批 AES-128 加密热循环的中位数加速比为 2.24× 和 1.34×，AES-256 为 2.07× 和 2.31×。15 个 NEON helper 在本机单独计时提速 2.30–21.35×。AES 整机测试将展开的轮密钥放在寄存器中，只计指令循环耗时。APFS、TLS 等应用还包含访存、认证和 I/O。

## Part A · AES

### 等价性与翻译边界

[A64 解码表](../target/arm/tcg/a64.decode) 的 `@r2r_q1e0` 把旧目的寄存器也作为第一个输入。轮操作先计算 `t = Vd ^ Vn`，再用 [AES 轮接口](../include/crypto/aes-round.h) 的全零末轮加数。加密使用 `aesenc_SB_SR_MC_AK`，解密使用 `aesdec_ISB_ISR_IMC_AK`。大端宿主在进入接口前和写回时各交换一次 64 位半部。所有输入在写回前取完，支持 `Vd == Vn`。

[翻译器](../target/arm/tcg/translate-a64.c) 默认融合，进程启动前设置 `FASTQVM_AES_FUSION=0` 可关闭。每个翻译线程首次建 TB 时读取开关。开关只改变配对，两侧共用相同的单指令优化。

- 先检查 AES 特性、FP 访问和流式模式限制。两条指令受相同控制，均无独立访存。单步、icount、断点页、有断点的 CPU、插件构建、剩余指令配额不足或缺少首个代码页的宿主地址时跳过前瞻。
- 确认下一地址与 `pc_curr` 同页后，沿用 `arm_ldl_code` 取指。仅接受 `0x4e286800 | (rd << 5) | rd` 或 `0x4e287800 | (rd << 5) | rd`，方向与首条匹配。来宾数据端序不改变 A64 取指顺序。
- [translator_loop](../accel/tcg/translator.c) 已计入首条。命中后生成一次 helper 调用，再为第二条生成正常的 `insn_start` 并更新 `db->insn_start`。这样 [TCG](../tcg/tcg.c) 的恢复表仍有两条记录，末条的 `can_do_io` 插入点也正确。递增 `num_insns`，把 `pc_curr` 和 `insn` 移到第二条，`pc_next` 指向其后。TB 恰好结束时，出口按新的 `pc_curr + 4` 继续。
- [crypto_helper.c](../target/arm/tcg/crypto_helper.c) 用一次比较识别 [simd_desc(16, 16, 0)](../tcg/tcg-op-gvec.c) 的标准编码。四个单指令 helper 保留可变长度循环和清尾。两个融合 helper 仅由 AdvSIMD 调用，总是计算一个块，按实际 VL 清零高位。SHA512H、H2、SU0、SU1 的标量旋转已折叠为常量移位，复用相同的 16 字节清尾判断。

### 编译与正确性

在 AArch64 Linux 上复制 `454d1f0` 对应的 `aarch64-softmmu` 构建产物和生成头，按原链接列表增量链接完整 `fastqvm`。重编 `translate.c` 生成新增 helper 的注册信息。并发上限为 2。原生 GCC 13 和交叉 Clang 18 均使用 `-O2 -Wall -Werror -fwrapv -fno-strict-aliasing`。x86-64 使用 Linux amd64 sysroot、x86 的 host 与 TCG 头、关闭 KVM 的目标配置，分别编译 `-maes -mssse3`、`-maes -mno-ssse3` 和 `-msse2 -mno-ssse3 -mno-aes`。三种配置的 `crypto_helper.c`、`neon_helper.c`、`translate-a64.c` 整个翻译单元均通过。额外编译定义 `CONFIG_PLUGIN` 的 AArch64 前端，符号表中没有融合调用。

| 实测环境 | 覆盖和结果 |
| --- | --- |
| 完整 fastqvm，`-M virt -cpu max` | 开关 0、1 各执行全部 1,213 例双向测试。加密和解密各 1,000,000 组独立随机状态、轮密钥，与中间插入 NOP 的两条指令比较，零差异 |
| AArch64 GCC、x86-64 Clang 的 helper 测试 | 待测 helper、通用 AES 代码及测试入口开启 ASan 和 UBSan。原生、`qemu-x86_64 11.1.4 -cpu max` 的 AES-NI 与动态分派、`-cpu qemu64` 的软件回退均通过上述向量与双向百万组差分 |
| 别名、长度和清尾 | 各环境分别对 6 个 AES 和 4 个 SHA-512 helper 各做 20,000 组基线对照，比较整块缓冲和两端哨兵。含输入重叠、16 至 256 字节寄存器、多块单指令和单块清尾，零差异 |
| 大端宿主 | Clang 交叉编译无 libc 的 AArch64 BE 测试，`qemu-aarch64_be -cpu max` 分别选择通用和硬件轮函数。每个方向、每条路径 1,000,000 组。两路与拆分结果一致，按 64 位字累计的异或值与小端来宾一致 |

另给完整 fastqvm 的 `translate-a64.c` 和 `crypto_helper.c` 加上 ASan 与 UBSan，单线程 TCG 下开关各跑一遍全部向量和随机测试，输出相同。整机运行关闭 ASan 的栈返回后访问检测，运行库提示对 `makecontext/swapcontext` 支持有限。未报告越界或未定义行为。

裸机测试通过 UART 输出结果，使用 semihosting 退出。随机流采用 xorshift64，种子 `0x5c4d3a21875069bf`，依次左移 13、右移 7、左移 17 并异或。每组取两个状态字和两个轮密钥字。完整虚拟机的两方向合并异或值为 `7389976274694921594`、`1942553689991156093`。

- [FIPS 197](https://doi.org/10.6028/NIST.FIPS.197-upd1) 的 128、192、256 位各一例。[SP 800-38A 附录 F](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-38a.pdf) 的 ECB、CBC、CTR 分别取三种密钥长度的四块消息，共 9 例。36 块参考密文均已逐块对照 NIST 原文。轮密钥用仓库的密钥扩展预生成，模式测试逐块运行来宾指令或 helper。
- [NIST CAVP XTS 数据](https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Algorithm-Validation-Program/documents/aes/XTSTestVectors.zip) 取 128 位十六进制 tweak 目录中所有完整块用例，AES-128、AES-256 各 600 例。逐例用 Python cryptography 交叉核对。另用两个 192 位密钥和独立的 ECB 加 tweak 运算构造 1 例四块扩展测试。标准 XTS 只定义两把 128 位或两把 256 位密钥。

边界 ELF 组合 12 种序列，覆盖正常双向、不同目标或源、混用方向、源目标重合、V31、大端数据、页尾恰好两条、跨页、FP 访问陷阱和随后未定义指令。检查 ELR 和异常类，恢复后继续执行。默认及显式开启均在 `-d op` 中看到 6 对加密和 2 对解密融合，其余 4 对拆分。关闭、`-icount shift=0`、`-accel tcg,one-insn-per-tb=on` 各有 24 次单指令调用，输出逐字节相同。通过 GDB 远程协议在第二条设置断点，停在 `0x40081004`。从首条单步，PC 依次为 `0x40081000`、`0x40081004`、`0x40081008`。

另在融合对后执行地址为 `1` 的非对齐 LDXR，验证运行时数据异常的 PC 恢复。开启和关闭融合时的 `ELR_EL1 = 0x40081090` 均指向该 LDXR，`ESR_EL1 = 0x96000021`，`FAR_EL1 = 1`，异常返回后的状态与原测试一致。

### AES 热循环

每块串行依赖上一块，128 位执行 9 个可配对轮，256 位执行 13 个，再执行一次不混列的末轮和 EOR。每种先校验一块，再预热 1,000 块。固定逻辑 CPU 2，交替顺序各测 13 次，报告 MiB/s 中位数和四分位区间。计时关闭日志。并行构建引起调度波动，尤其影响模拟 x86 的数据。

| 环境 | 操作 | 关 | 开 | 中位数比 |
| --- | --- | ---: | ---: | ---: |
| fastqvm | 128 加密 | 35.20 [32.95, 39.63] | 78.92 [55.67, 97.17] | 2.24× |
| fastqvm | 128 解密 | 39.40 [33.24, 46.69] | 54.10 [46.11, 86.89] | 1.37× |
| fastqvm | 256 加密 | 27.35 [24.82, 32.86] | 56.61 [41.45, 66.17] | 2.07× |
| fastqvm | 256 解密 | 25.92 [24.40, 37.94] | 37.94 [36.80, 49.27] | 1.46× |
| 模拟 AES-NI | 128 加密 | 5.93 [3.73, 9.38] | 11.03 [5.96, 15.03] | 1.86× |
| 模拟 AES-NI | 128 解密 | 5.64 [5.04, 6.55] | 12.02 [9.22, 15.34] | 2.13× |
| 模拟 AES-NI | 256 加密 | 6.02 [3.97, 9.32] | 8.74 [6.27, 14.66] | 1.45× |
| 模拟 AES-NI | 256 解密 | 5.87 [4.27, 7.80] | 7.09 [6.01, 11.07] | 1.21× |

第二批用同样方法复测 13 次，核对调度波动对吞吐和加速比的影响。下表按总处理字节数除以循环用时计算 MiB/s。

| 操作 | fastqvm 关 → 开 | 比值 | 模拟 AES-NI 关 → 开 | 比值 |
| --- | ---: | ---: | ---: | ---: |
| 128 加密 | 66.28 → 88.60 | 1.34× | 10.22 → 16.43 | 1.61× |
| 128 解密 | 59.08 → 137.07 | 2.32× | 8.49 → 16.39 | 1.93× |
| 256 加密 | 43.71 → 100.84 | 2.31× | 7.38 → 14.95 | 2.03× |
| 256 解密 | 45.89 → 103.80 | 2.26× | 7.50 → 16.06 | 2.14× |

AArch64 使用 `-M virt -cpu neoverse-n1 -accel tcg,thread=multi -smp 1`，每次 200,000 块，按 CNTVCT_EL0 和 62.5 MHz 换算。另开 `-d op,out_asm` 读取循环 TB。下表的机器码区按 OUT 总长减去 16 字节常量池计算，每 4 字节一个 A64 指令槽，包含出口和对齐。

| 加解密循环 | 来宾指令 | helper 调用 | A64 指令槽 | 机器码字节 |
| --- | ---: | ---: | ---: | ---: |
| 128 位 | 22 → 22 | 19 → 10 | 150 → 106 | 600 → 424 |
| 256 位 | 30 → 30 | 27 → 14 | 198 → 134 | 792 → 536 |

x86-64 由 `qemu-x86_64 -cpu max` 运行 Clang 编译的展开循环。测试入口按同一环境变量选择拆分或融合 helper，每次 20,000 块，计时用 CLOCK_MONOTONIC_RAW。宿主为 AArch64，数据包含 x86 指令模拟耗时。按 objdump 统计从循环头到条件回跳的指令和字节，并按调用次数累加 16 字节快路径至 RET 的指令数。

| 操作 | 循环体指令 | 循环体字节 | 含 helper 的每块指令 |
| --- | ---: | ---: | ---: |
| 128 加密 | 91 → 55 | 370 → 226 | 243 → 135 |
| 128 解密 | 91 → 55 | 370 → 226 | 216 → 135 |
| 256 加密 | 127 → 75 | 518 → 310 | 343 → 187 |
| 256 解密 | 127 → 75 | 518 → 310 | 304 → 187 |

加密的单对 helper 路径从 16 条、61 字节缩到 8 条、30 字节，AESENCLAST、AESDECLAST、AESENC 合为一条 AESENC。解密从 13 条、48 字节缩到 8 条、30 字节，AESDECLAST 和 AESIMC 合为一条 AESDEC。每对仍需在轮前异或密钥。

## Part B · NEON

### 调用链与饱和标志

从 [A64 翻译器](../target/arm/tcg/translate-a64.c) 追到 [gengvec.c](../target/arm/tcg/gengvec.c)，再用整机 `-d op` 核实调用。性能表中的 15 个符号都出现在运行日志中，实现在 [neon_helper.c](../target/arm/tcg/neon_helper.c)。

| 来宾操作 | 调用路径和实现 |
| --- | --- |
| SRSHL、URSHL | `gen_gvec_srshl/urshl` 按元素宽度选择 8 个 helper。AArch64 用 SRSHL 或 URSHL 每次处理 16 字节，余下 8 字节单独读写。移位量只取每个元素的低 8 位，按有符号数解释。SME2 使用完整移位量的路径独立保留 |
| SQSHL、UQSHL、SQRSHL、UQRSHL 的字节向量 | `gen_neon_*` 传入 CPU 环境。AArch64 先用普通或舍入移位计算结果，按饱和掩码选择上限或下限。跨块汇总后只在发生饱和时写 `qc[0] = 1` |
| SQXTUN、UQXTN、SQXTN 的 16 → 8 位窄化 | 标量指令、窄化移位和向量回退共用三个 helper。x86-64 上若已有直接生成的向量窄化代码，该指令绕过 helper。单次调用处理四个半字，SSE2 用 PACKUSWB 或 PACKSSWB，AArch64 用 MIN/MAX 和 UZP1，其他宿主使用逐元素限幅 |

对非零输入，带符号左移量严格大于 CLS、无符号左移量严格大于 CLZ 才饱和。例如无符号 `1 << 7` 得到 128，QC 保持不变。右移和零输入均不触发饱和。对 8 字节操作，未使用的高半部补零，避免高半部影响 QC。使用普通整数指令计算掩码，避免依赖或设置宿主 FPSR.QC。

窄化用 64 位掩码一次检测四个半字。无符号结果要求输入的高字节为零。带符号结果要求位 15 至 8 都等于位 7，因此检测 `(x ^ (x << 1)) & 0xff00ff00ff00ff00`。PACKUSWB 的输入是带符号数，处理无符号源时先用饱和减法计算超过 255 的部分，再从原值扣除。

向量 SQDMULH 和 SQRDMULH 位于 [vec_helper.c](../target/arm/tcg/vec_helper.c)。SADDLP 和 SADALP 在支持相应向量操作的后端优先由 TCG 内联。本轮以实际调用 helper 的上述指令为测量对象。

### 差分与吞吐

将基线和改后版本的整份 `neon_helper.c` 分别编译，给基线符号加前缀，链接到同一测试程序。原生 AArch64 与 `qemu-x86_64 -cpu qemu64` 均用 ASan 和 UBSan 检查待测实现和测试入口。每个 helper 各 1,000,000 组随机输入及 65,536 组边界输入，两端均零差异。随机流种子为 `0x4e454f4e6b1d7395`，移位序列同 Part A。

- 字节移位穷举 256 个输入与全部 -128 至 127 移位量。较宽元素把零、符号边界、全一等与每个移位量组合，同时改变高位。窄化遍历全部 65,536 个半字值。随机组包含目标与源重叠、两源相同和全部重叠。
- 比较完整寄存器缓冲、前后哨兵、四个 QC 存储字。覆盖 QC 初值为零、1 和其他非零位图。另对 12 个移位 helper 以 8 字节步长验证 8 至 2,048 字节的操作长度。
- 大端 `qemu-aarch64_be` 每个 helper 另跑 65,536 组边界和 10,000 组随机输入，结果一致。取消定义 `__ARM_NEON` 后，三个便携窄化实现也通过完整百万组和边界测试。
- 同一组 A64 内联汇编在原生 CPU、完整 fastqvm 以及三个改动翻译单元均带 ASan 和 UBSan 的 fastqvm 上运行。每种指令 65,536 组，逐组累计结果及 FPSR，15 组摘要与 QC 置位次数全相同。

性能测试关闭 ASan 和 UBSan。对 4,096 组预生成数据循环调用，移位操作宽度为 16 字节，窄化输入宽度为 8 字节。每个版本先预热一轮，交替顺序测 9 轮。下表为 CLOCK_THREAD_CPUTIME_ID 测得的中位数，单位为 ns/次，加速比以未取整的时间计算。原生 AArch64 每轮 200,000 次，x86-64 模拟执行每轮 100,000 次。

| helper | AArch64 基线 → 优化 | 加速比 | 模拟 SSE2 基线 → 优化 | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| `gvec_srshl_b` | 72.24 → 3.38 | 21.35× | — | — |
| `gvec_srshl_h` | 34.98 → 3.36 | 10.43× | — | — |
| `gvec_srshl_s` | 18.92 → 3.38 | 5.60× | — | — |
| `gvec_srshl_d` | 10.99 → 3.38 | 3.25× | — | — |
| `gvec_urshl_b` | 69.37 → 3.40 | 20.42× | — | — |
| `gvec_urshl_h` | 34.48 → 3.38 | 10.22× | — | — |
| `gvec_urshl_s` | 18.54 → 3.39 | 5.47× | — | — |
| `gvec_urshl_d` | 11.13 → 3.37 | 3.31× | — | — |
| `neon_sqshl_b` | 94.98 → 5.15 | 18.44× | — | — |
| `neon_uqshl_b` | 90.39 → 4.48 | 20.16× | — | — |
| `neon_sqrshl_b` | 94.38 → 5.14 | 18.37× | — | — |
| `neon_uqrshl_b` | 91.47 → 4.35 | 21.03× | — | — |
| `neon_unarrow_sat8` | 9.47 → 2.14 | 4.43× | 57.99 → 41.02 | 1.41× |
| `neon_narrow_sat_u8` | 4.67 → 2.03 | 2.30× | 47.17 → 42.50 | 1.11× |
| `neon_narrow_sat_s8` | 5.22 → 2.14 | 2.44× | 53.81 → 38.25 | 1.41× |

x86-64 上 12 个可变移位 helper 继续走原标量实现，因此只列出改用 SSE2 的三项。

## 整机回归

最终增量链接的 fastqvm 分别以 1 核、2 核运行 `/dev/shm/fqvm-bench/bench.elf`，两次均通过 MMU、间接分支、访存、NEON 和 EL0 系统寄存器共 5 项。单次总耗时分别为 88,173,331 和 102,687,551 ticks，频率为 1 GHz。两次 NEON 校验值均为 `aebbc9d8dbeffee5 48535b6b778894a1`。

在构建目录运行，`bios` 指向源码树的 `pc-bios` 目录。

```sh
for cores in 1 2; do
    ./fastqvm -L "$bios" -M virt -cpu max -accel tcg,thread=multi \
        -smp "$cores" -m 128M -nodefaults -display none -monitor none \
        -serial stdio -semihosting-config enable=on,target=native \
        -kernel /dev/shm/fqvm-bench/bench.elf
done
```
