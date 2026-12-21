# Wave 11 · AArch64 客体的 TCG 编译耗时

基线 `b65153d`，代码截至 `fc96376`。在 16,384 个来自 AArch64 共享库的 TB 上，原生 Neoverse-N1 编译每个 TB 的线程 CPU 时间中位数从 **11,711 降至 9,403 ns**，耗时减少 **19.71%**，吞吐提高 **24.55%**。x86-64 后端在模拟器中执行的编译指令数减少 **10.08%**。两套后端分别对照自己的基线，16,448 个 TB 的最终机器码、搜索表、长度和异常恢复 PC 逐字节一致。实测范围是 JIT 编译，iOS 冷启动和 App 打开时间需要在相应系统镜像上另测。

## 基线剖析与改动

优化前先在完整 `fastqvm` 中做 4 轮分段计时。按每 TB 线程 CPU 时间的中位数，寄存器分配和主机码发射占 3,539 ns，收尾和缓存刷新占 3,117 ns，可达性及活跃性分析占 1,542 ns，前端翻译占 1,385 ns，`tcg_optimize` 占 1,169 ns。`tcg_func_start` 约 137 ns，`encode_search` 约 104 ns。分段测量和外层总计时分别运行。

基线的 411,754 个 IR 操作中，205,065 个进入通用分配器。361,003 个输入里有 197,601 个已在寄存器中。`tcg_reg_alloc` 共调用 220,400 次，115,757 次在分配顺序的第一项命中，未触发 spill。x86-64 基线按模拟执行地址归属符号，`tcg_reg_alloc_op` 自身约 1.394 亿条，`liveness_pass_1` 约 8,611 万条，`tcg_optimize` 约 8,319 万条。优化集中在以下五处。

| 提交 | 实现与等价条件 |
| --- | --- |
| `8ecf16b` | [tcg_gen_code](../tcg/tcg.c) 在 TB 发布前用 `reloc_pc26` 填入 AArch64 初始 `B` 位移并保存 RX 目标。源使用 RW 地址，重定位函数换算到 RX 视图。目标在同一 TB 内，原整块缓存刷新覆盖补丁。紧凑 x86-64 的 `E9 rel32` 已写入零位移，复位目标就是下一字节。[tb_gen_code](../accel/tcg/translate-all.c) 跳过这些初始复位，后续链接和失效时的原子修补照常执行。 |
| `31eff14` | [encode_search](../accel/tcg/translate-all.c) 按列保留上一行，首行根据 `CF_PCREL` 选择 PC 种子。SLEB128 用无符号偏移一次判断 `[-64, 63]`，每多一组右移 7 位，`[-8192, 8191]` 最多写两字节。保留逐行高水位检查和原解码器。 |
| `7feb271` | [translator_ldl_end](../accel/tcg/translator.c) 对四字节对齐、首页 RAM、真实指令、非单步且多条指令预算的读取直接 `qatomic_read`，保留端序转换。`host_addr[0]` 指向 `pc_first`，按真实页掩码判断同页，避免把页中起始的 TB 误判为还能读取一整页。其余读取和插件构建走原 `translator_ld`、MMU 和记录逻辑。 |
| `38bbd71` | 固定寄存器和全局量按各自的常驻位置重置，局部量按种类初始化。保留整张 `reg_to_temp` 清零。普通输入已在寄存器时直接检查约束。候选集合仅在偏好缩小范围时重试，保持空闲优先、寄存器次序、逆序和 spill 顺序。块尾纯检查使用 TCG 调试断言。 |
| `fc96376` | 初始化时缓存静态约束集指针，活跃性分析和寄存器分配共用。动态和目标相关约束继续按类型和标志查询。调试版逐次对照原查询并检查指令支持，发布版省去重复的支持查询。内联 `tcg_op_alloc`，保留空闲链表、参数容量和状态初始化。 |

`tcg_func_start` 的常量表、临时量池和队列重置关系到连续编译及出错重试，保留 Wave 5B 的 64 槽表及清理规则。页锁、第二页 MMIO 降级、`-2` 减半和 `-3` 重锁路径也保留。寄存器编号顺序不同于后端分配次序，因此多候选集继续按后端次序遍历。额外为无别名输入设置提前返回的试验，7 轮分配与发射中位数从 3,244 升至 3,259 ns/TB，已舍弃。`mov` 和 helper 调用沿用原有生命周期与 ABI 处理。

## 语料与计量方法

主机为 Linux AArch64 Neoverse-N1，原生及交叉 GCC 均为 13.3.0。语料软件包为 libc6 2.39-0ubuntu8.13、libglib2.0-0t64 2.80.0-6ubuntu3.10 和 libstdc++6 14.2.0-4ubuntu2~24.04.2。按顺序读取 Ubuntu arm64 的 `libc.so.6`、`libglib-2.0.so.0`、`libstdc++.so.6` 和 `libm.so.6` 的 ELF `.text`，保留页内偏移，段尾补齐 4 KiB 并隔开一页。每个库独立使用 Python `random.Random(119).sample`，从下列分支后的段内指令地址抽 4,096 个，按地址排序，合计 16,384 个不同入口。按入口翻译，交给目标前端决定 TB 终点。

```python
from pathlib import Path
import os
import random
import re
import struct
import subprocess


def branch(w):
    return ((w & 0x7c000000) == 0x14000000
            or (w & 0xff000000) == 0x54000000
            or (w & 0x7e000000) in (0x34000000, 0x36000000)
            or (w & 0xfe000000) == 0xd6000000)


ram = bytearray()
pcs = []
for name in ["libc.so.6", "libglib-2.0.so.0", "libstdc++.so.6", "libm.so.6"]:
    path = Path("/usr/lib/aarch64-linux-gnu") / name
    sections = subprocess.check_output(["readelf", "-SW", path], text=True)
    row = re.search(r"\.text\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)", sections)
    addr, off, size = (int(field, 16) for field in row.groups())
    code = path.read_bytes()[off:off + size]
    start = len(ram) + addr % 4096
    ram += bytes(addr % 4096) + code
    ram += bytes(-len(ram) % 4096 + 4096)
    candidates = [start + i + 4 for i in range(0, size - 4, 4)
                  if branch(struct.unpack_from("<I", code, i)[0])]
    pcs.extend(sorted(random.Random(119).sample(candidates, 4096)))

out = Path(os.environ["TMPDIR"])
(out / "ram").write_bytes(ram)
(out / "pcs").write_bytes(struct.pack("<16384I", *pcs))
```

内存镜像 SHA-256 为 `230ce4340941d4e8467e990d12d113fa7e639915305e29cfceaee19b98e5cbd4`，按小端 uint32 存放的入口偏移为 `a80f9a298b0c1d15aee449ac993e2521b8136f336f2eb72d5f880b3071c1718f`。镜像载入 `0x41000000`。计时和差分共用入口列表。完整虚拟机使用 `-cpu max`，差分驱动启用 ARMv8、AArch64 和 NEON，且 x86-64 默认允许长 TB 和侧出口，故各组的客体指令总数不同。

### AArch64 原生时间

在临时构建中从首次 `tb_gen_code` 入口取得真实 CPU 上下文。清除 `flags` 的第 9、10 位及 `cflags` 的指令数限制，逐个设置 PC，调用完整 `tb_gen_code`，包含页处理、生成、搜索表、缓存维护及 TB 发布。每轮启动独立进程，绑定 CPU 2，`virt`、单 vCPU、128 MiB RAM、`-accel tcg,thread=multi,tb-size=128`。两版每轮均翻译 75,029 条客体指令，发射 3,788,320 字节。

每个测量模式先预热一对，再做 13 对，奇数轮基线先跑，偶数轮优化版先跑。取各进程 `CLOCK_THREAD_CPUTIME_ID` 总量除以 16,384，再取中位数。外层只在循环两端读钟。`tcg_gen_code` 总量单独计时，第三组才逐阶段插桩。每轮用 16,384 对空读钟校正区间开销，分段中位数不可直接相加。下表使用本轮从头构建的系统对象重新链接后的结果。

| 测量范围 | 基线 ns/TB | 优化 ns/TB | 耗时降幅 | 优化更快的轮数 |
| --- | ---: | ---: | ---: | ---: |
| `tb_gen_code` 全程 | 11,711.03 | 9,402.76 | 19.71% | 13/13 |
| `tcg_gen_code` 全程 | 8,679.10 | 8,327.00 | 4.06% | 12/13 |
| `tcg_func_start` | 103.61 | 89.46 | 13.66% | 10/13 |
| 前端 `translate_code` | 1,188.34 | 1,108.16 | 6.75% | 9/13 |
| `tcg_optimize` | 1,053.68 | 1,038.61 | 1.43% | 10/13 |
| 可达性与活跃性 0、1 | 1,349.18 | 1,284.25 | 4.81% | 13/13 |
| 分配准备、分配和发射合计 | 3,454.73 | 3,002.31 | 13.10% | 13/13 |
| 其中含 `tcg_reg_alloc_start` 的初始化段 | 206.46 | 174.10 | 15.67% | 13/13 |
| 其中分配与发射主循环 | 3,226.03 | 2,831.56 | 12.23% | 13/13 |
| 收尾、重定位及缓存刷新 | 2,778.71 | 2,714.24 | 2.32% | 7/13 |
| `encode_search` | 88.84 | 62.57 | 29.57% | 13/13 |

外层时间的四分位区间分别为 11,337–12,097 和 9,263–9,547 ns/TB。`tcg_gen_code` 吞吐提高 4.23%。此前复用预构建系统对象、替换三个编译单元的独立 13 对测量，外层为 13,041.65 → 10,080.97 ns/TB，`tcg_gen_code` 为 8,386.83 → 8,132.41 ns/TB。两轮都显示外层收益更大。初始跳转在基线中于 `tcg_gen_code` 返回后逐条刷新，单独改这一处的 6 对试验就让外层时间从 11,862.41 降至 9,919.06 ns/TB。

空读钟约 340 ns，对小阶段的相对误差较大。另在相同 TB 上每次连续重复 128 次、交替 5 对，整块指令读取折合 45.88 → 21.63 ns/TB，搜索表编码 51.77 → 33.44 ns/TB。基线 75,029 个主机偏移差中，59,961 个占一字节，15,068 个占两字节。`tcg_func_start` 和 `tcg_optimize` 本身未改动，其小幅时间变化计入测量波动。

### x86-64 模拟执行指令数

在 AArch64 上用 `qemu-x86_64` 8.2.2 运行交叉编译的非 PIE 驱动。仅计入 16,384 个真实入口。用 `-d op,exec,nochain` 按翻译块缓存 `insn_start` 数，在每次执行该块时累加，以编译循环前后标记限定区间。依据两版反汇编各自定位阶段入口和返回点。基线、优化版交替两对，每版两轮总数相同，无缺失块或首地址错配。该指标按模拟器执行轨迹计数，包含循环和测试桩开销，不能直接折算为物理 x86-64 的周期或时间。

| 区间 | 基线指令 | 优化指令 | 降幅 |
| --- | ---: | ---: | ---: |
| 完整编译循环 | 1,032,058,068 | 928,014,778 | 10.08% |
| `tcg_func_start` | 6,051,653 | 6,051,653 | 0.00% |
| `arm_translate_code` | 186,307,375 | 174,246,640 | 6.47% |
| `tcg_gen_code` 全程 | 820,299,602 | 732,958,571 | 10.65% |
| `tcg_optimize` 至可达性分析入口 | 164,430,830 | 164,413,095 | 0.01% |
| 可达性分析至活跃性第 1 遍结束 | 211,988,331 | 202,826,320 | 4.32% |
| 后续分配、发射和收尾 | 442,176,505 | 364,015,220 | 17.68% |
| 生成返回至 `perf_report_code`，含搜索表 | 12,450,757 | 8,629,525 | 30.69% |

两版各执行一次减半重译，共 16,385 次前端尝试。每版最终覆盖 115,894 条客体指令，产生 5,579,980 字节主机码。相邻指令的 99,510 个 PC 差中 99,004 个为 `+4`，其他差值也走通用有符号编码。

## 逐字节差分和恢复验证

差分驱动链接实际的 ARM 翻译器、TCG 优化器、两套后端各自的分配器与发射器、`tb_gen_code` 和 `cpu_restore_state_from_tb`。使用 `flags=0x821`、`cs_base=0x104004`、`cflags=0xff020000`，页大小 4 KiB。驱动提供内存映射、页锁计数、TB 发布桩和与 `target/arm/cpu.c` 相同的 `arm_restore_state_to_opc`。固定代码缓冲区和外部 helper 地址，未执行的外部符号用陷阱桩占位。生成后按 TB 顺序直接比较原始字节，保留重定位值和填充。执行生成代码的测试使用下文的完整虚拟机。

在真实语料后追加 64 个边界 TB，循环覆盖 NOP、立即数加、NEON 加、单寄存器加载、寄存器加、成对加载、浮点加和最后一字单步，切换 `CF_PCREL` 和 `CF_PARALLEL`。每组从头到尾复用同一翻译上下文。

| 每种构建的覆盖量 | AArch64 后端 | x86-64 后端 |
| --- | ---: | ---: |
| TB 数 | 16,448 | 16,448 |
| 客体指令数 | 83,804 | 125,342 |
| 最长 TB 的指令数 | 512 | 512 |
| 实际 `-2` 减半重译次数 | 48 | 49 |
| 真实语料中恰好结束于页界的 TB | 75 | 129 |
| 解出并核对的初始跳转目标 | 15,305 | 16,492 |
| 机器码字节数 | 4,320,296 | 5,774,768 |
| 搜索表字节数 | 390,116 | 571,514 |
| 主机码区间长度为零的客体指令 | 10,931 | 16,558 |
| 每条客体指令的三次恢复检查合计 | 251,412 | 376,026 |

每条指令检查主机区间的起点、最后一个字节和右边界。以 `gen_insn_end_off` 中第一个严格大于偏移的条目为准，跳过所有空区间，直接从 `gen_insn_data` 计算期望 PC。调用时加回 `GETPC_ADJ`，无匹配时要求预置的哨兵 PC 保持原值。除对照基线，每个结果还单独对照上述期望值。

在 ASan + UBSan 下另跑一遍全偏移检查。每个 TB 从偏移 `-1` 到 `tc.size` 逐字节调用恢复函数，包含代码区前后边界、慢路径和尾部数据。每版 AArch64 检查 4,353,192 次，x86-64 检查 5,807,664 次，全部符合预期，完整恢复 PC 流与基线相同。

- **取指。** 对 4 KiB 页内全部 4,096 个起始偏移各执行原序、换序读取并用 `translator_st` 取回原始字节。A64 对齐指令最多到页末，跨页读取用偏移 4093、4094、4095 直接调用 `translator_ldl_end` 触发。另测首页 MMIO、第二页 MMIO、页锁计数、记录长度和伪指令回读。
- **SLEB128。** 对 `[-100000, 99999]` 和 100 万个伪随机 64 位值，逐字节对照原编码算法，再用原解码器检查值和读指针终点。两后端均通过。
- **寄存器压力。** 提取两版 `tcg_reg_alloc`，按两套后端寄存器顺序构造空闲、全占用、单候选、偏好和逆序组合，每套 100 万组，比较选中寄存器和被换出寄存器。AArch64 触发 400,688 次 spill，x86-64 触发 407,443 次，差异均为零。
- **调试和分离映射。** `CONFIG_DEBUG_TCG=y` 下用同一 memfd 的 RW 与 RX 双映射，地址分别为 `0x08000000` 和 `0x10000000`。两后端各重跑 16,448 个 TB，全部断言通过，机器码、搜索表、长度和恢复 PC 均与同配置基线相同。
- **ASan + UBSan。** 以 `-O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` 编译三个改动单元、TCG 核心和驱动，保留工程的 `-fwrapv`。ARM 客体译码器和支持对象复用普通构建。关闭泄漏检测，x86-64 通过 `qemu-x86_64` 10.0.13 运行。两后端的基线与优化版均无 ASan、UBSan 报错。

### SHA-256

每行同时适用于该配置的基线和优化版。先用 `cmp` 逐字节比较，再计算摘要。普通版和 ASan + UBSan 版分别链接，绝对地址可能随构建配置变化。长度流每 TB 按小端写入四个 uint32，依次为指令数、客体跨度、主机码和搜索表字节数。PC 流按小端 uint64 写入。

| 数据流 | AArch64 | x86-64 |
| --- | --- | --- |
| 普通版机器码 | `2e4588a07f3ed8ba147b203480a12c8a2b3453797fcd2a7bc23372d40e471e41` | `e9b31fb7b5848bcf0b492a4a9d7bb8a1cd7ce387051a1629918c21dc8052dea1` |
| ASan + UBSan 机器码 | `be8403cbc6ceb54cb93c6df56e482cf0f1eaa5c68bee5e20869ba661509024f3` | `a3f431576517724651e5fcd052fa7ca375a7969ee18264693ee68bda6f9249eb` |
| 两种构建的搜索表 | `bbe8d6954bf45cd1963ec64daa0f5f9c83c0f975c9b1a2d7162e38d4fb865b71` | `17c696e4b64b540b8f93a0ad92d0a65884c5f7d336469f8221161bfa1bec0152` |
| 两种构建的长度流 | `dc88a5439d1ad10ea54bdedfb1794edd4c5d337cd8e48f887cca7ef2b8b6e37e` | `f57e6bc3942da9cfd5b5a48625686c647d2c4c00b12f8decaf3a88c867676be8` |
| 两种构建的三点恢复 PC | `b9f0466426ac037c151a10872c1cbf75933bdc062a215627a42c02df3acf9224` | `3dfa5cc7a990d08b224387eb234f4907b040ca86eb576c1fa9b24782520b2ff9` |
| ASan + UBSan 全偏移恢复 PC | `8ad71dcd72b2745bd1d29a733053f5df8dcbe9fe7a125f51c69c6ffbfb969e4b` | `cd98f82e7e6051cefd20d2458b797d150aba478c41e093d5f3f704102c10c6cd` |
| 调试版双映射机器码 | `7fd3f2d2ece7da9184700a15bc473d75958da0fa69d3d16b5f23142e3c2f24c6` | `2b84ed084d07fe8d96db13068873ae3fabaa5954c900708db45ad817f1a2576d` |
| 调试版双映射搜索表 | `331d3d0628d76aa491cc40b4ad2260469e9a5dacaaf81233e254e9d46f6bcbcb` | `17c696e4b64b540b8f93a0ad92d0a65884c5f7d336469f8221161bfa1bec0152` |

## 构建和整机回归

- AArch64 GCC 和 x86-64 交叉 GCC 分别用 `-O2 -Wall -Werror` 编译 `tcg/tcg.c`、`accel/tcg/translator.c` 和 `accel/tcg/translate-all.c`。`CONFIG_DEBUG_TCG` 开、关共 12 个对象，零警告、零错误。
- 原生 `aarch64-softmmu` 使用 `virt` 设备配置和内置 FDT。先以 `ninja -j2 fastqvm` 从头构建基线，再替换三个源文件执行同一命令，三项重编和最终链接成功。完整基线构建沿用 `--disable-werror`，其他源文件有既有警告。
- 下例在各自的构建目录执行，环境变量 `src` 指向源码根目录。另将加速器替换为 `-accel tcg,thread=single -icount shift=0,sleep=off` 做确定性复测。优化版两种模式也都加 `split-wx=on` 复跑。

```sh
for n in 1 2; do
    ./fastqvm -L "$src/pc-bios" -M virt -cpu max -accel tcg,thread=multi \
        -smp "$n" -m 128M -nodefaults -display none -monitor none -serial stdio \
        -semihosting-config enable=on,target=native -kernel /dev/shm/fqvm-bench/bench.elf
done
```

每次均通过 MMU/ASID/TLBI、IBC/RAS、访存合并、NEON、EL0 系统寄存器共 5 项。IBC/RAS 校验为 `0x7041f125f9df1f32`，访存为 `0x000ea60000142440`，NEON 为 `0xaebbc9d8dbeffee5` 和 `0x48535b6b778894a1`。EL0 项将 `CNTVCT_EL0` 读数混入 `el0_res`，随实时计数变化。固定 icount 时 1 核与 2 核两版的完整串口输出完全相同，`el0_res=0x00000001003bc240`，总计 6,357,855 ticks，输出 SHA-256 为 `a65cb7a13b4e92738599b7b2d6a1144c7d24f39d0cf9966a0c24e9ed4e958ebf`。
