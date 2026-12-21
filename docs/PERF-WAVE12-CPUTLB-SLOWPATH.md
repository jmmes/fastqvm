# Wave 12 · SoftMMU 慢路径、RAM 填表与局部失效

基线为 `e96188f`，测试代码为 `3fb45ef`。在 AArch64 Neoverse-N1 上，按全部跨页切分点循环访问 16 KiB 普通 RAM，4、8、16 字节读写的中位耗时下降 22.60%～27.34%。随机选切分点时下降 11.65%～19.90%。常规 RAM 填表下降 6.42%，8 个 victim 槽都用过时刷新 16 页下降 80.35%。

计时从 C 接口入口开始。未命中测试包含桩函数返回翻译结果后的填表和访存，真实 ARM 页表遍历由整机测试覆盖。下列百分数衡量各路径的耗时变化。

## 测量方法和结果

Ubuntu AArch64、GCC 13.3.0、`-O2`。独立编译两版 [cputlb.c](../accel/tcg/cputlb.c)，链接同一份驱动，保留实际 TLB 锁、比较器、填表、victim、失效和访存 helper。CPU 外围、地址空间分发和脏位图后端使用测试桩。主表 1,024 项，目标页偏移 14 位。设置 `VPHONE_TLB_VICTIM_REUSE=1`、`VPHONE_TLB_RANGE_PAGES=1`、`FASTQVM_TLB_MIN_BITS=10`、`VPHONE_TLB_LIVE_GROW=0`，固定表长以便持续制造冲突。

进程绑定 CPU 2，使用 `CLOCK_THREAD_CPUTIME_ID`。先丢弃一对预热进程，随后交替 AB、BA 顺序测 11 对。每进程每项先预热 4,096 次，再计时 350,000 次。表中单位为 ns/op，降幅按两版未舍入的中位数计算。35 项中，常规填表有 10 对更快，其余 34 项均为 11 对更快。计时含循环、造址及读结果累加。

### 跨页和单页访存

两虚页相邻，对应 RAM 的物理页号为 0 和 3。地址取页末减去 `k`，循环组依次枚举 `1 .. 宽度−1`，使用 `MO_ATOM_WITHIN16`。随机组从预先生成的 4,096 个偏移取值，使用 `MO_ATOM_IFALIGN`。两组均为小端。单页对照直接调用 C helper。

| 路径 | 读基线 | 读优化 | 读降幅 | 写基线 | 写优化 | 写降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 循环 2 B | 29.89 | 22.20 | 25.74% | 28.83 | 21.46 | 25.57% |
| 循环 4 B | 37.38 | 28.93 | 22.60% | 38.14 | 29.01 | 23.92% |
| 循环 8 B | 38.54 | 28.00 | 27.34% | 39.77 | 29.36 | 26.16% |
| 循环 16 B | 39.48 | 30.49 | 22.78% | 40.97 | 31.16 | 23.95% |
| 随机 4 B | 42.96 | 34.41 | 19.90% | 43.29 | 36.86 | 14.85% |
| 随机 8 B | 46.05 | 38.37 | 16.67% | 46.10 | 40.73 | 11.65% |
| 随机 16 B | 50.35 | 43.03 | 14.54% | 51.19 | 44.10 | 13.85% |
| 单页主表命中 8 B | 20.57 | 16.57 | 19.45% | 21.05 | 17.14 | 18.57% |
| 固定 victim 槽 8 B | 44.35 | 40.43 | 8.83% | 45.43 | 41.07 | 9.59% |
| 轮换 victim 槽 8 B | 50.33 | 46.16 | 8.27% | 50.82 | 47.50 | 6.53% |
| 主表和 victim 均 miss，8 B | 107.50 | 88.26 | 17.90% | 108.42 | 88.08 | 18.76% |

victim 组先用 9 个同索引虚页填满主槽和 8 个 victim 槽。每次读取当前槽中的地址发起访问，固定第 7 槽可反复触发延迟提升，轮换 0～7 槽覆盖实际交换。双 miss 组循环访问 32 个同索引虚页。

### RAM 填表和首次写入

| 路径 | 基线 | 优化 | 降幅 |
|---|---:|---:|---:|
| 64 个普通页循环重填，双槽 RAM 缓存命中 | 37.78 | 35.35 | 6.42% |
| 32 个同索引页轮换，含 victim 逐出 | 65.51 | 49.98 | 23.71% |
| 32 个相邻全局页，含 physmap 记录 | 41.13 | 38.10 | 7.38% |
| 清 VGA 位、重置写权限、首次 8 B 写 | 378.77 | 104.92 | 72.30% |

首次写入组只有一个活动 MMU 模式，CODE 位为脏。这里测得的是重置与首次写的合计成本。逐提交对照中，单独缩小 `tlb_set_dirty` 扫描范围后从 367.15 降至 106.86 ns，5 对均加速。随后单独优化填表，普通页从 37.41 降至 35.23 ns，7 对均加速。

### 页和范围刷新

页刷新调用 `tlb_flush_page`，范围刷新调用 `tlb_flush_range_by_mmuidx`，选择模式 0、有效位数 56。跳转缓存已分配。非空组失效区间避开常驻页，使每轮都测到相同占用状态。命中删除、区间相交和升级整表刷新另作差分。

| 状态 | 单页基线 | 单页优化 | 降幅 | 16 页基线 | 16 页优化 | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| 完整刷新后，模式位清零 | 14.61 | 12.72 | 12.90% | 68.20 | 46.85 | 31.31% |
| 删掉最后一个主槽，模式位仍在 | 22.88 | 19.01 | 16.95% | 147.65 | 54.90 | 62.82% |
| 一个主槽，无 victim | 23.29 | 18.98 | 18.51% | 148.58 | 87.92 | 40.83% |
| 一个主槽，8 个 victim | 46.48 | 29.11 | 37.37% | 504.39 | 99.13 | 80.35% |

同样饱和时，按 56 位 VA 刷新仅一页的范围调用从 63.19 降至 50.31 ns，下降 20.38%。

## 路径选择和安全审计

### 读写及 victim 命中 · `3fb45ef`

- 内联 `mmu_lookup1`，让编译器分别处理第一页的原始 MemOp 和第二页的常量零。主表、refill、victim 三条路径在汇合处使用最终标签。只有快速标志全零且 `MO_AMASK` 为零时省去标志解码和对齐计算。保留 `cpu_req_mo`、`pointer_wrap`、refill 后重新索引、第二页可能引起扩容时更新第一页 full 指针的顺序。
- 饱和 victim 仍展开 8 次比较。交换在 `tlb.c.lock` 内成对移动快速标签和完整元数据，空主槽仍登记 `filled`。延迟提升时重新原子读取命中槽，能看见远端新加的 `NOTDIRTY`。拆出独立提升函数的试验使轮换命中读、写分别慢 7.60%、6.44%，未采用。
- 先完成两页翻译，再按原顺序处理 watchpoint 和写脏。第二页缺页可以在第一页产生访存副作用前退出。MMIO 的事务宽度、地址顺序、BQL、失败回调及只读丢弃分支保持原样。插件调用点和 shadow 探测条件保持原样。
- 仅改写原本可逐字节处理的 RAM 片段。2 B 跨页仍各读写一字节。16 B 的 8+8 仍调用两个 8 B helper，较长片段沿用原来的 8 B 主体。剩余 1～7 B 按长度的 4、2、1 位依次处理。每段恰好访问指定字节，无跨界预读、重叠写或宿主地址连续性前提。QEMU 的非对齐访问函数内部使用定长 `__builtin_memcpy`。
- 读按大端拼接，写从低位按小端消费，最终字节序仍由外层 MemOp 决定。`ldl_be_p` 返回有符号 `int`，必须先转 `uint32_t` 再并入累加值。差分在 8 B、1+7 切分、第二页 watchpoint 返回后捕获过符号扩展错误，修正后重新跑完差分和计时。
- `MO_ATOM_SUBALIGN` 及两种 PAIR 模式要求原子的片段仍走原子函数。只有原分派已允许按字节传输的分支使用新实现。试过把两个片段直接拷入临时标量，5 对计时中 4 B 和 8 B 读取分别慢 0.48%、1.36%，未采用。

### 填表及首次写入 · `b5a9955`、`bf28886`

- 将含临时 pin 和重新翻译的 `tlb_ram_insert` 留在独立函数中。双槽查找仍核对 FlatView 和 dispatch，保留源地址空间、固定 RAM、区间和引用检查。full 条目保存原 section、页对齐 PA、转换偏移、属性、原始权限、页大小、去掉输入专用全局位的填充标志和目标扩展字段。
- 三类 dirty bitmap 读取在锁内展开。写标志覆盖读标志，只有写标志、watchpoint 结果和 `PAGE_WRITE_INV` 均为零才直接按 R/W/X 生成三个标签，禁用的方向写入全一。full 初始化时清零三组慢标志。小页、MMIO、ROMD、只读、干净可写页以及慢标志仍由 `tlb_set_compare` 处理。大页在此前照常登记。
- 只在持锁时发布新标签和 `physmap_record`。输入的全局位不会绕过主 RAM、调试状态、权限和连续性检查。提前复制整份 full 到栈上再进锁的方案使全局填表慢 2.14%，未采用。
- `notdirty_write` 继续检查 CODE、必要时失效 TB、设置 VGA 和 MIGRATION，确认三个客户均脏后才调用 `tlb_set_dirty`。后者持原锁枚举 `c.dirty`，每个活动模式检查对应主槽及 `min(vindex, 8)` 个 victim，保留完整标签等值判断。整表刷新清模式位，ASID 切换在同一锁内交换槽和对应状态。即使主表为空也检查 victim。
- 远端 `tlb_reset_dirty` 的锁、扫描和发布顺序保持不变。先保护 SoftMMU 主表、victim 及相关 shadow 写标签，再撤销候选写权限，以 `qatomic_store_release(&m->w_limit, 0)` 关闭直映写入口。直映按宿主区间检查，已从两表逐出的页仍可撤写。

### 页与范围失效 · `31cec26`

基线已经在锁内以 `c.dirty` 筛选活动模式。空模式仍需处理休眠 ASID 和跳转缓存。`n_used_entries` 只计主表，零值只能在检查直映、整表升级条件和 victim 后跳过主表循环。编入 inline shadow 时继续遍历主表并按原标签撤销别名。

原范围循环对每一页重扫所有 victim。现在活动和休眠表各自只扫描一次。设 `mask = 2^bits − 1`，起始虚页为 `addr`。三方向标签中缺失方向为全一，其余方向有相同页号。三者按位与后，先拒绝仍含 `TLB_INVALID_MASK` 的项，取页基址 `page`。最早可匹配的偏移为 `(page − addr) & mask`。起始地址和页基址均对齐，且有效位覆盖页内偏移，所以该值小于 `len` 当且仅当原逐页循环存在匹配项。无符号减法同时覆盖 TBI 别名、回绕和非整页长度。

保留活动表原有的范围末地址大页检查、休眠表的 `tlb_range_hits_large_page` 区间检查及 ASID 过滤。候选页和已发布区间继续通过 `physmap_overlaps` 失效。跳转缓存按批次清一次当前 vCPU 的返回栈，仍从前一页起逐页增加桶代数，回绕时清空该桶。

**活动表已有的大页边界行为。** 在 `V = 0xffff000080000000` 填入 1 MiB 大页的首个主槽，另在 `V + 2 MiB` 填入普通页。从 `V + 16 KiB` 刷新两页，64 位比较使两版均升级为整表刷新。将起点异或 `1ULL << 56` 并按 56 位比较，或保留原起点、把长度扩到 64 页使末地址越过大页，两版均保留两个主槽。此时按页扫描没有直接命中首槽。活动表的末地址检查与休眠表的区间判定存在差别。改成统一的区间语义会改变失效集合，本轮按等价约束保留现状。

## 差分和并发验证

两版对象以 GCC `-O2 -fwrapv -fno-strict-aliasing -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer` 独立构建。夹具用同一随机种子 `0x129516ae77143`，通过真实 helper、`tlb_set_page_full`、`tlb_flush_*` 和 `tlb_reset_dirty` 驱动。非连续 RAM 之间的两个页用 ASan 标毒。故障和停机 watchpoint 由桩通过 `longjmp` 模拟。

| 检查 | 结果 |
|---|---|
| 2,640 个定向用例 | 4 种宽度 × 15 个页尾距离 × 2 种端序 × 读写 × 11 种页状态。距离不小于宽度时为不跨页对照 |
| 300,000 次随机访存 | 覆盖 RAM、第二页 MMIO、任一页 NOTDIRTY、第二页未映射、watchpoint 停止和返回、丢弃写、refill、双 victim 和对齐检查。逐次核对返回值、两侧各 32 字节、故障和回调记录 |
| 合计 302,640 次访存 | 成功 219,914 次，第二页故障 27,786 次，watchpoint 停止 27,480 次，对齐异常 27,460 次 |
| 300,000 次随机状态操作 | 比较主表、victim、有效 full 字段、占用、填充记录、大页、活动及休眠 ASID、直映读写范围和跳转缓存桶代数的逐步摘要 |
| 定向失效和标志 | 8 种脏位组合、32 个 MMU 模式、主表清空后残留 victim、双表逐出后撤写、候选页失效、TBI 回绕、休眠大页包络、跳转桶代数回绕和单页 BSWAP 均通过 |
| 精确故障顺序 | 第一页同时带 watchpoint 和 NOTDIRTY，第二页未映射。16 B 写的 15 种切分均命中第二页故障，地址、类型、余长和返回 PC 符合预期，第一页 RAM 与脏位未变 |
| 双线程压力 | 20,000 轮远端清 VGA 位并重置两页，与本地重填、写入或等待撤写交错。13,333 轮在结束屏障前以 acquire 观察写上限归零并核对主槽或 victim。允许并发写已重新置脏。每轮随后跨页写，确认两页均脏且标签正确 |

60 万次随机操作与定向访存的记录共 19,347,840 字节，`cmp` 零差异，最终两版 ASan、UBSan 均零报错。记录 SHA-256 为 `0da7412952581791154aefbdfea3cf63d3c43179fdf1a6012551c171b4080658`。

## 编译及整机回归

### 工具链

| 目标 | 配置和结果 |
|---|---|
| AArch64 Linux GCC 13.3.0 | `-O2 -Wall -Werror` 分别编译默认、`CONFIG_PLUGIN`、`CONFIG_DEBUG_TCG`，三个对象零警告零错误。默认严格对象另以 `--fatal-warnings` 重链完整 fastqvm |
| x86-64 Linux Clang 18.1.3 | `--target=x86_64-linux-gnu -mcx16 -O2 -Wall -Werror`，默认、`-DSINAPIS_TCG_SHADOW` 两个 ELF x86-64 对象零警告零错误。`nm` 确认后者包含 `sinapis_shadow_lookup` 和 `sinapis_tcg_shadow_register` |
| 完整 fastqvm | AArch64 GCC，基线全量 1,985 步，替换同一源码镜像中的 cputlb.c 后增量编译链接。输出 FastQVM 0.1.0 / QEMU 10.2.2 |

独立严格编译使用经 `cmp` 核对的源文件副本，将共享的 `accel/tcg` 头文件和 `.inc` 目录作为 `-isystem` 搜索路径。交叉编译使用 x86-64 Linux sysroot、x86-64 宿主头、i386 TCG 后端和调整宿主宏后的临时生成头。完整工程使用 `--disable-werror`，增量构建仍报告基线已有的 `vphone_tlb_fill_code` 缺原型及 `ldst_common.c.inc:135` 的未使用变量 `ret`。x86-64 结果为交叉编译，所有执行数据来自 AArch64。

### 访客和校验值

原文件 `/dev/shm/fqvm-bench/bench.elf` 的 SHA-256 为 `8fda9344c0e4b2a748d5009347566f38bcccf5a36c26a044e5b2d8bc8a906548`。分别使用标准 virt 基线和优化版、16 KiB 测试链接的基线和优化版、严格 GCC 对象重链版。每版运行 1、2 vCPU，各跑 MTTCG 及单线程 icount。20 次均通过全部 5 项，包括 `bench1_mmu_asid_tlbi` 对 ASID、TBI、VALE1IS 和 VAE1IS 的映射核对，以及 `bench3_ldst_coalesce` 的跨页 Q 寄存器对检查。

| 项目 | 一致结果 |
|---|---|
| bench2 IBC/RAS | `0x7041f125f9df1f32` |
| bench3 访存 | `0x000ea60000142440` |
| bench4 NEON | `0xaebbc9d8dbeffee5` 和 `0x48535b6b778894a1` |
| bench5 EL0 | 包含实时 CNTVCT 的异或值，MTTCG 下随运行时间变化。10 次 icount 均为 `0x00000001003bc240`，五段合计 6,357,855 ticks |

16 KiB 测试链接通过 `--wrap=set_preferred_target_page_bits` 在 virt 机型设置 14 位页偏移，退出时读取实际 `target_page.bits`，均为 14。这个设置独立于访客的 16 KiB 翻译粒度。

原 ELF 中跨页的 Q 寄存器对从页末前 16 字节开始，且只有启动核执行基准。另编两份临时裸机 ELF 补充验证。

- 单指令切分测试把相邻虚页映到相隔 7 页的 RAM。对 2、4、8、16 B 的 26 个跨页切分点，各测 256 个 TBI 顶字节。逐字节核对读取、写回和两侧未写区域。标准优化版、16 KiB 基线与优化版共 12 次均得到 `0x6c92ebd7e9493000`。
- 双核 MTTCG 测试用 PSCI CPU_ON 启动第二核。CPU0 先撤销第二页 PTE，发出 DSB、VAE1IS、DSB、ISB，再交替装入两个物理页，通过 release/acquire 与 CPU1 交接。CPU1 从带 TBI 的地址执行跨页 `LDR Q`、异或和 `STR Q`。CPU0 从物理别名核对目标及相邻字节。标准和 16 KiB 的两版各通过 3,000 轮，摘要均为 `0x8564009f3f304960`。

### 复测

从基线导出临时源码镜像，准备仓库固定的 mlib `d0fd65a`、dtc 和 keycodemapdb。下列命令中 `src`、`b` 和设备配置均在同一临时根目录。先链接基线并保存可执行文件，再仅替换镜像中的 `accel/tcg/cputlb.c` 并重复 Ninja 命令。

```bash
export TMPDIR=/dev/shm/codex-wt-cputlb-tmp
export XDG_CACHE_HOME="$TMPDIR/cache"
cd "$TMPDIR"
printf '%s\n' CONFIG_ARM_VIRT=y CONFIG_APPLE_SOC=n CONFIG_VMAPPLE=n \
    CONFIG_VRESEARCH101=n > virt-only.mak
mkdir -p b
(
    cd b
    ../src/configure --target-list=aarch64-softmmu \
        --with-devices-aarch64=../../../../virt-only --disable-tools \
        --disable-guest-agent --disable-vnc --disable-gtk --disable-sdl \
        --disable-spice --disable-curl --disable-slirp --disable-werror \
        --disable-debug-info -Dpixman=enabled -Dpng=enabled
)
ninja -C b -j2 fastqvm
for n in 1 2; do
    for mode in multi single; do
        opts=(-accel "tcg,thread=$mode")
        if [ "$mode" = single ]; then
            opts+=(-icount shift=0,sleep=off)
        fi
        ./b/fastqvm -M virt,gic-version=3 -cpu max -m 512M -smp "$n" \
            "${opts[@]}" -display none -nic none -serial stdio -monitor none \
            -semihosting-config enable=on,target=native \
            -kernel /dev/shm/fqvm-bench/bench.elf
    done
done
```

本机临时目录中的 `retest.sh` 汇集原生构建、两份补充 ELF、差分和计时命令。`bench.c`、`san.c`、`race.h`、`edge.c`、`large.c` 及配套文件为独立夹具，`opt.times` 保存 11 对原始数据。可在该目录执行 `python3 summary.py opt.times base opt` 重新计算中位数。
