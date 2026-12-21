# Wave 3 · x86-64 TCG 内核线性直映

`vresearch101` 上，独立的 8 字节内核读命中直映时执行 8 条 x86-64 指令，共 44 字节。原 SoftMMU 主表命中需要 10 条、47 字节。已建满 3 GiB 区间后，随机遍历 196,608 页的主表 miss 从 195,584 次降到 0。直映为空时仍要支付探测成本，测试中的主表命中从 10 条增加到 18 条。

## 启用条件

在启动前设置环境变量，修改后重启进程。两项默认均开启。

| FASTQVM_LINEAR_PHYSMAP | FASTQVM_LINEAR_PHYSMAP_JIT | 行为 |
| --- | --- | --- |
| 0 | 任意 | 不建立直映，不生成直映探测 |
| 1 | 0 | 保留 Wave 2B 的 C 路径，JIT 使用普通 TLB |
| 1 | 1 | C 路径和符合条件的 JIT 访存均可直映 |

- `tlb_init` 通过 `vphone_tcg_defaults()`、主 RAM、插件配置及 `QEMU_TLB_UNSYNCED` 决定 `linear_enabled`。模式 1 禁用直映，模式 2 使用现有屏障。x86-64 后端在翻译时读取当前 vCPU 的静态资格，按线程缓存 JIT 开关。没有当前 vCPU 时回退。
- 仅启用 64 位地址、16 KiB 目标页、64 位指针的 x86-64 SoftMMU。编入 `CONFIG_PLUGIN` 或 `SINAPIS_SHADOW_INLINE` 时省略该 JIT 路径。即使旧 shadow 运行时关闭，定义了内联宏的构建也沿用原出码。跳过 `CF_SINGLE_STEP`、`CF_NOIRQ`、`CF_MEMI_ONLY` 和 `CF_USE_ICOUNT`。
- `tcg.c` 为目标无关的编译单元。下表按 `target/arm/cpu.h` 的枚举和 `target/arm/internals.h` 的 `arm_to_core_mmu_idx()` 计算，保留低 5 位，包括 GXF 位 `0x10`。只有后四项通过出码掩码。实际授权还要求 `ptw.c` 与 `tcg/tlb_helper.c` 确认非安全、全局、最终 TTBR1 叶项，且为主 AP 的普通 RAM。

| ARMMMUIdx | core 索引 |
| --- | ---: |
| E10_0 | 0 |
| E10_1 | 2 |
| E10_1_PAN | 4 |
| GE10_1 | 18 |
| GE10_1_PAN | 20 |

运行时通过 env 取当前 CPU 的描述符，TB 不含 CPU 指针、VA 基址或 RAM 地址。区间变化不增加 TB 编译标志。沿用 32 字节的 `CPUTLBLinearPhysmap` 和无 shadow 时 64 字节的 `CPUTLBDescFast`，无需额外映射、系统调用或 VEH。`FASTQVM_PHYSMAP_STATS` 统计 C 路径，JIT 命中不会增加其计数。

## 出码和回退

以下为 Linux SysV，索引 2，R13 保存 VA，RBP 保存 env，R8 接收结果的实际 8 字节读。写访问最后一次比较改用 `[rbp - 0xa0]` 的 `w_limit`。

```asm
test  r13b, 7
jne   softmmu
mov   rsi, r13
sub   rsi, qword ptr [rbp - 0xb0]
mov   rdi, qword ptr [rbp - 0x98]
cmp   rsi, qword ptr [rbp - 0xa8]
jae   softmmu
mov   r8, qword ptr [rdi + r13]
```

L1 计算完整 64 位无符号偏移，L0 提前加载 addend。两个分支在 TB 收尾时指向同一段冷代码。那里按原来的对齐要求执行 `tcg_out_tlb_cmp`，命中后从表项重取 L0，跳回最后一个 rel32 之后的访存指令。重入地址经过 W^X 地址转换。未命中继续原 helper，使用原 VA、MemOpIdx 和访存后的返回 PC。标签中暂存的对齐位和直映标志在构造 helper 参数前清除。

- 使用原有直接访存指令。可用 MOVBE 的换序访问沿用 MOVBE，要求 16 字节原子性的换序由 TCG 在访存外处理。保留 `MO_ATOM_WITHIN16`、`MO_128` 的原子宽度及 VMOVDQA / VMOVDQU 选择。原子读改写保留独立的内联检查与 `atomic_mmu_lookup`。
- 带 `X86_LDST_MORE` 或 `X86_LDST_REUSE` 的整段窗口沿用 Wave 2A，即使首笔无法保留寄存器也不插入直映检查。读窗口由 L0 传递 addend。写窗口用 L0 保存表项、L1 保存 addend，每笔后续写复核 `addr_write` 低位。窗口首笔主表 miss 时仍可能调用 helper。独立访存的零 miss 结果不适用于窗口。

## 范围、对齐和回绕

令页长为 P，起点 B，所选读写长度 L，访问宽度 S，偏移 D 为 `(uint64_t)(VA - B)`。Wave 2B 按完整页逐个授权。B 和 L 均为 P 的倍数，写区间是读区间的前缀。TTBR1 选区不包含零页，连续区间不会从最高页延伸至地址 0。用数学整数表示上端点时允许 `B + L == 2^64`。

**方案 A，采用自然对齐。** S 取 1、2、4、8 或 16，均整除 P 和 2^64。检查地址满足自然对齐和后端所需对齐中较强的一项。D 和 L 都是 S 的倍数，因此 `D < L` 当且仅当数学整数上的 `D + S <= L`。同理，页内最大合法起点为 `P - S`。当 VA 小于 B 时，D 至少为 `2^64 - B >= L`。L 为零时无符号比较必然失败。机器码无须计算末字节或从 L 减去常数。最高地址附近的 `0xfffffffffffffff8` 在最后一页已授权时可读 8 字节，16 字节访问会回退。

**方案 B，检查末字节。** 支持非自然对齐时，精确条件为 `L >= S && D <= L - S`，还需满足原对齐和 `VA % P <= P - S`，才能保留单页路径。短路条件避免下溢。若使用固定护栏，严格小于比较可改用 `D < (L >= 16 ? L - 15 : 0)`。用 `L - 16` 配合严格小于会额外丢掉最后一个合法的 16 字节起点。护栏只保护区间末端，不能排除内部跨页。另存两份上限会增加 16 字节，还需同步撤写。方案 A 仅在对齐要求大于 1 时增加 TEST 和条件跳转。

### 可复现的边界单测

以下 C 程序用 128 位整数作参照，穷举每个选定页的全部偏移。以 GCC 或 Clang 编译并启用断言。共 32,112,640 组，方案 A 与自然对齐的完整判断相符，方案 B 的精确式与完整判断相符，固定护栏在这些输入中拒绝了 1,144 次合法访问。

```c
#include <assert.h>
#include <stdint.h>

typedef uint64_t U;
typedef __uint128_t Wide;

int main(void)
{
    const U p = 16384;
    U cases = 0, rejected = 0;

    for (int top = 0; top < 2; top++) {
        for (int i = 0; i < 4; i++) {
            U len = (U[]){ 0, p, 2*p, 3ULL << 30 }[i];
            U base = top ? -(len ? len : p) : 0xffffffe000000000ULL;
            U pages[] = { base-p, base, base+p, base+len-p, base+len, -p, 0 };

            for (int j = 0; j < 7; j++) {
                for (U k = 0; k < p; k++) {
                    U va = pages[j] + k, d = va - base;

                    for (U s = 1; s <= 16; s *= 2) {
                        for (U a = 1; a <= 64; a *= 2) {
                            int fits = va >= base && (Wide)va+s <= (Wide)base+len;
                            int page = va % p <= p-s && va % a == 0;
                            int ref = fits && page;
                            int natural = va % (a > s ? a : s) == 0 && d < len;
                            int exact = page && len >= s && d <= len-s;
                            int guard = page && d < (len >= 16 ? len-15 : 0);

                            assert(natural == (ref && va % s == 0));
                            assert(exact == ref && (!guard || ref));
                            rejected += ref && !guard;
                            cases++;
                        }
                    }
                }
            }
        }
    }
    assert(cases == 32112640 && rejected == 1144);
}
```

## 撤写和失效

- 授权、增长、矛盾重填和 TLBI 在所属 vCPU 或安全点执行，由 `tlb.c.lock` 串行化。远端脏位重置在同一锁内清除候选页的 `seed_write`，对已发布的四个字只清 `w_limit`，保留基址、addend 和读上限。JIT 从相对 env 的自然对齐地址做 64 位内存比较，每次独立写都重新取值。
- `tlb_protect_code` 清除 CODE 脏位，回调经 `tlb_reset_dirty_range_all` 进入每个 CPU 的 `tlb_reset_dirty`。原实现先清直映写权限，再扫描 TLB。若在两者之间回退，主表可能还没有 `TLB_NOTDIRTY`。现在按模式先保护主表和 victim，再用 release 存储发布零上限。x86 的有序读取使观察到零的后续查表看见保护位。已在撤写前完成权限比较的在途访问沿用 SoftMMU 的并发语义。
- `cpu_watchpoint_insert` 先将观察点插入目标 CPU 队列，再执行单页或全表刷新。单页刷新遍历全部脏模式，有观察点时即使地址不重叠也撤销直映。跨页观察点直接刷新全表。有观察点时禁止建立新授权。观察点按 CPU 生效。
- FlatView 发布时，`system/physmem.c` 的 `tcg_commit` 给各受影响 CPU 排队并唤醒，`tcg_commit_cpu` 调用 `tlb_flush`。每个 vCPU 执行该工作时清除所有脏模式的候选和读写区间。JIT 与普通 TLB 共用这个安全点，发布指针到工作执行之间存在异步间隔。原视图由 RAM 缓存持有引用。若先发生 C 侧查找，`tlb_ram_lookup` 检测到视图或 dispatch 不符时会先撤销区间，再释放引用。
- `tlb_flush_all_cpus_synced` 的全模式工作也进入 `tlb_flush_mmuidx_work`。填表先设模式脏位，整表刷新先清区间再清脏位，故已从主表和 victim 驱逐的直映页仍受失效约束。页及范围刷新保留 Wave 2B 的重叠判断。

## 测量

### 指令和字节

用 Capstone 4.0.2 解码实际出码。单笔从第一条检查到 RAM 指令及必要的结果搬运，排除测试调用框架。采用 R13、R8/R9、`MO_UNALN`、`MO_ATOM_IFALIGN` 和支持原子 VMOVDQU 的配置。表内均为 JIT 关闭 → 开启，比较两个路径各自命中时的成本。

| 宽度 | 读指令 | 读字节 | 写指令 | 写字节 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10 → 6 | 47 → 35 | 10 → 6 | 47 → 34 |
| 2 | 10 → 8 | 48 → 45 | 10 → 8 | 49 → 45 |
| 4 | 10 → 8 | 47 → 44 | 10 → 8 | 48 → 44 |
| 8 | 10 → 8 | 47 → 44 | 10 → 8 | 48 → 44 |
| 16 | 12 → 10 | 60 → 57 | 12 → 10 | 61 → 57 |

以 8 字节读为例，冷代码由 29 增至 73 字节，含冷代码的单笔总量由 76 增至 117 字节。对齐且直映 miss、主表命中时执行 7 条探测、10 条回退和 1 条 RAM 读。主表也 miss 时直接进入 helper。内核代码中大量访问直映区之外的地址时，需要计入回退分支和代码缓存成本。

### 3 GiB 独立读

Linux AArch64 上以 `qemu-x86_64` 8.2.2、`-cpu max` 执行 x86-64 代码，固定在 CPU 2。通过 `physmap_record` 顺序提交 196,608 个 16 KiB RAM 页，预置主表最后 1,024 页。地址区间和授权固定，JIT 开关两组均开启 C 直映。测试 helper 记录主表 miss 后调用真实 `mmu_lookup1`，C 直映命中不回填主表。数据工作集使用匿名 RAM，只读测试不模拟 iOS 的实际数据分布。

| 8 字节读负载 | 每轮访问 | 主表 miss，关 → 开 | 模拟 TSC 刻度/次，关 → 开 |
| --- | ---: | ---: | ---: |
| 从头至尾，步长 8 字节 | 402,653,184 | 400,556,032 → 0 | 402.02 → 73.81 |
| 每页首字，顺序 | 196,608 | 195,584 → 0 | 355.88 → 95.50 |
| 每页首字，随机排列 | 196,608 | 195,584 → 0 | 399.27 → 136.41 |
| 同页循环，主表与直映均有效 | 1,048,576 | 0 → 0 | 43.47 → 43.95 |
| 同页循环，主表有效、直映为空 | 1,048,576 | 0 → 0 | 43.53 → 50.47 |

连续 8 字节遍历每组各一轮。其余各重复三组，每组七轮，取 21 轮中位数。随机排列采用种子 `0x12345678` 的 xorshift32 和 Fisher–Yates。按 Capstone 路径长度和实测命中次数计算，随机一轮 JIT 指令从 2,944,000 减至 1,572,864，包含进入和返回 helper 的 JIT 指令，排除 C 函数体。测试计数仅覆盖已发布的完整区间。实际建区需要相邻页样本和相同 addend，失效会缩短有效时间。

模拟 TSC 与本机单调时钟约为 1 刻度/ns，含循环、调用框架和回退，受宿主调度影响。原生 x86-64 周期尚未实测。将反汇编的命中序列送入 LLVM MCA 18.1.3，使用 `-mtriple=x86_64 -iterations=1`，分支按直落执行。下表为单次序列的模型总周期，未建模真实缓存缺失与误预测。

| 模型 | 8 字节读 | 8 字节写 | 16 字节读 |
| --- | ---: | ---: | ---: |
| Skylake | 21 → 13 | 18 → 11 | 26 → 18 |
| Zen 4 | 19 → 13 | 15 → 10 | 23 → 17 |

### 验证记录

基线为 `e5ad0c0`。复用既有生成头与编译参数的隔离副本，调整 x86-64 宿主配置和 sysroot。Clang 18 交叉编译 shadow、plugin、debug-tcg 三项的八种组合，GCC 13 原生编译 AArch64。各编译 `tcg.c` 和 `cputlb.c`，18 个目标通过，警告内容与基线一致。

- 微测试直接调用后端 `tgen_qemu_ld/st`、双寄存器变体和 TB 末尾的慢路径生成、重定位逻辑。切换环境变量后重启同一测试程序，在相同地址生成并执行代码。功能差分使用记录地址、MemOpIdx 和返回 PC 的 helper 测试桩。窗口输入按 A64 翻译器的元数据约定构造。
- 每个开关状态运行 31,008 组访存差分，覆盖四个索引、五种宽度、读写、未对齐、强制对齐、换序、原子选项、区间两端、跨页、零上限及地址空间最高页。普通与 debug-tcg 构建均通过。另在仅支持原子 VMOVDQA 的配置复测。
- 72 组窗口与独立序列逐字节一致，覆盖四次 STP X、四次 LDP X、LDP Q 的直映有效、无授权、主表 miss、跨页、预留寄存器失败和首笔后远端撤写。另有 16 组 FP 对拆分测试。EL0 的 72 段机器码含冷代码共 8,454 字节，四段内核窗口共 1,208 字节，开关前后分别逐字节相同。
- 10,000 轮远端调用 `tlb_reset_dirty` 后，JIT 观察零上限后的第一次写均进入带保护位的慢路径。驱逐主表项后读仍直通。另在原生 AArch64 上将目标放在主表末槽，观察到零上限却仍见旧写标签的次数从 5,330/10,000 降至 0/10,000。ASan/UBSan 复测 4,096 次填表、10,000 轮重填与撤写并发、页与范围失效、代码保护和视图切换。
- 调用实际的单页、跨页观察点插入函数，以及切换视图后的 `tcg_commit_cpu` 回调，验证四个索引的读写上限清零，原有 JIT 代码再次执行时回退。另核对父开关、JIT 开关、非目标机器、同步模式 1/2、插件及内联 shadow 的出码选择。

iOS 26.6.2 整机验收需在同一 x86-64 主机上固定 vCPU 数和亲和性，保留 C 直映，仅交替切换 JIT 开关。重点比较真实直映覆盖率、内核主表 miss、vCPU 周期和帧时间分位数。本轮未运行 iOS 整机。
