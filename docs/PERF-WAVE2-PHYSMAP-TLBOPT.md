# Wave 2 · SoftMMU、TTBR1 线性直映与 ARM 热路径

## 启用与观察

`vresearch101` 的 64 位 TCG 默认启用 `FASTQVM_LINEAR_PHYSMAP=1`。设为 `0` 可单独关闭直映。插件构建及 `QEMU_TLB_UNSYNCED=1` 禁用直映。所有开关在启动进程前设置。

`FASTQVM_PHYSMAP_STATS=1` 按 vCPU 输出统计。每 1,048,576 次直映探测和销毁 vCPU 时报告一次。用 `peak_bytes` 看最大连续区间，用 `(reads + writes) / probes` 看已建立区间时 C 路径的命中率。`samples` 统计参与建区或更新的页样本，`invalidations` 含候选页失效，`revokes` 统计脏位重置撤写次数。计数不含 JIT 命中。

旧 shadow 默认不回退到 indexed。Windows 自动布局要求 16 KiB 视图，大页、探测失败、运行中视图替换失败均退回 SoftMMU 并记录原因。复测 indexed 时须显式设置 `SINAPIS_SHADOW_MODE=indexed`，旧 JIT 的 `SINAPIS_TCG_SHADOW_LAYOUT` 用 `auto` 或 `indexed`。独立的 `fault` / `fault64` 仍需显式选择。

## 热点与修改依据

Windows x64 滑动采样共 965 个 C 热点样本。下列占比来自改动前，缺少调用栈时无法把同一符号的样本分摊给各调用者。

| 符号及占比 | 主要操作与优化 |
| --- | --- |
| `tlb_set_page_full` 7.4% | 原物理分发表已有单项 MRU。新增每 vCPU 两槽普通 RAM 缓存，命中时直接计算 host 和 RAM 偏移。空 watchpoint 队列省去匹配调用。只对可写 RAM 在锁内读取 VGA、CODE、MIGRATION 三个位，替代三次区间扫描。大页仍按原尺寸登记失效范围。 |
| `victim_tlb_lookup` 5.0% | 基线填表已跳过空旧槽。饱和时展开 8 项比较，命中才提升。提升到空主槽时只复制有效的完整元数据。保留冲突复用、在线扩容、默认 1024 项下限和 70% 增长阈值。窗口内单轮驱逐达到表长时按至少 50% 的占用率估算，避免低占用高冲突时收缩。 |
| `probe_access_internal` 5.9% | `DC ZVA`、MOPS 的指针探测与普通读写探测可走直映。取指、MTE、页表遍历等需要完整条目的调用保留 SoftMMU。 |
| `mmu_lookup1` 5.8% | 访存 helper 处理主表未命中、跨页、对齐和慢标志。与 probe 共用 `TLB_FORCE_SLOW` 契约，普通命中省去慢标志读取。单页对齐数据访问主表 miss 后先试直映。原子读改写另走 `atomic_mmu_lookup`，设备 DMA 走地址空间接口。 |
| `rebuild_hflags_a64` 1.5% | EL0/EL1 在无 EL2、EL3、PMSA、SVE、SME、BTI、MTE、GCS 时直接解码 EL1 的 TCR/SCTLR。共享 PAC、LSE2、FPCR 和单步逻辑。`arm_get_tb_cpu_state` 继续读取已缓存的 flags。 |
| `get_phys_addr_nogpc` 10.6–15.3% | 单阶段 A64 VMSA 快路径直接进入 LPAE。复用阶段、EL 和 SPRR 状态，PWC 只在 miss 时构造待写入的键。每次重新读取叶项和当前权限表，按四位属性查普通或 GXF 权限，保留 AF/DBM、PAN、WXN 和异常检查。 |

`sinapis_shadow_sample()` 的调用点在访存 helper。没有 probe 时跳过整个 lookup。空窗口填表不调用 shadow 函数、不投票、不清标签。旧 x86 JIT 用固定偏移寻址，编入 shadow 时仍保留三组 512 项数组。空窗口标记紧邻主表字段。x86-64 的 `CPUTLBDescFast` 编入 shadow 时占 12,496 字节，关闭编译宏时占 64 字节。旧 JIT 独立读取环境变量，显式配置固定基址后即使视图探测失败，生成的代码仍可能检查标签。测量直映时应取消设置 `SINAPIS_TCG_SHADOW`。

## 生命周期与 Wave 3 接口

`address_space_translate_for_iotlb()` 在 RCU 读侧从当前 FlatView 取 dispatch。发布前完成 sections 数组构造和压缩。缓存限地址空间 0，通过 `address_space_cache_init()` 持有视图和 MR 引用，复核原始 PA 区间、section、偏移、长度及 host。直映探测在视图或 dispatch 不匹配时回退，下一次 RAM 缓存查找会撤销直映并释放旧引用。强引用避免地址复用。普通 TLB 同基线一样保存原 dispatch 的 section 指针，由地址空间监听器触发刷新，不引用可替换的缓存槽。IOMMU 重映射、子页、RAM device、可丢弃或非固定 RAM 等继续使用通用路径。

每个 vCPU 的每个 MMU 模式维护一个区间。`linear` 含 `va_base`、`r_limit`、`w_limit`、`addend` 四个宿主字。64 位布局占 32 字节。MMU 0 的 `mask` / `table` 相对 env 为 −80 / −72 字节，编译期校验对齐、字段位置和 disp8。只接受 AP 的非安全全局 TTBR1 最终叶项翻译和主 RAM，普通、PAN、GXF 索引各自独立。

- 首个合格页只作候选。相邻两页 addend 相同才发布，之后只在两端逐页扩展。单个区间不会跳过空洞或自动授权整个 RAM。只有无慢标志且 VGA、CODE、MIGRATION 三个脏位均置位的可写页可延长写前缀。CODE 位清零表示代码受保护。
- 授权与失效由同一 TLB 锁串行化。远端重置脏位按宿主区间直接撤销写权限，保留读权限，已被主表和 victim 驱逐的页同样受保护。`tlb_protect_code` 通过脏位清除回调进入 `tlb_reset_dirty_range_all` 和 `tlb_reset_dirty`。
- 页和范围 TLBI 按有效 VA 位数检查重叠，覆盖 TBI 别名和回绕。按 VA 加 ASID 刷新高地址时，失效范围包含全局内核索引。整表刷新、TTBR1 换根、watchpoint 插入和矛盾的重填都会撤销相应区间，候选也参与失效。
- Wave 3 可对自然对齐、已知不跨页的访问用无符号 `addr - va_base < limit`，命中地址为 `addr + addend`。写上限必须在每次访问时重新加载。接入 JIT 时须保留视图一致性、watchpoint 和调试状态约束。任意宽度还需检查末字节、跨页及对齐，取指和需要完整元数据的调用继续走原路径。本轮只接入 C 路径，直映不安装 VEH、不映射额外视图。

## 验证

以 `09f498a` 为基线。在隔离目录复用已有构建的生成头和编译参数，为 x86-64 调整宿主配置及系统头文件。Linux AArch64 原生 GCC 与 Linux x86-64 交叉 Clang 分别编译 shadow 开关两种配置。每组编译 `cputlb.c`、`hflags.c`、`ptw.c`、`tlb_helper.c`、`helper.c` 和包含对应 TCG 后端的 `tcg.c`，24 个目标全部通过，零新增警告。只有 x86-64 启用宏时编入内联 shadow。检查该配置的汇编确认空窗口分支跳过两处标签维护调用。

| 测试 | 覆盖与结果 |
| --- | --- |
| A64 hflags | 对照基线函数，穷举 5 种 EL0/EL1、PAN、GXF 索引 × 3 种 PAC 状态 × 2 种 LSE2 状态 × 2,048 种 SCTLR × 16 种 TBI/TBID × 128 种 IL、UAO、CNT、单步和 FP 异常级别组合 × 64 种 FPCR。`flags` 与 `flags2` 共 8,053,063,680 组逐位一致。单步、HCR 等外部查询使用测试桩。 |
| ARM PTW | 预填 RAM 缓存并构造 4 KiB 和 16 KiB 页表，覆盖 TTBR0/1、大小端、5 种索引、32 种表属性、SPRR 关闭及两种权限模型、16 个键、16 种属性和读写取指。2,949,120 组中成功 1,157,632 组，故障 1,791,488 组，更新叶项 541,952 次。翻译结果、异常结构、叶项回写、返回值逐字节一致。 |
| SoftMMU | 4,096 次填表覆盖全部 8 种脏位组合。FlatView 与 dispatch 切换、双槽替换、区间偏移、引用释放、空主槽、victim 提升和交换通过。408,000 组标签比较与基线一致。 |
| 线性直映 | 196,608 个连续 16 KiB 页合成 3 GiB 区间。正反向扩展、跳页拒绝、只读前缀、驱逐后直通、代码保护撤写、页和范围 TLBI、整表刷新、watchpoint、跨页拒绝通过。另通过 10,000 轮本地重填与远端脏位重置并发测试，并验证统计输出时发生撤写会回退。 |
| 旧 shadow | 640 组活跃标签和 512 组空窗口测试通过。用 Win32 测试桩执行实际注册与 VM 启动逻辑，144 组布局与视图探测组合通过。 |

PTW、SoftMMU、直映和 shadow 标签测试使用 ASan、UBSan。SoftMMU 测试直接编译 `cputlb.c`，用桩模拟内存分发、CPU 外部依赖及代码脏位清除回调。尚未整机链接或在 Windows x64 上运行 iOS。实机复测时固定 vCPU 数、内存布局和滑动场景，分别设置 `FASTQVM_LINEAR_PHYSMAP=0` 和 `1`，记录帧时间、热点占比和直映统计。3 GiB 是连续输入的状态机测试结果，实际区间长度取决于访存顺序和失效频率。
