# Wave 7 · ARM NEON 浮点和按元素乘法

基线为 `0b00aeb`，开发提交为 `5644318`、`84236ab`、`2419af8`、`fdebc2e`。在 AArch64 Linux 上用 QEMU 8.2.2 执行 x86-64 helper，4S 加法的动态指令从 177 条降至 96 条，2D 加法从 377 条降至 110 条，2D 融合乘加从 531 条降至 125 条。两种 CPU 配置各完成 5,238,473 次向量差分，均为零差异。测量范围是 helper，未采集 iOS 应用帧率或整机耗时。

## 调用与开关

[vec_helper.c](../target/arm/tcg/vec_helper.c) 对接 [vec-f32-fast.h](../target/arm/tcg/vec-f32-fast.h)。启动进程前设置 `VPHONE_FAST_F32=0` 可关闭这一组浮点快路径，包括 FP64、比较、最值和转换。默认开启，首次调用缓存模式。x86-64 以 SSE2 为基线，`__builtin_cpu_supports("fma")` 决定能否调用单独使用 `target("fma")` 编译的融合函数。其他宿主使用原浮点循环。整数索引操作独立于此开关。

- FP32 的 8、16 字节和 FP64 的 16 字节算术直接读入 XMM。索引乘法、乘加和乘减在写回前广播选中的元素。即使 2S 的所选元素在 Vm 高半段，也要从原 128 位寄存器取值。
- 单段路径不分配结果数组，不执行分段循环或 memcpy。全部 lane 通过检查后仅写有效的 8 或 16 字节。允许目的与任意源相同。helper 最后统一调用 `clear_tail` 清到描述符指定的最大长度。
- 超过 16 字节的算术调用独立且禁止内联的 `vf_long`，每 16 字节重新取索引，最多暂存 256 字节，全部成功后再复制。FP32 长度为 8 的倍数，FP64 为 16 的倍数。更长的向量、非 NEON 长度的比较和转换交给原循环。

## IEEE 754 与状态契约

[host-fpcr.h](../target/arm/tcg/host-fpcr.h) 在原生 FP 执行期间把舍入模式装入 MXCSR，累积状态最终会进入 FPSR。浮点快路径不改写 `float_status`。拒绝时必须保留原 MXCSR 和全部目的字节，供原 helper 重算。成功时比较和最值保持 MXCSR 完全不变，算术和转换至多新增已经在 guest 状态中置位的 inexact。

### 分类与运算顺序

对去掉符号的 FP32 位模式或 FP64 的高 32 位，令指数最低位的权值为 U，分别为 `1 << 23` 和 `1 << 20`。用 `paddd` 做模 2³² 加法，再用有符号 `pcmpgtd` 判断 `mag + U > 2U - 1`。

| 原指数 | 加 U 后的带符号值 | 分类 |
| --- | --- | --- |
| 0 | [U, 2U) | 零或次正规数 |
| 1…254 或 1…2046 | [2U, 2³¹) | 有限正规数 |
| 全 1 | 负数 | Inf 或 NaN |

FP64 只读取每个掩码的高 32 位。检零时将低字左移 32 位并与高字按位或，所以仅低字非零的次正规数和 NaN 也能识别。比较和最值放行正规数或尾数全零的值。指数全 1 时这只放行无穷，指数为 0 时只放行有符号零。

算术先要求 guest 已置 inexact、guest 舍入为最近偶数、`(MXCSR & ~0x3f) == 0x1f80`。这同时要求异常屏蔽、RC 为最近偶数且 FTZ 和 DAZ 关闭。先用整数分类输入，再通过带 XMM 读写约束的空汇编阻止编译器提前发射浮点运算。非法输入在第一段直接返回，无需恢复 MXCSR。若已有段执行或结果被拒绝，带检查结果依赖的 `stmxcsr` 重新读取状态，仅在变化时 `ldmxcsr` 恢复完整快照。

所有算术输入只接受零和有限正规数，除数还须非零。非零结果仅接受绝对值严格大于 `FLT_MIN` 或 `DBL_MIN` 的有限数。最小正规数本身也回退，因为精确结果可能在舍入前极小，舍入后才到达这个边界。FP64 逐位排除 `DBL_MIN`，其紧邻的更大值可以通过。溢出、次正规结果和可能由下溢产生的零同样回退。

| 运算 | 硬件操作与精确零规则 |
| --- | --- |
| ADD、SUB | `addps/pd`、`subps/pd`。两项都是最小次正规数的整数倍，非零差至少有一个这样的单位，渐进下溢下零必为精确零。 |
| FABD、AH FABD | 减法后清符号。已排除 NaN，两种语义相同，零统一为 +0。 |
| MUL、MUL by element | `mulps/pd`。只有至少一个乘数为零时才接受零，避免把非零乘积下溢当作精确零。 |
| DIV | `divps/pd`。除数为正规数，只有零被除数可以得到可接受的零。2S 用低半除数填充高半，高半两个 lane 的运算为零除以非零数，避免 0/0。 |
| FMA、FMS 及索引形式 | `vfmadd132ps/pd` 单次舍入。FMS 先翻转 n 的符号位，计算 `a + (−n) × m`。乘数之一为零才接受零结果，非零乘积的完全抵消也保守回退。AH FMS 保留原 `float_muladd_negate_product` 路径。 |

### 比较、最值与转换

- CEQ、CGE、CGT、ACGE、ACGT 和 EQ/GE/GT/LE/LT 零比较只处理无 NaN、无次正规数的输入。绝对值比较先清符号。SSE 比较生成全 1 或全 0，正负零相等，正负无穷按数值排序。这些操作无需检查 guest inexact、舍入模式、FTZ 或 DAZ。
- MAX、MAXNUM 对两个次序的 `maxps/pd` 结果取按位与。MIN、MINNUM 对两个次序的 `minps/pd` 结果取按位或。数值不同则两个次序选择同一值，数值相等时只有异号零的位模式可能不同。SSE 在相等时选择第二项，两个次序正好各取一个输入。NaN 的传播、数字优先规则和 AH 专用最值仍由原有实现处理。

| n | m | MAX / MAXNUM | MIN / MINNUM | CEQ | ACGE | ACGT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| +0 | +0 | +0 | +0 | 真 | 真 | 假 |
| +0 | −0 | +0 | −0 | 真 | 真 | 假 |
| −0 | +0 | +0 | −0 | 真 | 真 | 假 |
| −0 | −0 | −0 | −0 | 真 | 真 | 假 |

两种转换都要求 guest 已置 inexact 且 MXCSR 的精度异常已屏蔽。AArch64 的实际分派见 [translate-a64.c](../target/arm/tcg/translate-a64.c)。

| 转换 | helper 与门限 |
| --- | --- |
| SCVTF | `gvec_sitos`、`gvec_vcvt_sf` 的无缩放形式。guest 和 MXCSR 都是最近偶数时使用 `cvtdq2ps`。int32 全域可转换，超过 24 位有效精度时可能舍入，例如 16,777,217 舍入为 16,777,216。不会上溢或下溢。 |
| FCVTZS | `gvec_tosizs`、舍入参数为向零的 `gvec_vcvt_rm_ss` 和零移位的 `gvec_vcvt_rz_fs`。整数位检查先排除次正规数和非有限值，要求绝对值小于 2³¹ 或原位模式恰为 `0xcf000000`。允许 −2³¹，最大正输入为 2,147,483,520。越界、NaN 回退到 ARM 饱和及异常处理。`cvttps2dq` 固定截断，不依赖 RC。 |

### 整数索引乘法

MUL、MLA、MLS 以无符号 8 或 16 字节向量计算，保留元素宽度内的低位。先加载每段的 `m[H(idx)]` 再写回，保留原有端序映射。H/S/D 共用分段实现。AArch64 的 H/S 可生成带索引的 `mul`、`mla`、`mls`。x86-64 SSE2 用 `pmullw` 处理 H，4S 用两次 `pmuludq` 计算偶、奇元素再交错低字。GCC 会把 2S 标量化，因此在 SSE2 下显式复制两个 32 位输入到偶数位置，一次 `pmuludq` 后用 `pshufd` 取两个低字。

## 差分测试

[测试程序](../tests/fp/vphone-f32-fast.c) 固定随机种子，设置 `softfloat_hardfloat_disabled = true`，以仓库 [softfloat.c](../fpu/softfloat.c) 逐 lane 计算结果和异常。另用标量位模式判断应否命中。通过时核对有效位、尾部 16 字节、状态和 MXCSR，拒绝时核对目的原值、尾部及完整状态。测试覆盖 8、16、32 字节随机向量和 256 字节末段拒绝。

| 边界 | 检查 |
| --- | --- |
| 每种精度 36 个有符号输入 | ±0、最小和最大次正规数、最小正规数及后继、0.5、1 及相邻值、2、3、整型边界、最大有限数、Inf、SNaN、QNaN。二元操作遍历 36² 组，融合操作遍历 36³ 组。 |
| 舍入与异常 | 预置不同粘滞位，切换 guest inexact、舍入、输入和输出刷新、极小检测时机及 MXCSR 的 RC/FTZ/DAZ。比较的定向组合使用向零舍入且 guest 未置 inexact。 |
| 极端结果 | 正负精确零、相消、除零、上溢、下溢到次正规数或零、最小正规数乘以 1 的前驱、首段 1/3 后末段 SNaN。 |
| 索引与重叠 | 普通操作和逐段广播，2S 也选索引 2、3。目的独立或与 n、m、a 重合，长向量失败不得部分写回。 |
| 有符号转换 | ±2,147,483,520、±2,147,483,648、相邻越界值、±0.5、±0、Inf、两种 NaN，另测 INT32_MIN/MAX 和 ±16,777,217。 |

| GCC 13.3 x86-64 运行配置 | 随机 | 定向 | 快路径命中 | 差异 |
| --- | ---: | ---: | ---: | ---: |
| SSE2，关闭 FMA | 5,000,000 | 238,473 | 2,445,770 | 0 |
| SSE2，运行时 FMA | 5,000,000 | 238,473 | 2,663,309 | 0 |
| `VPHONE_FAST_F32=0`，CPU max | 100,000 | 238,473 | 0 | 0 |

实测输出节选，分数为命中数除以该项总测试数。

```text
enabled=1 FMA=0 random=5000000
fma 32=0/155505 64=0/165859
fms 32=0/155143 64=0/166228
div 32=28117/109820 64=47458/119739
acge 32=55685/109528 64=71431/119938
max 32=55756/109973 64=71766/120437
scvtf 32=59127/109788
fcvtzs 32=33720/110458
OK 0 mismatch(es)
enabled=1 FMA=1 random=5000000
fma 32=45487/155505 64=63017/165859
fms 32=45474/155143 64=63561/166228
div 32=28117/109820 64=47458/119739
acge 32=55685/109528 64=71431/119938
max 32=55756/109973 64=71766/120437
scvtf 32=59127/109788
fcvtzs 32=33720/110458
OK 0 mismatch(es)
enabled=0 FMA=1 random=100000
fma 32=0/48807 64=0/49079
fms 32=0/48786 64=0/49051
div 32=0/3485 64=0/3679
acge 32=0/3376 64=0/3632
max 32=0/3465 64=0/3636
scvtf 32=0/3466
fcvtzs 32=0/3493
OK 0 mismatch(es)
```

### 交叉编译复现

在 AArch64 Ubuntu 24.04 上，交叉 GCC 和 QEMU 用户模式工具从 Ubuntu 软件包解到独立目录。以下命令从仓库根目录运行，假定工具链已在 PATH 中，`X` 指向包含 `usr/x86_64-linux-gnu` 的交叉 sysroot，`B` 指向已有 `aarch64-softmmu` Meson 生成头的原生构建目录。两个 Linux 宿主均为小端 LP64。测试只需 GLib 头文件，静态链接时用链接器回收未用节。

```sh
export TMPDIR=/dev/shm/codex-wt-neonfp-tmp
D=$TMPDIR
mkdir -p "$D/xbuild"
sed -e 's/HOST_AARCH64/HOST_X86_64/' -e '/^#define CONFIG_ARM_/d' \
    "$B/config-host.h" > "$D/xbuild/config-host.h"
flags="--sysroot=$X -O2 -msse2 -mno-fma -std=gnu11 -D_GNU_SOURCE
    -DNDEBUG -DG_DISABLE_ASSERT -Wall -Werror -fwrapv -fno-strict-aliasing
    -ffunction-sections -fdata-sections -I$D/xbuild -I$B -I. -Iinclude
    -Ihost/include/x86_64 -Ihost/include/generic -Itcg/i386
    $(pkg-config --cflags glib-2.0)"
x86_64-linux-gnu-gcc $flags -c fpu/softfloat.c -o "$D/sf.o"
x86_64-linux-gnu-gcc $flags -static tests/fp/vphone-f32-fast.c \
    "$D/sf.o" -Wl,--gc-sections -lm -o "$D/test"
VPHONE_FAST_F32=1 qemu-x86_64 -cpu qemu64,-sse3,-ssse3,-sse4.1,-sse4.2,-avx,-fma "$D/test" 5000000
VPHONE_FAST_F32=1 qemu-x86_64 -cpu max "$D/test" 5000000
VPHONE_FAST_F32=0 qemu-x86_64 -cpu max "$D/test" 100000
```

### 实际 helper 和原生构建

以下补充检查使用临时测试驱动，单独链接完整翻译单元中的目标函数。交叉编译 `vec_helper.c` 和 `vfp_helper.c` 时从目标配置副本移除 KVM 宏，使用 x86-64 宿主和 i386 TCG 头文件，链接上述 softfloat 对象。

- 新旧 FP32 快路径同进程对照。基线和新版分别编译，开启快路径，在 `host-fpcr.h` 定义的控制模式下对 ADD、SUB、MUL、FMA、FMS 比较返回值、结果、完整 MXCSR 和 `float_status`。8、16、32 字节均遍历边界集合，乘法和融合操作另测广播。无 FMA 时两版同为 7,380/575,424 命中，有 FMA 时同为 194,916/575,424 命中，均逐位一致。
- 55 个浮点 helper 各测 10,000 组。用 objcopy 重命名基线对象定义的符号，基线以关闭快路径的模式初始化，再开启新版。随机覆盖源和目的任意重叠、8 至 256 字节、尾部清零、转换移位与舍入参数。比较全部寄存器和状态。AArch64、x86-64 qemu64、x86-64 max 各通过 550,000 组。
- 整数单元测试对照独立的无符号标量乘积和模加减。H/S/D 各 100,000 组，覆盖 8 字节、16 至 256 字节每种分段长度、段内全部索引、重叠及尾部。GCC 13.3 和 Clang 18.1.3 在 AArch64、x86-64 的四个组合各通过 300,000 组。Clang 编译的 x86-64 浮点测试另通过 200,000 轮随机加全部定向用例。
- 原生构建在临时源码副本进行，使用本地同版本 mlib、dtc 和 keycodemapdb。目标为 `aarch64-softmmu`，设备配置启用 ARM virt 并关闭 APPLE_SOC、VMAPPLE、VRESEARCH101，使用 `--disable-debug-info --disable-werror` 和 `ninja -j2 fastqvm`。先完成基线全量构建，再替换为与工作树逐字节相同的两个源码文件，重编并链接成功。FastQVM 0.1.0 的 QMP 能力协商、查询 prelaunch 和退出均成功。
- Meson 的全量构建有既有警告，包括格式、未使用变量及 mlib 的格式属性建议。本轮重编只报告 `util/mlib/m-core.h:3101` 的 `-Wsuggest-attribute=format`，基线编译同一单元时也有这一条。另用 GCC 和 Clang 的 `-Wall -Werror` 分别完整编译两种宿主的 `vec_helper.c`，零警告。将 GCC 原生对象放入 Ninja 的链接响应文件，以 `-Wl,--fatal-warnings` 重链完整 fastqvm 并运行 `--version` 成功。
- 在 AArch64 上用本轮 fastqvm 运行 [vphone-native-fp](../tests/fp/vphone-native-fp/run.sh) 的裸机程序。644 种指令形式、22 种 FPCR 配置、每组 1,000 轮，另含异常间隔批处理。两次运行分别设置 `VPHONE_NATIVE_FP=1` 和 `0`，结果为 `MATCH (646 lines) TOTAL 7cd5f6f6dc71aff0`。此处覆盖本机便携路径，SSE2 和 FMA 的执行验证由 x86-64 差分完成。

## 微基准与反汇编

使用与差分相同的 x86-64 GCC 选项，静态链接真实 helper，保持 `softfloat_hardfloat_disabled = true`。三组进程分别使用新版关闭开关、`0b00aeb` 开启开关、新版开启开关。关闭组仍会执行新版的开关判断。整数不受开关影响。每项调用结果的 16 字节和 guest 异常位在三组中均一致。

- `qemu-x86_64 -cpu max` 下预调用一次，再将目的重置为 n。4S 输入为 n = (1.25, 2.5, 0.75, 3.75)、m = (3, 5, 3, 5)。2D 使用前两项，2S 只写低 64 位并清零高半。a 初值等于 n，索引为 1。整数乘法和 SCVTF 直接使用这些位模式。guest 为最近偶数，预置 inexact。
- 使用 `-one-insn-per-tb -d exec,nochain` 跟踪一次预热后的调用。结合 `x86_64-linux-gnu-nm -S` 和 `objdump -d`，从进入 helper 到返回外层调用函数之前计数，包含所有内部调用、状态检查、回退及清尾。排除外层分派和计时。单段快路径的结果只由一次 `movups` 或 `movq` 写回，没有结果数组或 memcpy。算术仍有 MXCSR 快照的标量栈槽。比较和最值的命中路径没有 MXCSR 访问。
- 耗时单独关闭指令跟踪后测量。每组每项连续 20,000 次，交替顺序执行 5 轮，报告 `CLOCK_PROCESS_CPUTIME_ID` 每次调用的中位 ns，包含外层分派。VFMA 和 VFMS 连续累加到目的寄存器。计时包含 QEMU 对 x86 指令的模拟成本，不能据此推算原生 x86 周期数。

GCC 13.3 反汇编节选。基线 `vf32_fast` 为局部对象及栈保护等预留 0x148 字节，`addps` 后先暂存结果。新版内联至 `helper_gvec_fadd_s`，两次 `movmskps` 分别检查输入与输出。下列指令省略常量装载、跳转和其他检查。

```asm
# 0b00aeb, vf32_fast
sub      $0x148,%rsp
cmpleps  %xmm3,%xmm8
cmpeqps  %xmm4,%xmm10
addps    %xmm1,%xmm0
movaps   %xmm0,(%rsi,%rax,1)

# helper_gvec_fadd_s, 4S
paddd    %xmm0,%xmm1
pcmpgtd  %xmm7,%xmm1
movmskps %xmm1,%edx
cmp      $0xf,%edx
addps    %xmm1,%xmm4
movmskps %xmm0,%edx
cmp      $0xf,%edx
movups   %xmm4,0x0(%rbp)

# helper_gvec_fmax_d, 2D
maxpd    %xmm0,%xmm1
maxpd    %xmm3,%xmm0
andpd    %xmm1,%xmm0
movups   %xmm0,(%r12)
```

| helper 后缀 | 关闭指令数 | 基线指令数 | 新版指令数 | 关闭 ns | 基线 ns | 新版 ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fadd_s` | 729 | 177 | 96 | 617 | 415 | 192 |
| `fsub_s` | 727 | 174 | 95 | 643 | 417 | 231 |
| `fmul_s` | 613 | 176 | 98 | 556 | 413 | 188 |
| `vfma_s` | 1053 | 196 | 111 | 810 | 507 | 236 |
| `vfms_s` | 1060 | 199 | 113 | 809 | 528 | 239 |
| `fdiv_s` | 649 | 634 | 94 | 923 | 928 | 172 |
| `fabd_s` | 731 | 716 | 97 | 613 | 609 | 147 |
| `fcge_s` | 376 | 364 | 74 | 380 | 375 | 138 |
| `facgt_s` | 372 | 360 | 77 | 372 | 367 | 123 |
| `fmax_s` | 916 | 904 | 77 | 933 | 948 | 144 |
| `fminnum_s` | 912 | 900 | 77 | 931 | 928 | 141 |
| `fmul_idx_s` | 641 | 181 | 105 | 566 | 418 | 145 |
| `fadd_d` | 389 | 377 | 110 | 328 | 329 | 137 |
| `fsub_d` | 388 | 376 | 110 | 363 | 340 | 136 |
| `fmul_d` | 324 | 312 | 109 | 326 | 325 | 136 |
| `vfma_d` | 543 | 531 | 125 | 441 | 439 | 176 |
| `vfms_d` | 538 | 530 | 127 | 433 | 433 | 198 |
| `fdiv_d` | 343 | 331 | 105 | 490 | 490 | 145 |
| `fabd_d` | 392 | 382 | 110 | 363 | 346 | 135 |
| `fcge_d` | 195 | 186 | 75 | 218 | 217 | 117 |
| `facgt_d` | 195 | 188 | 81 | 217 | 212 | 117 |
| `fmax_d` | 483 | 474 | 78 | 511 | 508 | 125 |
| `fminnum_d` | 481 | 472 | 78 | 512 | 504 | 125 |
| `fmul_idx_d` | 362 | 343 | 118 | 346 | 342 | 139 |
| `fceq0_s` | 363 | 354 | 60 | 351 | 346 | 114 |
| `fceq0_d` | 185 | 178 | 58 | 205 | 199 | 105 |
| `vcvt_sf` | 568 | 554 | 65 | 621 | 613 | 103 |
| `vcvt_rm_ss` | 644 | 625 | 82 | 778 | 759 | 176 |
| `fmla_idx_s` | 1095 | 203 | 122 | 793 | 503 | 197 |
| `fmla_idx_d` | 581 | 554 | 135 | 449 | 440 | 205 |
| `mul_idx_s` | 37 | 66 | 37 | 86 | 98 | 87 |
| `mul_idx_h` | 32 | 90 | 32 | 77 | 119 | 76 |
| `fadd_s (2S)` | 398 | 187 | 105 | 345 | 402 | 153 |
| `fdiv_s (2S)` | 359 | 346 | 104 | 512 | 495 | 157 |

4S 加法相对原有快路径减少 45.8% 的动态指令，2D 加法相对原逐 lane 实现减少 70.8%。2D 除法从 331 条降到 105 条。索引整数乘法 H/S 分别从 90/66 条降到 32/37 条。各项输入固定，随机差分里的命中率反映刻意加入的边界值分布。
