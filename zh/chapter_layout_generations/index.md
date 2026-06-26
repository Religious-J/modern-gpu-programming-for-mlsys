(chap_layout_generations)=
# 跨 GPU 世代的 Tensor Core Operand 布局

:::{admonition} 概览
:class: overview

- 从 Ampere 到 Hopper 再到 Blackwell，Tensor Core 执行的高级运算始终一致：`D = A B + C`。
- 代际之间变化的，是 operand 如何到达 Tensor Core、支持哪些 tile 形状和 dtype，以及累加器驻留在何处。
- Ampere 使用 warp 级寄存器 fragment。Shared memory tile 通过 `ldmatrix` 加载到 fragment 中，累加器保持在寄存器中。
- Hopper 让 `wgmma` 通过 matrix descriptor 直接从 shared memory 读取 operand。Descriptor 指明 Tensor Core 所期望的 shared-memory swizzle 格式。
- Blackwell 保留了 shared-memory operand 路径，但把累加器搬到了 TMEM 中。Block-scaled MMA 也通过 TMEM 暂存其 scale factor。
- 有两项内存约束在所有世代中始终存在：global memory 合并访问与 shared memory bank conflict。
:::

从远处看，Tensor Core 运算看起来一直很稳定。它把 A 和 B 的 tile 相乘，加上累加器 C，得到 D。这个形式从 Volta 起就没变过。

但围绕这项运算的具体细节并非一成不变。在一个世代上快的 kernel，到下一代可能变慢。用了错误 layout 的 kernel 甚至可能算出错误的结果，即便逻辑上的数学仍然是 `D = A B + C`。原因是 Tensor Core 消费的并非抽象矩阵。它消费的是具有特定硬件布局的 operand。

本章追踪这个布局约定在三个世代中的演变。Ampere 通过 warp 级寄存器 fragment 暴露 Tensor Core。Hopper 将输入 operand 移至 shared memory descriptor。Blackwell 保留了 shared memory operand，但将累加器搬到了 TMEM。运算本身仍然是矩阵乘加，但进入和离开 Tensor Core 的路径每次都在变。

来自 {ref}`数据布局 <chap_data_layout>` 章节的布局记法是我们描述这些约定的语言。Blackwell TMEM 的细节将在 {ref}`chap_tmem` 中单独展开。

## 两项从未消失的约束

在涉及 Tensor Core 之前，有两项普通的内存约束已经在塑造 GPU kernel 的布局。

第一项是 global memory 合并访问（coalescing）。当一个 warp 的 32 条 lane 发出一次 global memory 加载时，内存子系统希望这些地址落在为数不多的连续、对齐的内存段内。如果地址是分散的，这次 warp 加载就会变成多次内存事务。同样的数据搬运需要更多带宽和更多时间。

第二项是 shared memory bank conflict。Shared memory 被划分为 32 个 bank。如果 warp 中的各条 lane 访问了映射到同一 bank 的不同地址，这些访问就无法同时完成。硬件会把它们串行化。一个在扁平 shared memory 数组中看似无害的 layout，就可能因为其 bank 模式而变得缓慢。

Swizzle 是解决 shared memory 一侧问题的常用方法。逻辑 tile 保持不变，但物理地址映射被置换，使得访问模式分散到多个 bank 上，而不是堆积到同一个 bank。

这两项约束即使对从不使用 Tensor Core 的 kernel 也同样适用。Tensor Core kernel 则增加了第三项约束：operand 必须按照 Tensor Core 指令本身所期望的 layout 来排布。本章其余部分将讲述这第三项约束在 Ampere、Hopper 和 Blackwell 之间如何变化。

## Ampere：Warp Lane 上的 Register Fragment

在 Ampere 级 GPU 上，主要的 Tensor Core 指令是 warp 级的 `mma.sync.aligned.m16n8k*` 系列。关键事实是指令从何处读写数据：寄存器。

A、B 以及 C 或 D 累加器都是每个线程的寄存器 fragment，分布在 warp 的 32 条 lane 上。Shared memory 仅仅是中转区域。在 MMA 可以运行之前，operand tile 必须从 shared memory 搬到指令所要求的精确寄存器 fragment 布局。

数据路径如下：

```text
SMEM → 寄存器，使用 ldmatrix
寄存器 → 寄存器，使用 mma.sync
寄存器 → SMEM，使用普通 store
```

Ampere 布局的故事大多源于这条路径。Kernel 必须把 tile 以能高效加载的形式存入 shared memory，然后用 `ldmatrix` 生成 `mma.sync` 所需的寄存器 fragment。

## Ampere Tensor Core 所期望的布局

Ampere Tensor Core 读取由 8×8 子 tile 单元构建的寄存器 fragment。这些正是 `ldmatrix` 加载、MMA 消费的单元。

以 fp16 或 bf16 输入、fp32 累加的 `mma.m16n8k16` 为例。累加器 tile 形状为 16×8。它按固定模式分布在 32 条 lane 上。

对于 C 或 D 累加器，lane `l` 拥有行：

```text
l / 4
l / 4 + 8
```

和列：

```text
2 * (l % 4)
2 * (l % 4) + 1
```

因此每条 lane 拥有四个 fp32 累加值：来自两个 8 行半区的两行，与两个相邻列交叉得到。连续四条 lane 覆盖一行的八列。

A operand 使用相同的 M 侧行切分。K 维度分布在 `l % 4` 以及 lane 持有的寄存器上。对于 fp16 或 bf16，每个 32 位寄存器打包两个 K 值。

B operand 使用匹配的 K 放置方式，并将 N 侧分布在 lane 组和寄存器上。

具体细节因指令形状和 dtype 而异，但原理是固定的。Tensor Core 期望一种特定的每 lane 寄存器 fragment。如果值不在那些寄存器里、没有按该模式排布，指令就会乘错元素。

用布局记法表示，m8n8 fragment 是一种用命名 lane 轴书写的模式，例如：

```text
S[(8, 4, 2) : (4@laneid, 1@laneid, 1@m)]
```

两个 `laneid` 迭代维度共同描述了行和列的片段如何散布到各条 lane 上，而最后的 `m` 分量描述了每条 lane 内的寄存器槽位。

## `ldmatrix`：从 Shared Memory 到 Register Fragment

`ldmatrix` 是 Ampere 上连接 shared memory 与 Tensor Core 寄存器 fragment 的指令。它是一个 warp 集体加载指令。一条指令将一或多个 8×8 的 16 位矩阵从 shared memory 搬入 `mma.sync` 所期望的分布式寄存器布局。

指令形式为：

```text
ldmatrix.sync.aligned.m8n8.x1.shared.b16
ldmatrix.sync.aligned.m8n8.x2.shared.b16
ldmatrix.sync.aligned.m8n8.x4.shared.b16
```

带有可选的 `.trans` 修饰符。

`.x1`、`.x2` 和 `.x4` 形式分别加载一、二或四个 8×8 矩阵。行基地址由各条 lane 提供。对于矩阵 `m` 和第 `r` 行，基地址来自 lane `m * 8 + r`。也就是说，`.x1` 使用 lane 0 到 7 提供行地址，`.x2` 使用 lane 0 到 15，`.x4` 使用 lane 0 到 31。

结果直接落到 MMA fragment 中。对于基本的 8×8 情形，lane `l` 接收到 Tensor Core 所期望的行列对。一个每条 lane 分别执行 `ld.shared` 的朴素循环需要手动完成那种散布。而 `ldmatrix` 作为一个 warp 集体指令，一步完成从 shared memory 到 fragment 的重排。

`.trans` 形式在加载时对每个 8×8 矩阵进行转置。当 operand 的存储方向与 MMA 指令所期望的方向相反时使用它。

![ldmatrix 将 8×8 的 shared memory tile 加载到 warp 寄存器 fragment 中；在 Ampere 上回写方向使用普通 store，而专用的 stmatrix 指令到 Hopper 才出现](../img/ldstmatrix.svg)

## 回写 Ampere Fragment

`mma.sync` 完成后，累加器仍然是一个寄存器 fragment。Epilogue 必须将该 fragment 搬出。

在 Ampere 上，没有 `ldmatrix` 的专用反向指令。Kernel 使用普通的每线程 store，有时在 store 之前辅以 warp shuffle 或局部重排，将累加器以有用的 layout 写入 shared memory 或 global memory。

这使 Ampere 模型保持简单，但也将大量的布局工作暴露给 kernel。输入侧使用 `ldmatrix` 创建 fragment。计算指令读写寄存器 fragment。输出侧则通过从这些 fragment 的普通 store 来处理。

## Ampere 上的 Swizzle

Ampere kernel 已经需要 shared memory swizzle。原因是 shared memory tile 通常以一种访问模式写入、以另一种模式读取。

假设一个 tile 按行从 global memory 填充。行优先 layout 使该写入过程合并且对 bank 友好。但 `ldmatrix` 之后可能以向下走列或跨 8×8 子 tile 的方式读取该 tile。若采用朴素的按行优先 layout，这些读取就可能堆积到同一个 shared memory bank 上。

对于一个简单的 (8, 64) float16 tile，一行是：

```text
64 × 2 字节 = 128 字节
```

这正好是一条完整的 shared memory bank line。沿着某一列向下走，每行前进 128 字节，因此 bank 索引重复。八行可能塌缩到同一个 bank，产生 8 路冲突。

改为朴素的按列优先 layout 并不能完全解决问题。它通常只是把冲突转移到另一侧：按行写入变差，而按列式的读取变好。

XOR swizzle 通过使物理列依赖于行来解决这个问题。一个简单的版本是：

```text
physical_col = logical_col xor row
```

逻辑 tile 不变。物理上在 shared memory 中的放置被置换，使得按行的写入和 Tensor Core 的读取模式都可以避免 bank conflict。

在 Ampere 上，这个 swizzle 通常通过手写的 shared memory 索引计算来表达。后来的世代则将其纳入硬件引擎所使用的 descriptor 格式。

![在朴素的按行优先 tile 上，按行写入分布在各个 bank 上，而按列读取则撞到同一个 bank；XOR swizzle 将按列读取分散到各个 bank，同时不牺牲合并写入的按行写入](../img/swizzle_conflict.svg)

## Hopper：`wgmma`、Shared Memory Descriptor 与 Swizzle 格式

Hopper 改变了 Tensor Core 路径的输入侧。它不再要求每个 operand 都用 `ldmatrix` 加载到寄存器，Hopper `wgmma` 可以直接从 shared memory 读取 operand。

B operand 从一个 shared memory matrix descriptor 读取。A operand 可以从 shared memory descriptor 或寄存器读取，分别对应 `.ss` 和 `.rs` 形式。

这移除了 SMEM 源 operand 的显式 `ldmatrix` 步骤，但并没有移除布局要求。Tensor Core 仍然期望 operand 以精确的 shared memory 格式存储。不同之处在于，这种格式现在通过 matrix descriptor 描述给硬件。

## Hopper Tensor Core 所期望的布局

Hopper shared memory matrix descriptor 是对 shared memory 中一个矩阵 tile 的紧凑描述。它告诉 `wgmma` 如何将逻辑 operand 坐标转换为 shared memory 地址。

Descriptor 包含以下字段：

```text
起始地址
leading dimension 偏移
stride dimension 偏移
swizzle mode
base 偏移
```

具体解释取决于 operand 的 major mode。对于 K-major tile，一个 stride 沿 K 前进，另一个沿 M 前进。对于 MN-major tile，两者的角色互换。

Swizzle mode 是 shared memory descriptor 格式之一，例如：

```text
SWIZZLE_NONE
SWIZZLE_32B
SWIZZLE_64B
SWIZZLE_128B
```

Swizzle mode 决定两件事。它决定了 descriptor 使用的 atom 形状，也决定了在该 atom 内部应用的 XOR 置换。例如，128 字节 swizzle mode 将 operand 视为 8 行 × 128 字节的 atom 网格，swizzle 在每个 atom 内部应用。

Kernel 仍然需要正确地放置字节。TMA 通常负责填充 shared memory tile，而 TMA descriptor 必须使用与后续 `wgmma` descriptor 相同的 swizzle 格式。如果 TMA 写入的是 128 字节 swizzled tile，那么 `wgmma` descriptor 必须按 128 字节 swizzled tile 读取。如果 descriptor 与数据不一致，Tensor Core 就会读到乱序的 operand。

这是与 Ampere 的主要区别。Swizzle 不再只隐藏在手写的 shared memory 索引中。Hopper 把它变成了一个头等 descriptor 格式。写入 tile 的 TMA load 和读取 tile 的 `wgmma` 指令都可以指定同一种格式。

![Hopper shared memory matrix descriptor 将 operand 坐标映射到 swizzled shared memory atom：descriptor stride 选择 atom，swizzle 选择 atom 内的字节位置](../img/smem_descriptor.svg)

## Hopper 输出仍使用寄存器

Hopper 改变了输入路径，但累加器仍然驻留在寄存器中。

`wgmma` 指令将累加器写入每线程寄存器 fragment。具体的 fragment 大小和寄存器数量取决于指令形状，例如 `m64nNk16` 中的 N 改变累加器寄存器的数量。但基本思想与 Ampere 相同：epilogue 消费的是一个寄存器 fragment。

因此 Hopper 有一种混合的布局模型。输入 operand 可以直接来自 shared memory descriptor，swizzle 由硬件描述。输出累加器仍然是一个寄存器布局问题。

Blackwell 改变了输出侧。

## Blackwell：`tcgen05` 与 TMEM

Blackwell 保留了数据 operand 的 shared memory descriptor 方式。A 和 B 仍然按照 Tensor Core 所期望的布局在 shared memory 中准备。某些模式也可以从 TMEM 读取 A operand。

主要变化在累加器。`tcgen05.mma` 将其累加器写入 Tensor Memory（TMEM），而不是将其保留为长期存在的寄存器 fragment。在计算阶段，累加器停留在 TMEM 中。Epilogue 随后使用 `tcgen05.ld` 将其加载回寄存器。

这将输出布局问题从寄存器移到了 TMEM。Kernel 必须分配 TMEM、选择正确的 TMEM layout、等待 MMA 完成，然后使用匹配的 `tcgen05.ld` 路径恢复累加器 fragment 以供 epilogue 使用。

关于 `cta_group::1` 和 `cta_group::2` 如何将一个或两个 CTA 之间的累加器分割的细节将在 {ref}`chap_tensor_cores` 中介绍。与之前世代差异最大的布局，是 block-scaled 的 scale-factor 布局。

## TMEM 中的 Scale Factor 布局

Block-scaled MMA 模式（如 `mxfp8` 和 `nvfp4`）增加了 scale-factor operand。除了 A 和 B，MMA 还读取：

```text
SFA(M, SFK)
SFB(N, SFK)
```

其中 `SFK` 是 K scale block 的数量。

数据 operand A 和 B 驻留在 shared memory 中。Scale factor 驻留在 TMEM 中。这给了它们一条不同的移动路径。

TMA 从 global memory 加载到 shared memory。它不能直接加载到 TMEM。因此 scale factor 通常分两步移动：

```text
global memory → shared memory，使用 TMA
shared memory → TMEM，使用 tcgen05.cp
```

只有在这步拷贝之后，scale factor 才处于 `tcgen05.mma` 期望读取的内存空间中。

TMEM scale-factor 布局使用 TMEM 硬件坐标 Lane 和 Col。在 TIRx 布局记法中，这些轴写作 `TLane` 和 `TCol`。

一个 128 行的 scale vector 被压缩到一个 32-lane 组中，然后复制到 TMEM 的四个 32-lane 窗口上。用布局记法表示，核心模式是：

```text
S[(32, sf_per_mma) : (1@TLane, 1@TCol)] + R[4 : 32@TLane]
```

基分片（shard）放置了基本的 32 行组：

```text
TLane = r
TCol  = s
```

复制项（replica term）在 lane 偏移 0、32、64、96 处添加副本：

```text
TLane = r + 32 * q，其中 q ∈ {0, 1, 2, 3}
TCol  = s
```

这就是 `warpx4` broadcast pattern。同一份紧凑的 scale-factor 组在整个 128-lane 的 TMEM 空间中可见。

此外，在 32 位的 `TCol` 单元内部还有字节打包。打包方式取决于 `scale_vec` 模式：

```text
1X：一个 scale 值广播到整个 32 位单元
2X：两个 scale 值打包，每个被复制一份
4X：四个 K-block scale 值打包
```

![scale_vec 字节打包：1X 将一个 scale 广播到 4 字节单元；2X 打包两个 scale，每个复制一份；4X 打包四个 K-block scale](../img/sf_scale_vec.svg)

这种打包在 Ampere 或 Hopper 上没有直接对应物，因为那些世代没有用于 `tcgen05` block-scaled MMA 的 TMEM scale-factor operand。

在 `cta_group::2` 中，scale factor 跟随其缩放的数据。SFA 缩放 A，因此它按 M 维度被分割到两个 CTA 上，与每个 CTA 拥有的 A 行对应。SFB 缩放 B，B 由计算的两个 CTA 半区共享，因此 SFB 被 multicast 到两个 CTA（{ref}`chap_tensor_cores`）。

## 一个反复出现的 Fragment

即使周围的 memory 路径在变化，有一种结构不断回归：m8n8 风格的寄存器 fragment。

在 Ampere 上，`ldmatrix` 构建该 fragment 供 `mma.sync` 读取。

在 Hopper 上，`wgmma` 将其累加器写为寄存器 fragment 供 epilogue 使用。

在 Blackwell 上，累加器在计算期间驻留在 TMEM 中，但 `tcgen05.ld` 在 epilogue 处理并存储之前将其加载回寄存器 fragment（{ref}`chap_tmem`）。

因此该 fragment 并未消失。只是它的角色发生了变化。较早的世代在整个计算阶段都把累加器保留在那里。Blackwell 则主要在 TMEM 与 epilogue 之间的边界上使用它。

## 贯穿线

在 Ampere 上，kernel 显式构建 Tensor Core 寄存器 fragment。Shared memory swizzle 主要通过 kernel 自身的索引计算来负责。

在 Hopper 上，Tensor Core 可以通过 matrix descriptor 直接从 shared memory 读取 operand。Swizzle 成为一种命名的 descriptor 格式，由 TMA 和 `wgmma` 共享。

在 Blackwell 上，输入侧仍然使用 shared memory operand，但累加器移到了 TMEM。Block-scaled MMA 还增加了必须暂存到 TMEM 的 scale-factor operand。

Descriptor 并没有消除布局工作。它使约定变得显式。Kernel 仍然必须确保数据移动路径、内存布局和 Tensor Core 指令三者一致。写入 swizzled SMEM tile 的 TMA descriptor、读取该 tile 的 MMA descriptor，以及附加到 buffer 的 layout，都必须描述相同的物理排布。

如果其中任何一项不一致，硬件仍然会运行。只是它会读错字节，或者读得慢。这就是为什么 layout 不是 Tensor Core kernel 的装饰品，而是指令接口的一部分。