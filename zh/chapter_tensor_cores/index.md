(chap_tensor_cores)=
# Tensor Core：`tcgen05`

:::{admonition} 概览
:class: overview

- `tcgen05` 是 Blackwell 的 Tensor Core 指令族。它的 MMA 指令以协作方式执行 tile 矩阵乘加运算，由选中的一个线程提交。
- 累加器位于 TMEM 而非寄存器中。后续的 epilogue 通过 `tcgen05.ld` 将其读回寄存器。
- `cta_group::1` 和 `cta_group::2` 控制是一个还是两个 CTA 协作执行 MMA。这一选择也改变了 M 维度到 TMEM 的映射方式。
- 块缩放（block-scaled）MMA 模式（如 `mxfp8` 和 `nvfp4`）额外引入了 scale factor 操作数。数据操作数放在 SMEM 中，而 scale factor 则经由 TMEM 过渡。
:::

稠密线性代数占据了现代 GPU 绝大部分有意义的工作量。普通的 CUDA core 矩阵乘法无法接近芯片的标称峰值（{ref}`chap_background`）。快速的 GEMM 和 attention kernel 通过以正确的 tile 形状、layout 和同步方式给 Tensor Core 喂数据，才达到那个峰值。

自 Volta 以来，基本操作的本质没有变过。Tensor Core 消费矩阵 tile，将它们相乘，并将结果累加。每一代之间变化的是操作如何发射、操作数的 layout 如何组织，以及累加器放在哪里。

Blackwell 对最后一点做出了重大改变。`tcgen05` 的累加器不再作为长期存活的寄存器 fragment 来维护。它被写入 Tensor Memory，即 TMEM（{ref}`chap_tmem`）。这一个变化影响了整个 kernel。MMA 写入 TMEM。完成状态被异步追踪。后续的 epilogue 将累加器从 TMEM 中加载出来，转换回它所需的寄存器 fragment，以便进行格式转换和存储。

本章聚焦于计算指令本身。TMA（{ref}`chap_tma`）负责将操作数搬入 SMEM。TMEM 负责保存累加器以及部分 scale factor 操作数。`tcgen05.mma` 就是居于这两次内存搬运之间的 Tensor Core 运算。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/tcgen05_intro.html" title="tcgen05 and Tensor Memory" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：`tcgen05` 累加器行为。切换 A 或 B 的转置，选择输出宽度 `N`，逐步遍历 `K` 次迭代，观察部分和在 TMEM 中逐步累加的过程。*

## `tcgen05` MMA

`tcgen05` MMA 是 Blackwell Tensor Core 的矩阵乘加指令。它是一条协作式指令。工作以 warpgroup 为单位执行，某些模式下还可以涉及同一个 cluster 中的两个 CTA。指令并非由每个线程独立发射，而是由一个被选中的线程代表整个参与组提交。

可以把 MMA 拆解为三个问题来理解。

第一个问题是**谁在协作**。普通模式使用一个 CTA，记作 `cta_group::1`。更大的模式使用 cluster 中的两个 CTA，记作 `cta_group::2`。两种情况下，指令表示的都是一次跨 tile 的 Tensor Core 运算，而不是单个线程的标量操作。

第二个问题是**操作数和结果在哪里**。数据操作数通常位于 SMEM 中。某些变体也可以从 TMEM 读取 A 操作数。累加器写入 TMEM。操作数的 layout 必须符合 Tensor Core 的预期，包括数据操作数所需的 swizzled shared-memory layout（{ref}`chap_data_layout`）。

第三个问题是**如何观测完成**。`tcgen05.mma` 是异步的。发射 MMA 并不意味着乘加已经完成。指令在操作被提交后就返回，而 Tensor Core 仍在继续执行。kernel 通过一个 commit group 和一个 `mbarrier` 来获知结果何时就绪（{ref}`chap_async_barriers`）。

正是这种异步行为让 overlap 成为可能。一个快速的 kernel 不会发射一条 MMA 后立即等待它完成。它可以先发射 MMA，着手准备后续的 tile，只在真正需要结果时才等待。代价是每一次交接都必须是显式的。如果 epilogue 在 MMA 的 completion barrier 还未触发之前就去读取 TMEM，那就读得太早了。

## 累加器位于 TMEM

在 Ampere 和 Hopper 上，累加器作为寄存器暴露给程序。MMA 为每 lane 产生一个寄存器 fragment，epilogue 直接消费这个 fragment。这样虽然简单，但累加器的大小受限于每个线程的寄存器预算。

Blackwell 打破了这一绑定。`tcgen05.mma` 将累加器写入 TMEM——一个作用于 CTA 级别的 Blackwell 内存空间。累加器可以在整个计算阶段都待在 TMEM 中，之后 epilogue 通过 `tcgen05.ld` 将其加载回寄存器。

这改变了 kernel 的形态。寄存器 fragment 在边界处仍然重要。epilogue 仍然需要寄存器来进行格式转换、执行逐元素运算并将结果存出去。但长期存活的累加器状态不再是寄存器分配的问题，而是一个 TMEM 分配与 layout 的问题（{ref}`chap_tmem`）。

这正是 `tcgen05` 和 TMEM 必须放在一起理解的原因。MMA 指令决定计算什么 tile，TMEM 决定累加器落在哪里。epilogue 必须使用对应的加载路径，以它预期的寄存器 layout 恢复累加器。

## `cta_group::1` 与 `cta_group::2`

`tcgen05` MMA 可以在 `cta_group::1` 或 `cta_group::2` 模式下运行。

在 `cta_group::1` 模式下，一个 CTA 独享该 MMA。它的操作数位于该 CTA 的 SMEM 中，累加器写入该 CTA 的 TMEM 中。

在 `cta_group::2` 模式下，一个 cluster 中的两个 CTA 协作完成一个 MMA tile。每个 CTA 有自己的 SMEM 和自己的 TMEM。累加器并非存储在一个跨越两个 CTA 的物理 TMEM 区域中，而是在两个 CTA 之间划分，每个 CTA 持有自己的那部分。偶数号 CTA 负责提交指令并提交这对 CTA 的 completion barrier。

这一选择之所以重要，是因为它改变了逻辑累加器 tile `C(M, N)` 到 TMEM 的映射方式。TMEM 有 128 个硬件 Lane 行和最多 512 个硬件 Col 列。在 TIRx layout 记法中，这两个轴记为 `TLane` 和 `TCol`。MMA 模式决定了 `C` 的行和列如何放置到这些 TMEM 轴上。

有四种需要记住的实用情形。

下面的图沿用 demo 的颜色约定：紫色标记 SMEM 操作数，橙色标记 TMEM 累加器状态，绿色标记 Tensor Core MMA 路径。CTA 身份通过标签和位置来区分，而不是通过改变这些硬件颜色。

### `cta_group::1`，`M = 128`

这是最简单的情形。一个 CTA 计算一个 128 行的 tile。TMEM 也有 128 个 Lane 行。因此映射是直接的：累加器的第 `m` 行映射到 Lane `m`，`N` 维度映射到 TMEM 列。

结果填满 128 个 Lane 行乘以 `N` 个 Col 列。这是基准图景。CTA 在 SMEM 中拥有 A 和 B，并在其 TMEM 中拥有完整的累加器 tile。

![cta_group::1, M=128: row m maps directly to TMEM Lane m](../img/mma_cg1_m128.svg)

### `cta_group::1`，`M = 64`

当 `M = 64` 时，累加器只有 64 行，但 TMEM 仍然有 128 个 Lane 行。硬件并非简单地把行 0 到 63 打包到 lane 0 到 63。相反，它将它们以四个 16 行的段散布在 128 个 lane 上。

行 0 到 15 进入 lane 0 到 15。行 16 到 31 进入 lane 32 到 47。行 32 到 47 进入 lane 64 到 79。行 48 到 63 进入 lane 96 到 111。

这就在 lane 16 到 31、48 到 63、80 到 95 和 112 到 127 处留下了间隙。这些间隙是有意为之。通过不同的 lane 对齐方式，另一个独立的 `M = 64` MMA 可以占据互补的 lane。这样两个更小的 M tile 就可以共享 128-lane 的 TMEM 结构而不会互相冲突。

N 维度仍然映射到 TMEM 列。唯一不寻常的部分是 M 行在 Lane 上的放置方式。

![cta_group::1, M=64: four 16-row runs at a Lane stride of 32, leaving space for another aligned M=64 tile](../img/mma_cg1_m64.svg)

### `cta_group::2`，`M = 256`

当 M 维度大于一个 CTA 自然能容纳的大小时，MMA 可以使用 `cta_group::2`。对于 `M = 256`，划分是直接的。CTA 0 持有行 0 到 127。CTA 1 持有行 128 到 255。

每个 CTA 使用自己的 TMEM Lane 行 0 到 127 以及全部的 N 列。物理上，这是两个独立的 128 行 TMEM 区域，每个 CTA 各一个。逻辑上，它们构成一个 256×N 的累加器 tile。

每个 CTA 还提供与其 M 行对应的那部分 A。B 按模式要求对所有 CTA 都可用。偶数号 CTA 负责发射 MMA 并为这对 CTA 提交 completion barrier。

这正是 {ref}`chap_gemm_advanced` 中双 CTA cluster GEMM 所使用的模式。

![cta_group::2, M=256: M split contiguously across two CTAs, 128 rows per CTA](../img/mma_cg2_m256.svg)

### `cta_group::2`，`M = 128`

`cta_group::2`、`M = 128` 模式仍然使用两个 CTA，但 M 维度更短。由于总共只有 128 行，每个 CTA 获得 64 行 M。

剩余的 lane 容量用于打包 N 维度。在每个 CTA 内部，N 的一半占据 lane 0 到 63，另一半占据 lane 64 到 127。这使得每个 CTA 虽然只拥有 64 行 M，却能使用全部 128 个 Lane 行。

因此划分有两部分。M 在 CTA 对之间划分，每个 CTA 得到 64 行。然后 N 在每个 CTA 内部进一步划分到 TMEM Lane 行的下半部分和上半部分。

![cta_group::2, M=128: 64 M rows per CTA, with the two halves of N stacked across the lower and upper Lane halves](../img/mma_cg2_m128.svg)

纵观这些模式，原理是一样的。`tcgen05.mma` 计算一个逻辑上的累加器 tile，但这个 tile 必须被放置到物理的 128 Lane × 最多 512 Col 的 TMEM 空间中。模式和 M 的形状决定了这一放置方式。kernel 的其余部分在之后读回累加器时，也必须使用相同的映射。

在本书的 kernel 中，累加器通常是 TMEM 中的 f32。这是常用的高精度路径。但并非唯一的累加器类型。`.kind::f16` 路径可以在 f16 中累加。

## 操作数放置

对于稠密 MMA 模式，A 和 B 在 MMA 运行之前就在 SMEM 中准备好了。TMA 负责将 global memory tile 搬入 SMEM。kernel 按照 Tensor Core 期望的 layout（包括所需的 swizzle）来摆放这些 SMEM tile。

累加器 C 被写入 TMEM。这是与早期各代之间最主要的区别。epilogue 不再直接从 MMA 指令的输出接收累加器。它必须使用 `tcgen05.ld` 显式地从 TMEM 加载。

在 `cta_group::1` 模式下，一个 CTA 提供操作数并拥有累加器。在 `cta_group::2` 模式下，每个 CTA 从自己的 SMEM 提供自己那一侧的操作数，每个 CTA 拥有自己的那部分 TMEM 累加器。当 A 按 M 拆分时，每个 CTA 保留对应自己 M 切片的 A 行。B 按模式要求被共享，因为两个 M 切片乘的是同一个 N×K tile。

这一区分在阅读 kernel 时很重要。SMEM 的放置方式回答了 Tensor Core 如何读取 A 和 B。TMEM 的放置方式回答了累加器去往何处。两种 layout 通过 MMA 模式相关联，但它们不是同一个内存空间，也不能被当作可互换的。

## 块缩放 MMA（Block-Scaled MMA）

稠密模式直接从 SMEM 读取数据操作数并累加到 TMEM。块缩放 MMA 额外引入两个操作数：A 和 B 的 scale factor 张量。

这一特性用于非常低精度的格式，如 `mxfp8` 和 `nvfp4`。低精度格式效率高，但动态范围很小。单一的全局缩放通常过于粗糙。如果缩放因子根据最大值选取，较小的值会丢失精度；如果根据小值选取，较大的值可能发生截断。

块缩放通过为小的 K 块分配 scale factor 来解决这一问题。一组连续的 K 元素共享一个缩放因子。MMA 在概念上先用各自的缩放因子对每个块进行反量化，然后以累加器类型累加乘积。

对于 A 和 B，这引入了两个 scale factor 张量：

```text
SFA(M, SFK)
SFB(N, SFK)
```

其中 `SFK = K / B`，`B` 是沿 K 方向的块大小。

具体的块大小取决于格式。关键在于缩放轴以更粗的粒度跟随 K。每个 scale factor 描述的是一个 K 值块，而不是单个元素，也不是整个矩阵。

数学形式如下：

```text
acc += (Aq * scale_a) * (Bq * scale_b)
```

其中 `Aq` 和 `Bq` 是量化后的低精度值，缩放因子在累加之前恢复其近似幅度。

缩放因子的 dtype 也很重要。使用 `e8m0` 缩放时，每个 scale factor 实际上是 2 的幂。使用 `e4m3` 缩放（如 `nvfp4` 所用）时，缩放因子是一个小的浮点值，可以表达 2 的幂之间的数值。

## Scale Factor 存放在哪里

块缩放 `tcgen05.mma` 与稠密 MMA 在一个重要的放置规则上不同：scale factor 从 TMEM 读取。

数据操作数 A 和 B 仍然驻留在 SMEM 中。scale factor SFA 和 SFB 则经由 TMEM 过渡。由于 TMA 只能加载到 SMEM，scale factor 通常需要额外的一步。kernel 先将它们加载到 SMEM，然后用 `tcgen05.cp` 将它们从 SMEM 拷贝到 TMEM。只有当 scale factor 进入 TMEM 后，块缩放 MMA 才能读取它们。

这赋予了 scale factor 与数据操作数不同的移动路径：

```text
A, B:     global memory → SMEM, 然后 MMA 读取 SMEM
SFA, SFB: global memory → SMEM, 然后 tcgen05.cp 将 SMEM 拷贝到 TMEM, 然后 MMA 读取 TMEM
```

TMEM 中 scale factor 的布局是紧凑的。一个 128 行的缩放向量可以打包进 32 个 Lane 行，基于 `r % 32` 确定 lane 位置，`r / 32` 沿列方向展开。数据随后可以广播到读取完整 128 Lane 空间的四个 warp（{ref}`chap_layout_generations`）。

这是一个很好的例子，说明了为什么 TMEM layout 必须是显式的。累加器 layout 和 scale factor layout 都在 TMEM 中，但它们的 layout 并不相同。累加器使用 MMA 输出映射。scale factor 使用块缩放 MMA 所期望的紧凑布局。

## `cta_group::2` 中的 Scale Factor

在双 CTA 的情况下，scale factor 跟随它们所缩放的数据。

SFA 缩放 A。由于 A 在 CTA 对之间按 M 拆分，SFA 也按 M 拆分。每个 CTA 持有与自己 A 行相对应的 SFA 行。

SFB 缩放 B。由于两个 CTA 乘的是同一个 B tile，SFB 必须对两个 CTA 都可见。在实践中，这意味着 SFB 在 CTA 对之间做 multicast。

这就是块缩放 cluster GEMM 中常见加载模式的根源。SFA 按 CTA 独立加载，使用对应 CTA 自身 M 切片的 mask。SFB 广播到整个 CTA 对，因为两个 CTA 需要相同的 N 侧 scale factor。

![Block-scaled MMA placement: A and B packed in SMEM; SFA, SFB, and C in TMEM, with SFA split by M across CTAs and SFB multicast across the CTA pair](../img/mma_block_scaled.svg)

## 保持 MMA 契约一致

一个 Blackwell GEMM tile 需要流经若干条专门的路径。

TMA 将 A 和 B 从 global memory 搬入 SMEM。对于块缩放模式，它也将 scale factor 搬入 SMEM。`tcgen05.cp` 在需要时将 scale factor 转移到 TMEM。`tcgen05.mma` 读取操作数，在 Tensor Core 上异步运行，并累加到 TMEM。completion barrier 告知 kernel 累加器何时就绪。然后 epilogue 使用 `tcgen05.ld` 将累加器从 TMEM 加载回寄存器，并存储最终的输出。

在所有这些路径中，kernel 必须保持三个契约一致：SMEM 操作数 layout、TMEM 累加器或 scale factor layout，以及确保下一个消费者可以安全运行的异步完成信号。