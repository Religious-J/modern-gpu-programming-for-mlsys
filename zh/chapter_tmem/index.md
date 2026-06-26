(chap_tmem)=
# 特殊内存：TMEM

:::{admonition} 概览
:class: overview

- TMEM 是 Blackwell 专属的内存空间，由 `tcgen05` 使用。它是每个 SM 上的二维 scratchpad，包含 128 条 Lane 行，最多 512 列 Col。
- `tcgen05.mma` 将其累加器写入 TMEM。Block-scaled MMA 也使用 TMEM 存放 scale factor。
- TMEM 通过 Lane 和 Col 寻址。在 TIRx 的 layout 记法中，这两个硬件轴分别写作 `TLane` 和 `TCol`。
- TMEM 不像寄存器那样由编译器自动分配。kernel 必须显式地分配并释放 TMEM，分配粒度为 32 列。
- 普通的 shared-memory load/store 无法访问 TMEM。数据在 TMEM、寄存器与 shared memory 之间通过专用的异步 `tcgen05` 指令移动。
:::

在 Hopper 及更早的 GPU 上，Tensor Core（{ref}`chap_tensor_cores`）的累加器存放在寄存器中。这种模型很直观。MMA 指令产生一个 register fragment，kernel 在计算阶段中保持该 fragment 活跃，后续的 epilogue 将其读出、转换并存储结果。

问题在于寄存器压力。寄存器是每个线程的固定资源。随着 MMA tile 变大，accumulator fragment 也随之增大。到一定程度，累加器会挤占线程所需持有的其他值。更大的 tile 有利于 Tensor Core 吞吐，但把整个累加器留在寄存器中反而让这些大 tile 更难使用。

Blackwell 改变了这条数据通路。`tcgen05` 的累加器不必在整个计算阶段都留在寄存器中。相反，`tcgen05.mma` 将累加器写入 Tensor Memory，即 TMEM。TMEM 是早期 NVIDIA GPU 所没有的内存空间。它是 SM 上的二维 scratchpad，形状为 128 条 Lane 行乘以最多 512 列 Col，作用域为使用它的 CTA。

这个额外的内存空间让 Blackwell 能够支持更大的 Tensor Core tile，而无需将整个累加器压入每个线程的寄存器。但 TMEM 并不像寄存器那样自动工作。编译器不会简单地将其作为普通寄存器存储来分配。kernel 必须分配 TMEM，以正确的 layout 寻址，用正确的指令搬入搬出数据，并在 CTA 完成后释放它。

## 二维地址空间

TMEM 不是扁平的字节数组。它是一个二维地址空间。硬件的两个坐标分别叫做 Lane 和 Col。共有 128 条 Lane 行和最多 512 列 Col。每一 Col 是一个 32 位列。

这种形状之所以重要，是因为 `tcgen05.mma` 正是利用这个二维结构将其累加器写入 TMEM。一个 TMEM 位置由 Lane 坐标和 Col 坐标共同描述，而不是由单一的 shared-memory 风格的字节偏移量来描述。

当 kernel 在 TIRx 中声明一个 TMEM buffer 时，它为该 buffer 定义了在这两个硬件坐标上的 layout。在 layout 记法（{ref}`chap_data_layout`）中，我们将 TMEM 的 Lane 轴写作 `TLane`，将 TMEM 的 Col 轴写作 `TCol`。这些名称并非要取代官方的硬件术语，而是 DSL 内用来显式表达 TMEM 维度的 layout 轴名称。

例如，一个 accumulator tile 可以写作：

```text
S[(128, N) : (1@TLane, 1@TCol)]
```

这表示该 tile 沿硬件 Lane 维度有 128 行，沿硬件 Col 维度有 `N` 列。在 layout 记法中，这两个维度分别表现为 `TLane` 和 `TCol`。这是一个直接 layout：相邻行沿 `TLane` 移动，相邻列沿 `TCol` 移动。下图展示了这个网格，其中硬件 Lane 沿 128 行纵向排列，硬件 Col 沿各列横向排列。

![TMEM 作为二维网格：TLane 行 × TCol 列](../img/tmem_grid.png)

核心要点在于，TMEM 是 tile layout 的一部分。它不仅仅是 Tensor Core 背后隐藏的临时存储。kernel 必须为这片内存命名，从中分配列，并使用与 `tcgen05` 指令读写方式相匹配的 layout。

## 分配

在 kernel 可以使用 TMEM 之前，必须先在其中预留空间。这与寄存器不同。寄存器由编译器分配，而 TMEM 由 kernel 显式分配。

分配是按 CTA 进行的。CTA 内的一个 warp 请求一段 TMEM 列区间。请求以 32 列为单位，请求的列数会根据硬件分配规则向上取整。分配完成后，CTA 收到一个 TMEM 基地址。后续的 `tcgen05` 指令使用该基地址来访问已预留的区域。

把 TMEM 看作 CTA 的资源预算是有帮助的，就像 shared memory 一样。CTA 拥有它已分配的 TMEM 列。kernel 决定需要多少列来存放累加器、scale factor 或临时暂存。当 CTA 完成时，它必须释放该分配。

这使得 TMEM 成为 kernel 资源规划的一部分。更大的 accumulator tile 可能提升 Tensor Core 吞吐，但会消耗更多的 TMEM 列。Block-scaled MMA 可能需要额外的 TMEM 空间来存放 scale factor。kernel 必须让这些用途都适配在可用的 TMEM 预算之内，就像它必须让 shared-memory buffer 适配在 SMEM 预算之内一样。

## 读写 TMEM

普通的 `ld.shared` 和 `st.shared` 指令无法访问 TMEM。TMEM 是一个独立的地址空间，因此数据移动需要通过专用的 `tcgen05` 指令。

主要有三条路径。

第一条路径是 `tcgen05.ld`，它将数据从 TMEM 加载到寄存器。这是 MMA 阶段之后 epilogue 使用的路径。累加器已经在 TMEM 中产生，但 epilogue 通常需要一个 register fragment，以便进行 cast、逐元素运算并存储最终结果。

在 DSL 层面，一次 TMEM load 是 warpgroup-distributed 的。它下降为四条 warp 级的 `tcgen05.ld` 操作，每个 warp 一条。每个 warp 处理 128 条 TMEM Lane 行中的 32 行，因此四个 warp 共同覆盖了整个 Lane 维度。在 layout 记法中，这一完整维度就是 `TLane` 轴。

指令本身来自一系列 load 形状，例如 `.16x64b`、`.16x128b`、`.16x256b`、`.32x32b` 和 `.16x32bx2`，重复因子从 `.x1` 到 `.x128`。选择的形状决定了读取多少 TMEM 列，以及每个线程获得多少寄存器。

这里重要的结果是 register fragment 的 layout。对于常见的 epilogue 路径，lane `l` 从 TMEM 行 `l / 4` 和两列接收数据。这产生了与早期架构从 MMA 直接暴露的 per-lane accumulator fragment 相同的形式（{ref}`chap_layout_generations`）。这种连续性很重要。它意味着 Blackwell 的 epilogue 可以复用已经在 Ampere `mma` 或 Hopper `wgmma` 上使用过的同一套 register-level 的 cast 与 store 结构，即使累加器在计算阶段位于 TMEM 之中。

![tcgen05.ld / st 在 m8n8 fragment 中将 TMEM 累加器搬入搬出寄存器（lane l → 行 l/4，两列）](../img/tcgen05_ldst.svg)

第二条路径是 `tcgen05.st`，它将数据从寄存器存回 TMEM。这是 `tcgen05.ld` 的反向操作。当一个线程已经持有 register fragment 并需要将其放入 TMEM 时使用。例如，某些 operand 或中间值可能先经过寄存器暂存，再写入 TMEM 以供后续的 `tcgen05` 操作使用。

第三条路径是 `tcgen05.cp`，它将数据从 shared memory 拷贝到 TMEM。这是一条批量拷贝路径，通常用于 block-scaled MMA 中的 scale factor。在这种情况下，TMA 或普通的线程代码先将 scale 数据准备好放入 shared memory，然后 `tcgen05.cp` 将其移动到 Tensor Core 所期望的 TMEM layout 中。

所有三条路径都是异步的。`tcgen05.ld`、`tcgen05.st` 或 `tcgen05.cp` 指令可能在数据移动完成之前就返回。因此 kernel 必须使用正确的完成机制，之后才能消费结果或重用存储（{ref}`chap_async_barriers`）。

等待路径因指令而异。`tcgen05.ld` 通过 `tcgen05.wait::ld` 完成。`tcgen05.st` 通过 `tcgen05.wait::st` 完成。`tcgen05.cp` 与 `tcgen05.mma` 一样，通过 commit group 和 `mbarrier` 完成。如果数据在一组线程与另一组线程之间交接，kernel 可能还需要 fence，以便接收线程按照预期的顺序看到已完成的写入。

TMEM 位于 Blackwell Tensor Core 数据通路的中央。TMA 将 operand 暂存到 shared memory。`tcgen05.mma` 读取 operand 并累加到 TMEM。对于 block-scaled MMA，scale factor 也可以暂存到 TMEM。计算阶段之后，`tcgen05.ld` 将累加器带回寄存器，epilogue 转换并存储最终输出。