(chap_background)=
# GPU 执行模型

:::{admonition} 概览
:class: overview

- 一个 kernel 运行在线程层级结构（thread → warp → warpgroup → CTA → cluster → grid）之上，跨越多个不同的内存空间（寄存器、SMEM、GMEM、TMEM）。
- 计算分为 CUDA core 与 Tensor Core；像 TMA 这样的专用引擎负责搬运喂给它们的数据。
- 一个 kernel 就是一条流水线，把数据在这些内存空间里逐级暂存，并在相互独立的计算引擎与数据搬运引擎之间交接工作；反复出现的目标，就是让这些引擎同时保持忙碌。
:::

要写出快速的 GPU 程序，重要的是先理解硬件本身，以及代码如何在这套硬件上运行。本章概述 GPU 的执行模型：执行工作的线程层级结构、持有并搬运数据的内存空间，以及承担重活的计算与数据搬运引擎。我们先逐一介绍这些部件，再把它们在一条 GEMM 流水线里组装起来，让数据与执行如何流经硬件一目了然。本书此后的几乎每一项优化，归根结底都是在这些部件之间安排工作。

现代 GPU 还包含许多专用硬件单元。为了先给一个直观印象，下面的交互 demo 展示了一颗 Blackwell streaming multiprocessor 内部的主要部件，之后我们再逐一放大。你可以点击每个部件查看其细节。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/sm_architecture.html" title="Blackwell SM architecture" loading="lazy"
        style="width:100%; min-width:1320px; height:680px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：Blackwell SM，展示其中的 warp/warpgroup、shared memory、Tensor Memory，以及 Tensor Core 与 TMA 引擎。*

## 执行层级结构

我们先从干活的线程说起。GPU 并不是把它成千上万的线程呈现为一个扁平的池子。相反，它把它们组织成一个嵌套的层级结构，之所以如此，是因为协作会在几个不同的尺度上同时发生。每一级的存在，都是为了让某个尺度上的协作变得廉价。下图展示了 Blackwell 上的这一层级；你可以点击每一级来高亮它。

```{raw} html
<iframe src="../demo/thread_hierarchy.html" title="Blackwell thread hierarchy" loading="lazy"
        style="width:100%; min-width:900px; height:520px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击一个层级：thread → warp → warpgroup → CTA → cluster → grid。*

- **Thread（线程）**：标量执行单元。每个线程有自己的程序计数器和自己的寄存器，并以其在所属 warp 内的 lane ID 标识。
- **Warp**：32 个线程，以 SIMT（*single instruction, multiple threads*，单指令多线程）方式执行。一个 warp 的各 lane 一起发射同一条指令，但每个 lane 各自保留自己的寄存器，也可以被单独 mask 掉——正是这一点让单个 warp 的各 lane 得以走不同的分支。
- **Warpgroup**：四个连续的 warp，即 128 个线程。Hopper 引入了 warpgroup，作为发射 warpgroup 级 MMA（`wgmma`）的单元；在 Blackwell 上它又承担了第二个角色：它是 Tensor Memory 访问的协作单元——这 128 个线程协同地把一个 TMEM tile 搬进或搬出寄存器。
- **CTA**（*Cooperative Thread Array*，即 CUDA 所称的 thread block）：硬件调度的基础单元。一个 CTA 运行在单个 SM 上，并在其中拥有一块私有的 shared-memory 分配。多个 CTA 可以同时驻留在同一个 SM 上，此时它们瓜分该 SM 的 shared-memory 容量。
- **Cluster**：一组协作的 CTA，它们可能分处不同的 SM。cluster 内的 CTA 之间可以同步，也可以读写彼此的 shared memory，这一能力称为 distributed shared memory。

这几个层级值得细究，因为与更早的架构不同，Blackwell 的关键操作**并非都由同一组线程发射**。一次 TMA copy 由单个线程发射、随后由硬件执行。一次 TMEM 到寄存器的加载是 warpgroup-distributed 的：四个 warp 协作，各自搬运 TMEM tile 的一份切片。一次 `tcgen05` MMA 由一个被选中的线程提交，而一次 clustered MMA 则一次跨越两个 CTA。因此每个操作都有自己天然的粒度，而执行它的那组线程，我们称之为该操作的 **scope（作用域）**——这是本书一再回头的三个反复出现的设计要素（scope、layout、dispatch）中的第一个。

## 内存空间

层级结构里的线程，其速度上限取决于送达它们的数据，于是我们接下来看数据存放于何处。没有任何单一内存能同时做到又大又快；物理规律在容量与速度之间施加了折中。因此 GPU 提供了多个内存而非一个，每个都在折中曲线的不同点上取衡，而一个 kernel 的工作就是把数据在这些内存间搬运。每个空间都有自己的容量、自己的延迟，以及谁能访问它的规则。

| 内存 | 归属 | 角色 | 备注 |
|--------|-----------|------|-------|
| **Global（GMEM）** | 全设备 | 持久 tensor 存储 | 大容量 HBM，所有 SM 共享 |
| **Shared（SMEM）** | 每 CTA（单个 SM） | Tile 暂存 | 低延迟 scratchpad；B200 上每 SM 最多 228 KB |
| **Tensor Memory（TMEM）** | 每 CTA | MMA 累加器存储 | Blackwell 新增；由 `tcgen05` 使用 |
| **Register File（RF）** | 每线程 | 标量与每线程 tile fragment | 快；保存 epilogue/临时值 |

按顺序读下来，这些空间描绘出一条路径。本书中几乎所有 kernel 的数据通路都是 **GMEM → SMEM →（计算）→ 寄存器 → SMEM → GMEM**，而对于 tensor-core kernel，TMEM 正好坐落在这条路径中间，在运算进行时承载累加器。

四者之中，**Tensor Memory（TMEM）** 是唯一在 Blackwell 之前的硬件上没有对应物的内存，其完整细节留待 {ref}`chap_tensor_cores`。不过它背后的动机值得现在就理解。更早的 GPU 把大型 MMA 累加器放在寄存器里，在那里它们要争抢一种稀缺资源。Blackwell 则把 `tcgen05` 的累加器输出写到 TMEM——一个 CTA 级、每 CTA 128 lane × 最多 512 列 32-bit 的 2D scratchpad（该阵列物理上就位于 SM 上）。随后 kernel 必须显式地把 TMEM 读回寄存器，才能进行 epilogue。这额外的一步并非没有代价，它的两个后果贯穿全书反复出现。其一是 TMEM 读取是**显式且 warpgroup-distributed 的**，由 warpgroup 的四个 warp 协同完成。其二是 TMEM 与寄存器不同，必须被**显式地分配与释放**。

### 跨 Cluster 的 Distributed Shared Memory

cluster 是层级结构中唯一一个成员可跨越多个 SM 的层级，这一触及范围带来了其他层级所欠缺的一种内存能力。一个 CTA 运行在一个 SM 上、从该 SM 的 shared memory 中取用数据，但单个 CTA 的 SMEM 预算是有限的，而大型 tile 往往需要的 operand 存储或复用，超出了单个 block 自身的供给。Hopper 的回答是 **thread block cluster**：一组 CTA，它们比彼此独立的 block 协作得更紧密——能够一起同步、读写彼此的 shared memory，这一能力称为 **distributed shared memory（DSMEM）**。Blackwell 保留了 cluster 并加以增强，加入了动态调度（{ref}`chap_clc`）与 2-CTA 协作 MMA。

DSMEM 让一个 CTA 可以直接寻址并访问一个 peer CTA 的 shared memory。一个线程可以指名一个 peer SMEM 中的位置，把一个 tile 从自己的 SMEM 批量拷贝到对方，并在字节落定后拉起一个 completion barrier（{ref}`chap_async_barriers`）。第三部分中的 2-CTA cluster GEMM 正是建立在这一机制之上，利用它在成对 CTA 之间共享 operand tile，而无需把它们再绕回 global memory。

下图展示了一个 CTA cluster 所带来的额外 DSMEM 这一跳；点击某一块可以看到每个 CTA 拥有什么、以及跨 CTA 的读取发生在何处。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/cta_cluster.html" title="A 2-CTA cluster sharing distributed shared memory" loading="lazy"
        style="width:100%; min-width:720px; height:580px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一个 2-CTA cluster，每个 CTA 拥有 A 的一半和 B 的一半，跨 cluster 读取对方的 B（DSMEM），这对 CTA 共同产出一个 256×256 的输出 tile。*

## 计算：CUDA Core 与 Tensor Core

线程和它们搬运的数据最终必须在一个算术单元上汇合，而一个 SM 提供的不是一种、而是两种截然不同的数学引擎。两者之间的分工形塑了几乎每一个 kernel 的写法，它们扮演互补的角色。

- **CUDA core** 是通用 SIMT ALU。它们运行标量与向量指令，处理索引算术、elementwise 数学、reduction 以及控制流——即包裹在沉重矩阵运算外围的胶水逻辑。
- **Tensor Core** 是固定功能单元，以 *tile* 粒度执行稠密矩阵乘加（multiply-accumulate），用一条指令计算 $D = AB + C$。

这一拆分之所以重要，在于 Tensor Core 提供的算术吞吐远超 CUDA core——以 FLOP/s 计约有一个数量级或更多的优势——因此稠密线性代数（GEMM、卷积、attention）只有在跑上 Tensor Core 时才能触及峰值性能。获取性能因此很大程度上成了一件"让 Tensor Core 吃饱"的事。从一代 GPU 到下一代，变化的是 Tensor Core *如何被编程* 以及其结果*落在哪里*。Hopper 引入了异步 warpgroup MMA（`wgmma.mma_async`）；Blackwell 的第五代 Tensor Core `tcgen05` 则把累加器放在 Tensor Memory 而非寄存器中，我们专门用 {ref}`chap_tensor_cores` 来讲它。

cluster 在两个方向上扩展了这些引擎，这两点贯穿 GEMM 各章反复出现。**2-CTA 协作 MMA** 让两个 CTA 各自贡献自己的 SMEM operand，凑成一个更大的单次 Tensor Core MMA tile。**TMA multicast** 让数据搬运引擎的一次加载，把同一块 GMEM tile 同时投递给多个 CTA，省去各自单独加载本会产生的冗余 global 流量。两者都建立在前面介绍的 distributed shared memory 之上。

## GEMM 数据流水线

到目前为止我们是分别介绍各个硬件单元的。要看它们如何协同，可以拿一条典型的通用矩阵乘法（GEMM）流水线作例子。下面的交互 demo 展示了一个三段式 GEMM tile 流水线所涉及的单元；点击某个动作（如 `tma load`）即可高亮它跨硬件单元所走的数据通路。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/pipeline_arch.html" title="Blackwell GEMM data pipeline" loading="lazy"
        style="width:100%; min-width:1320px; height:680px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：Blackwell 上的 load → MMA → epilogue 流水线；点击一个动作以追踪它跨硬件单元的数据通路。*

单个 GEMM tile 流经三个阶段。

1. **Load。** 一次 TMA copy（{ref}`chap_tma`）把 A 或 B 的 operand tile 从 GMEM 流式搬入 SMEM。单个线程发射这次 copy，预先记录预期将到达多少字节。随着字节落定，TMA 引擎汇报其进度，而一个 completion barrier 只在全部预期字节都送达后才翻转。
2. **Compute。** 一次 `tcgen05` MMA（{ref}`chap_tensor_cores`）从 SMEM 读出 operand tile，把乘积累加进一个 TMEM tile。它由一个被选中的线程发射，并在运算完成时向一个 barrier 发信号。
3. **Epilogue。** warpgroup 把 TMEM 累加器读回寄存器，将结果 cast 到输出 dtype，然后存到 GMEM——通常会先经 SMEM 中转，再发起一次 TMA store。

这样写出来三段看似严格串行，但慢 kernel 与快 kernel 的全部差别正在于 **overlap（重叠）**。一个朴素的 kernel 确实是按顺序跑这些步骤（load、wait、compute、wait、store），于是每个引擎在等前一个时就干等着。快的 kernel 则把它们流水线化：当 Tensor Core 正在算 tile `k` 时，TMA 引擎已经在取 tile `k+1`，而 epilogue 正忙着排空 tile `k-1`，三个引擎同时都占着。让三个异步引擎安全地相互交接工作，恰恰是 barrier 与 phase 模型（{ref}`chap_async_barriers`）的职责，而第三部分的 GEMM 阶梯就建立在它之上。

## 接下来读什么

看过这幅全局图景后，我们可以进入那些深入主要机制的章节了：

- {ref}`chap_tensor_cores` 详解 `tcgen05` 计算与 Tensor Memory。
- {ref}`chap_tma` 讲述基于 TMA 的异步数据搬运。
- {ref}`chap_async_barriers` 介绍协调这些引擎的 mbarrier 与 phase 模型。
