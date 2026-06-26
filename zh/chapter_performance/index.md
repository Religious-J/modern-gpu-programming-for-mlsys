(chap_performance)=
# Kernel 性能的决定因素

:::{admonition} 概览
:class: overview

- Roofline 模型给一个 kernel 设定了性能天花板。这个天花板由内存带宽或计算吞吐量决定。
- 算术强度（arithmetic intensity）决定哪个天花板适用。它是每搬运一个字节所完成的有效算术工作量。
- 算术强度低意味着 kernel 是 memory-bound。主要的改进方向是搬运更少的字节、更充分地复用数据、融合操作，或使用更小的 dtype。
- 算术强度高意味着 kernel 可以是 compute-bound。此时的主要任务是让 Tensor Core 保持忙碌。
- 在现代 GPU kernel 中，主要的杠杆是 overlap。只要依赖图允许，TMA、Tensor Core、epilogue 和 store 就应该同时运行。
:::

一个 kernel 的快是相对天花板而言的。像 330 TFLOP/s 这样的数字单独看可能很大，但如果它跑在一块对稠密 fp16 或 bf16 Tensor Core 工作能维持约 2 PFLOP/s 的 GPU 上，那意义就完全不同了。没有天花板，就很难判断一个 kernel 是逼近硬件极限，还是仍然让芯片的大部分处于空闲。

Roofline 模型给出了那个天花板。它把 kernel 分成两个基本活动：搬运字节和执行算术。如果 kernel 不能足够快地搬运数据，内存带宽就设定了上限。如果 kernel 有足够的数据复用和足够的算术工作，计算吞吐量就设定了上限。

本章的数字以 NVIDIA B200 为运行示例。沿用 {ref}`chap_background` 的习惯，我们使用便于推理的取整上限：稠密 fp16 或 bf16 Tensor Core 吞吐量大约 2 PFLOP/s，HBM3e 带宽大约 8 TB/s。精确值取决于具体设备、时钟频率、功耗限制和测量设置，因此应视为数量级上限，而非数据手册常数。

## Roofline 模型

每个 kernel 既搬运数据也执行算术。Roofline 模型以两者中较慢的那条路径来约束 kernel。

Compute ceiling（计算天花板）是硬件的最大算术吞吐量。对于 B200 上的 Tensor Core GEMM，相关的 ceiling 是 Tensor Core 吞吐量。对于标量或 elementwise kernel，相关的 ceiling 则可能是 CUDA core 吞吐量或其他功能单元。

Memory ceiling（内存天花板）是带宽乘以算术强度。如果一个 kernel 对每个搬运的字节只做了很少的算术操作，内存带宽就会限制性能。如果每个字节对应很多操作，内存就不太可能成为限制因素。

基本的 roofline 约束是：

```text
attainable FLOP/s <= min(peak FLOP/s, memory bandwidth * arithmetic intensity)
```

算术强度为：

```text
arithmetic intensity = useful FLOPs / bytes moved
```

必须指明是在哪个内存层级。对于 HBM roofline，字节数是 HBM 字节。对于 L2 roofline，字节数是 L2 字节。对于 SMEM roofline，字节数是 shared memory 字节。本章默认的 roofline 是 HBM roofline。

在 roofline 图上，x 轴是算术强度，以 FLOP/byte 为单位。y 轴是可达性能。Memory roof 是一条斜线：

```text
performance = bandwidth * arithmetic intensity
```

Compute roof 是一条水平线：

```text
performance = peak FLOP/s
```

两者相交于 ridge point（脊点）：

```text
ridge point = peak FLOP/s / bandwidth
```

对于这里使用的 B200 取整数值：

```text
ridge point ≈ 2000 TFLOP/s / 8 TB/s
            ≈ 250 FLOP/byte
```

算术强度低于此值的 kernel 在 HBM roofline 下是 memory-bound 的。它无法达到 Tensor Core 的峰值吞吐量，因为每秒能搬运的字节数不足以支撑那么多的算术操作。

算术强度高于此值的 kernel 则可以是 compute-bound 的。此时内存流量不再是首要限制，剩下的任务就是充分利用计算单元来接近那条水平 roof。

Roofline 模型有用的部分并非图本身，而是它告诉编程者哪个资源是瓶颈。一个 memory-bound 的 kernel 并不会因为算术指令稍好一些就变快。一个 compute-bound 的 kernel 也不会因为省了几字节无关紧要的流量就变快。第一步是搞清楚 kernel 处在 ridge 的哪一侧。

![B200 roofline 图，展示 memory roof、compute roof 及 ridge point，并标注了示例工作负载](../img/roofline.png)

## 常见工作负载的算术强度

算术强度在成为实现细节之前，往往首先是一个算法属性。在写 kernel 之前通常就能做出粗略估计。

### Elementwise 与 Reduction

Elementwise 类 kernel（如 GELU）和 reduction 类 kernel（如 RMSNorm）读写了大型 tensor，但每个元素只做少量 FLOP。

它们的算术强度很低，远远处于 ridge point 的左侧。这类 kernel 的最佳版本通常试图去接近内存带宽 roof，而非 Tensor Core 的 compute roof。

对于这类 kernel，重要的问题是一些实现层面的考量：

```text
load 和 store 是否 coalesced？
每个字节是否只搬运一次？
操作能否与 producer 或 consumer 融合？
能否使用更小的 dtype？
TMA 或 vectorized 访问是否有帮助？
```

如果没有数据复用和融合的机会，memory roof 就是真正的天花板。

### GEMM

GEMM 则是相反的情况。它的算术强度随着问题规模增长而增大，因为每个加载的 tile 可以被多次乘法累加操作复用。

对于 `M = N = K` 的方形 fp16 matmul，理想算术强度约为：

```text
AI ≈ 2N^3 / (3 * 2N^2)
   = N / 3 FLOP/byte
```

这个估算假设 A 和 B 各读一次、C 写一次、beta 为零、片上复用完美、且没有额外的元数据、填充或冗余流量。真实 kernel 搬运的数据比这个理想模型更多，但估算仍然有用。

当 `N = 4096` 时：

```text
AI ≈ 4096 / 3
   ≈ 1365 FLOP/byte
```

这远在 B200 约 250 FLOP/byte 的 ridge point 右侧。因此大型 GEMM 在 HBM roofline 下是 compute-bound 的。目标不仅仅是减少 HBM 流量，而是要使用 Tensor Core、让它们保持有数据可算，并将数据搬运与计算 overlap，使得 compute roof 变得可达。

这也解释了为什么一个朴素的 GEMM 即使算术强度很高也可能很慢。算法允许高性能，但实现可能让 Tensor Core 处于空闲。

### Attention

Attention 处于这两个极端之间。它的算术强度取决于序列长度、head 维度、分块方式、mask 策略以及中间 tensor 是否被物化到内存。

标准 attention 的关键问题在于 score 矩阵。如果 kernel 把 score 矩阵写到 HBM 后又读回来，就会有一大段中间数据经过内存。Flash Attention（{ref}`chap_flash_attention`）通过把相关 tile 保留在片上、避免那一次 HBM 往返，来提升算术强度。

因此 attention 优化既是一个 roofline 问题，也是一个调度问题。算法被改变以使得更少的字节落到 HBM 上，然后通过调度让剩余的搬运和计算互相 overlap。

## 当算术强度偏低时

如果一个 kernel 处于 ridge 左侧，它就是 memory-bound 的。Tensor Core 或 CUDA core 可能处于空闲，因为瓶颈是字节而非算术指令。

对此有两种应对方式。

第一种应对方式是**提高算术强度**。这是效果更大的路径，因为它可以把 kernel 向 compute-bound 区域推移。

最重要的技术是**融合（fusion）**。算术强度低的一个常见原因，是把中间 tensor 写到 HBM、紧接着又在下一步操作中把它读回来。将 producer 和 consumer 融合，就能把这个中间结果留在寄存器、SMEM 或 TMEM 中，HBM 往返就消失了。

例子包括：

```text
GEMM 加 elementwise epilogue
将 normalization 折叠到相邻操作中
计算 attention 而不物化完整的 score 矩阵
```

第二种技术是**分块以复用（blocking for reuse）**。如果一个 tile 被加载一次并在被逐出前多次使用，每个字节就能支撑更多的算术工作。GEMM 的高算术强度正来自于这种复用。其他工作负载只要反复使用同一个 tile，就可以应用相同的思路。

第三种技术是**减少每个值的字节数**。从 fp32 降到 fp16、fp8 或 fp4 可以减少流量，提高每字节对应的 FLOP。当格式需要元数据、缩放因子或额外的转换工作时，实际收益会低于原始 dtype 比率。Block-scaled fp8 和 fp4 就是例子。即便如此，更小的 dtype 通常是把 kernel 在 roofline 上向右推移最直接的方式之一。

第二种应对方式是**接受 memory roof 并尽力达到它**。有些 kernel 没有足够的工作可以融合、也没有足够的数据复用可以利用。纯拷贝、简单的 elementwise 操作、或对大型 tensor 的单次归约，从根本上说就是 memory-bound 的。

在这种情况下，目标不是要突破 roof，而是要**占满它**。

这意味着：

```text
每个字节只搬运一次
避免冗余读取
使用 coalesced 或 vectorized 访问
对规则的 bulk tile 使用 TMA
保持足够多的 in-flight 内存请求
在算法允许时使用更小的存储 dtype
```

一旦一个 memory-bound kernel 达到了 memory roof，进一步的计算优化就没有帮助了。唯一能更快的方式是改变算法，让它搬运更少的字节。

## 优化阶梯

Roofline 说明了什么是可能的，但它没有说达到那个极限有多容易。

一个大型 fp16 GEMM 在理论上可能是 compute-bound 的。这只说明 HBM roof 不是主要限制，但不意味着随便什么实现都能达到 Tensor Core roof。缩小差距需要正确的指令、layout、staging、同步和调度。

第三部分的 GEMM  kernel 以一系列步骤展示了这一点（{ref}`chap_gemm_advanced`）。每一步保持相同的基本算法，但改变了 tile 的计算或调度方式。

在 GEMM 阶梯中，第一个大的实测跨越是从 thread-copy 分块路径迁移到 TMA 支持的路径。TMA 将规则 GMEM 到 SMEM 的 tile 搬运从 CTA 线程身上卸下，让 kernel 通过硬件管理的批量拷贝来喂给 Tensor Core。

在第一次跳跃之后，主要的改进来自 overlap 和调度。TMA 将后续的 tile 预取到 shared memory。`tcgen05.mma` 异步执行。Epilogue 排空前一轮的结果。Software pipelining 和 warp specialization 将这些部分编排起来，使得各个硬件引擎能同时保持活跃。

另外，并非每个中间步骤都必须独自更快。像 warp specialization 这样的步骤，可能会暂时把资源花在一个并不能立即提升数字的结构上。但如果它能开启更简单的结构无法表达的后续 overlap，那它仍然可以是正确的一步。

![B200 上的 GEMM 优化历程：从同步分块 baseline 到 TMA、warp specialization、CTA cluster 和多 consumer 执行的实测数据点](../img/gemm_perf.png)

## Overlap 是主要杠杆

一旦一个 GEMM 是 compute-bound 且已经使用了 Tensor Core，剩余的性能差距通常来自空闲时间。

一个简单的 kernel 可能这样做：

```text
load tile k
compute tile k
store tile k
load tile k + 1
compute tile k + 1
store tile k + 1
```

这个调度会让硬件闲置。在 load 运行时，Tensor Core 在等待。在 Tensor Core 运行时，copy 引擎可能空闲。在 store 排空时，两者可能都在等待。

一个经过 pipeline 优化的 kernel 则试图让独立的阶段同时运行：

```text
load tile k + 1
compute tile k
store tile k - 1
```

这是本书稍后使用的 Blackwell kernel 结构背后的核心思想。TMA 处理异步数据搬运。`tcgen05.mma` 处理异步 Tensor Core 工作。Epilogue 和 store 处理输出侧。`mbarrier` 对象将各个阶段连接起来，使得每个 consumer 只在真正需要数据时才等待。

关键不是消除依赖，而是围绕依赖来调度。Tile `k` 的 MMA 只有在其依赖的 tile 加载完成后才能开始。Tile `k` 的 epilogue 必须等 tile `k` 的 MMA 完成后才能读取累加器。但 tile `k + 1` 的 load 通常可以在 tile `k` 的 MMA 飞行时运行，而 tile `k - 1` 的 store 也往往可以同时排空。

这就是为什么后续那么多章节都聚焦于异步机制：

```text
TMA 用于 global memory 到 shared memory 的搬运
mbarrier 用于 load 完成通知和资源交接
tcgen05 用于异步 Tensor Core 计算
TMEM 用于持久化的累加器
warp specialization 用于分离 producer 和 consumer 角色
cluster 用于更大的协作 tile 和 multicast
```

它们是不同的机制，但服务于同一个调度目标：让有用的工作在多个硬件路径上同时运行。

## Occupancy 与资源压力

Overlap 并不是唯一的延迟隐藏机制。更古老也更通用的机制是 occupancy。

Occupancy 是在一个 SM 上驻留的工作量。如果一个 warp 停顿了，调度器可以切换到另一个准备好的 warp。这通过维护一个可用的独立 warp 池来隐藏延迟。

Occupancy 受每个 SM 的资源限制。主要的限制包括寄存器、shared memory、warp slot 和 CTA slot。如果一个 kernel 每个线程用很多寄存器、或每个 CTA 用大量 shared memory，occupancy 就会偏低，因为 SM 上能容纳的 CTA 或 warp 数量有限。

许多现代 Tensor Core kernel 会有意以降低 occupancy 为代价来消耗资源。多级 shared memory pipeline 消耗 SMEM。大型寄存器 fragment 消耗寄存器。TMEM 分配消耗 Tensor Memory。Warp specialization 可能把整个 warp 保留给 producer 或 consumer 角色。

这种取舍是有意为之。这些 kernel 不是通过驻留大量无关 warp 来隐藏延迟，而是在更少的驻留 CTA 内部通过显式的 overlap 来隐藏延迟。一个低 occupancy 的 kernel 如果能让 TMA、Tensor Core 和 store 在其 pipeline 中保持忙碌，仍然可以很快。

两种方法没有哪一种普遍更优。有些 kernel 因为不规则内存访问或有限的显式 overlap 而需要高 occupancy。另一些则需要深度的 staging 和 specialization，因为这是高效喂饱 Tensor Core 的唯一方式。正确的关注点不是 occupancy 高不高，而是活跃的硬件单元是否被充分利用。

## 这为后续带来了什么

本书其余章节将反复回到同一个诊断：

```text
这个 kernel 在哪个 roof 之下？
哪个资源是瓶颈？
什么改动能让 kernel 更接近那个 roof？
```

对于 memory-bound 的 kernel，答案通常是更少的字节和更好的带宽利用。这意味着融合、coalescing、vectorized 访问、在适用处使用 TMA，以及更小的 dtype。

对于 compute-bound 的 GEMM，答案首先是 Tensor Core，其次是 overlap。Kernel 需要 staging operand、发射异步 MMA 工作、保持 pipeline 饱满、并在不阻塞计算路径的情况下排空结果。

对于 Flash Attention，第一步是通过将 score 和 probability tile 保持在片上来提高算术强度。之后，它使用与 GEMM 相同的 overlap 工具：分块数据搬运、shared memory staging、异步计算和精心的资源交接。

这就给出了一个实用的优化工作流。估算算术强度。定位 roof。判断 kernel 是 memory-bound 还是 compute-bound。然后优化真正设定天花板的那项资源。

没有这一步，kernel 优化就变成了试错。有了它，每次改动都有了理由：要么它提高了算术强度，要么它让内存路径更接近带宽峰值，要么它减少了 compute roof 下的空闲时间。