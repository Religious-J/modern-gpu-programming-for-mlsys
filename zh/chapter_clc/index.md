(chap_clc)=
# 高级：Cluster Launch Control

:::{admonition} 概览
:class: overview

- Persistent kernel 让一组固定的 CTA 或 CTA cluster 常驻设备，并在多个输出 tile 上循环计算，而非为每个 tile 启动一个 CTA。这些常驻单元的数量通常设置为大约每个 SM 一个活跃工作拥有者，但并不依赖严格的 1:1 映射。
- Cluster Launch Control（CLC）是 Blackwell 的硬件机制，允许常驻 cluster 在运行时申请下一个 tile。这是一条基于两条 PTX 指令的硬件 work stealing 通路：一条指令请求工作，另一条指令回读请求是否成功。
- 其主要优势在于更好的尾段表现。当各 tile 计算代价不均，或 tile 数量无法在所有 SM 上整除时，提前完成的 CTA 可以拉取更多工作，而不是空转等待。
:::

Persistent GEMM 不把 CUDA grid 视为一个固定的"每输出 tile 启动一个 CTA"的发射方案。相反，它启动一组数量较少的、长生命周期的 CTA 或 CTA cluster。每个 CTA/cluster 计算一个 tile，然后推进到下一个 tile，继续计算，直到输出空间被全部覆盖。这是 {ref}`chap_gemm_advanced` 中建立的执行模式。

一旦 kernel 变为 persistent，主要的调度问题就变得简单：一个 CTA 或 cluster 完成当前 tile 后，下一个 tile 从何而来？

最简单的答案是静态公式。例如，kernel 可以通过 CTA id 计算 tile 坐标，然后按 grid stride 递增。这很容易实现，而且当所有 tile 的代价大致相同、tile 数量在 GPU 上均匀分布时，效果很好。但调度在运行之前就已经定死了。如果少数几个 tile 耗时较长，或者最后几个 tile 分配不均，某些 SM 提前完成自己那份，而其他的还在处理尾部。

Cluster Launch Control（CLC）改变了这一调度模型。一个 persistent cluster 不再事先决定全部分配，而是可以向硬件 grid 调度器请求一个尚未发射的 cluster 的工作。如果请求成功，当前 cluster 就接管该 cluster 坐标，计算对应的 tile。如果请求失败，说明没有可偷取的工作了，循环退出。

这并非 thread block cluster 本身。Thread block cluster（即一同启动的 CTA，具有 cluster 级同步与访问 distributed shared memory 的能力）在 Hopper 架构中被引入（{ref}`chap_background`）。CLC 是 Blackwell 新增的功能，使得在这些 cluster 坐标上的调度变为动态。Cluster 本身已经是发射的单位；CLC 让一个已经在运行的 cluster 可以取消一个尚未发生的发射，并继承其坐标。

## 两条指令

Cluster Launch Control 通过两条 PTX 指令暴露给程序员。第一条指令向 grid 调度器发送一个异步请求。第二条指令读取响应。

请求指令是 `clusterlaunchcontrol.try_cancel.async`。

`try_cancel` 请求调度器取消一个待发射 cluster 的启动，并将该 cluster 的坐标返回给调用者。响应被写入 shared memory，作为一个 16 字节的记录。由于请求是异步的，该指令不会等待响应到达。相反，完成状态通过 `mbarrier` 来报告，使用的正是 TMA 所依赖的同一种 barrier-and-phase 模型。

这是一个重要的细节，因为这意味着 CLC 并没有引入一种新的等待模型。Kernel 发出请求，将其关联到一个 barrier，随后在读取响应之前等待该 barrier 触发。响应到达通过带有字节计数（byte-count）机制的 barrier 发出信号，风格与其他异步硬件操作相同（见 {ref}`chap_async_barriers`）。

barrier 触发后，kernel 使用查询指令。

第一条查询指令是 `clusterlaunchcontrol.query_cancel.is_canceled`。它返回一个 predicate，告诉 kernel 取消是否成功。predicate 为真意味着调度器找到了一个待发射的 cluster，取消了它，并返回了其坐标。predicate 为假意味着没有剩余待取的待办工作。

只有当 `is_canceled` 为真时，kernel 才应该读取坐标。它通过 `clusterlaunchcontrol.query_cancel.get_first_ctaid` 来读取，这条指令提取被取消 cluster 的第一个 CTA id。该 CTA id 是一个坐标向量，通常读取为 `(x, y, z)`，kernel 将其解码为下一步要计算的输出 tile。

这一协议中没有数字哨兵 tile id。Kernel 根据 predicate 进行分支。如果 predicate 为真，坐标有效。如果 predicate 为假，work stealing 循环结束。

从底层来看，这种形态直接反映了 CLC 的本质。硬件并非从一个软件队列中分配抽象任务，而是在取消一个尚未发生的 cluster 发射。因此，成功的响应包含一个真实的 cluster 坐标。失败的响应仅意味着发射队列已被耗尽。

## Work Stealing 循环

有了这两条指令，persistent scheduler 就变成了一个短循环。

在循环的任何时刻，每个 cluster 都有一个它负责计算的当前 tile。在开始计算当前 tile 之前，它先发送一个 `try_cancel` 请求来争取下一个 tile。该请求异步运行。在调度器处理该请求的同时，cluster 计算当前的 tile。

当前 tile 计算完毕后，cluster 等待与 `try_cancel` 响应关联的 `mbarrier`。响应就绪后，它调用 `query_cancel.is_canceled`。如果 predicate 为真，它调用 `query_cancel.get_first_ctaid`，解码返回的坐标，并将其作为下一个 tile。如果 predicate 为假，说明没有更多工作，cluster 退出。

用代码形式来描述，这个循环是：

1. 发出 `try_cancel` 请求可能的下一个 tile；
2. 请求在途的同时，计算当前 tile；
3. 等待响应 barrier；
4. 查询取消是否成功；
5. 要么用返回的坐标继续循环，要么退出。

请求的放置时机正是这个循环的价值所在。Cluster 不必等到当前 tile 计算完毕才开始争取下一个工作。它先请求、再计算。这样就把调度器请求与有用计算重叠起来了。到当前 tile 完成时，下一个 tile 的答案往往已经就绪。

这与 persistent kernel 在别处使用异步拷贝和 tensor-core barrier 的道理相同：kernel 避免将长延迟操作直接放在关键路径上。CLC 把同样的思路应用于 tile 调度：尽早请求下一个工作单元，计算当前单元，然后在需要时消费调度结果。

## 与 Persistent GEMM 的关系

{ref}`chap_gemm_advanced` 中的 persistent GEMM 在主流程中使用了一个静态调度器。静态调度器更容易解释，因为下一个 tile 可以直接从循环状态中计算得出。例如，`ClusterPersistentScheduler2D` 这样的调度器可以在输出 tile 空间上使用 grid-stride 模式来分配 tile。

CLC 是这种静态分配的动态替代方案。外层循环保持不变：每个常驻 cluster 反复计算一个输出 tile，然后推进到下一个。变化的是下一个 tile 的来源。在静态调度器中，下一个 tile 由公式计算得出。在 CLC 中，下一个 tile 由硬件 work stealing 返回。

这一差别在发射的尾段最为明显。在静态调度中，剩余工作可能无法均匀分布。有些 SM 可能已经耗尽分配的 tile，而其他 SM 还有多个待处理。使用 CLC 时，提前完成的 cluster 会请求另一个待发射的 cluster 坐标。只要发射队列中还有剩余工作，提前完成的单元就会不断拉取更多 tile。

当 tile 代价不均匀时，这一差别同样重要。某些 GEMM tile 可能因为边界条件、masking、稀疏性、分组调度或主矩阵乘法周边的融合操作而走不同的路径。静态调度假设在观察到任何代价差异之前，tile 分配就已经足够好了。CLC 不需要这个假设——它只在 cluster 变为可用时才分配更多工作。

因此，在 TIRx 中，CLC 可以作为一个动态 tile 调度器暴露出来。编程模型不需要改变 tile 的计算方式。tile 主体与静态调度器使用的 persistent GEMM 主体相同。调度器从"根据公式计算下一个 tile 坐标"变为"向硬件请求下一个可用的 cluster 坐标"。结果是一样的 persistent 循环，但工作分配由硬件驱动，而非固定的发射时调度。