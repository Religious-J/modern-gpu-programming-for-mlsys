(chap_async_barriers)=
# 异步协调：mbarriers

:::{admonition} 概览
:class: overview

- TMA 与 Tensor Core 是异步的，因此下发工作不等于完成工作，消费者需要一个显式的完成信号。
- mbarrier 就是那个信号：生产者 arrive（到达），消费者 wait（等待），它追踪到达计数以及（对 TMA 而言的）字节计数。
- 每个 barrier 带有一个 *phase*，每轮翻转一次；消费者等待正确的 phase 才能安全地访问数据。
:::

TMA（{ref}`chap_tma`）与 Tensor Core（{ref}`chap_tensor_cores`）操作是异步的。当一个 kernel 下发一次 TMA load 或一条 `tcgen05` MMA 指令时，下发的线程并不等待操作完成。指令仅仅是提交给硬件引擎；实际的数据搬运或矩阵运算与程序的其余部分并行执行。

这很有用，因为它让内存搬运与计算得以重叠。但这也意味着程序顺序不足以证明数据已就绪。后一条指令可能在先前的异步操作完成之前就开始执行。如果 TMA 还在写入一块 shared-memory tile 时 MMA 就开始读取它，MMA 读到的便是不完整的数据。如果 epilogue 在 Tensor Core 尚未写完累加器时就读取 TMEM，它读到的是错误的值。如果 kernel 等待了错误的条件，它可能永远无法推进。

因此 kernel 必须在每一个异步交接点设置显式的完成信号。`mbarrier` 就是那个信号。生产者在其工作完成时向 barrier 执行 arrive，消费者在使用生产的数据之前先等待 barrier。TMA 到 MMA 的交接、MMA 到 epilogue 的交接，以及跨 pipeline stage 的 buffer 复用，都使用同一套机制。

一个 barrier 不仅仅是一次性标志。它携带一个 phase 比特，每当 barrier 完成一轮 arrival 时这个 phase 比特就会改变。phase 让同一个 barrier 可以在多个循环迭代中被复用，而不会把上一轮的完成与下一轮的完成混淆。

## mbarrier

`mbarrier`（memory barrier 的缩写）是一个存放在 shared memory 中的硬件同步对象。概念上它包含两部分状态：一个 arrival counter（到达计数器）和一个 phase bit（相位比特）。counter 告诉 barrier 当前轮次还缺少多少次 arrival。phase bit 告诉 kernel 当前 barrier 正处在哪一轮。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/mbarrier_mechanism.html" title="mbarrier data structure and APIs" loading="lazy"
        style="width:100%; min-width:1320px; height:620px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：`mbarrier` 状态面板，展示 arrival counter、phase bit 以及 `init`、`arrive`、`wait` 操作；点击任一字段可聚焦。*

barrier 从初始化开始。在 `init` 期间，kernel 设置该 barrier 应期望多少次 arrival。barrier 从 phase 0 开始，其 counter 被加载为期望的到达次数。从那时起，barrier 就在等待所有必需的生产者或资源使用者报告它们已完成。

一次 arrival（到达）会减少 barrier 仍在等待的工作量。kernel 的不同部分可以以不同的方式向 barrier 执行 arrive，而这一区别至关重要。

对于 TMA load，通常的到达路径是 tx-count arrival。诸如 `mbarrier.arrive.expect_tx(bytes)` 这样的操作做两件事。第一，它算作发起线程对 barrier 的一次 arrival。第二，它记录了 TMA 引擎预期要传输的字节数。即使发起线程已经 arrive，barrier 并不会就此完成。它还要等待 TMA 引擎随着传输完成逐步消耗掉这些字节。只有当两个条件都满足时 phase 才会翻转：普通的 arrival count 达到零，且待处理的 tx byte count 也达到零。

这就是为什么 `expect_tx` 不应被理解为"又多了一次普通的 arrival"。它为异步拷贝设置了一个字节预算。硬件之后通过 complete-tx 更新来计入实际拷贝的完成情况。只有当 arrival 和字节传输都完成时，barrier 才完成。

对 Tensor Core 工作而言，到达路径则不同。一条 `tcgen05` MMA 并不会仅仅因为 MMA 被下发就自动推进 barrier。kernel 必须显式地将一次 barrier arrival 附着在 commit 路径上，例如通过 `tcgen05.commit.mbarrier::arrive` 操作。当那个已提交的组完成时，Tensor Core 一侧才执行 barrier arrival。如果 kernel 忘记了这个 commit arrival，等待该 barrier 的消费者将永远等下去。

普通线程也可以直接向 barrier 执行 arrive。这在普通线程代码是生产者时使用，或者当一组线程宣布它已用完某个资源时使用。例如，消费者读完了 shared-memory buffer 后，可以向 barrier 执行 arrive，告诉生产者该 buffer 可以复用了。

等待（wait）是同一协议的消费者一侧。消费者一直等待，直到 barrier 完成了当前迭代所期望的 phase。只有到那时，安全地读取数据或复用该 barrier 所保护的资源才是安全的。

关键的一点在于，异步硬件不仅跑在程序前面；它还会通过 barrier 把完成状态报告回来。TMA 可以发出信号表示一块 shared-memory tile 已就绪。Tensor Core 工作可以发出信号表示 TMEM 结果已就绪。普通线程可以发出信号表示一个 buffer 不再被使用。barrier 给所有这些场景赋予了相同的生产者-消费者形态：生产者 arrive，消费者 wait。

## Phase 追踪

barrier 通常不是为单次使用而分配的。一个流水线化的 K-loop 可能将同一个交接点执行数百次，为每次迭代分配一个新的 shared-memory barrier 是不可行的。相反，kernel 保留一小组固定的 barrier，随着循环推进而复用它们。

phase bit 正是让这种复用变得安全的机制。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/phase_tracking.html" title="mbarrier phase tracking" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：同一个 barrier 在多个 pipeline 迭代中被复用，展示每次完成一轮后 phase bit 翻转。*

每当一个 barrier 完成了当前轮次的所有 arrival，它就翻转 phase：phase 0 变为 phase 1，phase 1 变为 phase 0，以此类推。wait 操作检查消费者期望的 phase。该期望 phase 由 kernel 保存在一个寄存器中。当一个阶段成功地等完一轮后，kernel 在下一轮使用同一个 barrier 之前翻转本地的 phase 值。

这防止了 kernel 把旧的完成误认为新的完成。假设一个 barrier 曾用于一次 TMA load 并且已经完成。如果下一轮循环不加 phase 追踪就直接复用同一个 barrier，消费者可能观察到之前的完成状态，错误地认为新的 load 也已就绪。phase bit 将这两轮区分开来。迭代 0 等待一个 phase，迭代 1 等待相反的 phase，迭代 2 再次等待第一个 phase，如此往复。

在实际的 pipeline 中，记账工作通常是按 stage 来做的。kernel 有固定数量的 shared-memory stage、匹配的固定数量 barrier，以及寄存器中的一小套 phase 值。随着循环推进，每个逻辑迭代映射到一个物理 stage，而 phase 值告诉 wait 操作它正在等待该物理 barrier 的哪一轮。

这就是为什么后面 GEMM 代码不需要为每个 K tile 分配一个 barrier（{ref}`chap_gemm_async`）。它只需要每个可复用 stage 一个 barrier，再加上 phase 追踪。stage 索引选择对应的 shared-memory buffer 和 barrier。phase 值则将当前对该 stage 的使用与上一次的使用区分开。

**试试对你的 agent 说**：给它一个两阶段 pipeline，让它追踪四次迭代。对每次迭代，列出 stage 索引、本地 phase 值、barrier 何时翻转，以及如果在复用 stage 之前没有翻转 phase 会出什么问题。

## 同步规则

一旦 barrier 和 phase 的机制清楚了，tensor-core kernel 中的同步模式就相当机械了。每当一条路径生产出另一条路径将要消费的数据或释放某个资源时，交接必须显式地完成。

有三种常见情况。

第一种情况是线程代码为异步引擎生产数据。如果线程写入 shared memory，而后一条 TMA store 或 MMA 指令要读取该 shared memory，kernel 必须让线程的写入在引擎读取之前变得可见。这需要适当的线程级同步或 fence。具体指令取决于交接的作用域（scope），但原因始终如一：引擎不能在生产线程完成写入之前就看到 shared-memory buffer 的内容。

第二种情况是 TMA 为 MMA 生产数据。一次 TMA load 异步地填充一块 shared-memory tile。MMA 路径不能仅仅因为 TMA 指令被下发就推断 tile 已就绪。TMA 操作必须关联到一个 `mbarrier`，且 MMA 路径在读取该 tile 之前必须等待那个 barrier。

第三种情况是 MMA 为 epilogue 生产数据。一条 `tcgen05` MMA 将其结果异步写入 TMEM。epilogue 在 Tensor Core 完成相关工作之前不能安全地读取累加器。因此 MMA commit 路径向一个 completion barrier 执行 arrive，而 epilogue 在读取 TMEM 之前等待那个 barrier。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/mbarrier_tma_timeline.html" title="mbarrier signalling TMA completion" loading="lazy"
        style="width:100%; min-width:1320px; height:700px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：TMA load 通过 `mbarrier` 发出完成信号。MMA 路径先等待 barrier 再读取 shared-memory tile。Tensor Core 到 epilogue 的交接采用相同模式，区别在于由 Tensor Core commit 路径执行 arrival，而非 TMA。*

同样的思路也适用于资源复用。barrier 不仅仅是数据就绪的信号，它也可以是一个"资源空闲"的信号。一个 shared-memory stage 只有在旧 tile 的所有消费者都使用完毕后才能被覆写。一个 TMEM 区域只有在之前的使用者完成读写后才能被复用。在这些场景中，arrival 意味着"我已用完这个资源"，而 wait 意味着"现在可以安全地将此资源用于下一个 stage 了"。

这正是理解流水线化 GEMM kernel 中同步的正确方式。那些 wait 和 arrive 不是散落在代码中的防御性措施。每一个都标记着一个具体的所有权转移：一个 tile 就绪了，一个累加器可读了，或者一个 buffer 可复用了。一旦识别出这些交接点，控制流就变得容易理解得多了。