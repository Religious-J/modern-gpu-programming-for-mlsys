(chap_gemm_async)=
# 使用 TMA 对 GEMM 做流水线化

:::{admonition} 概览
:class: overview

- 基本的 GEMM 交替进行（拷贝一个 tile、计算、拷贝下一个），但这两件事本可以同时进行。
- 第 4 步切换到 TMA 异步加载，第 5 步对 SMEM 做双缓冲并预取（PIPE_DEPTH=2）；完整的加载与计算重叠直到第 7 步用 warp specialization 才实现，第 6 步通过 tile scheduler 将 kernel 变为 persistent。
- 目标是在 Tensor Core 计算当前 tile 的同时加载下一个 tile。
:::

Tensor Core 是芯片上最昂贵的单元，而上一章中正确的分块 GEMM 让它们在绝大多数时钟周期里处于空闲状态。kernel 在轮流干事：线程把 tile 拷贝到 shared memory，Tensor Core 计算它，线程再拷贝下一个 tile，然后 Tensor Core 再等待。每一阶段都要等前一阶段完成才能开始，即便加载下一个 tile 和计算当前 tile 使用的是完全独立的硬件，本来可以同时进行。要弥补这个缺口并不需要新的数据通路——tile、layout 和数学计算都已正确。需要改变的是工作*何时*发生以及*由谁*来调度。本章保持 tile 数据通路完全不变，直接针对空闲问题下手。

我们用三个渐进的步骤来达到目标，先知道终点在哪会有帮助。在第 4 步中，我们把 GMEM <-> SMEM 之间的大块传输交给 TMA，这样专用的拷贝硬件来搬运 tile，而不是线程来做。在第 5 步中，我们加入一个两阶段软件流水线，让下一个 K tile 在当前还在做矩阵乘时就有地方落脚。在第 6 步中，我们把 launch 重塑为由 tile scheduler 驱动的 persistent kernel，分摊每 tile 的初始化开销，并让我们能选择一个保持 operand 热度（hot）的 tile 执行顺序。在整个过程中，SMEM、TMEM 和寄存器 layout 与上一章完全一致。唯一真正的新想法是硬件单元之间的异步交接：让一个引擎跑在另一个之前，而不是让它们步调一致地齐步走。

(chap_tma_async)=
## 第 4 步：TMA 异步加载

我们的第一步是把拷贝本身从关键路径上移走。想想 Steps 1-3 中 CTA 在做什么：它的每一个线程都在计算地址、发射加载指令，所做的只不过是把 tile 搬进 SMEM。这是把指令带宽花在了管道工程上，而不是花在数学计算上。第 4 步用 TMA 替代同步的 `Tx.copy`——单个线程发射一条命令，TMA 引擎独立完成整个 tile 的传输。从这一节开始，示例运行在完整的 M=N=K=4096 规模上，而不是 Steps 1-3 的小规模，它们的端到端耗时出现在 {ref}`chap_gemm_advanced` 末尾的 *端到端结果* 表中。

> **这一步改变的内容：Dispatch**
> - Scope：不变，一个 warpgroup。
> - Layout：不变，相同的 SMEM/TMEM/寄存器 tile。
> - Dispatch：GMEM → SMEM 加载从同步的 `Tx.copy` 移到 TMA 引擎。

### TMA 发射模式

第 4 步的唯一改动是用 TMA load 替换同步的 tile 拷贝，因此值得仔细看看这条加载指令是如何发射的。源码只改动了几行，但这些行背后的执行模型却是根本性的不同。同步的 `Tx.copy` 是 CTA 线程自己完成的工作，使用它们自己的指令；TMA copy 是一条命令，由单个线程发射，之后 TMA 硬件完成所有的数据搬运。值得将两者并列对比。

**Before（第 3 步）**：全部 128 个线程参与拷贝，然后 `cta_sync` 使 shared-memory 写入可见：
```python
Tx.cta.copy(Asmem[:, :], A[m_st:m_st+BLK_M, i*BLK_K:(i+1)*BLK_K])   # 全部 128 个线程
Tx.cta.copy(Bsmem[:, :], B[n_st:n_st+BLK_N, i*BLK_K:(i+1)*BLK_K])
T.cuda.cta_sync()
```

**After（第 4 步）**：一个线程发射 TMA load，mbarrier 跟踪硬件传输何时完成：
```python
tid = warp_id * 32 + lane_id                 # 在 warpgroup 中取值范围 0..127
if tid == 0:  # 恰好一个线程启动 TMA
    Tx.copy_async(Asmem, A[...], dispatch="tma")
    Tx.copy_async(Bsmem, B[...], dispatch="tma")
    T.ptx.mbarrier.arrive.expect_tx(tma_bar, byte_count)  # 来自 TMA 的预期字节数
T.ptx.mbarrier.try_wait(tma_bar, phase)                  # 等待后再让 MMA 读取 SMEM
```

注意到 load 以 `tid == 0` 为条件，而非 `elect_sync()`，这个区别比看起来更重要。`elect.sync` 在每个 warp 中选出一个活跃 lane，而一个 warpgroup 有四个 warp，因此 `elect_sync()` 实际上会让四个线程进入加载协议。问题在于该协议要向 mbarrier 宣告期望的字节数，而且只能宣告一次；四次宣告会破坏计数，wait 就永远无法正确释放。严格按 warpgroup 全局 id 选出恰好一个线程，是避免这一问题的干净做法。

有必要坦诚地说明加速从何而来。第 4 步仍在每次 TMA load 之后等待，所以我们还没有让加载与计算重叠——那是第 5 步的工作。这里的收益纯粹来自数据搬运路径的变更：

- `Tx.copy` 使用 CTA 线程计算地址并发射 load/store 指令。
- TMA 使用一条发射的命令来启动硬件 tile 传输。地址生成、合并（coalescing）和 swizzle 由 TMA descriptor 描述、由 TMA 引擎执行。

因此尽管第 4 步仍然阻塞在每个 load 上，它最终还是更快了。TMA 接管了大块数据传输，从而释放了 CTA 线程，让它们不必再花费指令带宽来回倒腾 tile，仅这一项节省就足以让性能有所提升。

### TMA Load 与 Store 同步

我们已经看到了 TMA copy 是如何发射的；另一半故事是如何知道它何时完成。切换到 TMA 一次改变了两件事：谁启动拷贝，以及代码如何知道它已完成。第一点从代码中显而易见；第二点容易被忽略，而且弄错了不会崩溃，而是给出一个静默的正确性错误。使用 `Tx.cta.copy` 时，CTA 线程共同完成拷贝，之后的 `cta_sync()` 就足以知道拷贝已完成。使用 TMA 时，一个被选中的线程发射 `Tx.copy_async(..., dispatch="tma")`，引擎按自己的调度执行传输，并通过一个 mbarrier 通知完成。

这正是为什么 `cta_sync()` 不再足够。`cta_sync()` 只等待 CTA 自己的线程，并且只对它们的 shared-memory 写入排序；它对正在进行的 TMA 传输一无所知，因此在 tile 还在到达时就会愉快地返回。解决办法是让完成通知变为显式：对于 TMA load，被选中的线程首先告诉 mbarrier 期望接收多少字节，然后 CTA 在*那个* mbarrier 上等待，之后任何 MMA 才能触碰 SMEM tile。下图追踪了这一握手的端到端流程。

![TMA 异步加载：同步流程](../img/tma_sync_flow.png)

上图隔离了加载端的握手：一个被选中的线程发射 TMA，mbarrier 计数预期的字节，MMA 等待 release 之后才读取 SMEM。图中 "Elected Thread" 指启动 TMA 的被选中线程，在我们的代码中是 `tid == 0` 的线程，而不是 `elect_sync()` 选出的 lane。

把加载通路串联起来看就是：被选中的线程发射两个 `copy_async` 调用，然后紧接着执行 `arrive.expect_tx(total_bytes)`，其中字节计数就是 mbarrier 应该等待的数据量。一旦引擎完成了那么多字节的搬运，对应的 `mbarrier.try_wait(phase)` 就会释放，只有在这之后，SMEM tile 才能安全地喂给 MMA。

store 端走相同的硬件，但等待方式不同，因此有必要把两个协议在脑子里分清楚：load 用 mbarrier 和字节计数来跟踪完成，而 store 用 commit group 和 wait group 来跟踪完成。在线程将 fp16 结果写入 `Dsmem` 并同步之后，一个被选中的线程启动 `Tx.copy_async(D[...], Dsmem, dispatch="tma")`，然后依次 `cp_async.bulk.commit_group()` 和 `cp_async.bulk.wait_group(0)`，阻塞直到 store 排空。这个等待不是可选的：`Dsmem` 在之前的 store 完成之前不能被重用于下一个 tile。

**用你的 agent 试一试**：针对一个 K tile，追踪第 4 步的 load 与 store 同步。识别哪个线程启动每条 TMA 命令，哪个 mbarrier 或 commit group 跟踪完成，哪个 wait 保护 MMA 读取 `Asmem` 和 `Bsmem`，以及哪个 wait 保护 `Dsmem` 的重用。为什么 `elect_sync()` 不适合这里的 TMA load 协议的线程选择？

### 完整 Kernel

完整的 kernel 将 TMA load 和 store 嵌入到第 3 步的结构中，其余部分保持不变。导入与之前相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
```

它被包装在 `hgemm_v4(M, N, K)` 中，这是我们贯穿全书遵循的模式：wrapper 把依赖形状的常量和 layout 放在使用它们的 kernel 旁边。

```python
def hgemm_v4(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    F16_SIZE = 2

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])
    
        # --- SMEM 分配（现在包含用于 TMA store 的 Dsmem） ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((1,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()
    
        # --- Barrier + TMEM 初始化 ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.mbarrier.init(tma_bar.ptr_to([0]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)
    
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()
    
        tmem = T.decl_buffer(
            (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )
    
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0
    
        # --- 内联辅助函数 ---
        @T.inline
        def tma_load(k_st):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([0])
            })
            Tx.copy_async(Asmem[:, :],
                          A[m_st : m_st + BLK_M, k_st : k_st + BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[:, :],
                          B[n_st : n_st + BLK_N, k_st : k_st + BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([0]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE
            )
    
        @T.inline
        def mma(accum):
            Tx.gemm_async(
                tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                accum=accum, dispatch="tcgen05", cta_group=1
            )
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
    
        # --- 使用 TMA async 的 K 循环 ---
        tid = T.meta_var(warp_id * 32 + lane_id)
        for k in range(K_TILES):
            k_st = T.meta_var(k * BLK_K)
    
            # 单个线程发射 TMA load
            if tid == 0:
                tma_load(k_st)
    
            # 等待 TMA 完成；mbarrier 的 release 将 SMEM
            # 可见性带给后续的 MMA，因此不需要额外 fence。
            T.ptx.mbarrier.try_wait(tma_bar.ptr_to([0]), phase_tma)
    
            # 单个线程发射 MMA
            if tid == 0:
                mma(accum=k != 0)
    
            # 等待 MMA 完成
            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_tma ^= 1
            phase_mma ^= 1
    
        # --- TMA Store 写回 ---
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
    
        # 读取 TMEM -> 寄存器（异步；wait.ld 然后 cta_sync 以确保读取完成）
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        T.cuda.cta_sync()
        # 从 fp32 转为 fp16
        Tx.cast(Dreg_f16[:], Dreg[:])
        # 写入寄存器 -> Dsmem，flush，然后同步
        Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
        T.ptx.fence.proxy_async("shared::cta")
        T.cuda.warpgroup_sync(10)
        # TMA store: Dsmem -> GMEM。一个被选中的线程启动 store 并排空
        # store group，然后 Dsmem 才能被重用。
        if tid == 0:
            Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                          Dsmem[:, :], dispatch="tma")
            T.ptx.cp_async.bulk.commit_group()
            T.ptx.cp_async.bulk.wait_group(0)
        T.cuda.warpgroup_sync(10)
    
        # --- 释放 TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

### Kernel 中的 TMA 配置

该 kernel 中几乎所有内容都从第 3 步继承而来。只有五个配置点携带了 TMA 的语义，值得逐一了解：

- **TMA 配置**：`{"dispatch": "tma", "cta_group": 1, "mbar": tma_bar.ptr_to([0])}` 告诉 `Tx.copy_async` 使用 TMA，并通过 `tma_bar` 报告加载完成。

- **字节计数**：`(BLK_M * BLK_K + BLK_N * BLK_K) * 2` 是两个 fp16 operand tile 加载的字节数。`arrive.expect_tx(...)` 将该计数传递给 mbarrier。

- **mbarrier 初始化**：`init(tma_bar.ptr_to([0]), 1)` 创建 TMA load 所使用的完成 barrier。

- **`@T.inline`**：`tma_load(...)` 和 `mma(...)` 是辅助函数。它们在编译时被展开到 kernel 体中，可以使用外部 kernel 中的变量。

- **TMA store 同步**：epilogue 先将 fp16 行写入 `Dsmem`。`fence.proxy_async` 和 `warpgroup_sync` 使这些线程写入的 SMEM 值对 TMA store 通路就绪。然后 store 使用 `commit_group()` 和 `wait_group(0)` 等待 SMEM 到 GMEM 的传输完成。

此时我们有了正确的构件，但节奏不对。第 4 步仍然在每次加载完成后才启动相应的 MMA，因此加载和乘法从未真正同时进行；我们费力分离的两个引擎仍在轮流工作。下一步保持 TMA load 和 store 通路完全不变，而是重新安排调度，使得一个 K tile 的加载可以和另一个 tile 的计算并行进行。

(chap_software_pipeline)=
## 第 5 步：软件流水线（PIPE_DEPTH=2）

为什么第 4 步不能让加载与计算重叠，明明两个引擎是独立的？障碍在于存储。只有一个 SMEM tile 对时，下一个加载无处可去：它必须等当前的 MMA 读完那对 tile 才能开始，因为提前开始会覆盖仍在使用的数据。第 5 步通过 shared memory 的双缓冲消除了这一存储冲突。单 warpgroup 的循环仍然在每次 MMA 完成后才发射下一个 TMA load，但它现在有了不同的阶段来预取输入和重用输出。我们仍然保持在完整的 M=N=K=4096 规模。

> **这一步改变的内容：Layout**
> - Scope：不变，一个 warpgroup。
> - Layout：单个 SMEM tile 对变成 `PIPE_DEPTH` 阶段的环形缓冲区。
> - Dispatch：不变，TMA load 和 `tcgen05` MMA；这一步新增了预取和阶段重用，完整的加载/计算重叠将在第 7 步实现。

### 流水线详解

使用 `PIPE_DEPTH=2`，kernel 分配两个 SMEM 阶段，为加载通路和 MMA 通路提供独立的槽位。

将下图理解为两阶段缓冲所要实现的流水线结构，而不是这个单 warpgroup kernel 的确切执行轨迹。第 5 步构建了环形缓冲区并预取后面的阶段，但主循环仍然在当前的 MMA 完成后才发射下一个 TMA load。完整的加载/计算重叠在第 7 步以 warp specialization 形式出现，届时 TMA 和 MMA 将拥有各自的角色。

![*流水线 PIPE_DEPTH=2，此为目标的调度方式；这个单 warpgroup 步骤仅做预取，完整的重叠在第 7 步的 warp specialization 中实现*](../img/pipe_depth2.png)

一旦初始化完成，循环就在两个阶段之间交替。两个 TMA load 预先填满两个阶段；之后，循环等待当前阶段，对其运行 MMA，等待 MMA 读完该阶段，然后将 `k + PIPE_DEPTH` 的加载发射到刚刚变得可重用的阶段。这还不是一个并发的 TMA/MMA 调度，但它建立了环形缓冲区的结构，第 7 步将其拆分为生产者与消费者角色。

具体来说，代码与第 4 步有四处不同：

1. `Asmem` 和 `Bsmem` 增加了一个首维 `PIPE_DEPTH`，因此每个阶段有自己的 SMEM 存储。
2. `tma_bar` 变成一个数组，每个阶段有一个 mbarrier。
3. 在主 K 循环之前，kernel 预取前两个阶段。
4. K 循环使用 `stage = k % PIPE_DEPTH`：等待当前阶段，对其运行 MMA，然后将该阶段重用于 `k + PIPE_DEPTH`。

### 流水线机制

**1. 预取**：在主循环开始之前，加载前 `PIPE_DEPTH` 个阶段，这样循环在第一次迭代时总能找到等待处理的数据：
```python
for s in range(min(PIPE_DEPTH, K_TILES)):
    tma_load(s, s * BLK_K)
```

**2. 主循环**：对每个 K tile，等待其阶段就绪，对其运行 MMA，然后立即将该已空闲的阶段重新投入使用，发射 `PIPE_DEPTH` 之后的 tile 的加载：
```python
stage = k % PIPE_DEPTH
wait(tma_bar[stage], phase_tma)
mma(stage, accum)
wait(mma_bar[0], phase_mma)
phase_mma ^= 1
tma_load(stage, next_k * BLK_K)
```

**3. Phase 管理**：这是最容易让人困惑的部分，但其规则比乍看之下要简单。每个 barrier 的 phase 翻转规则直接取决于该 barrier 管理多少个槽位——这就是为什么两个 barrier 以不同的节奏翻转。MMA 累加器位于一个 TMEM 槽位中，因此 `mma_bar` 是一个单 barrier（`mma_bar.ptr_to([0])`），每次迭代都会重新访问它；而每次迭代都要重新访问的 barrier，phase 必须在每次迭代时翻转。TMA barrier 则不同：它们是一个 `PIPE_DEPTH` 元素的数组，每个阶段一个 barrier，任何一个阶段的 barrier 只有每轮环形缓冲区遍历一次才会被重新使用。因此 `phase_tma` 只在阶段索引回到 0 时才翻转：
```python
if stage == PIPE_DEPTH - 1:
    phase_tma ^= 1
```

**用你的 agent 试一试**：设 `PIPE_DEPTH=2` 和 `K_TILES=5`，让 agent 追踪主循环。对每个 `k`，列出 `stage`、传给 wait 的 `phase_tma` 和 `phase_mma` 值，以及是否发射了新的预取。`phase_tma` 在哪里翻转，为什么最后两次迭代没有预取？

### 完整 Kernel

完整的 kernel 原封不动地保留第 4 步的 TMA load 和 store 通路，然后用我们刚刚描述的分阶段缓冲区和 phase 逻辑来包裹它。导入保持不变：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
```

它被包装在 `hgemm_v5(M, N, K)` 中。常量 `PIPE_DEPTH=2` 设定了流水线阶段数（这里为 2，恰好是双缓冲）：

```python
PIPE_DEPTH = 2

def hgemm_v5(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    # 双缓冲 layout：第一个维度是流水线阶段
    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- SMEM 分配 ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        # 双缓冲 TMA barrier（每个阶段一个），单个 MMA barrier
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()

        # 初始化 barrier：PIPE_DEPTH 个用于 TMA，1 个用于 MMA
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
                for s in range(PIPE_DEPTH):
                    T.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )

        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)
        phase_tma: T.int32 = 0
        phase_mma: T.int32 = 0

        @T.inline
        def tma_load(stage, k_offset):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([stage])
            })
            Tx.copy_async(Asmem[stage, :, :],
                          A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[stage, :, :],
                          B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            Tx.gemm_async(tmem[:, :BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                          accum=accum, dispatch="tcgen05", cta_group=1)
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

        tid = T.meta_var(warp_id * 32 + lane_id)

        # === 预取：加载前 PIPE_DEPTH 个阶段 ===
        if tid == 0:
            for s in range(min(PIPE_DEPTH, K_TILES)):
                tma_load(s, s * BLK_K)

        # === 主循环 ===
        for k in range(K_TILES):
            stage = k % PIPE_DEPTH

            # 等待 TMA 完成加载该阶段
            T.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma)

            # 对该阶段的数据执行 MMA
            if tid == 0:
                mma(stage, accum=(k != 0))

            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

            # 发射下一个预取加载（k + PIPE_DEPTH）
            next_k = k + PIPE_DEPTH
            if next_k < K_TILES:
                if tid == 0:
                    tma_load(stage, next_k * BLK_K)

            # 当阶段绕回时 TMA phase 翻转
            if stage == PIPE_DEPTH - 1:
                phase_tma ^= 1

        # === TMA Store 写回：TMEM -> RF -> Dsmem -> TMA -> GMEM ===
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        T.cuda.cta_sync()
        Tx.cast(Dreg_f16[:], Dreg[:])
        Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
        T.ptx.fence.proxy_async("shared::cta")
        T.cuda.warpgroup_sync(10)
        if tid == 0:
            Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                          Dsmem[:, :], dispatch="tma")
            T.ptx.cp_async.bulk.commit_group()
            T.ptx.cp_async.bulk.wait_group(0)
        T.cuda.warpgroup_sync(10)

        # 释放 TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

(chap_persistent_kernel)=
## 第 6 步：Persistent Kernel + Tile Scheduler

到目前为止，所有优化都针对单个 tile 内部的工作。第 6 步改变了问题的尺度，在 tile 之间进行优化。

第 5 步为每个 128 x 128 的输出 tile 启动一个 CTA。对于 4096 x 4096 的输出，这意味着 1024 个独立的 CTA，每个 CTA 承担自己的初始化开销，然后在其 tile 完成后立即消失。

第 6 步改为启动一个固定数量的 CTA 池，然后让每个 CTA 依次处理多个 tile。这给我们带来两方面的收益：初始化工作被分摊到多个 tile 上，并且 tile 的分配被移入 kernel 内部，scheduler 可以选择一个能重用 operand 的执行顺序。我们仍然保持在完整的 M=N=K=4096 规模。

> **这一步改变的内容：Scope**
> - Scope：一个固定的 persistent CTA 池，每个 CTA 通过 scheduler 循环处理多个输出 tile。
> - Layout：不变，相同的每 tile SMEM/TMEM/寄存器通路。
> - Dispatch：不变。

### Persistent 调度

persistent kernel 的核心思想是，其 grid 的大小由硬件决定，而不是由问题规模决定。它启动 `SM_COUNT` 个 CTA——大约每个 SM 一个——无论有多少输出 tile，目标都是让每个 SM 持续保持忙碌。我们说"大约"是有意为之：精确的 1:1 驻留并不能保证，因为它取决于 occupancy 以及硬件如何调度 CTA。

在我们瞄准的 B200 上，`SM_COUNT=148`。这 148 个 CTA 各自循环处理由 `ClusterPersistentScheduler2D` 分配给它的 tile。

第一个收益是分摊。TMEM 分配、barrier 初始化和 scheduler 状态现在每个 CTA 只发生一次，并在该 CTA 处理的大约 7 个 tile 之间复用，而不是在 1024 个一次性 CTA 间重复 1024 次。

第二个收益来自 scheduler 选择的顺序。设置 `l2_group_size=8` 将相邻的 tile 分组在一起，因此共享同一行频带的 tile 复用相同的 A row-tile，共享同一列频带的 tile 复用相同的 B tile。将这些 tile 连续执行可以保持 operand 在 L2 中的热度（hot），而不是从 HBM 重新获取。这正是第 3 步未能利用的那种重用。

```python
bx = T.cta_id([SM_COUNT])  # 1D grid，每个 SM 一个 CTA

tile_scheduler = ClusterPersistentScheduler2D(
    "ts",
    num_m_tiles=M // BLK_M,
    num_n_tiles=N // BLK_N,
    l2_group_size=8,       # 将 8 个相邻 tile 分成一组
    num_clusters=SM_COUNT
)
tile_scheduler.init(bx)
```

循环处理 tile 带来一个容易被忽略的正确性问题。每个 tile 运行自己独立的 K 循环，这意味着其 barrier phase 必须从一个已知状态开始。在第 5 步中，一个 CTA 只处理一个 tile，因此初始化 `phase_tma` 和 `phase_mma` 各一次就完全足够了。在第 6 步中，这些初始化代码必须移到 `while tile_scheduler.valid()` 循环*内部*，这样每个 tile 的 phase 状态与其自身的 TMA 和 MMA 工作相匹配，而不是继承前一个 tile 可能留下的状态：

```python
while tile_scheduler.valid():
    phase_tma: T.int32 = 0
    phase_mma: T.int32 = 0
    ...
```

### 完整 Kernel

从结构上看，这个 kernel 只是第 5 步的流水线外套了一层 tile 级别的外层循环。唯一的新依赖是 scheduler 本身，与其他模块一起导入：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.lang.tile_scheduler import ClusterPersistentScheduler2D
```

grid 维度现在简单地变为 `SM_COUNT`，而非 `(M//BLK_M, N//BLK_N)`，一个 `ClusterPersistentScheduler2D` 负责将各个 tile 分配给每个 CTA：

```python
SM_COUNT = 148  # NVIDIA B200 GPU 上的 SM 数量
PIPE_DEPTH = 2

def hgemm_v6(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")
    F16_SIZE = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                  (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # 1D grid：每个 SM 一个 CTA（不再是 2D grid！）
        bx = T.cta_id([SM_COUNT])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- SMEM 分配（与第 5 步相同） ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma_bar = pool.alloc((PIPE_DEPTH,), "uint64", align=8)
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)
        pool.commit()

        # --- Barrier + TMEM 初始化（与第 5 步相同） ---
        if warp_id == 0 and lane_id == 0:
            T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            for s in range(PIPE_DEPTH):
                T.ptx.mbarrier.init(tma_bar.ptr_to([s]), 1)
        if warp_id == 0:
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)])
        )

        # Tile scheduler：以对 L2 友好的顺序向 CTA 分配 tile
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts",
            num_m_tiles=M // BLK_M,
            num_n_tiles=N // BLK_N,
            l2_group_size=8,
            num_clusters=SM_COUNT
        )
        tile_scheduler.init(bx)

        tid = T.meta_var(warp_id * 32 + lane_id)

        @T.inline
        def tma_load(stage, k_offset, m_st, n_st):
            tma_config = T.meta_var({
                "dispatch": "tma", "cta_group": 1,
                "mbar": tma_bar.ptr_to([stage])
            })
            Tx.copy_async(Asmem[stage, :, :],
                          A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                          **tma_config)
            Tx.copy_async(Bsmem[stage, :, :],
                          B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                          **tma_config)
            T.ptx.mbarrier.arrive.expect_tx(
                tma_bar.ptr_to([stage]),
                (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)

        @T.inline
        def mma(stage, accum):
            Tx.gemm_async(tmem[:, :BLK_N], Asmem[stage, :, :], Bsmem[stage, :, :],
                          accum=accum, dispatch="tcgen05", cta_group=1)
            T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

        # === 外层循环：遍历 tile ===
        while tile_scheduler.valid():
            # 从 scheduler 获取当前 tile 位置
            m_st = T.meta_var(tile_scheduler.m_idx * BLK_M)
            n_st = T.meta_var(tile_scheduler.n_idx * BLK_N)

            # === 内层循环：与第 5 步相同的流水线 ===
            phase_tma: T.int32 = 0
            phase_mma: T.int32 = 0

            # 预取前 PIPE_DEPTH 个阶段
            if tid == 0:
                for s in range(min(PIPE_DEPTH, K_TILES)):
                    tma_load(s, s * BLK_K, m_st, n_st)

            # 主 K 循环
            for k in range(K_TILES):
                stage = k % PIPE_DEPTH
                T.ptx.mbarrier.try_wait(tma_bar.ptr_to([stage]), phase_tma)
                if tid == 0:
                    mma(stage, accum=(k != 0))
                T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
                phase_mma ^= 1
                next_k = k + PIPE_DEPTH
                if next_k < K_TILES:
                    if tid == 0:
                        tma_load(stage, next_k * BLK_K, m_st, n_st)
                if stage == PIPE_DEPTH - 1:
                    phase_tma ^= 1

            # === TMA Store 写回：TMEM -> RF -> Dsmem -> TMA -> GMEM ===
            Dreg = T.alloc_local((BLK_N,), acc_type)
            Dreg_f16 = T.alloc_local((BLK_N,), d_type)
            Dreg_wg = Dreg.view(128, BLK_N,
                                layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
            Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
            T.ptx.tcgen05.wait.ld()
            T.cuda.cta_sync()
            Tx.cast(Dreg_f16[:], Dreg[:])
            Tx.copy(Dsmem[warp_id * 32 + lane_id, 0:BLK_N], Dreg_f16[:])
            T.ptx.fence.proxy_async("shared::cta")
            T.cuda.warpgroup_sync(10)
            if tid == 0:
                Tx.copy_async(D[m_st : m_st + BLK_M, n_st : n_st + BLK_N],
                              Dsmem[:, :], dispatch="tma")
                T.ptx.cp_async.bulk.commit_group()
                T.ptx.cp_async.bulk.wait_group(0)
            T.cuda.warpgroup_sync(10)

            T.cuda.cta_sync()
            tile_scheduler.next_tile()  # 移动到下一个 tile

        # 释放 TMEM
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

## 练习

1. 在第 4 步中，`arrive.expect_tx` 使用了 `(BLK_M * BLK_K + BLK_N * BLK_K) * 2` 字节。如果这个字节计数太小或太大，mbarrier 会等待什么？
2. 在第 5 步中，为什么每个 SMEM 阶段需要自己的 TMA barrier，而不是两个阶段共用一个 `tma_bar`？
3. 在第 6 步中，4096 x 4096 的输出以 `BLK_M=BLK_N=128` 分块有多少个输出 tile？若 `SM_COUNT=148`，每个 persistent CTA 平均处理多少个 tile？