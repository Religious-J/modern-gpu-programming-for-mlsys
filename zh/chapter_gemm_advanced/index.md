(chap_gemm_advanced)=
# 用 Warp Specialization 与 Cluster 扩展 GEMM

:::{admonition} 概览
:class: overview

- 流水线化的 GEMM 仍然只有一个 warpgroup 串行地执行 load、MMA 与 writeback——这正是本章要移除的瓶颈。
- Step 7 将 warp 特化为不同角色，Step 8 加入一个 2-CTA cluster，Step 9 加入第二个 consumer。
- 每一步都移除一个串行瓶颈，最终接近当前最先进的吞吐量。
:::

上一章的流水线化 GEMM（{ref}`chap_gemm_async`）已经够快了，但它仍然要求一个 warpgroup 包揽一切：发起 load、运行 MMA，再把结果写回。即时有了软件流水线，这一个线程团队仍然成了三个引擎交汇的地方。

症状显而易见。TMA 引擎在 Tensor Core 运行时陷入沉寂，Tensor Core 在结果排空到内存时陷入沉寂，每个引擎都在通过同一组线程等待其他引擎完成。突破这一瓶颈的方法，就是不再让一个团队包揽一切。

我们通过三个逐步扩大协作范围的步骤来实现这一想法。Step 7（{ref}`chap_warp_specialization`）将 warp 特化为 producer、consumer 与 writeback 三个角色。Step 8（{ref}`chap_cta_cluster`）将两个 CTA 合并为一个 cluster，在它们的 shared memory 之间共享 operand。Step 9（{ref}`chap_multi_consumer`）加入第二个 MMA consumer，让同一个 staged tile 喂给两倍的计算量。

把这三个步骤看作同一模式在不同尺度上的体现，会更容易理解。Step 7 将完整的流水线保持在一个 CTA 内部：TMA 与 MMA 共享一个 warpgroup，而 writeback 运行在另一个 warpgroup 中。Step 8 将协作范围扩大到 CTA 之间，产出一个横跨两个 CTA 的 256×256 tile。Step 9 进一步推高计算密度：cluster 输出增长到 512×256，每个 staged B tile 被两个 consumer 复用，我们由此到达本教程中密度最高的变体。

有一件事情自始至终保持不变。SMEM、TMEM 与寄存器的布局仍然遵守我们在前两章中建立的约定；变化的是*谁在协作*，而不是数据如何布局。Step 8 是协作范围首次超出单个 CTA，因此其 operand tile 被分割到两个 CTA 的 shared memory 中，一个布局沿着 `cbx` cluster 轴跨越两个 CTA。


(chap_warp_specialization)=
## Step 7: Warp Specialization + Pipeline

单一 warpgroup 的 kernel 之所以留有性能空间，原因很简单：每个线程走相同的路径——先 load，再 compute，再 write，于是在加载时 Tensor Core 无事可做，在计算时 TMA 引擎无事可做。解决方法是 **warp specialization（warp 特化）**。我们不再要求一个线程团队依次完成每个任务，而是将每个任务交给专门的 warp，让这些 warp 通过软件流水线衔接、同时运行。这是 GEMM 路径上最重大的架构变化，本章的其余部分都建立在此之上。这里的 benchmark 使用 M=N=K=4096。

> **本步改变的内容：Scope（作用域）**
> - Scope：一个 warpgroup 依次走 load → MMA → writeback，变为三个并发的角色（TMA producer、MMA consumer、writeback），通过 full/empty barrier 连接。
> - Layout：不变，与 Step 6 相同的 SMEM stages 与 TMEM accumulator。
> - Dispatch：不变，TMA 加载，`tcgen05` MMA。

**要点。**

- Warp specialization：将不同的 warp/warpgroup 分配给不同的任务

- 高层 barrier 抽象：`TMABar`、`TCGen05Bar`、`MBarrier`

- `PipelineState` 用于自动管理 stage/phase

- `warpgroup_sync` barrier ID 用于每个 warpgroup 级别的同步

（多级 SMEM 流水线和持久化 `ClusterPersistentScheduler2D` 直接从 Step 5-6 复用，没有改动；这里只有 scope 的拆分是新的。）

### 从串行到并发

在介绍角色与 barrier 之前，先隔离 warp specialization 所要移除的调度瓶颈，会更有帮助。下图先展示了 Step-4 风格的串行时间线，作为 Step 4-6 中 specialization 之前各 kernel 的紧凑参照，然后将其放在 Step 7 warp-specialized 调度之上，以便一目了然地看到引擎利用率上的差异。

![Warp Specialization Timeline](../img/warp_specialization_timeline.png)

上方是 specialization 之前的单一 warpgroup 模式：同一组未经特化的线程同时拥有 load 路径与 MMA 路径，因此当其中一个引擎活跃时，另一个很容易闲置下来。Step 5 和 6 通过双缓冲和持久化调度改善了基线，但它们尚未将加载和计算拆分为独立的 producer 与 consumer 角色。下方则通过 specialization 打破了这种轮流上阵的局面。TMA producer 在 MMA consumer 忙着计算时预取下一个 tile，同时 writeback 也在独立推进。Producer warp 3 在 consumer warp 0 还在处理当前 MMA 时就发起了下一次加载，于是任何引擎都不必等待另一个。load/MMA 的交接使用两个 barrier：

- **`tma2mma`**（TMA → MMA）：信号通知已加载的 SMEM 数据已就绪，可供 MMA 消费。
- **`mma2tma`**（MMA → TMA）：信号通知 MMA 已完成对某个缓冲区的读取，TMA 可以将其复用于下一次加载。

图中有一个细节乍看可能像是错误：`mma2tma` 箭头跳过了整整一个 stage。原因是环形缓冲区。当 `PIPE_DEPTH=2` 时有两个 SMEM 缓冲区，stage 0 和 stage 1；TMA Load k=0 填充缓冲区 0，TMA Load k=1 填充缓冲区 1。当 MMA Compute k=0 完成读取缓冲区 0 时，它发出 `mma2tma` 信号以释放该缓冲区，但实际想要取回缓冲区 0 的加载是 TMA Load k=2，而非 k=1（k=1 正在使用缓冲区 1）。这就是为什么从 MMA Compute k=0 发出的 `mma2tma` 箭头一路延伸到 TMA Load k=2。释放之所以跳过一个 stage，仅仅因为环形有两个槽。

### Warp 角色

时间线展示了*为什么*要拆分工作；下一个问题是*谁*来做每个部分。Specialization 将三项任务（load、compute、writeback）分配给特定的 warp，使它们能够同时运行。在 `WG_NUMBER=2` 时，kernel 使用两个 warpgroup（角色表中缩写为 WG）：

| Actor | 位置 | 任务 |
|-------|------|------|
| **TMA Producer** | Warpgroup 1, warp 3 | 通过 TMA 持续加载 A 和 B tile |
| **MMA Consumer** | Warpgroup 1, warp 0 | 数据就绪后立即运行 MMA |
| **Writeback** | Warpgroup 0（所有 warp） | 读取 TMEM 结果，写入 GMEM |

### 4 个 Barrier

三个并发的 actor 需要四个 barrier，这四个简单地分成两个相反的方向。正向路径（TMA → MMA → Writeback）传递数据*就绪*的信号；它的消息是"你在等的 tile 到了"。反向路径（Writeback → MMA → TMA）传递缓冲区*释放*的信号："你要的槽又可用回来了"。一旦了解命名惯例，名称本身就可自解释：每个都是 `source2destination`，因此 `tma2mma` 就是 TMA 向 MMA 发信号的 barrier。

| Barrier | 类型 | 方向 | 含义 |
|---------|------|------|------|
| **tma2mma** | `TMABar` | TMA -> MMA | "SMEM 数据已就绪" |
| **mma2tma** | `TCGen05Bar` | MMA -> TMA | "SMEM 缓冲区可复用" |
| **mma2ld** | `TCGen05Bar` | MMA -> Writeback | "TMEM 结果已就绪" |
| **ld2mma** | `MBarrier` | Writeback -> MMA | "TMEM 可用于下一个 tile" |

为什么每个 barrier 有它*所采用的*类型？类型取决于 producer 如何通知它已完成。**TMA Load** 使用 `TMABar`，一种带字节计数的 mbarrier：TMA 硬件本身在传输的字节落定后到达 barrier，因此 consumer 无需任何线程轮询即可获知数据已就绪。**TMA Store** 无法使用这一机制（store 没有需要通知的对象），因此退而使用 `cp_async.bulk.commit_group()` + `wait_group(0)`，由发起线程直接等待自己的写入完成。**MMA 操作**使用 `TCGen05Bar`，`tcgen05.commit()` 指令在 MMA 完成时向该 barrier 发出信号。

此处有一个小细节将在 Step 8 中发挥作用。`arrive` 调用传入 `cta_mask=0`，因为在单 CTA kernel 中没有其他 CTA 需要通知。当 Step 8 形成 cluster 时，这个参数将变为非零，并成为唤醒协作 CTA 的机制。

### PipelineState

四个 barrier 告诉角色*何时*缓冲区已就绪；但还需要有东西跟踪流水线循环中每个角色当前处于*哪个*缓冲区。这就是 `PipelineState` 所管理的簿记。环形缓冲区同时承载两方面的簿记：当前在哪个槽上，以及在等待该槽 barrier 的哪个"phase"。在流水线循环中手动跟踪这两者恰恰是 off-by-one 错误的温床，而一个 off-by-one 错误就会导致整个 kernel 死锁。`PipelineState` 的存在就是为了将两者捆绑在一起，你无需亲力亲为：

```python
tma_ps = PipelineState(PIPE_DEPTH, phase=1)   # Producer 初始就绪 (phase=1)
# tma_ps.stage = 当前 stage 索引
# tma_ps.phase = 当前 phase (0 或 1)
tma_ps.advance()                          # 前进到下一个 stage
```

初始 `phase` 决定了一个角色首次 `wait` 是让它立即通行还是阻塞，而正确的答案在管道的两端恰好相反——这正是容易搞错的地方：
- `phase=1`（producer）-> 首次 `wait(phase=1)` 看到 barrier 还在 phase 0，由于 0 != 1，它**立即通过**。这正好是我们想要的，因为缓冲区一开始是空的，producer 应该可以自由地立即开始填充它们。

- `phase=0`（consumer）-> 首次 `wait(phase=0)` 看到 barrier 在 phase 0，由于 0 == 0，它**阻塞**。这同样是我们想要的，因为尚无数据，consumer 在 producer 到达之前没有东西可读。

如果给两端都设成相同的起始 phase，就会导致死锁，或者更糟——静默损坏，因此这个选择值得做对。

### `warpgroup_sync` Barrier ID

Specialization 引入了一个很容易误入的同步隐患。一旦每个 warpgroup 运行不同的代码路径，熟悉的 `cta_sync()` 就会死锁：它使用硬件 barrier #0，要求*每个* CTA 线程都到达，但在 warpgroup 分支内部，只有部分线程存在。我们需要的是一种只作用于单个 warpgroup 的 barrier。GPU 提供了 16 个命名的 barrier（ID 0-15），因此这些 kernel 采用了 `warpgroup_sync(10)`，它只同步一个 warpgroup 内的线程。当多个 warpgroup 各自需要独立同步时（如在 multi-consumer 的 Step 9 中那样），它们通过 `warpgroup_sync(wg_id + 10)` 使用不同的 ID，从而不会冲突到同一个硬件 barrier 上。

**实现说明。**

此处使用 `PIPE_DEPTH=2`，这是让加载和计算产生重叠的最小深度。更大的深度可以隐藏更多内存延迟，直到 SMEM 预算的上限；下面的 *When Step 7 Misbehaves* 一节详细权衡了这一取舍。现在所有组件（角色、四个 barrier、`PipelineState`、warpgroup 作用域的同步）都已就绪，我们可以组装完整的 kernel 了：

```python
import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.lang.pipeline import TMABar, TCGen05Bar, MBarrier, PipelineState
from tvm.tirx.lang.tile_scheduler import ClusterPersistentScheduler2D

SM_COUNT = 148  # NVIDIA B200 GPU 上的 SM 数量
F16_SIZE = 2

def hgemm_v7(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K
    PIPE_DEPTH = 2
    WG_NUMBER = 2

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx = T.cta_id([SM_COUNT])
        wg_id = T.warpgroup_id([WG_NUMBER])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- 分配 ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, 1)
        ld2mma  = MBarrier(pool, 1)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, BLK_N), d_type, layout=D_layout)

        # --- Barrier 初始化 ---
        tma2mma.init(1)
        mma2tma.init(1)
        mma2ld.init(1)
        ld2mma.init(128)   # Warpgroup 0 的所有 128 个线程到达
        pool.commit()

        # --- TMEM 分配 + fence ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        # --- Tile 调度器 ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // BLK_M, num_n_tiles=N // BLK_N,
            l2_group_size=8, num_clusters=SM_COUNT)
        tile_scheduler.init(bx)
        m_st = T.meta_var(tile_scheduler.m_idx * BLK_M)
        n_st = T.meta_var(tile_scheduler.n_idx * BLK_N)

        # =============================================
        # Warpgroup 1: TMA Producer (warp 3) + MMA Consumer (warp 0)
        # =============================================
        if wg_id == 1:
            if warp_id == 3:
                # === TMA Producer ===
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset):
                    Tx.copy_async(Asmem[tma_ps.stage, :, :],
                                  A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=1,
                                  mbar=tma2mma.ptr_to([tma_ps.stage]))
                    Tx.copy_async(Bsmem[tma_ps.stage, :, :],
                                  B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=1,
                                  mbar=tma2mma.ptr_to([tma_ps.stage]))

                if T.filter(lane_id, T.ptx.elect_sync()):
                    while tile_scheduler.valid():
                        for k in range(K_TILES):
                            mma2tma.wait(tma_ps.stage, tma_ps.phase)
                            tma_load(k * BLK_K)
                            tma2mma.arrive(tma_ps.stage,
                                           (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id == 0:
                # === MMA Consumer ===
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if T.filter(lane_id, T.ptx.elect_sync()):
                    while tile_scheduler.valid():
                        # 等待上一个 tile 的 writeback 释放 TMEM
                        ld2mma.wait(ld_ps.stage, ld_ps.phase)
                        ld_ps.advance()

                        for k in range(K_TILES):
                            tma2mma.wait(mma_ps.stage, mma_ps.phase)
                            Tx.gemm_async(
                                tmem[:, :BLK_N],
                                Asmem[mma_ps.stage, :, :],
                                Bsmem[mma_ps.stage, :, :],
                                accum=(k != 0), dispatch="tcgen05", cta_group=1)
                            mma2tma.arrive(mma_ps.stage, cta_group=1, cta_mask=0)
                            mma_ps.advance()

                        # 通知 writeback 结果已就绪
                        mma2ld.arrive(0, cta_group=1, cta_mask=0)
                        tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0: Writeback
        # =============================================
        elif wg_id == 0:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((BLK_N,), d_type)

            while tile_scheduler.valid():
                # 等待 MMA 结果
                mma2ld.wait(wb_ps.stage, wb_ps.phase)
                wb_ps.advance()

                # 读取 TMEM -> 寄存器（warpgroup 作用域）
                reg = T.alloc_local((BLK_N,), acc_type)
                reg_wg = reg.view(128, BLK_N,
                    layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
                Tx.wg.copy_async(reg_wg[:], tmem[:, :BLK_N])
                T.ptx.tcgen05.wait.ld()

                # 通知 TMEM 已释放（所有 128 个线程到达）
                ld2mma.arrive(0, cta_id=0, pred=True)

                # 将 fp32 转换为 fp16
                Tx.cast(reg_f16[:], reg[:])

                # 写入 Dsmem + TMA store
                Tx.copy(Dsmem[warp_id * 32 + lane_id, :], reg_f16[:])
                T.ptx.fence.proxy_async("shared::cta")
                T.cuda.warpgroup_sync(10)
                if warp_id == 0:
                    if lane_id == 0:
                        Tx.copy_async(D[m_st:m_st+BLK_M, n_st:n_st+BLK_N],
                                      Dsmem[:, :], dispatch="tma")
                        T.ptx.cp_async.bulk.commit_group()
                        T.ptx.cp_async.bulk.wait_group(0)
                T.cuda.warpgroup_sync(10)

                tile_scheduler.next_tile()

        # --- 清理 ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

要运行这些 kernel 中的任意一个，复用我们在 Step 1（{ref}`chap_gemm_basics`）中展示过一次的编译/运行/检查流程：将 `hgemm_v1` 替换为 `hgemm_v7`、`hgemm_v8` 或 `hgemm_v9`，并选择一个问题规模如 `M=N=K=4096`。请注意，涉及 cluster 的步骤要求 `M` 和 `N` 是其 cluster tile（Step 8 为 `256×256`，Step 9 为 `512×256`）的倍数，因此很小的 `128×128` 规模不会产生任何 tile。每个步骤在新建的 Python 会话中编译，切换步骤前重启 kernel，因为 kernel 会复用内部名称，而编译器持有每会话的状态。每个步骤的时间在下面的 *End-to-End Result* 中汇总。

### Epilogue（Writeback）细节

Step 7 可以享有非常简单的 epilogue。由于只有 `BLK_N=128` 列，writeback warpgroup 一次就将整个 TMEM tile 读到寄存器，然后发起一次 TMA store。Step 8 和 9 将不会有这个便利，这正是它们需要引入分块的原因，但现在这个序列是：

1. 等待 MMA：`mma2ld.wait(phase)`。本教程的 Step 8 和 9 在这里额外加上了一个 `fence.after_thread_sync()` 作为保守的防护；MMA 完成 mbarrier 已经覆盖了排序要求，大多数 kernel（包括 CUTLASS）省略它，因此 Step 7 也省略了。
2. 读取 TMEM -> 寄存器（每线程 128 个 fp32，warpgroup 作用域，通过 `Tx.copy_async(reg_wg, tmem[:, :BLK_N])` 后跟 `T.ptx.tcgen05.wait.ld()`）。
3. 通知 MMA：`ld2mma.arrive(0, cta_id=0, pred=True)`（所有 128 个线程到达）；TMEM 现在可被下一个 tile 复用。两个 `arrive` 形参在涉及 cluster 的步骤中会重复出现：`cta_id` 指定*哪个 CTA* 的 barrier 副本要通知（`0` = 本 CTA，即局部 barrier；在 Step 8 中协作 arrive 通过 `cta_mask` 指向 CTA-0），`pred` 是一个逐线程的谓词，决定该线程是否实际到达（这里为 `True`，因此每个 writeback 线程都计入到达总数）。
4. 在寄存器中将 fp32 转换为 fp16。
5. 将寄存器写入 Dsmem，然后用 `fence.proxy_async("shared::cta") + warpgroup_sync(10)` 刷出。
6. 通过 `cp_async.bulk.commit_group() + wait_group(0)` 执行 TMA store 将 Dsmem 写入 GMEM。

Step 8（`BLK_N=256`）和 Step 9（每 consumer `MMA_N=256`）无法保持这种一次性形式，原因是寄存器压力。每线程读取 256 个 fp32 值意味着 256×4=1024 字节必须同时存活在每线程的寄存器中，这有可能溢出到 local memory，而且在之上还迫使更大容量的 Dsmem 缓冲区。因此这些步骤将 writeback 拆成 `EPI_N` 列的块（`EPI_N=64`）：每次迭代只保持 `EPI_N` 个 fp32 寄存器存活，并发出相应更小的 TMA store，以多几条 store 指令换取舒适的寄存器预算。

**实现说明。**

- **持久化 kernel**：`bx = T.cta_id([SM_COUNT])` --- 每个 SM 一个 CTA，循环处理 tile

- **L2 友好的调度**：`ClusterPersistentScheduler2D` 为缓存局部性优化 tile 顺序

- 这种模式——warp specialization 加上软件流水线——在高性能 GEMM kernel（包括 CUTLASS 风格的设计）中很常见。

### When Step 7 Misbehaves

Step 7 是第一个 TMA load、`tcgen05` MMA 与 writeback 同时并发的 GEMM kernel。同样的失败模式会出现在 Step 8 和 9 中：barrier 计数不匹配、角色守卫放错位置、缺少 fence、或在 TMA store 尚未排空前就复用了 staging 缓冲区。这些场景的调试检查清单汇总在 {ref}`chap_warp_spec_debug`。

**Pipeline 深度调优。** Step 7 kernel 运行于 `PIPE_DEPTH=2`，即最小值。将其推到 4 或 6 可以让 TMA producer 进一步领先于 MMA consumer，隐藏更多内存延迟，但代价是占用更多 SMEM，而 SMEM 是有限的。B200 每个 SM 提供 228 KB（见 {ref}`chap_background` 中的 *Numbers to Keep in Mind*）。在 `BLK_M=BLK_N=128, BLK_K=64, fp16` 配置下，每个 pipeline stage 需要 `(128*64 + 128*64) * 2 = 32 KB` 给 A 和 B 加在一起，加上 `Dsmem` writeback staging 缓冲区又添加 32 KB。这使得 `PIPE_DEPTH=4` 大约为 160 KB，`PIPE_DEPTH=6` 大约为 224 KB，已经逼近预算上限。要再往深处走，就必须重新考虑 writeback staging 策略。

---

Warp specialization 让一个 CTA 的线程协同工作。下一步将这种协作范围扩大到 CTA 本身的边界之外，将两个 CTA 投入到一个更大的 tile 上。


(chap_cta_cluster)=
## Step 8: 2-CTA Cluster

Step 7 让引擎得以重叠，但每个 CTA 仍然在孤立地计算自己的 128×128 tile，重新加载邻居无法借用的 operand。Step 8 打破了这种孤立。两个 CTA 加入一个 cluster，获得了访问彼此 shared memory 的能力，因此一次协作 `tcgen05` MMA 产生一个跨越两个 CTA 的 256×256 tile，一次 B 的加载现在可以喂给两倍于之前的 MMA 工作。与之前一样，M=N=K=4096。

> **本步改变的内容：Scope + Layout + Dispatch**
> - Scope：协作范围现在横跨一个 cluster 中的两个 CTA，而非一个。
> - Layout：operand tile 被分割到两个 CTA 的 SMEM 中；CTA 0 拥有共享的 completion barrier（`remote_view`）。
> - Dispatch：MMA 获得 `cta_group` / `cta_mask`，使 `tcgen05` 作为 2-CTA 协作操作运行。

**要点。**

- CTA cluster：多个 CTA 在更大的 tile 上协作

- 通过 `map_shared_rank` 实现跨 CTA 的 SMEM 访问

- `cta_group=2` 用于在 256x256 cluster tile 上的协作 MMA

- 使用 `cta_mask` 进行跨 CTA 的 barrier 信号传递


### Cluster Tile 形状

整个优化依赖于一个硬件能力：当 `cta_group=2` 时，MMA 被允许读取*两个* CTA 所暂存的 operand tile，而不仅仅局限于它所在的 CTA。每个 CTA 加载一个 stored B 的 128 行切片，经过转置后变成 128 个逻辑输出列，协作 MMA 将两个切片拼接回一个 operand。下图追踪了两个 CTA 的 A 和 B 切片如何组合成一个 256×256 的 cluster tile：

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/cta_cluster.html" title="一个 2-CTA cluster：通过跨 CTA SMEM 读取实现协作 MMA" loading="lazy"
        style="width:100%; min-width:720px; height:580px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：每个 CTA 拥有一个 A 行切片和一个 stored-B 行切片，然后跨 cluster（DSMEM）读取另一个 CTA 的 stored-B 切片。经过 `B.T` 后，两个 stored-B 切片覆盖了完整的输出列范围，因此这对 CTA 产生一个 256×256 的输出 tile。*

**为什么 A 和 B 在 cluster 中被拆分**：要理解 256×256 tile 如何被分区，请回顾本教程将 GEMM 存储为 `D = A @ B.T`，其中 stored B 的形状为 `N x K`。当 cluster 中有两个 CTA 时，拆分可以干净地得出：

- **A 被垂直拆分**：CTA-0 持有 A0（第 0-127 行），CTA-1 持有 A1（第 128-255 行）。堆叠起来：`[A0; A1]`（256 行）。
- **Stored B 按行拆分**：CTA-0 加载 B 的第 0-127 行，CTA-1 加载 B 的第 128-255 行。由于运算使用 `B.T`，这两个 stored 行切片成为逻辑右操作数的两个 128 列切片。
- 当 `cta_group=2` 时，MMA 硬件通过跨 CTA 的 shared memory 访问，从**两个** CTA 的 SMEM 中读取 B，因此它看到完整的逻辑输出列范围。
- 结果：两个 CTA 在一个 256x256 输出 tile 上协作。每个 CTA 写入该 tile 的 128x256 行条带。

值得停下来理解为什么这是真正的收益，而不只是工作的重新分配。每个 CTA 仍然只加载 128×K 的 A 和 128×K 的 B，因此整个 cluster 暂存的数据大约相当于一个 CTA 的 operand 的两倍，但它产出了一个 256×256 的 tile，其输出 FLOP 约为 128×128 tile 的 4 倍。因此 MMA 每暂存操作数字节所做的工作大约翻倍，因为通过协作 MMA，每个 CTA 的 B 切片被另一个 CTA 的 A 切片所复用。换句话说，算术强度大约翻倍，而这正是仍然偏向内存受限的 kernel 所需要的杠杆：End-to-End 表中约 2.2× 的加速正是来自将相同的字节喂给更多的计算。

### Tile 地址计算

既然 cluster 是工作单元，tile 调度器也必须以 cluster tile 为单位进行计数。它返回的每个 `(m_idx, n_idx)` 命名一个完整的 256×256 区域，cluster 内的两个 CTA 在该区域之间进行分拆。将 cluster 坐标转换为每个 CTA 实际加载的切片如下所示：

```python
m_st = (m_idx * CTA_GROUP + cbx) * BLK_M
n_st = (n_idx * CTA_GROUP + cbx) * BLK_N
```

两个 CTA 在*同一个* 256×256 cluster tile 上工作，而单个坐标 `cbx`（CTA 在 cluster 内部的位置，0 或 1）决定了该 CTA 在两条轴上的贡献。`m_st` 选择该 CTA 拥有的输出行条带，`n_st` 选择它供给协作 MMA 的 stored-B 切片，后续的 writeback 发出 256 列输出范围的两个 128 列半部。还要注意 `num_m_tiles = M // 256` 和 `num_n_tiles = N // 256` 计数的是 cluster tile，而不是单个 CTA tile。

乍一看 `cbx` 同时出现在 `m_st` 和 `n_st` 中，仿佛行偏移莫名其妙地泄露到了列中，但两个用法都是正确的，值得解开其中原因。在 writeback 路径上，`cbx` 只属于 M 轴：每个 CTA 拥有不同的 128 行条带（`m_st = (m_idx * CTA_GROUP + cbx) * BLK_M`，因此 CTA-0 写入第 `m_idx*256 .. +128` 行，CTA-1 写入接下来的 128 行），然而两个 CTA 都写入 cluster tile 的*全部* 256 个输出列。这恰恰是为什么 store 的列来自 cluster 的 `n_idx`（`n_st_epi = n_idx * 256 + no * 128`，完全没有 `cbx`）而不是来自每 CTA 的 `n_st`。`n_st` 之所以带有 `cbx`，是因为每个 CTA 向 MMA 加载不同的 stored-B 行切片：在那里，`cbx` 是一个*加载*偏移，而不是 CTA 的输出列偏移。

### 从 Step 7 的代码变化

Step 7 的 diff 有六处编辑，每处编码了我们刚才描述的 cluster 契约的某一部分：

```python
# 1. Cluster 启动
cbx, cby = T.cta_id_in_cluster([CTA_GROUP, 1])   # cbx = CTA 在 cluster 中的索引 (0 或 1)

# 2. 协作 MMA（原先为 cta_group=1）
Tx.gemm_async(..., cta_group=2)

# 3. 跨 CTA 的 shared memory 访问
B_remote = T.ptx.map_shared_rank(Bsmem, cta_id=1)

# 4. 跨 CTA barrier
tma2mma_cta0 = T.decl_buffer(
    [CTA_GROUP], "uint64",
    data=T.ptx.map_shared_rank(tma2mma.ptr_to([0]), 0),
    scope="shared"
)

# 5. mma2tma / mma2ld 的 arrive 从 cta_mask=0（单 CTA，Step 7）
#    变为 cta_mask=3（通知 cluster 中的两个 CTA）
mma2tma.arrive(mma_ps.stage, cta_group=CTA_GROUP, cta_mask=3)
mma2ld.arrive(0, cta_group=CTA_GROUP, cta_mask=3)

# 6. 末尾用 cluster sync 替换 cta_sync
T.cuda.cluster_sync()
```


### Cluster 作用域的改动

那六处编辑都源自同一个转变：协作范围现在是 cluster 而不是单个 CTA。下面的要点具体说明了这种扩大在实践中的含义：每个 CTA 如何找到自己的位置、cluster 在谁的 barrier 上协调、以及哪个 CTA 实际发出协作 MMA。

- **Cluster CTA ID**：`cbx` 告诉每个 CTA 它在 cluster 中的位置（0 或 1）。CTA-0 处理 A 第 0-127 行，CTA-1 处理第 128-255 行。

- **远程 barrier 视图**：在 cluster 中，每个 CTA 有自己的 SMEM 和自己的 barrier，这引出一个明显的问题：如果 CTA-1 需要等待 CTA-0 产生的某个条件，它实际上操作谁的 barrier？答案是将 CTA-0 的 barrier 指定为唯一的协调点，让 cluster 中的任何 CTA 都能访问它们。`map_shared_rank(tma2mma.ptr_to([0]), 0)` 返回一个指向 CTA-0 barrier 的 cluster 级指针，TIRx 封装为 `tma2mma.remote_view(0)`，此后每次 arrive 和 wait 都指向 CTA-0 的副本。

- **仅从 CTA-0 发起 MMA**：很容易将 `cta_group=2` 理解为两个引擎并行发射，但事实并非如此。CTA-0 只发出一个 `tcgen05.mma`，硬件随后驱动一个*单一的协作* MMA，跨越两个 CTA，从两个 SM 的 SMEM 中读取 operand，并将累加器写入两个 SM 的 TMEM。CTA-1 不发任何 MMA。（每个 SM 只有一个 `tcgen05` 引擎，因此 `cta_group=2` 是一个跨 SM 的 MMA，而不是两个引擎并排运行。）这就是代码用 `if cbx == 0:` 保护 MMA 的原因。

- **Multicast arrive**：`tcgen05.commit(..., cta_group=2, cta_mask=3)` 仅由 CTA-0 发出，但向两个 CTA 的 barrier 发信号。`cta_mask=3`（二进制 `11`）意味着 CTA-0 和 CTA-1 都被覆盖。

- **ld2mma init 计数**：`init(128 * CTA_GROUP)` --- 两个 CTA 的 writeback warpgroup（各 128 个线程）都到达。


**实现。**

```python
def hgemm_v8(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    CTA_GROUP = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_M, MMA_N = 256, 256
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    WG_NUMBER = 2
    F16_SIZE = 2  # fp16

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, 128))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx = T.cta_id([SM_COUNT])
        cbx, cby = T.cta_id_in_cluster([CTA_GROUP, 1])
        wg_id = T.warpgroup_id([WG_NUMBER])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- 分配 ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, 1)
        ld2mma  = MBarrier(pool, 1)
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((BLK_M, 128), d_type, layout=D_layout)

        # --- Barrier 初始化 ---
        tma2mma.init(1)
        mma2tma.init(1)
        mma2ld.init(1)
        ld2mma.init(128 * CTA_GROUP)  # 两个 CTA 的 writeback 线程
        pool.commit()

        # --- TMEM 分配（协作） ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=CTA_GROUP)
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        # --- Tile 调度器（cluster tile） ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // 256, num_n_tiles=N // 256,
            l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP)
        tile_scheduler.init(bx // CTA_GROUP)
        m_idx = T.meta_var(tile_scheduler.m_idx)
        n_idx = T.meta_var(tile_scheduler.n_idx)
        m_st = T.meta_var((m_idx * CTA_GROUP + cbx) * BLK_M)
        n_st = T.meta_var((n_idx * CTA_GROUP + cbx) * BLK_N)

        # --- 跨 CTA barrier 视图 ---
        tma2mma_cta0 = tma2mma.remote_view(0)

        # =============================================
        # Warpgroup 1: TMA Producer (warp 3) + MMA Consumer (warp 0)
        # =============================================
        if wg_id == 1:
            if warp_id == 3:
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset):
                    Tx.copy_async(Asmem[tma_ps.stage, :, :],
                                  A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=CTA_GROUP,
                                  mbar=tma2mma_cta0.ptr_to([tma_ps.stage]))
                    Tx.copy_async(Bsmem[tma_ps.stage, :, :],
                                  B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=CTA_GROUP,
                                  mbar=tma2mma_cta0.ptr_to([tma_ps.stage]))

                if T.filter(lane_id, T.ptx.elect_sync()):
                    while tile_scheduler.valid():
                        for k in range(K_TILES):
                            mma2tma.wait(tma_ps.stage, tma_ps.phase)
                            tma_load(k * BLK_K)
                            if cbx == 0:
                                tma2mma_cta0.arrive(tma_ps.stage,
                                    CTA_GROUP * (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id == 0:
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if cbx == 0:
                    if T.filter(lane_id, T.ptx.elect_sync()):
                        while tile_scheduler.valid():
                            ld2mma.wait(ld_ps.stage, ld_ps.phase)
                            ld_ps.advance()

                            for k in range(K_TILES):
                                tma2mma.wait(mma_ps.stage, mma_ps.phase)
                                Tx.gemm_async(
                                    tmem[:, :MMA_N],
                                    Asmem[mma_ps.stage, :, :],
                                    Bsmem[mma_ps.stage, :, :],
                                    accum=(k != 0), dispatch="tcgen05", cta_group=CTA_GROUP)
                                mma2tma.arrive(mma_ps.stage, cta_group=CTA_GROUP, cta_mask=3)
                                mma_ps.advance()

                            mma2ld.arrive(0, cta_group=CTA_GROUP, cta_mask=3)
                            tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0: Writeback（256 列，分 2 个 128 列块处理）
        # =============================================
        elif wg_id == 0:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((128,), d_type)

            while tile_scheduler.valid():
                mma2ld.wait(wb_ps.stage, wb_ps.phase)
                wb_ps.advance()
                T.ptx.tcgen05.fence.after_thread_sync()

                for no in T.unroll(2):  # 2 个 128 列块 = 总共 256
                    reg = T.alloc_local((128,), acc_type)
                    reg_wg = reg.view(128, 128,
                        layout=TileLayout(S[(128, 128) : (1@tid_in_wg, 1)]))
                    Tx.wg.copy_async(reg_wg[:], tmem[:, no * 128:(no + 1) * 128])
                    T.ptx.tcgen05.wait.ld()
                    Tx.cast(reg_f16[:], reg[:])
                    Tx.copy(Dsmem[warp_id * 32 + lane_id, :], reg_f16[:])
                    T.ptx.fence.proxy_async("shared::cta")
                    T.cuda.warpgroup_sync(10)
                    if warp_id == 0:
                        if lane_id == 0:
                            n_st_epi = T.meta_var(n_idx * 256 + no * 128)
                            Tx.copy_async(D[m_st:m_st+BLK_M, n_st_epi:n_st_epi+128],
                                          Dsmem[:, :], dispatch="tma")
                            T.ptx.cp_async.bulk.commit_group()
                            T.ptx.cp_async.bulk.wait_group(0)
                    T.cuda.warpgroup_sync(10)

                ld2mma.arrive(0, cta_id=0, pred=True)
                tile_scheduler.next_tile()

        # --- 清理 ---
        T.cuda.cluster_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=CTA_GROUP)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=CTA_GROUP)

    return kernel
```

**2 个 CTA 带来的变化。**

- `CTA_GROUP = 2`，`MMA_N = BLK_N * CTA_GROUP = 256`

- `ld2mma.init(128 * CTA_GROUP)` --- 两个 CTA 的 writeback WG 都到达

- TMA arrive 字节计数包括两个 CTA：`CTA_GROUP * (BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE`

- `tcgen05.alloc` 和 `tcgen05.dealloc` 必须使用 `cta_group=2`

- Writeback 将 256 个输出列拆成两个 128 列块——一次性读取所有 256 个 TMEM 列会超出寄存器容量。Step 9 将块进一步缩小为 `EPI_N=64`

- 末尾用 `cluster_sync()` 替换 `cta_sync()`（确保所有 CTA 在 TMEM 释放前完成）

所有这些额外算术强度直接体现在墙上时钟上：Step 8 在 4096³ 下达到 **0.104 ms**，约为同规模下 70 ms 的 Step-1 算法的 676 倍（见 End-to-End 表）。kernel 现在趋向于 compute-bound，这正是设置 Step 9 的契机——在 Step 9 中加入第二个 MMA consumer，让更多的 Tensor Core 工作同时进行。

如果 Step 8 比 Step 7 *更慢*，问题几乎总是某个新的 cluster 契约细节写错了。三件事值得首先检查：TMA arrive 字节计数是否为 `CTA_GROUP * (BLK_M*BLK_K + BLK_N*BLK_K) * F16_SIZE`；调度器维度对于 256×256 cluster tile 是否为 `num_m_tiles=M//256, num_n_tiles=N//256`；以及 writeback 是否发出两次 TMA store，每个 128 列块一次，且每次在 Dsmem 复用之前都已排空。

---

Cluster 提高了*跨 CTA* 的复用。最后一步转向内部，提高*每个 CTA 内部*的计算密度，为 producer 增加一个 MMA consumer 来喂饱。


(chap_multi_consumer)=
## Step 9: Multi-Consumer Warp Specialization

到 Step 8 为止，MMA 确实繁忙了，但单个 consumer warp 只能以一定速度处理一个 staged B tile，而这个 B tile 就一直留在 SMEM 里，谁愿意读都能读。最终的优化利用了这一点：它添加第二个 MMA consumer，将*不同的* A 块与*同一个* B tile 相乘。每个 CTA 的计算密度翻倍，cluster 输出从 256×256 增长到 512×256。与之前一样，M=N=K=4096。

> **本步改变的内容：Scope + Layout**
> - Scope：一个 MMA consumer 变为两个，由 `warp_id` 选择。
> - Layout：一个 staged B tile 被两个 consumer 复用；A 增加了一个 consumer 维度。
> - Dispatch：不变。

**要点。**

- 多个 MMA warp（consumer）用于更高吞吐量

- 多个 writeback warpgroup，各自拥有独立的 barrier 槽

- 本教程中最优化的 GEMM 变体所使用的结构


### 多 Consumer 结构

加入第二个 consumer 意味着 kernel 现在有更多不同的角色需要布局：两个 MMA warp 而非一个，以及匹配的第二个 writeback warpgroup 来排空额外的累加器。当 `NUM_CONSUMER=2` 且 `WG_NUMBER=3` 时，kernel 横跨三个 warpgroup（角色表中缩写为 WG）：

| Warpgroup | Warp | 角色 |
|-----------|------|------|
| **WG 2** | warp 0 | MMA consumer 0：`Asmem[..., 0] x B` -> TMEM 列 `[0:256]` |
| **WG 2** | warp 1 | MMA consumer 1：`Asmem[..., 1] x B` -> TMEM 列 `[256:512]` |
| **WG 2** | warp 3 | TMA producer：每 stage 加载 2 个 A 块 + 1 个 B 块 |
| **WG 0** | all | Consumer 0 的 writeback：读取 TMEM `[0:256]` |
| **WG 1** | all | Consumer 1 的 writeback：读取 TMEM `[256:512]` |

整个安排依赖于一个不对称性。每个 consumer 将自己的 A 块与*同一个* staged B tile 相乘，因此一次 B 加载现在喂给 2 倍于之前的 MMA 工作，B 每个有用 FLOP 的加载成本实际上减半。我们共享 B 而不是 A 的原因是，两个 consumer 覆盖不同的 M 行条带：它们的 A 块是真正不同的数据，而 B 对两者是相同的。练习 3 要求你确信这是唯一可行的共享方式。

### 从 Step 8 的改动

具体来说，支持第二个 consumer 会触及 kernel 中的少数几个地方，而每个改动都回溯到同一个事实：现在每 stage 有两个 A 块和两个 TMEM 范围需要供给和排空，而 B 保持共享。下面的编辑暂存了一个额外的 A 块，给每个 consumer 分配自己的 barrier 槽，并调整了更高 512×256 cluster tile 的 tile 地址。

- `Asmem = pool.alloc((PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K), ...)` --- 每 stage 2 个 A 块，每个 consumer 一个

- TMA 同时加载 `Asmem[stage, 0]` 和 `Asmem[stage, 1]`，TMA arrive 字节现在为 `CTA_GROUP * (NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE`（额外的 A 块）

- MMA warp `warp_id` 选择 A 块和 TMEM 范围

- `mma2tma.init(NUM_CONSUMER)` --- 两个 consumer 每 stage 都会通知 TMA

- `mma2ld` 和 `ld2mma` 具有 `depth=NUM_CONSUMER` --- 每个 consumer 使用自己的 barrier 槽（MMA 侧为 `warp_id`，writeback 侧为 `wg_id`）

- Tile 地址：`m_st = (m_idx * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M` --- M 方向包含了额外的 `NUM_CONSUMER` 因子，因为每个 cluster tile 现在在 M 方向上跨越 `NUM_CONSUMER` 个 consumer。Tile 调度器使用 `num_m_tiles = M // 256 // NUM_CONSUMER`（cluster tile 为 512x256）

- Writeback 使用分块的 `EPI_N`，使每次迭代在寄存器中保持更少的 TMEM 回读值存活


**实现。**

```python
def hgemm_v9(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    CTA_GROUP = 2
    NUM_CONSUMER = 2
    BLK_M, BLK_N, BLK_K = 128, 128, 64
    MMA_N = BLK_N * CTA_GROUP   # 256
    K_TILES = K // BLK_K
    PIPE_DEPTH = 4
    EPI_N = 64
    WG_NUMBER = 3
    F16_SIZE = 2  # fp16

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (PIPE_DEPTH, BLK_N, BLK_K))
    D_layout = tma_shared_layout(d_type, SwizzleMode.SWIZZLE_128B_ATOM,
                                 (NUM_CONSUMER, BLK_M, EPI_N))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx = T.cta_id([SM_COUNT])
        cbx, cby = T.cta_id_in_cluster([CTA_GROUP, 1])
        wg_id = T.warpgroup_id([WG_NUMBER])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        # --- 分配 ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        tma2mma = TMABar(pool, PIPE_DEPTH)
        mma2tma = TCGen05Bar(pool, PIPE_DEPTH)
        mma2ld  = TCGen05Bar(pool, NUM_CONSUMER)   # depth=2，每个 consumer 一个槽
        ld2mma  = MBarrier(pool, NUM_CONSUMER)     # depth=2，每个 consumer 一个槽
        pool.move_base_to(1024)
        Asmem = pool.alloc((PIPE_DEPTH, NUM_CONSUMER, BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((PIPE_DEPTH, BLK_N, BLK_K), b_type, layout=B_layout)
        Dsmem = pool.alloc((NUM_CONSUMER, BLK_M, EPI_N), d_type, layout=D_layout)

        # --- Barrier 初始化 ---
        tma2mma.init(1)
        mma2tma.init(NUM_CONSUMER)  # 每个 stage 期望 2 次到达
        mma2ld.init(1)              # 每个槽期望 1 次到达
        ld2mma.init(128 * CTA_GROUP)  # 两个 CTA 的 writeback 线程
        pool.commit()

        # --- TMEM 分配（协作） ---
        if wg_id == 0:
            if warp_id == 0:
                T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=CTA_GROUP)
        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
            (128, 512), acc_type, scope="tmem", allocated_addr=tmem_addr[0],
            layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        # --- Tile 调度器（512x256 cluster tile） ---
        tile_scheduler = ClusterPersistentScheduler2D(
            "ts", num_m_tiles=M // 256 // NUM_CONSUMER, num_n_tiles=N // 256,
            l2_group_size=8, num_clusters=SM_COUNT // CTA_GROUP)
        tile_scheduler.init(bx // CTA_GROUP)
        m_idx = T.meta_var(tile_scheduler.m_idx)
        n_idx = T.meta_var(tile_scheduler.n_idx)
        m_st = T.meta_var((m_idx * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M)
        n_st = T.meta_var((n_idx * CTA_GROUP + cbx) * BLK_N)

        tma2mma_cta0 = tma2mma.remote_view(0)

        # =============================================
        # Warpgroup 2: TMA Producer (warp 3) + 2 个 MMA Consumer (warp 0, 1)
        # =============================================
        if wg_id == 2:
            if warp_id == 3:
                # === TMA Producer：每 stage 加载 2 个 A 块 + 1 个 B 块 ===
                tma_ps = PipelineState(PIPE_DEPTH, phase=1)

                @T.inline
                def tma_load(k_offset):
                    m_st_c1 = T.meta_var(m_st + CTA_GROUP * BLK_M)
                    Tx.copy_async(Asmem[tma_ps.stage, 0, :, :],
                                  A[m_st:m_st+BLK_M, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=CTA_GROUP,
                                  mbar=tma2mma_cta0.ptr_to([tma_ps.stage]))
                    Tx.copy_async(Asmem[tma_ps.stage, 1, :, :],
                                  A[m_st_c1:m_st_c1+BLK_M, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=CTA_GROUP,
                                  mbar=tma2mma_cta0.ptr_to([tma_ps.stage]))
                    Tx.copy_async(Bsmem[tma_ps.stage, :, :],
                                  B[n_st:n_st+BLK_N, k_offset:k_offset+BLK_K],
                                  dispatch="tma", cta_group=CTA_GROUP,
                                  mbar=tma2mma_cta0.ptr_to([tma_ps.stage]))

                if T.filter(lane_id, T.ptx.elect_sync()):
                    while tile_scheduler.valid():
                        for k in range(K_TILES):
                            mma2tma.wait(tma_ps.stage, tma_ps.phase)
                            tma_load(k * BLK_K)
                            if cbx == 0:
                                tma2mma_cta0.arrive(tma_ps.stage,
                                    CTA_GROUP * (NUM_CONSUMER * BLK_M * BLK_K + BLK_N * BLK_K) * F16_SIZE)
                            tma_ps.advance()
                        tile_scheduler.next_tile()

            elif warp_id < NUM_CONSUMER:
                # === MMA Consumer：warp_id 选择 A 块和 TMEM 范围 ===
                mma_ps = PipelineState(PIPE_DEPTH, phase=0)
                ld_ps = PipelineState(1, phase=1)

                if cbx == 0:
                    if T.filter(lane_id, T.ptx.elect_sync()):
                        while tile_scheduler.valid():
                            ld2mma.wait(warp_id, ld_ps.phase)
                            ld_ps.advance()

                            for k in range(K_TILES):
                                tma2mma.wait(mma_ps.stage, mma_ps.phase)
                                Tx.gemm_async(
                                    tmem[:, warp_id * MMA_N:warp_id * MMA_N + MMA_N],
                                    Asmem[mma_ps.stage, warp_id, :, :],
                                    Bsmem[mma_ps.stage, :, :],
                                    accum=(k != 0), dispatch="tcgen05", cta_group=CTA_GROUP)
                                mma2tma.arrive(mma_ps.stage, cta_group=CTA_GROUP, cta_mask=3)
                                mma_ps.advance()

                            mma2ld.arrive(warp_id, cta_group=CTA_GROUP, cta_mask=3)
                            tile_scheduler.next_tile()

        # =============================================
        # Warpgroup 0/1: Writeback（每个读取自己 consumer 的 TMEM 范围）
        # =============================================
        elif wg_id < NUM_CONSUMER:
            wb_ps = PipelineState(1, phase=0)
            reg_f16 = T.alloc_local((EPI_N,), d_type)

            while tile_scheduler.valid():
                mma2ld.wait(wg_id, wb_ps.phase)  # 等待本 consumer
                wb_ps.advance()
                T.ptx.tcgen05.fence.after_thread_sync()

                # 以 EPI_N=64 列块形式读取 TMEM（256 列需要 4 次迭代）
                for i in T.unroll(MMA_N // EPI_N):
                    reg = T.alloc_local((EPI_N,), acc_type)
                    reg_wg = reg.view(128, EPI_N,
                        layout=TileLayout(S[(128, EPI_N) : (1@tid_in_wg, 1)]))
                    col_st = T.meta_var(wg_id * MMA_N + i * EPI_N)
                    col_end = T.meta_var(wg_id * MMA_N + i * EPI_N + EPI_N)
                    Tx.wg.copy_async(reg_wg[:], tmem[:, col_st:col_end])
                    T.ptx.tcgen05.wait.ld()
                    Tx.cast(reg_f16[:], reg[:])
                    Tx.copy(Dsmem[wg_id, warp_id * 32 + lane_id, :], reg_f16[:])
                    T.ptx.fence.proxy_async("shared::cta")
                    T.cuda.warpgroup_sync(wg_id + 10)
                    if warp_id == 0:
                        if lane_id == 0:
                            m_st_epi = T.meta_var(
                                (m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx) * BLK_M)
                            n_st_epi = T.meta_var(n_idx * MMA_N + i * EPI_N)
                            Tx.copy_async(
                                D[m_st_epi:m_st_epi+BLK_M, n_st_epi:n_st_epi+EPI_N],
                                Dsmem[wg_id, :, :], dispatch="tma")
                            T.ptx.cp_async.bulk.commit_group()
                            T.ptx.cp_async.bulk.wait_group(0)
                    T.cuda.warpgroup_sync(wg_id + 10)

                ld2mma.arrive(wg_id, cta_id=0, pred=True)
                tile_scheduler.next_tile()

        # --- 清理 ---
        T.cuda.cluster_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=CTA_GROUP)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=CTA_GROUP)

    return kernel
```

**实现说明。**

- 在这个 Step 9 设计中，`mma2ld` 和 `ld2mma` 各自是具有 `depth=NUM_CONSUMER` 的单个共享对象，而不是分别的 per-consumer 对象。槽 0 连接 MMA warp 0 到 Warpgroup 0，槽 1 连接 MMA warp 1 到 Warpgroup 1；MMA 侧通过 `warp_id` 索引，writeback 侧通过 `wg_id` 索引。

## End-to-End 结果

下表报告了从朴素基线到 warp-specialized cluster kernel 之间的测量里程碑，以及 cuBLAS 参考值。参考数值基于 NVIDIA B200，M=N=K=4096，fp16，锁定频率，1000 次迭代计时的 benchmark：

| Step | 技术 | 时间 | 加速比 |
|------|------|------|--------|
| 1 | Sync load + MMA | 70 ms | 1× |
| 2 | K-loop 累加 | --- | 处理大于一个 tile 的 K |
| 3 | 空间分块 | 53.6 ms | ~1.3× |
| 4 | TMA 异步加载 | 0.49 ms | ~142× |
| 5 | Software pipeline | --- | 重叠 load + compute |
| 6 | 持久化 kernel | --- | L2 缓存局部性 |
| 7 | Warp specialization | 0.23 ms | ~309× |
| 8 | 2-CTA cluster | 0.104 ms | ~676× |
| 9 | Multi-consumer | 0.094 ms | ~744× |
| --- | cuBLAS（参考） | 0.094 ms | ~744× |

表中的每个时间，包括 70 ms 的 Step 1 基线，都是在相同的 M=N=K=4096 规模下测量的，这使得加速比链可以端到端地比较。有必要精确理解这 70 ms 到底是什么，因为它容易被误解。它*不是*来自 {ref}`chap_gemm_basics` 的单 tile Step-1 kernel 在 4096³ 下的运行结果；那个 kernel 永远只计算一个 128×128 tile，只在很小的规模下运行。这 70 ms 是一个朴素的完整规模基线，它采用相同的串行单 tile 方法并将其扩展到完整的 4096³ 问题。Step 1-3 在 {ref}`chap_gemm_basics` 中以小规模（128×128 和 256³）介绍，以保持第一次讲解的简洁；这里的 Step 1 和 Step 3 行是它们在全规模下的 benchmark 对照版本。其余标注 "---" 的行（Steps 2, 5, 6）标记了为展示结构但未单独计时的步骤。

请将这些数字视为单次 B200 在受控条件下的参考运行，而非排行榜排名。嵌入在每一步中的 `{.python .input}` benchmark 细胞是快速验证 benchmark：适合观察趋势，不适合声称峰值性能。

四项技术几乎贡献了全部增益：

1. **TMA 异步数据搬运**：硬件拷贝引擎替换软件拷贝（Step 1 → Step 4 约 142×）。正确理解这个 142× 很重要：它反映了从单一 128×128 tile kernel（grid 1×1）一路到带有 K-loop、空间分块和众多 CTA 的完整分块并行 kernel，*再加上* TMA；它并非 TMA 在隔离条件下的独立贡献。隔离 TMA 需要比较仅在拷贝机制上有所不同、但其他方面一致的两个全规模 kernel。
2. **软件流水线 + Warp Specialization**：通过为每个任务指定专用角色来重叠加载和计算（Step 4 → Step 7 约 2.2×）。
3. **CTA Cluster**：2-SM 协作 MMA 提高了跨 CTA 的 B tile 复用（此 benchmark 中 Step 7 → Step 8 约 2.2×）。
4. **Multi-Consumer**：两个 MMA warp 提供更高计算密度（Step 8 → Step 9 约 10%）。

将测量的里程碑点绘制成图，这四个贡献描绘了从同步分块 kernel 向 cuBLAS 参考值下降的轨迹。下图显示了选定的测量点：

![GEMM 优化之旅](../img/gemm_perf.png)

请注意，增益随着列表向下逐渐缩小，这有结构性的原因，而非努力程度减弱。早期的步骤针对*内存*瓶颈（TMA 替换软件拷贝、cluster 提高算术强度），而这正是 70 ms 中大部分时间实际花费的地方，因此这些步骤的回报最大。到 Step 8，kernel 已经接近 cuBLAS 的 ~10% 以内（0.104 vs 0.094 ms），接近了 *compute-bound*，意味着几乎没有剩余的内存停顿可以隐藏；Step 9 的 multi-consumer 重叠恢复了仅存的大部分。约 10% 的最终增益正是对计算天花板附近效果的预期：它是一个几乎已解决的问题的递减回报，而非一个薄弱优化的标志。

我们在本章中构建的所有内容（TMA load、`tcgen05` MMA、TMEM 回读以及 warp-specialized barrier）都将直接延续到下一章。Flash Attention 复用了所有这些内容，然后通过在两个 MMA 阶段之间嵌入一个 online-softmax 步骤而非简单地重复同一个阶段，提高了难度。


## 练习

1. 如果在 Step 7 中将 TMA 和 MMA 的 `PipelineState` 初始 `phase` 都设为 `0`，会发生什么？画出死锁场景。
2. 在 Step 8 的 `cta_group=2` 中，TMA arrive 字节计数为 `CTA_GROUP * (BLK_M*BLK_K + BLK_N*BLK_K) * F16_SIZE`。为什么当每个 CTA 加载自己的数据时还要乘以 `CTA_GROUP`？
3. 在 Step 9 中，每个 consumer 处理不同的 M 行但使用相同的 B tile。为什么共享 B（而非 A）是正确的选择？

**尝试与你的 agent 一起**：粘贴 Step 7 的 kernel，让它跟踪一个 K-tile 穿越四个 barrier（`tma2mma`、`mma2tma`、`mma2ld`、`ld2mma`）的过程。对于每个 barrier，询问谁在等待、谁到达、哪个 tile 变得可安全读取、以及哪个缓冲区随后变为可复用。