(chap_gemm_basics)=
# 构建分块 GEMM

:::{admonition} 概览
:class: overview

- 从 TIRx tile primitive 出发，从单个输出 tile 开始，构建一个正确的分块 GEMM。
- 第一步是单 tile GEMM，第二步加入 K-loop 累加，第三步通过空间分块扩展到完整矩阵。
- 正确性优先；性能是接下来两章的任务。
:::

GEMM 是整个这本书围绕的基础 workload。它位于线性层、attention projection 和卷积之下，占据了 GPU 最主要的时间，因此一个正确 GEMM 与一个快速 GEMM 之间的差别，就是让大部分芯片闲置与让芯片饱和之间的差别。

这一差距太大，无法一步跨越。一个饱和 kernel 会让你同时调试内存搬运、累加、分块和 Tensor Core 调度，且没有任何可信的东西可供对比。更安全的路径是从能产生正确结果的最小 kernel 开始，然后一次一项决策地逐步成长。

本章就编写那第一个正确的分块 GEMM。前面的章节在抽象层面介绍了 TIRx scope / layout / dispatch 模型；这里我们将它应用于一个真正的 kernel。我们从单个 128 x 128 输出 tile 开始，逐步扩展为一个能处理完整尺寸矩阵的 kernel，加入 K 维累加，然后通过空间分块跨越多个 CTA。

这是连续三个章节中的第一篇，它们完整走通单条 GEMM 优化路径。在这一章里我们构建一个正确的分块 kernel 并止步于此。下一章（{ref}`chap_gemm_async`）将 thread copy 替换为 TMA，并通过流水线技术重叠数据传输与计算，而 {ref}`chap_gemm_advanced` 则更进一步地引入 warp specialization 和 CTA cluster。每一章都建立在前一章基础上，因此各 kernel 逐步累积功能，而非从头再来。

最好将每一步理解为对一份包含三项合约的 edit：哪个 **scope** 执行操作、operand tile 使用哪种 **layout**、以及走哪条 **dispatch** 路径执行。多数步骤只有一项主要改动，因此我们用一个小的卡片来打开每一步，卡片中指明该改动，并指出为确保 reuse 安全所需的任何同步细节。Step 1 建立了基础，后续路径的所有 edit 都在此之上进行。

## GEMM

GEMM 是位于线性层、attention projection 和许多卷积实现之下的稠密矩阵乘法，这正是为什么一个快速的 GEMM kernel 几乎在任何地方都物有所值。本教程中的例子使用 $D = A B^{\top}$：

- $A$ 的形状为 $M \times K$。
- $B$ 的形状为 $N \times K$。
- $D$ 的形状为 $M \times N$。
- $D[m,n] = \sum_k A[m,k] \cdot B[n,k]$。

转置并非我们选择执行的额外操作；它是数据存储方式的自然结果。本例中保持 $B$ 为 $N$ 行长 $K$ 的布局，这通常是线性层 weight 的存储形式，因此沿 K 收缩自然就是读取 $B^{\top}$，无需任何重排。

在本教程中，我们以 TFLOPS 衡量的吞吐量来度量 kernel，统计每次乘加运算的两个浮点操作相对于 wall-clock 时间：

$$\text{TFLOPS} = \frac{2 \times M \times N \times K}{t_{\text{seconds}} \times 10^{12}}$$

### GEMM 数据通路

本教程中的每一项优化，归根结底都是关于数据存在于何处以及如何移动，因此在写任何代码之前值得先把这一点弄清楚。从根本上说，一个 Blackwell GEMM kernel 围绕两种活动组织：在内存之间移动 tile，以及对它们进行计算。下图中追踪了一个 tile 从输入到输出所经过的每一个内存：

![*Memory Data Flow*](../img/memory_dataflow.png)

上图展示的基线路径，是后面所有优化都 edit 但从不替换的。从左到右阅读：operand tile 先由 GMEM 搬至 SMEM；`tcgen05.mma` 随后消耗 SMEM 中的 operand 并将累加器写入 TMEM；最后 epilogue 把 TMEM 读回寄存器，再将结果存储到 GMEM。请牢记这条链路，因为后续的每一步改变的都是其中*某一段跳如何*发生，而从不改变这些跳本身。

## 优化路径

上述朴素的数据通路足以得到正确结果，但会让大多数硬件闲置。本教程的其余部分通过一次添加一项 Blackwell 特性来弥合这一差距，每个特性都通过一个 TIRx tile primitive 来表达。我们将依次访问这些特性：

- **TMA 异步搬运** 通过 Blackwell 的硬件拷贝路径移动 GMEM <-> SMEM tile，由 barrier 跟踪完成状态。
- **软件流水线** 使用多个 SMEM stage，使下一个 K tile 的数据搬运可以与当前 tile 上的 Tensor Core 计算重叠。
- **Persistent 调度** 保持一个固定的 CTA 池，每个 CTA 通过 tile scheduler 处理多个输出 tile，而不是每个 tile 启动一个 CTA。
- **Warp specialization** 将 producer、MMA consumer 和 writeback 角色划分为独立的 warpgroup。
- **CTA cluster** 让两个 CTA 协作处理一个更大的 Blackwell MMA tile。
- **多 consumer 执行** 使用多个 consumer warpgroup 同时计算 tile 的不同部分，提高计算密度。

---

(chap_single_tile)=
## Step 1：顺序单 Tile GEMM

最简单的 GEMM——仍然完整走通硬件路径——是计算单个输出 tile。这就是我们的起点。Step 1 计算一个 128 x 128 输出 tile，K = 64，小到无需任何循环，数据通路的每一段恰好出现一次。没有重复，我们可以在需要推理循环之前先单独审视每一跳。

> **此步骤建立的内容：baseline**
> - Scope：单个 warpgroup（128 线程）按顺序走完整条路径，一个 stage 接一个 stage。
> - Layout：A 和 B tile 位于 SMEM，累加器位于 TMEM，结果通过寄存器 stage 输出。
> - Dispatch：同步 `Tx.copy` 执行 load，`tcgen05` 执行 MMA。

### 单 Tile 数据流

确定了 baseline 合约后，下一步是确定一个 tile 遍历该合约的顺序。这第一个 kernel 恰好走一次核心 GEMM 数据通路，即与数据流图中相同的 GMEM -> SMEM -> TMEM -> registers -> GMEM 链路，没有环绕的循环。它分配工作内存、加载 operand、计算乘积、将结果写回，并在最后清理：

1. **Allocate**：SMEM（pool allocator）、TMEM（`tcgen05.alloc`）、mbarrier
2. **Load**：全部 128 线程协作将 A 和 B tile 从 GMEM 拷贝到 SMEM（同步 `Tx.copy`）
3. **Compute**：单个被选中的线程发出 `Tx.gemm_async` + `tcgen05.commit`；所有线程等待 mbarrier
4. **Writeback**：Warpgroup 读取 TMEM → 寄存器；每个线程将 fp32 cast 为 fp16 并写入 GMEM
5. **Deallocate**：释放 TMEM

### 第一个 Kernel 的四个片段

完整的 kernel 只有几十行，但分成几部分来理解更容易。我们将分四个片段来阅读（内存分配、同步 load、MMA dispatch 和 writeback），然后再把它们组装成一个完整的 kernel。沿途出现的 API 名称是第二部分（{ref}`chap_tirx_primer`、{ref}`chap_tirx_layout_api`）介绍的 TIRx tile-primitive 词汇。

**Memory allocation.** Kernel 首先为 operand 划分共享内存，以及一个用于 TMEM 地址的槽和一个 mbarrier：

```python
pool = T.SMEMPool()
tmem_addr = pool.alloc((1,), "uint32")           # TMEM 地址（4 字节）
mma_bar = pool.alloc((1,), "uint64", align=8)    # mbarrier（8 字节）
pool.move_base_to(1024)                           # 跳到偏移 1024
Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)  # 128×64 fp16
Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)  # 128×64 fp16
pool.commit()
```

这里有两个细节值得停下注意。`pool.move_base_to(1024)` 将 Asmem 和 Bsmem 推到偏移 1024 之后，把低地址留给上面的小元数据，使得大块 operand tile 落在整洁的边界上。而 `layout=A_layout` 请求 `tma_shared_layout` 提供一个经 swizzle 的 SMEM 布局，使得 TMA 和 `tcgen05.mma` 都能直接读取——这正是第二部分所描述的 layout-as-contract 义务的体现。

**Synchronous load.** 缓冲区就位后，operand 还需要到达 SMEM。在第一个版本中，我们让 CTA 自己的线程来完成拷贝：

```python
Tx.cta.copy(Asmem[:, :], A[:, :])
Tx.cta.copy(Bsmem[:, :], B[:, :])
T.cuda.cta_sync()
```

因为这里只有一个 tile（M=N=128, K=64），拷贝整个 A 和 B 就是全部的 load。`Tx.cta.copy(...)` 让 CTA 协作完成这个拷贝，每个线程负责自己的那部分数据。紧随其后的 `T.cuda.cta_sync()` 一箭双雕：它等待每个线程都完成，并发布它们的 shared-memory 写入，以便 MMA 之后读取 `Asmem` 和 `Bsmem` 时看到的是完整的 tile 而非半满的缓冲区。这个 thread-driven copy 也是我们将替换的第一个东西；下一章（{ref}`chap_gemm_async`）会把它换为 TMA。

**MMA dispatch.** operand 现在位于 SMEM 中，我们可以发出 MMA 指令了，由一个被选中的线程完成：

```python
if warp_id == 0:
    if T.ptx.elect_sync():
        Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                      accum=False, dispatch="tcgen05", cta_group=1)
        T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
```

两层嵌套的 guard 分两步缩小发射者的范围。外层 `if warp_id == 0` 只保留 warpgroup 的 warp 0，内层 `if T.ptx.elect_sync():` 则在该 warp 内选出单个活跃 lane。两者共同确保恰好有一个线程来运行 `Tx.gemm_async` 和 `tcgen05.commit`。

关于单一线程的含义有必要说清楚，因为自然的阅读方式会让人误解。单一线程发射*并不*意味着是单线程乘法。计算仍然是完整的 tile 级 MMA：硬件对 SMEM operand layout 和 TMEM accumulator layout 所描述的 tile 执行协作乘法。关键在于 `Tx.gemm_async` 是*一个 tile 操作*，而不是一条硬件指令。K = 64 的 tile 比硬件 MMA K-atom（`MMA_K = 16`）更宽，因此这一个 tile op 会被拆解为沿 K 步进的一小段原始 `tcgen05.mma` 指令序列，而 warpgroup 协作驱动其中的每一条。之所以只有一个线程发出 tile op，是因为每条底层的 `tcgen05.mma` 本身就是一个*单指令协作操作*：一次发射就驱动了 tile MMA 的那个 K-atom。如果全部 128 个线程都发出这个序列，同样的工作就会被启动 128 次。最后，`accum=False` 标志告诉 MMA 覆盖 TMEM 目标而非累加到其中，这正是我们想要的——因为没有先前的部分和需要扩展。

**Writeback.** 乘积现在位于 TMEM 中，但调用者希望它以 fp16 形式回到 GMEM。因此 epilogue 必须将结果通过寄存器降下来，并沿途做 cast：

```python
Dreg = T.alloc_local((BLK_N,), acc_type)        # 每线程 fp32 寄存器行
Dreg_f16 = T.alloc_local((BLK_N,), d_type)      # 同一行，cast 为 fp16
Dreg_wg = Dreg.view(128, BLK_N, layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
T.ptx.tcgen05.wait.ld()
Tx.cast(Dreg_f16[:], Dreg[:])
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])
```

MMA 在 TMEM 中留下了一个 128 x 128 的 fp32 累加器 tile。fp32 是刻意的：GEMM 沿 K 累加许多乘积，用更高精度保持运行和可以抑制本可能累积的舍入误差。但 `D` 是 fp16，因此这些值不能直接输出。它们先落到寄存器中，在那里被收窄到 fp16，然后才到达 GMEM。

两个寄存器缓冲扮演不同的角色。`Dreg` 是一个每线程 `BLK_N` 个元素的缓冲区，而 `Dreg_wg` 是这些相同寄存器的 warpgroup 级*视图*，使用选定的 layout：

```python
TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)])
```

这个 layout 将 tile 的第一维映射到 warpgroup 的线程：线程 0 拥有行 0，线程 1 拥有行 1，依此类推直到行 127。第二维留在每个线程自己的寄存器缓冲内，因此单个线程持有其一行上的所有列。warpgroup 有 128 个线程，tile 有 128 行，128 x 128 输出正好划分为每线程一行。

在该视图下读取累加器正是 `Tx.wg.copy_async(Dreg_wg, tmem)` 所做的，它被拆解为 Blackwell TMEM load 路径 `tcgen05.ld`。由于该 load 是异步的，`T.ptx.tcgen05.wait.ld()` 必须在任何线程触碰 `Dreg` 之前完成；否则线程将读取 load 尚未填充完毕的寄存器。

wait 返回后，每个线程私有的 `Dreg[:]` 持有其对应逻辑输出行的 fp32 值。该线程将这些值收窄为 fp16 存入 `Dreg_f16`，计算出它负责的全局行号：

```python
m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
```

然后写入 `D[m_thr, n_st:n_st + BLK_N]`。各行在四个 warp 间干净地划分：warp 0 写入行 0-31，warp 1 写入行 32-63，warp 2 写入行 64-95，warp 3 写入行 96-127。

### 完整 Kernel

现在我们把四个片段拼接回一个可运行的 kernel（M=N=128, K=64）。首先是 import：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

kernel 以与后续步骤相同的 `hgemm_vX(M, N, K)` 风格包装。Step 1 以 `M=N=128, K=64` 运行，因此 launch 恰好包含一个输出 tile：

```python
def hgemm_v1(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    # MMA_M/MMA_N/MMA_K 记录底层硬件 MMA tile；它们并不
    # 传给 gemm_async（后者从 operand 和 accumulator tile 推导 MMA 形状），
    # 因此后续步骤将其省略。
    MMA_M, MMA_N, MMA_K = 128, 128, 16

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # Step 1 是单 tile kernel：M = BLK_M 且 N = BLK_N，所以 grid
        # 是 1x1。从 1x1 grid 开始使每 CTA 的 tile 偏移
        # (m_st, n_st) 为零，简化处理；Step 3+ 将其推广到更大的 M / N。
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])      # 单个 warpgroup，所以 wg_id 始终为 0（下面未使用）
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])
    
        # --- SMEM 分配 ---
        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()
    
        # --- Barrier + TMEM 初始化（仅 warp 0） ---
        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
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
        phase_mma: T.int32 = 0
    
        # --- Load：所有线程协作拷贝 global -> shared（同步）。
        # 当 M=BLK_M 且 N=BLK_N 时，以下切片覆盖整个矩阵；
        # 保留切片形式以便最小化与 Step 3（多 tile）的 diff。
        Tx.cta.copy(Asmem[:, :], A[m_st:m_st + BLK_M, :])
        Tx.cta.copy(Bsmem[:, :], B[n_st:n_st + BLK_N, :])
        T.cuda.cta_sync()
    
        # --- Compute：单个被选中的线程发出 MMA ---
        if warp_id == 0:
            if T.ptx.elect_sync():
                Tx.gemm_async(
                    tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                    accum=False, dispatch="tcgen05", cta_group=1
                )
                T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
    
        T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
    
        # --- Writeback：TMEM -> RF -> GMEM ---
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))
        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()
        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])
    
        # --- 释放 TMEM ---
        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

后续的每一个 GEMM step 都以相同方式进行编译、运行和自检，因此我们在此完整展示一次这个脚手架，之后只展示 kernel 本身。要运行后续 step，只需将其 `hgemm_vX` 及相应的 problem size 替换到下面即可。有一点值得记住：每个 step 应在新的 Python 会话中编译，再运行下一个前需重启，因为示例复用内部名称，而编译器持有每会话状态。

```python
import torch

target = tvm.target.Target("cuda")
device = torch.device('cuda')  # gpu(0)

M, N, K = 128, 128, 64
kernel = hgemm_v1(M, N, K)
with target:
    ex = tvm.compile(tvm.IRModule({"main": kernel}), target=target, tir_pipeline="tirx")

torch.cuda.empty_cache()
torch.cuda.synchronize()
A_tensor = torch.randn(M, K, dtype=torch.float16, device=device)
B_tensor = torch.randn(N, K, dtype=torch.float16, device=device)
D_tensor = torch.zeros(M, N, dtype=torch.float16, device=device)

# ex.mod(...) 直接接收 torch tensor，每章使用相同的调用形式。
ex.mod(A_tensor, B_tensor, D_tensor)

D_ref = (A_tensor.float() @ B_tensor.float().T).half()
max_err = float((D_tensor - D_ref).abs().max())
print(f"Max error vs torch reference: {max_err:.6f}")
# 相对容差，与 warp-specialization 和 Flash Attention 的 cell 一致：
# 输出规模随 K 增长，因此固定的绝对限值在较大 K 时会失效。
torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)
print("PASS")

# 可选：对较大 kernel 的计时。
ITERS = 10
for _ in range(3):
    ex.mod(A_tensor, B_tensor, D_tensor)
torch.cuda.synchronize()
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    ex.mod(A_tensor, B_tensor, D_tensor)
end.record()
torch.cuda.synchronize()
ms = start.elapsed_time(end) / ITERS
tflops = 2 * M * N * K / ms / 1e9
print(f"Performance: {ms:.3f} ms, {tflops:.1f} TFLOPS")
```

Step 1 到 Step 3 刻意在较小的尺寸下运行（此处 128×128，Step 3 为 256³），以保持这些入门 walkthrough 简单易读。{ref}`chap_gemm_advanced` 末尾的跨 Step *端到端结果* 表格则采用相反的方式：它在单一 M=N=K=4096 尺寸下测量包括 Step 1 算法在内的每一步，使各加速比可以直接比较。

### 单 Tile Kernel 的局限

这个 kernel 是正确的——这正是 Step 1 的全部目的——但它只在非常狭窄的设定下正确。有四个局限性是刻意留下来的，后续的优化路径将逐个解除它们：

- 它只处理单个 K tile，因此无法在大的 K 上做 contraction。
- 它只处理单个输出 tile，因此 M 和 N 被固定在 128。
- 它使用同步的 GMEM -> SMEM 拷贝而非 TMA。
- 它没有将数据搬运与计算重叠，因此两者从不同时运行。

---

(chap_k_loop)=
## Step 2：K-Loop 累加

第一个需要解除的限制是最小的。Step 1 只处理单个宽度为 64 的 K tile，而实际矩阵在该维度上的 contraction 远不止如此。在 Step 2 中，我们保持单个输出 tile，但允许 K 跨越多个 64 宽的 chunk。

思路很直接：每 chunk 重复一次 load -> MMA -> wait 序列，并让每个 MMA 累加到同一个 TMEM slot 中。真正的工作，结果证明，在同步上。跨迭代重用单个 mbarrier 引入了本章的第一个真正的正确性隐患。如果代码跟踪了错误的 phase，一个 wait 可能在其 MMA *实际完成之前*就返回，悄无声息地破坏结果。下面的机制展示了这如何出错，以及如何避免。

> **此步骤的改动：Layout reuse**
> - Scope：不变，仍然是单个 warpgroup。
> - Layout/reuse：同一对 SMEM tile 和同一个 TMEM accumulator slot 在 K-loop 中重复使用。没有分配新的存储；operand tile 流经一对固定的缓冲区，累加器状态驻留在同一个 TMEM slot 中。
> - Synchronization：重用的 MMA barrier 必须在每个 K chunk 上推进到正确的 phase，否则后面的 wait 可能观察到前面的完成。
> - Dispatch：不变。

### K-Loop 机制

Step 1 在单个宽度为 64 的 K tile 上做 contraction；这里我们保持其单个输出 tile，但让 K 运行到矩阵所需的任意长度。要覆盖大于 64 的 K，我们以 `BLK_K=64` 为 chunk 步进 K。每次迭代将下一个 A 和 B 的 K-slice 加载到 SMEM 中，并发出 `Tx.gemm_async`。`accum` 标志将这些 chunk 缝合为一个完整的 dot product：在第一个 chunk 上，`accum=False` 初始化 TMEM 累加器；在之后每个 chunk 上，`accum=True` 将当前 chunk 的乘积加到 TMEM 中已有的运行和上。

同步是需要小心的地方。我们为每个 MMA 完成重用单个 mbarrier，而安全地重用它取决于跟踪我们正在等待哪一个 barrier phase。一个 mbarrier 携带一个 1 位的 phase（0 或 1），每次预期的 arrival 到达时它就会翻转为另一个值。微妙之处在于 wait 条件本身：`try_wait(bar, phase)` 会阻塞直到 barrier 的内部 phase *不同于* `phase` 参数。因此我们传递的参数必须指名我们期望*离开*的 phase，而非我们正在等待到达的 phase：

| K 迭代 | wait 前的本地 `phase_mma` | `try_wait` 等待的内容 | wait 后的本地更新 |
|---|---:|---|---:|
| 0 | 0 | barrier 翻转为 1 | `phase_mma = 1` |
| 1 | 1 | barrier 翻转为 0 | `phase_mma = 0` |
| 2 | 0 | barrier 翻转为 1 | `phase_mma = 1` |

一行 `phase_mma ^= 1` 就保证了上表的正确性。如果漏掉它，第二次迭代仍会调用 `try_wait(bar, 0)`，但 barrier 在第一次 MMA 后已经翻转为 phase 1，因此 wait 看到不匹配并立即返回——而第二次 MMA 尚未完成。kernel 随后读取一个仅部分计算完成的累加器，报告一个错误答案，且没有任何错误提示。这是一个能够编译且完美运行的 bug，这正是 phase flip 值得如此多关注的原因。

### 完整 Kernel

下面的完整 kernel 就是 Step 1 加上 K-loop 和 phase flip。import 与之前相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

它以 `hgemm_v2(M, N, K)` 包装。grid 仍然是 `[1, 1]`，因为我们仍在计算单个输出 tile；所增长的只有它的 K 范围：

```python
def hgemm_v2(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])  # 仍然是一个输出 tile（M=N=128）
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
        (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
        layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        phase_mma: T.int32 = 0
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # === K-loop：以 BLK_K 为 chunk 遍历 K ===
        for i in T.serial(K_TILES):   # serial device loop（保持全 K 的 A/B 参数形状正确）
            # 加载第 i 个 K chunk
            Tx.cta.copy(Asmem[:, :], A[:, i*BLK_K:(i+1)*BLK_K])
            Tx.cta.copy(Bsmem[:, :], B[:, i*BLK_K:(i+1)*BLK_K])

            T.cuda.cta_sync()

            # MMA：第一个 tile 用 accum=False，其余用 True
            if warp_id == 0:
                if T.ptx.elect_sync():
                    Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                                  accum=(i != 0), dispatch="tcgen05", cta_group=1)
                    T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

            # 等待 MMA，然后翻转 phase
            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

        # === Writeback（与 Step 1 相同） ===
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))

        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()

        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st : n_st + BLK_N], Dreg_f16[:])

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

---

(chap_spatial_tiling)=
## Step 3：空间分块（Multi-CTA）

K-loop 解决了 contraction 维度，但 M 和 N 仍然固定在单个 128 x 128 tile 上。实际输出远比一个 tile 大，因此基础 kernel 的最后一块是同时用多个 tile 覆盖 M 和 N。Step 3 启动一个 2D grid 的 CTA，每个输出 tile 对应一个 CTA，让 GPU 并行计算所有 tile。示例使用 M=N=K=256，产生一个 2x2 的 tile grid，足够让索引变得有意义而不至于淹没其中。

> **此步骤的改动：Scope**
> - Scope：2D grid 的 CTA，每个 CTA 拥有一个 128 x 128 输出 tile。
> - Layout：不变；在 CTA 内部，与 Step 2 相同的 SMEM/TMEM/register 路径。
> - Dispatch：不变。

### Grid 映射

grid 的形状直接来自分块：每个 128 x 128 输出 tile 对应一个 CTA，总共需要 `[M // BLK_M, N // BLK_N]` 个 CTA。相比 Step 2，唯一真正的新工作是教会每个 CTA 矩阵的哪个部分是*它的*部分。

CTA `(bx, by)` 拥有这个输出区域：

```text
D[bx * BLK_M : (bx + 1) * BLK_M,
  by * BLK_N : (by + 1) * BLK_N]
```

为了产生它，CTA 的 K-loop 重复加载其自身 A 的行 band 和 B 的列 band 中相匹配的 K-slice：

```text
A[bx * BLK_M : (bx + 1) * BLK_M, k : k + BLK_K]
B[by * BLK_N : (by + 1) * BLK_N, k : k + BLK_K]
```

索引直接遵循 `D = A @ B.T` 约定：`bx` 选择 A 和 D 的行，`by` 选择 B 的行，转置后这些行就成为 D 的列。

每 CTA 一个 tile 是最简单的可行映射，但也是浪费的。同一行中的每个 CTA 都从 GMEM 重新加载相同的 A tile，同一列中的每个 CTA 都重新加载相同的 B tile，因此没有任何数据被相邻 CTA 已经拉取的数据所重用。我们暂时保留这种浪费；persistent 调度（{ref}`chap_gemm_async` 中的 Step 6）会回来处理它，并将那些共享 operand 保持在 L2 中。

**试试与你的 agent 一起思考**：当 `M=N=K=256`、`BLK_M=BLK_N=128`、`BLK_K=64` 时，请它追踪 CTA `(1, 0)` 和 CTA `(0, 1)`。对每个 CTA，列出 `m_st`、`n_st`、每个 K 迭代加载的 A 和 B slice，以及写入的 D 区域。因为 kernel 计算的是 `D = A @ B.T`，哪些 B 行成为了 D 的列？

### 完整 Kernel

该 kernel 再次以 Step 2 为基础，这次只有两个变化：grid 形状和每 CTA 的偏移。内部的 K-loop 和 writeback 保持不变。import 相同：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

grid 变为 `[M // BLK_M, N // BLK_N]` 而非 `[1, 1]`，load 和 store 现在都偏移了 CTA 自身的 `m_st` 和 `n_st`：

```python
def hgemm_v3(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    K_TILES = K // BLK_K

    A_layout = tma_shared_layout(a_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_M, BLK_K))
    B_layout = tma_shared_layout(b_type, SwizzleMode.SWIZZLE_128B_ATOM, (BLK_N, BLK_K))

    @T.prim_func
    def kernel(
        A: T.Buffer((M, K), a_type),
        B: T.Buffer((N, K), b_type),
        D: T.Buffer((M, N), d_type),
    ):
        T.device_entry()
        # 2D grid：每个 128x128 输出 tile 对应一个 CTA
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])
        warp_id = T.warp_id_in_wg([4])
        lane_id = T.lane_id([32])

        pool = T.SMEMPool()
        tmem_addr = pool.alloc((1,), "uint32")
        mma_bar = pool.alloc((1,), "uint64", align=8)
        pool.move_base_to(1024)
        Asmem = pool.alloc((BLK_M, BLK_K), a_type, layout=A_layout)
        Bsmem = pool.alloc((BLK_N, BLK_K), b_type, layout=B_layout)
        pool.commit()

        if warp_id == 0:
            if lane_id == 0:
                T.ptx.mbarrier.init(mma_bar.ptr_to([0]), 1)
            T.ptx.tcgen05.alloc(T.address_of(tmem_addr), n_cols=512, cta_group=1)

        T.ptx.fence.proxy_async("shared::cta")
        T.ptx.fence.mbarrier_init()
        T.cuda.cta_sync()

        tmem = T.decl_buffer(
        (128, 512), "float32", scope="tmem", allocated_addr=tmem_addr[0],
        layout=TileLayout(S[(128, 512) : (1@TLane, 1@TCol)]))

        phase_mma: T.int32 = 0

        # 每 CTA 的 tile 偏移
        m_st = T.meta_var(bx * BLK_M)
        n_st = T.meta_var(by * BLK_N)

        # 带偏移 A 和 B slice 的 K-loop
        for i in T.serial(K_TILES):   # serial device loop（保持全 K 的 A/B 参数形状正确）
            Tx.cta.copy(Asmem[:, :], A[m_st:m_st+BLK_M, i*BLK_K:(i+1)*BLK_K])
            Tx.cta.copy(Bsmem[:, :], B[n_st:n_st+BLK_N, i*BLK_K:(i+1)*BLK_K])

            T.cuda.cta_sync()

            if warp_id == 0:
                if T.ptx.elect_sync():
                    Tx.gemm_async(tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                                  accum=(i != 0), dispatch="tcgen05", cta_group=1)
                    T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)

            T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
            phase_mma ^= 1

        # Writeback 到正确的输出 tile
        Dreg = T.alloc_local((BLK_N,), acc_type)
        Dreg_f16 = T.alloc_local((BLK_N,), d_type)
        Dreg_wg = Dreg.view(128, BLK_N,
                            layout=TileLayout(S[(128, BLK_N) : (1@tid_in_wg, 1)]))

        Tx.wg.copy_async(Dreg_wg[:, :], tmem[:, :BLK_N])
        T.ptx.tcgen05.wait.ld()

        Tx.cast(Dreg_f16[:], Dreg[:])
        m_thr = T.meta_var(m_st + warp_id * 32 + lane_id)
        Tx.copy(D[m_thr, n_st:n_st+BLK_N], Dreg_f16[:])

        T.cuda.cta_sync()
        if warp_id == 0:
            T.ptx.tcgen05.relinquish_alloc_permit(cta_group=1)
            T.ptx.tcgen05.dealloc(tmem_addr[0], n_cols=512, cta_group=1)

    return kernel
```

## 练习

1. 在 Step 1-3 中，`Tx.copy` 在 MMA 之前将 A 和 B tile 搬到 SMEM。为什么 kernel 在 `Tx.gemm_async` 读取这些 SMEM tile 之前需要 `T.cuda.cta_sync()`？
2. 在 Step 2 中，如果从 K-loop 中移除 `phase_mma ^= 1` 会发生什么？kernel 是否仍能等待每个 MMA 完成，还是后面的 wait 可能过早通过？
3. 对于 M=N=4096、BLK_M=BLK_N=128，Step 3 会启动多少个 CTA？哪些 operand tile 在逻辑上被相邻 CTA 重用，Step 3 是否利用了这种重用？