(chap_tirx_primer)=
# TIRx 入门

:::{admonition} 概览
:class: overview

- TIRx 是一个 Python DSL，用于在 IR 层面编写 GPU kernel：你直接指称硬件，但通过结构化的 IR。
- 每一个 tile 操作都由三个设计要素控制：*scope*（哪些线程）、*layout*（tile 位于何处）和 *dispatch*（走哪条硬件路径）。
- 一个可运行的单 MMA GEMM 演示了这三者；本书其余部分则是这些设计要素的规模化应用。
:::

:::{admonition} 运行示例
:class: note

这些示例需要一块 Blackwell GPU（`sm_100a`，如 B200）。TIRx 编译器随 Apache TVM wheel 以 `tvm.tirx` 模块提供；将其与 CUDA 版的 PyTorch 一同安装：

```bash
pip install apache-tvm
```

用 `python -c "import tvm, tvm.tirx; print(tvm.__version__)"` 确认它能导入。相同的环境配置运行本书中所有可运行的示例。
:::

第一部分解释了硬件是什么。要让它执行计算，我们需要一种编程方式。

我们可以直接写原生 CUDA 或 PTX，许多快速的 kernel 正是这样写出来的。问题在于，真正决定一个 kernel 行为的选择在那里很难看清：哪些线程执行一个操作、每个数据 tile 位于何处、以及哪条硬件路径来执行它。这些选择被埋没在 intrinsic 参数、地址计算和惯例之中。

TIRx（Tensor IR neXt）是一个 Python DSL，它将上述三个决策提升到明面上来：**scope**（哪些线程运行一个操作）、**layout**（operand tile 位于何处）以及 **dispatch**（哪条硬件路径执行它）。它仍然直接指称硬件概念，包括线程、shared memory、tensor memory、barrier 和 `tcgen05` MMA。不同之处在于，这些选择现在是结构化的 IR，编译器可以对其进行 lower、检查与调度。

与其抽象地介绍这些概念，我们将从一个完整的 kernel 入手：一个极简的单 MMA GEMM。我们先让它跑起来，然后再逐行回顾，来看 scope、layout 和 dispatch 如何各自塑造它、以及 kernel 是如何被编译的。这个 kernel 所依赖的 tensor layout 模型将在 {ref}`chap_tirx_layout_api` 中独立展开，完整的语言特性集则在 {ref}`chap_language_reference` 中；这里我们只聚焦于这一个 kernel 和三个设计要素。

## 第一个 Kernel：单 MMA GEMM

我们承诺的 kernel 是一个极简 GEMM，精简至仍然能实践 Tensor Core 的最小版本。它计算一个 128 x 128 的输出 tile，`D = A B^T`，K = 64。整个计算自始至终表现为一个 `Tx.gemm_async` tile 操作。（这一个 tile 操作并不映射到单条硬件指令：由于硬件 MMA K-atom 为 16，K=64 的 tile 会 lower 为一串沿着 K 步进的 `tcgen05.mma` 指令。DSL 的精髓恰恰在于我们写的是 tile，而不是这一串指令。）围绕这个操作，kernel 执行常规的例行工作：分配 shared memory（SMEM）和 tensor memory（TMEM），把 A 和 B 从 global memory 拷贝到 shared memory，将 tile MMA 发起到一个 TMEM 累加器中，通过寄存器将累加器读回，最后存储结果。虽然小巧，这个 kernel 正是我们在 {ref}`chap_gemm_basics` 中将要攀登的 GEMM 阶梯的第 1 步，在那里它会带着完整的逐行讲解重现。

每个 TIRx kernel 都以相同的少量 import 开始，因此值得提前看一次：

```python

import tvm
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.operator.tile_primitive.tma_utils import tma_shared_layout, SwizzleMode
from tvm.tirx.layout import TileLayout, S, TLane, TCol, tid_in_wg
```

我们把 kernel 包装在一个小型构建器 `hgemm_v1(M, N, K)` 中，它接收问题形状并返回一个 `PrimFunc`。对于我们选择的形状 `M=N=128, K=64`，这次 launch 恰好只包含一个输出 tile，这正使得第一个版本足够简单，能一口气读完：

```python
def hgemm_v1(M, N, K):
    a_type = tvm.DataType("float16")
    b_type = tvm.DataType("float16")
    d_type = tvm.DataType("float16")
    acc_type = tvm.DataType("float32")

    BLK_M, BLK_N, BLK_K = 128, 128, 64
    # MMA_M/MMA_N/MMA_K 记录底层硬件 MMA tile；它们不
    # 传给 gemm_async（后者从 operand 和 accumulator tile
    # 推导 MMA 形状），因此后续步骤会省略它们。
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
        # Step 1 是单 tile kernel：M = BLK_M 且 N = BLK_N，因此 grid
        # 为 1x1。从 1x1 grid 开始使得每 CTA 的 tile 偏移量
        # (m_st, n_st) 为零；Step 3+ 将其推广到更大的 M / N。
        bx, by = T.cta_id([M // BLK_M, N // BLK_N])
        wg_id = T.warpgroup_id([1])      # 单个 warpgroup，因此 wg_id 始终为 0（下面未使用）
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
    
        # --- Barrier + TMEM 初始化（仅 warp 0）---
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
    
        # --- Load：所有线程执行 global -> shared 同步拷贝。
        # 由于 M=BLK_M 且 N=BLK_N，下面的切片覆盖整个矩阵；
        # 保留切片形式以便与 Step 3（多 tile）的 diff 最小。
        Tx.cta.copy(Asmem[:, :], A[m_st:m_st + BLK_M, :])
        Tx.cta.copy(Bsmem[:, :], B[n_st:n_st + BLK_N, :])
        T.cuda.cta_sync()
    
        # --- Compute：单个被选中线程发起 MMA ---
        if warp_id == 0:
            if T.ptx.elect_sync():
                Tx.gemm_async(
                    tmem[:, :BLK_N], Asmem[:, :], Bsmem[:, :],
                    accum=False, dispatch="tcgen05", cta_group=1
                )
                T.ptx.tcgen05.commit(mma_bar.ptr_to([0]), cta_group=1)
    
        T.ptx.mbarrier.try_wait(mma_bar.ptr_to([0]), phase_mma)
    
        # --- 写回：TMEM -> RF -> GMEM ---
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

在阅读 kernel 之前，我们先确认它能运行。我们编译它并对照 torch 参考实现检查其输出。我们无需指定确切的架构：架构（如 `sm_100a`）会从设备自动检测，因此目标 `"cuda"` 就够了，而 `tir_pipeline="tirx"` 则负责选择 TIRx 的 lowering 流水线。编译完成后，`ex.mod(...)` 可以直接接收 torch tensor，中间无需手动转换。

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

# ex.mod(...) 直接接收 torch tensor，各章均使用同样的调用形式。
ex.mod(A_tensor, B_tensor, D_tensor)

D_ref = (A_tensor.float() @ B_tensor.float().T).half()
max_err = float((D_tensor - D_ref).abs().max())
print(f"Max error vs torch reference: {max_err:.6f}")
torch.testing.assert_close(D_tensor, D_ref, rtol=2e-2, atol=1e-2)
print("PASS")
```

## Scope、Layout、Dispatch

既然 kernel 能跑了，我们可以回过头来审视它的每一行究竟在决定什么。从这个角度看，整个 kernel 就是沿着三个设计要素做的一组选择。其中的每一个操作都回答三个同样的问题：*谁*来运行它、数据*在哪*、以及*如何*执行，而这三个答案恰恰就是 scope、layout 和 dispatch。本节接下来的部分逐一介绍这些设计要素；下面的交互 demo 可以让你看到每个设计要素控制了哪些代码行。

```{raw} html
<iframe src="../demo/tirx_dispatch.html" title="TIRx: scope, layout, dispatch" loading="lazy"
        style="width:100%; min-width:960px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击 Scope / Layout / Dispatch 来突出显示 kernel 中每个设计要素所控制的代码行。*

使用 demo 时，留意三个问题：

- **Scope：谁执行这个操作？** `Tx.cta.copy(...)` 是 CTA-scoped 的，因此所有 128 个线程都参与 GMEM -> SMEM 的拷贝。`Tx.gemm_async(...)` 由被选中的单个线程发起一次，因为每条 lower 后的 `tcgen05.mma` 指令本身已经是一次协作式 MMA launch。`Tx.wg.copy_async(...)` 是 warpgroup-scoped 的，因此 warpgroup 的 128 个线程逐行分摊 TMEM 的读回。
- **Layout：每个 tile 位于何处？** A 和 B 使用 `tcgen05.mma` 所期望的 swizzle SMEM layout。累加器位于 TMEM 中，采用 `TLane`/`TCol` layout。寄存器的读回视图将行映射到 `tid_in_wg`，因此每个 warpgroup 线程拥有一个行片段。
- **Dispatch：哪条硬件路径执行它？** `Tx.gemm_async(..., dispatch="tcgen05", ...)` 选择了 Blackwell Tensor Core 路径。拷贝操作也有 dispatch 选择：这第一个 kernel 使用的是普通线程拷贝，后续的 GEMM 步骤会用 TMA 替换这些拷贝，而无需改变周围的 scope 或 layout。

**用你的 agent 试一试**：从第一个 kernel 中挑三行：一个 copy、一个 MMA、一个 TMEM 读回。让它标出每行的 scope、layout 和 dispatch，然后检查答案是否与代码中的条件判断、buffer layout 和 `dispatch=` 参数匹配。

## 编译过程

我们已经在上面编译 kernel 来测试了；现在我们来更仔细地看看这一步做了什么。配方很简短：将 `PrimFunc` 包装进 `IRModule` 并交给 `tvm.compile(mod, target=..., tir_pipeline="tirx")`。这会运行 TIRx 的 lowering 流水线并返回一个可以直接调用的 `Executable`。

```python
target = tvm.target.Target("cuda")
ex = tvm.compile(tvm.IRModule({"main": kernel}), target=target, tir_pipeline="tirx")
```

至少从梗概上了解 `tir_pipeline="tirx"` 启动了什么是值得的。流水线的核心 pass `LowerTIRx` 将每个 tile primitive 对照其 scope / layout / dispatch 合约进行解析：这正是我们刚才讨论的三个设计要素被真正兑现为指令的地方。在此之后，通常的 host/device 拆分和 finalize 步骤生成可 launch 的模块。如果你愿意，也可以在 `with target:` 块内编译，这使得 kernel 能拾取周围的 target 上下文。

这个流程的一个好处是没有任何东西对你隐藏：结果可以在两个层面上检查。你可以用 `.show()` 或 `.script()` 读取 IR 本身，也可以直接从编译后的模块读取编译器最终生成的 CUDA C。

```python
kernel.show()                          # 格式化输出 TIRx（TVMScript）
print(kernel.script())                 # 同上，以字符串形式输出

# 编译后的 Executable 中生成的 CUDA C 源码：
print(ex.mod.imports[0].inspect_source())
```

这只是一个梗概。完整的 lowering 故事——涵盖所有 pass、tile primitive dispatch 如何解析、以及 host/device split 如何完成——请参见 {ref}`chap_arch`。

## 接下来读什么

一个 kernel 就足以让我们认识 scope、layout 和 dispatch，并看到它们被编译和运行。三个设计要素中的每一个，以及 kernel 本身，都通向一个更深入的章节：

- {ref}`chap_tirx_layout_api`：tensor layout 模型（`TileLayout`、命名轴、swizzle），上面的 operand 和累加器放置正是基于它构建的。如果 layout 这个设计要素在三个中让你觉得最神秘，就从这里开始。
- {ref}`chap_language_reference`：完整的语言特性集，涵盖解析器工具、数据类型、buffer 与内存、控制流以及线程同步，适合当你想要完整的词汇表而非概览时查阅。
- {ref}`chap_gemm_basics`：这个 kernel 作为 GEMM 优化路径的第 1 步，通过 K-loop 累加、空间 tiling、TMA 以及 warp specialization 逐步构建起来。如果你想看到同样的三个设计要素如何扩展到一个真实的 kernel，这是自然的下一站。