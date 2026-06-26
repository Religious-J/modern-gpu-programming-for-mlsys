(chap_flash_attention)=
# Flash Attention 4

:::{admonition} 概览
:class: overview

- Attention 在两个 MMA 之间夹杂了一个 softmax，因此它不能像 GEMM 那样简单地重复同一个 MMA。
- 该 kernel 组合了第一部分的硬件原语（TMA、`tcgen05`、TMEM、barrier）、第三部分的 GEMM 技术，以及 warp 角色分工、online-softmax rescaling、causal masking 和 GQA。
:::

Attention 是决定一个 transformer 能否真正跑起来的 kernel，也是我们此前构建的一切最终必须协同工作的地方。我们为 GEMM 组装的每一块零件都会原封不动地迁移过来：TMA tile 搬运、`tcgen05` MMA、TMEM、warpgroup 寄存器 tile，以及显式 barrier。

挑战在于，attention 不是重复一个 MMA。它是两个 MMA，中间夹杂着实实在在的工作：online softmax、causal masking，以及在前后 block 之间维持统一尺度的 rescaling。

这个中间阶段才是新难度的所在。纯矩阵乘法只需在累加器上做加法；attention 则必须在新 key/value 源源流入时，回头去 rescale 已经算出的结果。softmax 本身也在两个 Tensor Core MMA 之间运行在 CUDA core 上，因此指数运算和行级 reduction 直接位于关键路径之上。

这正是为什么 attention 优化的很大一部分其实就是 softmax 优化：重新表述 `exp`，以及将 softmax 与 MMA 重叠起来而不是卡在它上面。

本章的目标不是从头推导 Flash Attention。我们只保留理解 kernel 所必需的算法轮廓，然后把注意力放在真正新的部分：这个算法如何变成 TIRx。

最清晰的切入方式是跟随一个 tile 流经 kernel 的完整路径。`Q`、`K` 和 `V` 作为输入 tile 从 GMEM 加载到 SMEM。score MMA 将 `Q` 和 `K` 乘入 TMEM 中的一个 score tile `S`。Softmax 将 `S` 转化为 numerator tile `P`，而 value MMA 将 `P` 和 `V` 组合起来更新输出累加器 `O`。

到目前为止，这看起来像是两个 matmul 粘在一起，但有一个 GEMM 从未需要处理的转折：每当运行的 softmax 最大值发生变化，之前累积的 `O` 就突然处在了错误的尺度之下。它必须在下一次 value MMA 安全地累加之前被 rescale。下面的小节先沿着这条路径走一遍，然后才展示 TIRx 如何把每个阶段交给一个 warpgroup，以及如何将这些阶段串联在一起。

## 算法形状

在把 tile 放到内存中之前，我们需要知道这些 tile 所服务的算法。对于一个 query block，Flash Attention 计算：

$$O = \text{softmax}(QK^{\top} / \sqrt{d})V$$

按字面理解，公式先形成完整的 score 矩阵 `S = QKᵀ`，再对其做 softmax，然后乘以 `V`。这正是我们不能采用的方法，因为完整的 `S` 过于庞大。当 seq=4096 时，每个 head 大约包含 1600 万个元素，在 fp32 下约 64 MB，比 SMEM 或单个 128×512 TMEM 区域大数个数量级。芯片上根本没有地方放得下它。Flash Attention 的答案是**从不 materialize `S`**。取而代之的是，它将 `K/V` 分块流式处理，并为每一行维护三个运行状态来汇总迄今所见的一切：

- `row_max`：迄今为止见过的最大 score。
- `row_sum`：softmax 的运行分母。
- `O`：运行的输出累加器。

流式更新的作用，是在新的 block 到来时让这些状态保持正确。微妙之处在于，每次处理一个 block 时，运行最大值都可能升高，而一旦它升高了，我们在旧最大值下计算的一切就都处于错误的尺度上。因此在加入新贡献之前，我们先把旧状态拉回到新的尺度之下：

```text
S = Q_block @ K_block.T
m_new = max(row_max, rowmax(S))
scale = exp((row_max - m_new) / sqrt(d))
P = exp((S - m_new) / sqrt(d))
row_sum = row_sum * scale + rowsum(P)
O = O * scale + P @ V_block
row_max = m_new
```

单个 `scale` 因子在此一箭双雕：它同时 rescale 了运行的分母和运行的输出，使得前后 block 的贡献最终在统一尺度下度量。

上面的伪代码使用了自然的 `exp` 和显式的 `/sqrt(d)`，因为那是最易读的形式，但 kernel 采用了一条更经济的路径。它将 `1/sqrt(d)` 和 `log2(e)` 合并为一个常数 `scale_log2 = log2(e)/sqrt(d)`，并在原始 score 上使用硬件 `exp2` 来求所有指数，利用的恒等式是 `exp(x/sqrt(d)) = exp2(x · scale_log2)`。动机很简单：在这套硬件上 `exp2` 比自然 `exp` 更快。

有一点值得在继续之前明确：此处的 `P` **不是**最终归一化的 attention 矩阵。它只是当前 K/V block 的 softmax 分子。归一化被刻意推迟，只有到最后一个 block 之后，kernel 才会写出 `O / row_sum`。

对于 TIRx，知道算法计算什么只是图景的一半。另一半是 kernel 运行时**每个 tile 驻留在哪里**，因为那才决定了 layout 和 barrier 代码。`S`、`P` 和 `O` 都是 tile 值，每个都有自己的归宿：

- `S` 是 score tile。score MMA 将其写入 TMEM。
- `P` 是 softmax numerator tile。Softmax 从 TMEM 将 `S` 读入寄存器，计算 `P = exp((S - m_new) / sqrt(d))`，再将 `P` 写回 TMEM。
- `O` 是输出累加器 tile。Value MMA 从 TMEM 读取 `P`、从 SMEM 读取 `V`，然后累加到 TMEM 中的 `O` 上。

我们之前标记过的 rescale 也是一种 tile 操作，而非标量记账：当 `row_max` 变化时，旧的 `O` 从 TMEM 读出、在寄存器中相乘、再写回 TMEM，然后下一次 value MMA 才能累加到它上面。后面的每个小节都遵循同样的结构：tile 放置、硬件路径、以及证明下一消费者可以运行的 barrier。

## Tile-Primitive 图

有了运行状态及其归宿之后，我们可以将算法铺陈为一组具体的 tile 移动序列。对于一个 K/V block，kernel 自上而下走完这条 tile 路径：

```text
Q, K, V in GMEM
  -> Q, K, V in SMEM        by TMA load
  -> S in TMEM              by score MMA: QK^T
  -> P in TMEM              by softmax numerator: TMEM -> RF -> TMEM
  -> O in TMEM              by value MMA: P V
  -> O in GMEM              by normalization, SMEM staging, and TMA store
```

与 GEMM 的区别归结于一行。GEMM 是一条重复的 MMA 链；FA4 有两个 MMA 阶段，softmax 居于链的中间。此后几乎所有内容都是这一个额外阶段的后果。

如果将简短的路径展开为显式的生产者-消费者边，我们就得到了完整的图：

| 阶段 | Tile 搬运或计算 | TIRx 原语 | 硬件路径 |
|-------|--------------------------|----------------|---------------|
| Load Q/K/V | GMEM tile -> SMEM tile | `Tx.copy_async(..., dispatch="tma")` | TMA load |
| Score MMA | Q in SMEM 和 K in SMEM -> score tile `S` in TMEM | `Tx.warp.gemm_async(..., dispatch="tcgen05")` | `tcgen05.mma` |
| Softmax read | `S` in TMEM -> warpgroup register tile | `Tx.wg.copy_async(reg, tmem)` | `tcgen05.ld` |
| Softmax write | numerator tile `P` in registers -> fp16 TMEM view | `Tx.copy_async(tmem_as_f16, reg)` | TMEM store, 随后 `tcgen05.wait.st()` |
| Value MMA | `P` in TMEM 和 V in SMEM -> output accumulator `O` in TMEM | `Tx.warp.gemm_async(..., dispatch="tcgen05")` | `tcgen05.mma` with a TMEM operand |
| Correction | `O` in TMEM -> registers -> `O` in TMEM | TMEM readback, register multiply, TMEM store | `tcgen05.ld` / TMEM store |
| Epilogue | 最终 `O` in TMEM -> registers -> SMEM -> GMEM | TMEM readback, `Tx.copy`, TMA store | `tcgen05.ld` + TMA store |

新增的行是 softmax 和 correction。两者都增加了 TMEM -> register -> TMEM 的流量，并在 score MMA 与 value MMA 之间创建了额外的交接。

**动手试试：让你的 agent 只追踪上面的短路径。对于每个箭头，指出生产者阶段、消费者阶段、源 tile、目标 tile 和硬件路径。然后指出哪些箭头在 GEMM 各章中不存在。**

## Warp 角色与作用域

数据路径确定之后，下一个自然的问题是每个阶段到底由谁运行。每个 CTA 在此有 4 个 warpgroup，共 512 个线程，它们的划分不是根据它们触摸哪份数据，而是根据一个 warpgroup **做什么类型的工作**：

- WG3 驱动硬件引擎：TMA load、MMA 和 TMA store。
- WG0、WG1 和 WG2 执行这些引擎调用之间以寄存器为主的计算：softmax、correction 和 epilogue。

具体的角色表是：

| 拥有者 | 角色 | 做什么 |
|-------|------|--------------|
| WG3, warp 1 | TMA load | 将 Q、K、V tile 从 GMEM 加载到 SMEM |
| WG3, warp 0 | MMA | 发起 score MMA 和 value MMA |
| WG3, warp 2 | TMA store | 将最终的 O tile 从 SMEM 存储到 GMEM |
| WG0 | Q stage 0 的 softmax | 从 TMEM 读取 S，计算 P，将 P 写入 TMEM |
| WG1 | Q stage 1 的 softmax | 为第二个 Q pipeline stage 做同样的工作 |
| WG2 | Correction 与 epilogue | rescale TMEM 中的 O，归一化，暂存输出 |

很容易把"两个 Q stage"误解为两个 attention head，但它们不是。它们只是 Q pipeline 中的两个槽位，WG0 拥有一个、WG1 拥有另一个，这样两个 Q tile 可以同时处于飞行中。这就是 softmax 工作出现两次的原因，一次在 WG0 上，一次在 WG1 上。

代码用符号坐标来选定这些角色：

```python
wg_id = T.warpgroup_id([4])
warp_id = T.warp_id_in_wg([4])
```

当你阅读 kernel 时，首先要找到角色分支。它告诉你哪个团队拥有每个嵌套在其中的 tile primitive。

- WG3 warp 1 启动 TMA load 指令。一个 elected lane 发起 copy，TMA 引擎搬运 tile。
- WG3 warp 0 发射 `tcgen05.mma` 指令。
- WG0 和 WG1 在完整的 warpgroup scope 下运行 softmax。
- WG2 在完整的 warpgroup scope 下运行 correction 和 epilogue。

有一种不对称最终塑造了整个 barrier 图：*每一个* MMA，无论是 score 还是 value，都仅由 WG3 warp 0 发起。WG0 和 WG1 从不发起 MMA。它们只消费 score tile、运行 softmax，并将 `P` 写回 TMEM。

这种分离正是 softmax 需要 barrier 围绕它的原因。`s_ready` 将 score tile 从 MMA warp 传递给 softmax；`p_o_rescale` 传递 `P` 和一个对 value MMA 安全的 `O` 槽位——要么已经 rescale 过了，要么因无需 rescale 而被释放。本章剩余部分将反复回到这两个名字。

## 片段阅读指南

本章中的片段摘自 [`flash_attention4.py`](https://github.com/mlc-ai/tirx-kernels/blob/main/tirx_kernels/attention/flash_attention4.py)，因此它们不可避免地引用了我们在 kernel 中没有复现的部分中定义的名字。那些自描述的名称（`wg_id`、`warp_id`、`BLK_M`/`BLK_N`、`HEAD_DIM`、`kv_stage`、`SMEM_PIPE_DEPTH_*` / `TMEM_PIPE_DEPTH` 深度、`should_accumulate` 和 `CTA_GROUP`（此处为 1））我们会在它们首次出现的地方介绍。其余的名称在下表中给出了一行简要说明，这样当某个片段把一个不熟悉的名字摆在你面前时，你有个地方可以查阅：

| 名称 | 含义 |
|------|---------|
| `q_stage`, `i_q` | Q pipeline stage，0 或 1，即哪个 Q tile 槽位（`SMEM_PIPE_DEPTH_Q = 2`）。在 WG0/WG1 softmax 内部，warpgroup 自己的 `wg_id`（0 或 1）*就是*这个 stage index，因此 `S_region[q_stage]`、`P_region[wg_id]` 和 `O_region[i_q]` 都选中了同一个 Q stage |
| `MMA_N` | score/output tile 在 TMEM 列上的宽度（128） |
| `MMA_K` | MMA 在 `P`/`V` 列上的 inner-K 步长（16）；`K_SPLIT = 6 * MMA_K = 96` |
| `K_SPLIT` | value-MMA 调度的分割点（见 *两个 MMA 阶段*）；第一个 value MMA 覆盖列 `0:K_SPLIT`（`6 * MMA_K = 96`） |
| `should_rescale` | WG2 每行标志：在下次 value MMA 之前是否需要 rescale 旧的 `O`（通过 `any_sync` 跨 warpgroup 归约） |
| `rescale_threshold` | 小 row-max 变化的跳过阈值；当前 kernel 使用 `8.0`，跳过的 rescale 将 `acc_scale` 精确设为 `1.0` |
| `scale_log2` | 以 log2 为单位的 softmax 尺度，`log2(e)/√d`，即 `P = exp2((S - m) · scale_log2)` |
| `acc_scale` | softmax 通过 SMEM mailbox 传递给 WG2 的每行 rescale 因子 |
| `chunk_start`/`chunk_end`, `p_start`/`p_end` | 正在读/写的 32 宽度 softmax chunk 的列范围 |

## 两个 MMA 阶段

对于每个流式传入的 K/V tile，Flash Attention 运行两个 MMA 阶段，由 softmax 衔接：

```text
Q, K -> score MMA -> S
S    -> softmax   -> P
P, V -> value MMA -> O
```

可以把这看作一条由三个依次串联的生产者构成的流水线。第一个 MMA 产生 attention scores `S`，softmax 将 `S` 转化为分子 `P`，第二个 MMA 消费 `P` 来更新输出累加器 `O`。`row_sum` 的归一化留到 epilogue，在每一个 K/V tile 都贡献完毕之后进行。

下面的每个 tile op 都配有我们在 GEMM 步骤中使用过的同一套 **scope / layout / dispatch** 卡片，外加一行 **Handoff**，标明将该 tile 传递给下一角色的 barrier。

计算代码从不直接使用原始的 TMEM 列号。相反，kernel 将其单个 TMEM 分配划分为按阶段划分的视图（`S_region`、`P_region`、`O_region`），并通过 pipeline stage 来索引（`S_region[q_stage]`、`O_region[i_q]`、`P_region[i_q, 0:K_SPLIT]`）。这些视图在 [TMEM 布局与复用](#tmem-layout-and-reuse)一节中用 `T.TMEMStages` 定义；目前只需把每个 region 视为同一块物理 TMEM 的一个命名切片即可。

### Score MMA

两个阶段中的第一个是 score MMA，即开启每次 K/V 迭代的 matmul。它计算：

$$S = Q_{\text{block}}K_{\text{block}}^{\top}$$

然后将 `128 x 128` 的 score tile 写入 TMEM：

```python
Tx.warp.gemm_async(
    S_region[q_stage],
    Q_smem[q_stage, 0:BLK_M, 0:HEAD_DIM],
    K_smem[kv_stage, 0:BLK_N, 0:HEAD_DIM],
    dispatch="tcgen05",
    cta_group=CTA_GROUP,
)
if T.ptx.elect_sync():
    s_ready.arrive(q_stage)
```

我们可以问 GEMM 各章对每个 tile op 问过的四个同样的问题：谁运行它、tile 在哪里、如何 dispatch、以及如何 handoff：

> **Tile-primitive readout: Score MMA**
> - Scope（作用域）：WG3 warp 0 发起；一个 elected lane 在 `s_ready` 上 arrive。
> - Layout：Q、K in SMEM → `S` in TMEM（`S_region[q_stage]`）。
> - Dispatch：`tcgen05`。
> - Handoff：`s_ready`（→ softmax）。

那一个被选中的线程在 `s_ready` 上 arrive 就是整个 handoff。它宣布这个 score tile 已完成，softmax warpgroup 现在可以自由地读取它了。

### 两个 MMA 之间的 Softmax

在两个 MMA 之间是 softmax，这个阶段将 score tile `S` 转化为 numerator tile `P`。它的 readout 卡片是：

> **Tile-primitive readout: Softmax**
> - Scope（作用域）：WG0（Q stage 0）/ WG1（Q stage 1），完整 warpgroup。
> - Layout：`S` in TMEM → registers → `P` in fp16 TMEM（`P_region[wg_id]`）。
> - Dispatch：`tcgen05.ld` 读取，TMEM store 写入；两者之间在寄存器中执行行级运算。
> - Handoff：等待 `s_ready`；在 `p_o_rescale`（前 96 列）和 `p_ready_2`（最后 32 列）上 arrive。

这个阶段在 GEMM 中完全没有对应物。WG0/WG1 等待 score tile 在 `s_ready` 上到达，然后以寄存器大小的块为单位将其从 TMEM 读出：

```python
Tx.copy_async(
    s_chunk[:, chunk_start : chunk_end],
    S_region[wg_id, chunk_start : chunk_end],
)
```

这是 warpgroup scope 下的 TMEM-to-register tile 读取。现在 score 已经存在于寄存器中，softmax warpgroup 按顺序做三件事：

1. 计算行最大值和行和，
2. 计算 softmax numerator tile `P`，
3. 将 `P` 以 fp16 写回 TMEM。

最后一步看起来像：

```python
Tx.copy_async(
    P_region[wg_id, p_start : p_end],
    p_chunk[:, p_start : p_end],
)
```

为什么要把 `P` 写回 TMEM，明明我们刚刚在寄存器中算好了它？因为 value MMA 需要 `P` 作为一个 **tile operand**，而 MMA 无法将散落的每线程标量寄存器当作矩阵来读取。在这个 kernel 中，`P` 的 MMA 可读形式是 `P_region`，即 fp16 TMEM 别名 `tmem_as_f16` 上的一个视图。因此写回并非多余的搬运；它恰恰是把 `P` 放到了下一个 MMA 能够消费的唯一形态中。

### Value MMA

第二个阶段，也是结束每次 K/V 迭代的阶段，是 value MMA。它计算：

$$O = O + P_{\text{block}}V_{\text{block}}$$

到这个 MMA 运行时，`O` 已经处于适合当前 K/V block 的正确状态（第一个 block 上初始化，后续 block 上 rescale），因此 MMA 只需做累加。它与 GEMM 的区别在于 operand 的存放位置：A operand 是 TMEM 中的 `P`，B operand 是 SMEM 中的 `V`，而累加器 `O` 也在 TMEM 中：

```python
# 第一个子 MMA：列 0:K_SPLIT（P 的前 96 列 / V 的前 96 行）。
Tx.warp.gemm_async(
    O_region[i_q],
    P_region[i_q, 0:K_SPLIT],
    V_smem[kv_stage, 0:K_SPLIT, 0:HEAD_DIM],
    transB=True,
    accum=should_accumulate,
    dispatch="tcgen05",
    cta_group=CTA_GROUP,
)
# 第二个子 MMA（相同形式，accum=True，由 p_ready_2 控制）覆盖剩余的列 K_SPLIT:BLK_N。
```

> **Tile-primitive readout: Value MMA**
> - Scope（作用域）：WG3 warp 0。
> - Layout：`P` in TMEM + V in SMEM → `O` in TMEM（`O_region[i_q]`）。
> - Dispatch：带 TMEM operand 的 `tcgen05`。
> - Handoff：等待 `p_o_rescale`、`p_ready_2`、`kv_load.full`；在 `o_ready` 上 arrive（→ epilogue）。

这种 operand 摆放是两个 MMA 之间的硬件差异：

- Score MMA 的两个 operand 都从 SMEM 读取：Q 和 K。
- Value MMA 的其中一个 operand `P` 从 TMEM 读取。
- Value MMA 的另一个 operand V 从 SMEM 读取。
- 结果累加到 TMEM 中的 `O` 上。

`accum=should_accumulate` 标记实现了算法中的"初始化或累加"选择：在某个 query block 的第一个 K/V tile 上为 false，此后每个 tile 上为 true。

你可能还注意到 value MMA 并非一次性完成，而是被拆分为 `96 + 32` 的调度：

1. Softmax 以四个 32 列 chunk 的形式写入 `P`。
2. 前三个 chunk 一就绪，value MMA 就立即开始处理 `P` 的前 96 列以及 `V` 中对应的行。
3. 最后 32 列等待 `p_ready_2`。
4. 第二个 MMA 消费这最后的 chunk 并完成该 tile。

这种拆分的目的是让 Tensor Core 保持忙碌。如果一次性运行整个 value MMA，整个阶段就会卡住，直到所有四个 32 列的 `P` chunk 都完成了指数运算和存储。通过在前三个 chunk 就绪后立即发射，kernel 将最后一个 chunk 的 `exp` 和 TMEM 写入与一个已经在飞行中的 96 宽度 MMA 重叠起来，把原本的空闲时间变成了有效工作。

(tmem-layout-and-reuse)=
## TMEM 布局与复用

所有 `S`、`P` 和 `O` 必须共享同一块 `128 x 512` 的 TMEM 分配，而它们被塞入这块分配的方式正是 barrier 和 layout 在这个 kernel 中变得不可分割的原因：

下图直接展示了这种打包方式：score 槽位、numerator 槽位和输出槽位都共享同一块 TMEM 分配，因此 barrier 协议使得复用成为合法行为。

![TMEM Layout](../img/tmem_layout_v3.png)

该图可解读为一组 tile 槽位：

- Score 槽位持有 `S = QK^T`。
- Numerator 槽位持有经过 softmax 指数步骤后的 `P` tile。
- 输出槽位持有 fp32 的 `O` 累加器。

这些不是独立的 buffer。它们是**同一块**分配的区域，而共享不是风格选择，而是被迫的。当 Q-pipeline 深度为 2 时，两个 `S` 槽位（2 × MMA_N = 256 列）和两个 `O` 槽位（2 × MMA_N = 256 列）已经占满了所有 512 个 fp32 列。没有空间留给 `P`，因此 `P` 别无选择，只能通过更窄的 fp16 视图来别名同一块字节。这之所以安全，唯一的理由是每个区域都在其前一个消费者严格完成后才被复用，而那个时机正是 barrier 所保证的。因此在 FA4 中，barrier 不仅仅用于调度；它们首先让这个布局在合法性上成为可能。

这个别名技巧通过一个 `T.TMEMPool` 来设置。Kernel 首先取一个 fp32 视图（`tmem`）用于 score 和输出累加器，然后将 pool 基址回卷到 0，再在**相同的**物理字节上取第二个 fp16 视图（`tmem_as_f16`）：

```python
tmem_pool = T.TMEMPool(pool, total_cols=N_COLS_TMEM, cta_group=CTA_GROUP, tmem_addr=tmem_addr)
tmem = tmem_pool.alloc((128, N_COLS_TMEM), "float32")
tmem_pool.move_base_to(0)
tmem_as_f16 = tmem_pool.alloc((128, N_COLS_TMEM * 2), "float16")
tmem_pool.commit()
```

由于 fp16 元素的宽度只有一半，fp16 视图在同一段字节上暴露了两倍的可索引列数，而这正是 `P` 所在的空间——fp32 layout 中没有空间容纳它。有了两个视图之后，kernel 用 `T.TMEMStages` 将 `S`、`P` 和 `O` 槽位切割成按阶段的 region，使计算代码可以按 pipeline stage 而非原始列号来索引：

```python
S_region = T.TMEMStages(tmem,        col_start=0,                       width=MMA_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N)
O_region = T.TMEMStages(tmem,        col_start=MMA_N * SMEM_PIPE_DEPTH_Q, width=MMA_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N)
P_region = T.TMEMStages(tmem_as_f16, col_start=MMA_N,                   width=BLK_N, stages=SMEM_PIPE_DEPTH_Q, stride=MMA_N * 2)
```

`P_region` 步长中的 `* 2` 是别名唯一在代码中留下可见痕迹的地方。`S_region` 和 `O_region` 以 fp32 `tmem` 列为单位，而 `P_region` 以 fp16 `tmem_as_f16` 列为单位（宽度减半），因此阶段之间的移动需要双倍步长才能落在相同的物理字节上。不过，一旦 region 定义完毕，计算代码就保持干净：它写入 `S_region[q_stage]`、读取 `S_region[wg_id, ...]`、写入 `P_region[wg_id, ...]`、累加到 `O_region[i_q]`，从不触碰原始列号。

**动手试试：让你的 agent 解释这个 FA4 kernel 中的 fp32（`tmem`）和 fp16（`tmem_as_f16`）视图。哪些物理 TMEM 区域持有 `S`、`P` 和 `O`，为什么 `P_region` 的步长使用 `MMA_N * 2`？把复用问题留到下一节：在 barrier 表格之后，检查在复用每个区域之前必须有哪些消费者完成。**

## Barrier 如何连接各个角色

这是 kernel 最困难的部分，因此循序渐进是值得的。先关注沿主计算路径搬运数据的少数几个 barrier，把其余的都视为可以稍后查阅的记账信息。数据就绪的 handoff 是：

| Handoff | 含义 |
|---------|---------|
| TMA load -> score/value MMA | Q、K 或 V 已到达 SMEM，可以供 MMA 使用 |
| score MMA -> softmax | `S` 已在 TMEM 中就绪 |
| softmax/correction -> value MMA | `P` 已在 TMEM 中就绪，且 `O` 对累加是安全的 |
| value MMA -> epilogue | 最终 `O` 已在 TMEM 中就绪 |
| epilogue -> TMA store | `O_smem` 已准备好被存储 |

不在该列表中的一切都是 pipeline 记账：释放 SMEM、TMEM 或 staging buffer 以便其他角色复用的 barrier。有用的是，每个 barrier，无论是搬运数据还是仅做记账，都以同样的方式解读，即作为一个 tile handoff。你问谁生成了数据、谁消费它、以及当两者都完成后哪个 buffer 变空闲。

下一幅图将这些 handoff 浓缩为两个 MMA 阶段确切的就绪门控条件：score MMA 等待什么，以及 value MMA 在可以累加之前必须等待什么。

![Flash Attention 4 MMA Input Gates](../img/flash_attention_main_handoff.png)

将这张图解读为一组正确性门控而非一个调度。它回答的是"在这个 MMA 可以发射之前什么必须为真"，对时序不做任何说明。Score MMA 等待 Q 和 K 在 SMEM 中就绪，然后产生 `S`。Value MMA 同时等待三件事：SMEM 中的 V、来自 softmax 的 `P` tile，以及 WG2 已释放或已 rescale 的 `O` 槽位。softmax 到 value 的门控被拆分，原因我们已经见过：一旦 `P` 的前 96 列就位，value MMA 就可以开始，而 `p_ready_2` 释放最后的 32 列。

有一个 handoff 不符合 tile 就绪的模式：softmax 到 correction 的边。Softmax 不是传递一个 tile，而是通过一个单槽位的 SMEM mailbox 向 WG2 传递一个标量（K/V 循环中的 `acc_scale`，或 epilogue 中的最终 `row_sum`）。由于这个槽位在每次迭代中被复用，一对 `full`/`empty` barrier 必须保护它：

下图放大了那个 mailbox 握手，这就是为什么这一对 barrier 应当被解读为标量生产者-消费者通道，而非 tile 就绪门控。

![Flash Attention 4 Softmax Scale-Slot Handshake](../img/flash_attention_softmax_correction.png)

将 `softmax_corr.full` 和 `softmax_corr.empty` 视为一对生产者-消费者：

1. Softmax 在复用 scale/sum 槽位之前等待 `softmax_corr.empty`。
2. Softmax 将 `acc_scale` 或最终的 `row_sum` 写入该槽位。
3. Softmax 在 `softmax_corr.full` 上 arrive。
4. WG2 等待 `softmax_corr.full`，然后读取该槽位。
5. WG2 在 `softmax_corr.empty` 上 arrive。
6. Softmax warpgroup 可以在下一阶段复用该槽位。

值得小心理解 `softmax_corr.empty` 的含义和不含义。它仅表示 WG2 已消费了 scale/sum 槽位。它不表示 `P` 是否就绪，而且它**绝对不是**让 value MMA 开始的门控。那个门控是 `p_o_rescale`，它在 `P` 的前 96 列已写入且 `O` 槽位对累加安全时触发。将两者混淆是产生错误结果的经典bug来源。

有了主路径之后，完整的 barrier 列表可作为参考：

| Barrier | 生产者 -> 消费者 | 什么变得安全 |
|---------|----------------------|-------------------|
| `q_load.full` | TMA load -> score MMA | Q SMEM tile 可以供 MMA 使用 |
| `q_load.empty` | 此 Q stage 的所有 score MMA -> TMA load | Q SMEM stage 可以供下一个任务复用 |
| `kv_load.full` | TMA load -> score/value MMA | K 或 V SMEM tile 可以供 MMA 使用 |
| `kv_load.empty` | score/value MMA -> TMA load | K/V SMEM stage 可以复用 |
| `s_ready` | score MMA -> softmax | S TMEM tile 可以被读取 |
| `p_o_rescale` | softmax + WG2 -> value MMA | P 的前 96 列已在 TMEM 中，且 O 槽位对 value MMA 安全 |
| `p_ready_2` | softmax -> value MMA | P 的最后四分之一已在 TMEM 中 |
| `o_ready` | value MMA -> epilogue | 最终 O 累加器已就绪 |
| `softmax_corr.full` | softmax -> WG2 | `acc_scale` 或最终 `row_sum` 已在 SMEM mailbox 中就绪 |
| `softmax_corr.empty` | WG2 -> softmax | 在 WG2 读取后，同一 SMEM mailbox 槽位可以复用 |
| `corr_epi.full` | epilogue -> TMA store | O_smem 已准备好被存储 |
| `corr_epi.empty` | TMA store -> epilogue | O_smem stage 可以复用 |

就像在 GEMM 中一样，你可以从谁产生信号来预测 barrier 的类型：

- TMA load 使用 `TMABar`，因为 TMA 引擎自己按字节计数完成量。
- MMA 完成使用 `TCGen05Bar`，因为 `tcgen05.commit` 向 completion group 发信号。
- 纯线程到线程的 handoff 使用 `MBarrier`，由参与的线程显式 arrive。

拆分后的 softmax 到 value 的 handoff 值得仔细审视。它使用两个门控：

- `p_o_rescale` 让 value MMA 在 `P` 的前 96 列已写入且 `O` tile 对累加安全时开始。
- `p_ready_2` 释放 `P` 的最后 32 列，匹配上一节中的 `96 + 32` value-MMA 调度。

第一个 K/V block 是简单的情况。WG2 预先在 `p_o_rescale` 上 arrive，因为还没有旧的 `O` tile 需要 rescale。

后续的 block 必须更加小心。WG2 只有在跳过了不必要的 rescale 或者完成了旧 `O` 的 rescale 之后，才在 `p_o_rescale` 上 arrive。跳过测试是刻意保守的：softmax 计算以 log2 为尺度的差值 `(m_old - m_new) * scale_log2`；如果该值仍然高于 `-rescale_threshold`，新的最大值没有移动得足够远来证明 rescale 的必要性，因此 kernel 保留旧的最大值并将 `acc_scale` 精确设为 1.0。只有更大的最大值跳跃才会走 `exp2` 路径并要求 WG2 对 `O` 做 rescale。

然后 WG2 通过 `any_sync` 跨 warpgroup 归约 `should_rescale`。如果没有行需要更新，它保持 `O` 不变。这个跳过很重要，因为 rescale `O` 是一次完整的 TMEM -> RF -> TMEM read-modify-write，覆盖整个累加器，当阈值逻辑已经将 `acc_scale` 保持在 1.0 时，这是纯粹的白费功夫。

注意所有新增的 barrier 都聚集在一个地方。`s_ready`、`p_o_rescale`、`p_ready_2` 以及 softmax/correction 这一对——它们都是围绕 softmax 的 barrier。它们的存只有一个原因：score MMA 和 value MMA 不再相邻。寄存器内计算、TMEM 重写和输出 rescaling 现在位于两者之间，而其中的每一步都需要自己的 handoff。

**动手试试：让你的 agent 追踪一个 K/V block 依次经过 `s_ready`、`p_o_rescale`、`p_ready_2` 和 `o_ready`。对于每个 barrier，问谁在等待、谁 arrive、哪个 tile 变得可读、以及之后哪块存储可以复用。**

## 流水线结构

Barrier 告诉我们在一个角色消费 tile 之前什么必须**就绪**。但它们没有告诉我们的是实际上什么在**并发运行**，而这就是我们现在要转而探讨的问题。这两者确实不同：一个正确性门控可能在生产者碰巧运行之前很久或之后很久才被满足。

这里没有单一的 pipeline 深度，因为不同的 tile 流以不同的速率移动。因此 kernel 为每个流维护一个独立的 ring：

- Q pipeline 深度 2：一个 CTA 处理两个 Q stage。WG0 处理一个 stage，WG1 处理另一个。
- KV pipeline 深度 3：K 和 V block 在内循环中流式传输，而相同的 Q stage 被复用。
- TMEM pipeline 深度 2：每个 Q stage 拥有自己的 S/P/O TMEM 槽位，这些槽位在匹配的 barrier 触发后被复用。

下图从正确性门控切换到了时间线视角，展示了当这些独立的 ring 都在飞行时，哪些角色可以大致同时活跃。

![Flash Attention 4 Pipeline Structure](../img/flash_attention_pipeline_v2.png)

将其解读为一条时间线而非 barrier 图。它展示哪些角色在大致相同的时刻活跃，而之前的 barrier 流向图是用于检查精确的生产者-消费者等待的。这两幅图之间回答了我们在本节开头提出的两个不同问题。

每一行对应代码中的一个角色分支：

- WG3 warp 1 发射 TMA load。
- WG3 warp 0 发射 score MMA 和 value MMA。
- WG0 和 WG1 为两个 Q stage 运行 softmax。
- WG2 释放或 rescale `O`，然后归一化最终的输出。
- WG3 warp 2 发射 TMA store。

从左到右跟随该图追踪一个代表性的 pipeline 波。加载 warp 以 `Q0`、`K[n-1]`、`Q1`、`V[n-1]` 开始，然后持续流式传输更低索引的 K/V block。MMA warp 发射第一批 score MMA 以产生 `S0` 和 `S1`，WG0/WG1 将它们转化为 `P0` 和 `P1`。

重要的是，MMA warp **并非**先运行所有 score MMA 再运行所有 value MMA。一旦两个 Q stage 都启动了，它就将两种 MMA 交错执行：先为当前的 `V` block 做 value MMA，再为下一个 `K` block 做 score MMA，以此类推：

```text
score Q0*K[n-1]
score Q1*K[n-1]
value P0*V[n-1]
score Q0*K[n-2]
value P1*V[n-1]
score Q1*K[n-2]
value P0*V[n-2]
...
```

这种交错正是 score、softmax、correction 和 value 行在图中全部重叠而不是整齐地依次运行的原因。

WG2 行标注为 `release / rescale`，两半对应我们见过的两种情况。在第一个 K/V block 上还没有旧的 `O`，因此 WG2 只参与让 value MMA 得以进行的 handoff；在后续 block 上，它可能在 value MMA 累加之前 rescale 旧的 `O`。归一化和 TMA store 恰好发生一次，在 attention 任务的最后一个 K/V block 之后。

没有任何单一的 GEMM 风格的 pipeline 能够描述 FA4，因为 Q、K/V 和 TMEM 槽位都以独立的进度前进。TIRx 将这些进度显式地保留为独立的 tile buffer、`PipelineState` 游标和 barrier phase，而不是将 kernel 隐藏在单一的整体原语之后。代价是更多的活动部件，但好处是复杂性始终可见且可检查。

## Rescaling 与 Writeback

Rescale 是必需的，而非我们可以丢弃的优化。Online softmax 每次新的 score tile 到来时都可能会提高每行的最大值，而一旦它提高了，从较早 block 累积的 `O` 是以**旧的**最大值为尺度进行缩放的。这使得每个较早的项都偏大了因子 `exp(m_new - m_old)`。跳过校正，这些 block 就会被过度加权，最终的输出就是错的。修正方法是一次 TMEM → registers → TMEM tile 操作：

$$O_{\text{old}} \leftarrow O_{\text{old}} \cdot e^{(m_{\text{old}} - m_{\text{new}}) / \sqrt{d}}$$

工作由两个角色分担。Softmax 计算每行的 scale 并将其放入 SMEM mailbox；WG2 等待 `softmax_corr.full`，从 TMEM 读出当前的 `O`，乘以该 scale，再将 `O` 写回：

```python
RESCALE_TILE = T.meta_var(16)
o_row = T.wg_reg_tile(RESCALE_TILE)
Tx.copy_async(o_row, O_region[i_q, d_start : d_start + RESCALE_TILE])
Tx.mul(o_row, o_row, acc_scale)
Tx.copy_async(O_region[i_q, d_start : d_start + RESCALE_TILE], o_row)
T.ptx.tcgen05.wait.st()
```

值得强调的是，这是一次完整的 TMEM → registers → TMEM tile 操作，覆盖整个 `O` 累加器，而非一点标量记账，它与其他所有阶段一样配有相同的 readout 卡片：

> **Tile-primitive readout: Correction (rescale)**
> - Scope（作用域）：WG2，完整 warpgroup。
> - Layout：`O` in TMEM → registers → `O` in TMEM（`O_region[i_q]`）。
> - Dispatch：`tcgen05.ld` 读取，TMEM store 写入；两者之间做寄存器乘法。
> - Handoff：等待 `softmax_corr.full`；在 `p_o_rescale`（→ value MMA）和 `softmax_corr.empty`（→ softmax）上 arrive。

追踪端到端的同步过程：

1. Softmax 将 scale 值写入 SMEM。
2. WG2 等待 `softmax_corr.full`。
3. WG2 在 TMEM 中 rescale `O`。
4. WG2 在 `p_o_rescale` 上 arrive。
5. WG3 的 value MMA 现在可以消费 `P` 并累加到 rescale 后的 `O` tile 中。

循环在 WG2 读取后 `softmax_corr.empty` 释放 SMEM 槽位时闭合，从而允许 softmax 在下次迭代中复用该 mailbox。

一旦 K/V 循环结束，WG2 从 correction 切换到 epilogue。它等待最终的 `row_sum` 和 `o_ready`，从 TMEM 读出最终的 `O`，乘以 `1 / row_sum`（我们在最开始推迟的归一化），cast 到 fp16，并写入 `O_smem`。然后 WG3 的 TMA store warp 将 `O_smem` 送回到 GMEM。

有一个限制值得任何计划扩展此 kernel 的人注意。它只计算 forward 输出，而训练的前向通常会额外存储 backward 所需的 log-sum-exp（LSE）。添加这一功能时有一个缩放细节需要留意：该 kernel 将 `row_max` 保持为**原始**、未缩放的 `QK^T` score 的最大值，而 `row_sum` 累加的是 `exp((S - row_max) / sqrt(d))`。因此在构造自然对数 LSE 时，必须将 `1/\sqrt{d}` 因子重新应用到 `row_max` 上：

$$\mathrm{LSE}_i = \log(\mathrm{row\_sum}_i) + \mathrm{row\_max}_i / \sqrt{d}$$

此实现仅为 forward 输出，不写入 LSE。

## Causal Masking

Causal attention 增加了一个约束（一个 query 只能 attend 到与其位置相同或更早的 key），kernel 以两种互补的方式遵守它，一种廉价、一种精确。

廉价的方式是直接跳过工作。许多 K/V block 完全位于对角线之上，对给定的 Q block 没有贡献，因此 `get_n_block_max(...)` 计算出该 block 可能需要的最后一个 block，循环直接不再加载或计算其余部分。

精确的方式处理那些跨越对角线的 block，其中部分列有效、部分无效。这些 block 仍然运行 score MMA，但 softmax 在指数运算之前 mask 掉无效列。对于每一行，它从该行的 query 位置和 block 偏移导出列限制，保留该限制及以下的列，并将超出限制的每一列在寄存器中设为 `-inf`，使这些列对行最大值和 `exp2` 分子都没有贡献。

该实现不是逐元素分支，而是使用 `mask_r2p(...)` 来应用限制，它将其转换为一个覆盖整个 32 宽度 score chunk 的位掩码，并一次性 mask 整个 chunk。完全位于对角线以下的 block 保留所有列，不需要 mask。

从 tile-primitive 视角来看，causal 模式并没有重写数据路径。它只修剪了 K/V 的行程计数，并在寄存器驻留的 softmax 中插入了一个 masking 步骤，位于 score MMA 和 `P` 回写之间。

## GQA 支持

Grouped Query Attention 允许多个 query head 共享一个 K/V head。这节省了内存带宽，但它提出一个打包问题：如何在只保留一个 K/V tile 的同时仍然喂养许多 query head？Kernel 的答案是，一次处理一整个 query head group 与一个被调度的 `kv_head_idx`：

```python
GQA_RATIO = num_qo_heads // num_kv_heads
SEQ_Q_PER_TILE = BLK_M // GQA_RATIO
```

诀窍在于重新解释 128 个 Q tile 行。当 `GQA_RATIO=4` 时，它们不再代表 128 个序列位置；它们代表 32 个序列位置乘以 4 个 query head，打包在一起，使得全部四个 head 共享同一个 K/V tile。行的解码方式是：

```text
seq_pos = row // GQA_RATIO
q_head  = row % GQA_RATIO
```

Q 加载通过一个 3D 视图来表达这种打包。源是自然的 `Q[batch, seq, qo_head, dim]` 布局，而目的地正是 score MMA 后续将作为平坦的 `128 x HEAD_DIM` operand 读取的同一个 SMEM tile。该视图协调两者，无需任何拷贝：

```python
Q_smem_3d = Q_smem.view(SMEM_PIPE_DEPTH_Q, SEQ_Q_PER_TILE, GQA_RATIO, HEAD_DIM)
Tx.copy_async(
    Q_smem_3d[i_q, :, :, :],
    Q[batch_idx,
      m_start : m_start + SEQ_Q_PER_TILE,
      kv_head_idx * GQA_RATIO : (kv_head_idx + 1) * GQA_RATIO,
      :],
    **tma_copy_q,
)
```

K 和 V 永远不会在内存中被展开，而这正是 GQA 的全部意义：`kv_head_idx` 的单个 K/V tile 被打包到 Q 行中的所有 `GQA_RATIO` 个 query head 复用。输出侧镜像输入侧，在 epilogue 之后以匹配的 3D 视图将打包的行存回 `O[batch, seq, qo_head, dim]`。

其结果是 GQA 完全存在于 Q 加载和 O 存储的边界上。在计算路径内部，score MMA 仍然看到一个普通的 `128 x HEAD_DIM` Q tile，其余 tile-primitive 图不受影响。

## Tile 调度

调度器的工作是将每个 CTA 映射到一个 `(batch, kv_head, m_block)` attention 任务，而正确的策略取决于 masking 是否使这些任务的代价相等：

- 非 causal 模式使用 `FlashAttentionLinearScheduler`。每个任务做等量的工作，因此一个固定的 CTA 池按 `num_ctas` 步进就足以均匀地分配它们。
- Causal 模式使用 `FlashAttentionLPTScheduler`，因为 causal masking 使得工作极其不均：靠近开头的 Q block 大约 attend 到一个 K/V block，而靠近末尾的 attend 到所有 block。朴素的分片会让一些 CTA 远比其他 CTA 更晚完成，因此最长处理时间调度器会把重 block 提前加载，以均衡完成时间，同时仍然将相近的 batch/head 任务放在一起以获取 L2 locality。

尽管有这些差异，两个调度器暴露了相同的循环接口：

```python
while scheduler.valid():
    m_block_idx = scheduler.m_block_idx
    batch_idx = scheduler.batch_idx
    kv_head_idx = scheduler.head_idx
    # 处理一个 Q block 及其对应的 K/V block 范围
    scheduler.next_tile()
```

唯一的行为差异在于 `next_tile()` 做什么：在非 causal 模式下它将 CTA 推进到下一个任务，而在 causal 模式下它在当前任务结束后结束循环。无论哪种方式，这纯粹是一个调度决策：它选择 CTA **拥有哪个** attention tile，从不关心该 tile 如何计算。循环内部运行相同的本地原语：TMA load、score MMA、softmax、value MMA、correction、TMA store。

## 编译与验证

以上全部都是片段，因此为了把一切组装起来并实际运行 kernel，我们从 `tirx-kernels` 导入真正的 kernel，编译它，并对照 torch 参考进行检查。完整的 kernel，本章走过的每一部分都组装在一个文件中，位于 `tirx-kernels` 仓库的 [`flash_attention4.py`](https://github.com/mlc-ai/tirx-kernels/blob/main/tirx_kernels/attention/flash_attention4.py)。与 GEMM 验证 cell 有两处不同：Flash Attention 有一个更丰富的入口点（`get_flash_attention4_kernel`），并且它接受一个额外的 `profiler_buf` 参数给其内置的 profiler。这是本章需要运行的唯一一个 cell：

```python
import torch
import torch.nn.functional as F
import tvm
from tirx_kernels.attention.flash_attention4 import (
    get_flash_attention4_kernel, PROFILER_BUFFER_SIZE)

B, S, Hq, Hkv, D = 1, 1024, 32, 8, 128   # GQA: 32 query heads share 8 KV heads
Q = torch.randn(B, S, Hq, D, dtype=torch.float16, device="cuda")
K = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
V = torch.randn(B, S, Hkv, D, dtype=torch.float16, device="cuda")
O = torch.empty(B, S, Hq, D, dtype=torch.float16, device="cuda")
prof = torch.zeros(PROFILER_BUFFER_SIZE, dtype=torch.uint64, device="cuda")

kernel = get_flash_attention4_kernel(B, S, S, Hq, Hkv, D, is_causal=False)
target = tvm.target.Target("cuda")
with target:
    ex = tvm.compile(tvm.IRModule({"main": kernel}), target=target, tir_pipeline="tirx")
ex.mod(Q, K, V, O, prof)   # ex.mod takes torch tensors directly, like every other chapter
torch.cuda.synchronize()

# torch reference; enable_gqa lets the 32 query heads share the 8 KV heads
qt, kt, vt = (x.transpose(1, 2).float() for x in (Q, K, V))
ref = F.scaled_dot_product_attention(qt, kt, vt, enable_gqa=True).transpose(1, 2).half()
torch.testing.assert_close(O, ref, rtol=1e-2, atol=1e-2)
print(f"FA4: B={B} S={S} Hq={Hq} Hkv={Hkv} D={D}, non-causal -> PASS")
```

**预期输出**：`... -> PASS`。Kernel 以 fp32 累加 online softmax，但仍有几个不同的近似将其结果与高精度参考分开。包括输入和 operand 的 fp16 存储与舍入；基于 `exp2` 的 softmax 重表述（用 `scale_log2 = log2(e)/√d` 重新表述每个指数）；online-softmax 的重排序和每行 rescaling，将 block 以运行尺度而非一次性累加起来；以及最后输出回写时的 fp16 cast。此处选择的 `rtol`/`atol`——源 kernel 自身测试使用的相同容差——是为了覆盖所有这些因素与 torch 参考之间的差异，而非仅 fp16 舍入本身。因此如果你在此处看到真正的失败（而非边界上的接近失误），应将其视为指向 softmax 路径的路标：遗漏的 `s_ready` / `p_o_rescale` / `p_ready_2` 等待，或者 `row_max` / `row_sum` 更新未被 rescale 步骤应用。这些恰恰是本章投入 barrier 的那些 handoff。

## 与 GEMM 的差异

下表沿变化的轴比较了 FA4 与 GEMM：

| 方面 | GEMM | Flash Attention 4 |
|--------|------|-------------------|
| MMA 阶段 | 一个重复的 MMA | score MMA 和 value MMA |
| MMA 之间的工作 | 除 pipeline handoff 外无 | online softmax、masking 和 O rescaling |
| 运行状态 | 仅累加器 | row max、row sum、O 累加器 |
| 主要中间值 | 累加器 TMEM tile | S、P 和 O 的 TMEM tile 区域 |
| Warp 角色 | TMA 生产者、MMA 消费者、writeback | TMA load、MMA、softmax、correction、TMA store |
| Barrier | 主要是 load/compute/writeback handoff | 额外增加 score/softmax/value/correction handoff |
| 调度单元 | 输出矩阵 tile | attention 任务：`(batch, kv_head, m_block)` |

这些差异的每一个都追溯到我们在本章开头提出的结构性变化：第二个 MMA，中间夹着一个 softmax。而底层的 TIRx 契约则从未改变：

- tile primitive 说明什么 tile 在搬运或计算，
- 周围的 scope 说明哪些线程协作，
- layout 说明 tile 在哪里，
- barrier 说明下一角色何时可以消费它。

因此 FA4 比 GEMM 更难，不是因为依赖不同的硬件，而只是因为 tile 值和它们之间的 handoff 更多了。

## 练习

1. 与 GEMM 相比，FA4 的两个 MMA 阶段之间出现了什么新的 tile handoff？指出生产者、TMEM tile 和消费者。
2. 为什么 softmax 将 numerator tile `P` 写回 TMEM，而不是仅将其保留在寄存器中供 value MMA 使用？
3. 选择 `p_o_rescale` 或 `p_ready_2`。该 barrier 究竟证明了什么，如果 value MMA 跳过了那次等待，会出什么问题？

**动手试试：让你的 agent 选择一个未注释的 tile primitive，例如 epilogue 中的 `Tx.copy_async`、fp32 -> fp16 的 `Tx.cast`，或第二个 `gemm_pv` 子 MMA。索要其 scope / layout / dispatch / handoff 卡片，然后对照源代码的 guard、分配和等待来验证答案。**