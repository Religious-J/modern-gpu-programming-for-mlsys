(chap_tma)=
# 异步数据搬运：TMA

:::{admonition} 概览
:class: overview

- TMA 是一个硬件引擎，负责在 global memory 和 shared memory 之间异步搬运 tile。单个线程发起 copy，由引擎搬动字节。
- TMA copy 由一个 tensor-map 描述符定义。该描述符告知引擎 global tensor 的形状、stride、tile 坐标以及 shared-memory swizzle 模式。
- 在 load 路径上，TMA 在写入 shared memory 时可以 swizzle 该 tile，使 tile 以 Tensor Core 所期望的布局落地。
- TMA load 通过一个带字节计数追踪的 mbarrier 来完成。TMA store 则使用 commit group 和 wait group。
:::

Tensor Core 只有在数据就绪时才能发挥作用。在 GEMM 或 attention kernel 中，一旦流水线填满，数学计算可能变成 compute-bound（{ref}`chap_performance`），但流水线只有当下一个 operand tile 及时到达时才能保持满负荷运转。

过去搬运 tile 的方式是让线程自己动手。每个线程计算地址、从 global memory 发出 load、再把值存入 shared memory。这样做可以工作，但它把 warp 指令消耗在了地址计算和搬运簿记上，而非计算本身。同时，这也让拷贝路径暴露在理应供 Tensor Core 使用的同一批 warp 的指令流中。

Tensor Memory Accelerator（TMA）把这项工作移到了一个硬件 copy 引擎中。一个线程发射一次 tile copy，copy 引擎随即在 global memory 和 shared memory 之间异步搬运一个矩形 tile。在引擎搬运字节的同时，CTA 中的其余部分可以继续做其他工作。

TMA 还处理了部分布局问题。Tensor Core 在 shared memory 中需要的不仅仅是正确的数值，还需要它们以正确的 shared-memory 布局存在。在 load 路径上，TMA 可以在写入 tile 时施加一个 shared-memory swizzle，让 tile 直接以后续 MMA 所期望的布局落地。

```{raw} html
<div style="overflow-x:auto;">
<iframe src="../demo/tma_intro.html" title="TMA: the Tensor Memory Accelerator" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：TMA 将一个 tile 从 global memory 拷贝到 shared memory。切换 swizzle 模式，悬停在某个源单元格上查看它在 shared memory 中的落地位置。*

## 单线程发起，硬件搬动 Tile

一次 TMA copy 始于一个发起线程。该线程不会遍历 tile 中的所有元素。它给硬件提供一个拷贝描述，然后 TMA 引擎完成实际的传输。

主要输入是一个 tensor-map 描述符。该描述符描述了 global tensor 以及如何从其中读取一个 tile。它记录了 tensor 形状、stride、元素大小、tile 形状和 swizzle 模式等信息。发起线程还要提供 tile 应在 shared memory 中落地的地址。

指令发出后，拷贝异步执行。发起线程可以继续执行。CTA 中的其他线程也可以继续。传输现在由 TMA 引擎负责，而非一轮普通的 load 和 store 指令。

这使得 kernel 有两条不同的方式来表达同一逻辑操作"拷贝这个 tile"。

一条路径是线程拷贝。线程协作从 global memory 加载数据并存储到 shared memory。这赋予 kernel 对每次访问的直接控制，但它消耗线程指令和寄存器用于地址计算。

另一条路径是 TMA copy。一个线程发起传输，硬件 copy 引擎执行矩形拷贝。这是大型规整 tile 的自然选择，尤其是 Tensor Core kernel 所使用的 operand tile。

这两条路径有不同的同步规则和不同的性能行为。在它们之间做选择是一个 dispatch 决策。layout 告诉 kernel 想要什么样的内存排布，scope 告诉它哪些线程或 CTA 参与其中，dispatch 决定拷贝是由普通线程代码实现还是由 TMA 实现。

## Swizzled 布局

搬动 tile 还不够。tile 还必须以 Tensor Core 能够高效读取的布局放置在 shared memory 中。

这就是 TMA swizzling 发挥作用的地方。当 TMA 将 tile 写入 shared memory 时，它可以对 shared-memory 的地址模式进行排列。global memory 中的 tile 仍然是一个逻辑矩形，但 shared memory 中的目标布局可以进行 swizzle。

swizzle 模式是 TMA 描述符的一部分。描述符一旦设定，发起线程无需手动施加 swizzle。引擎会在字节写入 shared memory 时自动施加。

重要的要求是一致性。TMA 描述符、shared-memory tile 布局以及后续的 MMA 指令必须描述相同的布局（{ref}`chap_data_layout`）。如果 TMA 用一种 swizzle 写入 tile，而 MMA 以另一种 swizzle 读取它，硬件仍然会精确执行被要求的操作——只是字节排布对计算而言是错误的。

正是在这里，布局符号不再仅仅是簿记工具。DSL 所使用的布局必须与 TMA 描述符和 Tensor Core 指令所使用的硬件布局一致。例如，如果 kernel 说某个 operand tile 采用 128 字节 swizzle 布局存储，那么 TMA 描述符必须使用对应的 swizzle 模式，MMA dispatch 也必须期望同样的 shared-memory 排布。上面的 demo 允许你在无 swizzle 和 128 字节 swizzle 之间切换；悬停在某个源元素上查看施加 swizzle 后的落地位置。

理解 swizzle 的一个有用方式是：TMA 并没有改变逻辑 tile，它改变了逻辑元素在 shared memory 中的物理排列位置。后续的 MMA 仍然消费同一个逻辑 A 或 B tile。swizzle 仅决定该 tile 如何在 shared memory bank 之间排布。

## 用于 Tiling 与 Swizzling 的 3D TMA

普通的 TMA copy 搬运一个平坦的 2D tile，但 Tensor Core 所期望的 shared-memory 布局通常是 *tiled* 的——即划分为 swizzle atom（来自 {ref}`chap_data_layout` 的 8 × 128 字节 atom）。TMA 通过一个额外的描述符维度来处理这一点。**3D TMA** 将 shared-memory 盒子描述为 `(group, row, col)`，其中 group 维度在 atom 之间步进，内部两维在一个 atom 内寻址。一次 3D copy 既将 tile 按 atom 逐块排布（tiling），又在每个 atom 内部施加 swizzle，从而使数据以 MMA 所期望的布局直接到达，无需单独的 tiling 或 swizzle 处理。

```{raw} html
<div style="overflow-x:auto;">
<iframe class="demo-tma3d" src="../demo/tma_3d.html" title="Tiling and swizzling with 3D TMA" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
```
*交互：一次 3D TMA copy，以 (group, row, col) 寻址，tiling 进带 swizzle 的 shared memory。*

选择 swizzle *格式* 与这一 tiling 紧密相关。更宽的 swizzle 将一列散布到更多 bank 上，因此 128 字节 swizzle 在条件允许时是默认选项，但一个 N 字节的 atom 需要 tile 的连续维度来填满它。一个因形状约束而较小的 tile 因此无法使用 128 字节 swizzle，必须降至 64 字节或 32 字节：经验法则是选择 tile 能填满的最大 swizzle（{ref}`chap_data_layout`）。下面的 demo 直接展示了这一约束：对一个 16 × 16 tile 施加 128 字节 swizzle，只有当 tile 被拆分为匹配 atom 的 16 × 8 组时才能消除 bank conflict。

```{raw} html
<div style="overflow-x:auto;">
<iframe class="demo-tma3d" src="../demo/tiling_constraint.html" title="Swizzle imposes a tiling constraint" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
</div>
<script>
(function () {
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.type !== 'demoHeight' || !d.height) return;
    document.querySelectorAll('iframe.demo-tma3d').forEach(function (f) {
      if (e.source === f.contentWindow) f.style.height = d.height + 'px';
    });
  });
})();
</script>
```
*交互：一个 16 × 16 tile 上的 128 字节 swizzle，在 tiled 成 16 × 8 组后消除 bank conflict。*

## 完成：Load

拷贝是异步的，因此仅仅发起它还不够。消费方不能因为 TMA 指令已经发出就去读 shared-memory tile。tile 只有在引擎完成字节写入后才安全可读。

对于 TMA load，完成信号是一个 `mbarrier`（{ref}`chap_async_barriers`）。

通常的流程是：

1. 初始化或重用流水线段的一个 `mbarrier`；
2. 告知 barrier TMA 传输预期写入的字节数；
3. 发起 TMA load；
4. 让 TMA 引擎在字节陆续到达时更新 barrier；
5. 消费方在读取 shared-memory tile 之前等待 barrier phase 翻转。

字节计数通过如下操作设定：

```text
mbarrier.arrive.expect_tx(bytes)
```

这做了两件事。它记录了预期的传输大小，同时也完成了发起线程在 barrier 上的到达（arrival）。barrier 并不会仅仅因为这次调用就完成。它仍然等待 TMA 引擎报告预期字节已经到达。

随着传输推进，引擎对 barrier 执行 complete-tx 更新。barrier 的 phase 只有在两个条件都满足时才会翻转：到达计数已满足，且待处理字节数归零。

消费方随后等待该 barrier。一旦等待在预期的 phase 上完成，shared-memory tile 就绪了。此时 MMA 路径可以安全地读取它。

![TMA load synchronization flow](../img/tma_sync_flow.png)

这就是其他异步生产者-消费者交接所使用的同一 barrier 模型。生产者是 TMA 引擎，消费者是 MMA 路径或任何其他读取 shared-memory tile 的代码。barrier 是它们之间的显式交接点。

## 完成：Store

TMA store 反向搬运数据，从 shared memory 到 global memory。它们也是异步的，但完成机制不同。

TMA load 通常为同一 kernel 内部的消费方供给数据。MMA 路径需要知道 shared-memory tile 何时就绪。这就是 load 路径使用 `mbarrier` 的原因。

TMA store 通常将最终数据写出到 global memory。通常没有内核内的消费方在立即等待 store 的结果。kernel 主要需要知道的是何时可以安全地重用 shared-memory buffer 或结束 store 序列。

为此，TMA store 使用 commit group 和 wait group。kernel 发起一个或多个 store，提交该 group，之后等待该 group 排空。等待完成后，从 kernel 的角度来看，该 group 中的 store 已经完成，store 所使用的 shared-memory 区域可以安全地重用。

因此规则很简单：

```text
TMA load:  通过带字节计数追踪的 mbarrier 等待
TMA store: 通过 commit group 和 wait group 等待
```

两种机制在不同的交接点服务于同一目的。Load 需要使 shared-memory tile 对后续消费方可读。Store 需要确保传出传输已完成，kernel 才能重用源存储空间或依赖 store 已排空。

## TMA 对流水线的重要性

TMA 在作为流水线的一部分时最为有用。kernel 可以在 Tensor Core 计算当前 tile 的同时，为未来的 tile 发起 load。load 在后台运行，计算在前台运行。当未来的 tile 变成当前 tile 时，barrier 将两者连接起来。

一个典型的 GEMM 循环反复使用这一结构。shared memory 的一个阶段保存着当前被 MMA 消费的 tile。另一个阶段正在被 TMA 填充。随着循环推进，角色轮换。在 MMA 读取某个阶段之前，它等待该阶段的 load barrier。在 TMA 覆写某个阶段之前，kernel 确保之前的消费者已经用完它。

这就是为什么 TMA 和 `mbarrier` 在 Blackwell 和 Hopper 风格的 kernel 中通常成对出现。TMA 为 kernel 提供了一个异步 copy 引擎，barrier 则为 kernel 提供了一种精确知晓拷贝字节何时就绪的方式。