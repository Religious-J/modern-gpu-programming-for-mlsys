(chap_tirx_layout_api)=
# TIRx Layout API

:::{admonition} 概览
:class: overview

- TIRx layout API 把 {ref}`chap_data_layout` 中的布局记号（layout notation）转化为编译器对象。核心对象是 `TileLayout`、`SwizzleLayout` 和 `ComposeLayout`。
- `TileLayout` 描述在具名硬件轴上的 affine placement，由 shard 规格 `S[...]`、replica 规格 `R[...]` 以及可选的 offset 构成。
- 一个 layout 将单个逻辑坐标映射到一个或多个物理坐标。`layout.apply()` 完成这一映射的计算。
- `SwizzleLayout` 描述用于避免 bank conflict 的基于 XOR 的 shared-memory swizzle。`ComposeLayout` 把一个 swizzle 叠放（compose）在一个 tile layout 之上。
- 预置的构造函数如 `tmem_datapath_layout`、`tcgen05_atom_layout` 和 `wg_local_layout` 覆盖了 kernel 中反复出现的硬件布局。
:::

{ref}`chap_data_layout` 引入了本书通篇使用的记号：一个 tile shape、一组在具名轴上的 stride，以及一个可选的 replication 项——用于那些被拷贝而非被 partition 的值。本章把这些记号转化为编译器所使用的 API。

目标是让纸面上的记号和 kernel 中的代码看起来几乎一样。当你写下类似这样的布局时：

```python
S[(128, 256) : (1@TLane, 1@TCol)]
```

你写下的并不只是一段解释。你正在构造一个 `TileLayout` 对象，它可以被附加到一个 buffer 上。此后，每一个操作该 buffer 的 tile 操作都可以从 layout 中读取其 placement。placement 只写一次、只检查一次，然后由编译器复用。

Layout 在从 pool 分配 buffer 时或声明 buffer 时附加：

```python
pool.alloc(shape, dtype, layout=layout)

T.decl_buffer(shape, dtype, scope=scope, layout=layout)
```

从那一刻起，该 buffer 便携带了其物理 placement。tile 操作无需重复声明每个元素位于何处。

Layout 对象都位于同一个模块中：

```python
from tvm.tirx.layout import (
    TileLayout,
    SwizzleLayout,
    ComposeLayout,
    S,
    R,
    laneid,
    warpid,
    tid_in_wg,
    TLane,
    TCol,
    m,
    tcgen05_atom_layout,
    tmem_datapath_layout,
)
```

这个 API 背后有一个核心思想。Layout 不必把一个逻辑索引映射到单一的物理地址。它把一个逻辑索引映射到一组在具名轴上的物理坐标。在通常情况下，这一组坐标只有一个元素。当存在 replication 时，同一个逻辑元素便会拥有多个物理 placement。

这就是为什么 layout 模型由三个部分组成：shard、replica 和 offset。Shard 放置元素。Replica 把它复制到额外的坐标上。Offset 则平移整个 placement。

## 通过例子理解 Layouts

下面的例子展示了 API 的基本形态。

TMEM 中的累加器可以写成 TMEM 轴上的直接 placement：

```python
acc = TileLayout(S[(128, 256) : (1@TLane, 1@TCol)])
```

这里逻辑行映射到 `TLane`，逻辑列映射到 `TCol`。在 {ref}`chap_tmem` 中，硬件坐标被称为 Lane 和 Col。在 TIRx layout 记号中，这些硬件轴写作 `TLane` 和 `TCol`。

一个 block-scaled MMA 的 scale factor 布局使用 replication：

```python
scale_factor_layout = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)] + R[4 : 32@TLane]
)
```

shard 把一个 32 行的 group 放在 TMEM 中。Replica 以 32 个 lane 为 stride 将该 group 重复四次，因此这个 32 行的 group 在完整的 128 个 lane 的 TMEM 空间中都可见。

一个 tensor-core 寄存器 fragment 可以分布在 lanes 和 warps 上：

```python
frag = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
)
```

同一个物理轴可以出现多次。在这个例子中，两个不同的 iter 都对 `laneid` 有贡献。若 stride 没有指明轴，则使用默认内存轴 `m`。

在实际的 kernel 中，常见的硬件布局通常来自于构造函数：

```python
acc = tmem_datapath_layout("D", 128, 256)

ld = tcgen05_atom_layout("32x32b", (128, 64), "float32")
```

这些构造函数返回普通的 `TileLayout` 对象。它们是便利工具，并非另一套独立机制。你可以检查返回的 layout，将其与其它 layout 组合，或者在形状不常见时手写底层的 `S[...]` 和 `R[...]` 形式。

## 交互式 Demo

在讨论机制之前，先有一个可以动手操作的具体东西会很有帮助。下面的 demo 允许你选择一个预设的 layout，编辑逻辑 shape 和 `S` 或 `R` 项，选择 dtype 和 swizzle mode，然后点击一个元素来查看它被哪个或哪些物理坐标所拥有。

```{raw} html
<p>
  <a class="reference external" href="../_static/tirx-layout-demo/index.html"
     target="_blank" rel="noopener"
     style="display:inline-block; padding:10px 18px; background:#3b82f6;
     color:#fff !important; font-weight:700; border-radius:8px;
     text-decoration:none;">▶ 全屏打开 demo ↗</a>
</p>
<iframe id="tirx-layout-demo-frame" src="../_static/tirx-layout-demo/index.html?notitle"
        style="width:100%; height:1040px; border:1px solid #dfe1e6;
        border-radius:10px; margin:10px 0 6px; display:block;"
        title="TIRx 交互式 layout demo" loading="lazy"></iframe>
<script>
// The demo (viz-base.js) posts its content height; size the iframe to fit so
// there is no inner scrollbar. This demo is responsive (fills the width), so
// only the height follows content.
(function () {
  var f = document.getElementById('tirx-layout-demo-frame');
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.type !== 'demoHeight' || !d.height) return;
    if (f && e.source === f.contentWindow) f.style.height = d.height + 'px';
  });
})();
</script>
```

这个 demo 很有用，因为 API 的大部分内容只不过就是 demo 所展示内容的精确版本。一个逻辑元素进入 layout。Layout 将其展平（flatten），在各 iter 上拆分，在具名轴上累加坐标，然后如有需要再应用 replication。

## TileLayout

`TileLayout` 是主要的 affine layout 对象。它通常使用和正文中相同的记法来书写：

```python
TileLayout(S[shape : strides])
```

`S` 项是 shard spec。你可以这样理解：获取一个具有该 shape 的逻辑 tile，并使用这些 stride 在具名轴上放置它。

当一个值需要出现在多个位置时，shard spec 可以用 replica spec 来扩展：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride])
```

还可以加上一个可选的 offset：

```python
TileLayout(S[shape : strides] + R[replica_shape : replica_stride] + offset)
```

在底层，这些部分由 iters 来表示。一个 iter 是一个三元组：

```text
(extent, stride, axis)
```

它描述了在一个具名轴上的分步行走（strided walk）。extent 表示该 iter 拥有多少个位置。stride 表示每一步走多远。axis 表示正在改变的是哪个硬件坐标。

一个 layout 包含三个部分。

### Shard

Shard，或称 `D`，是由 `S[...]` 构建的部分。它把逻辑索引按一个或多个 iters 进行划分，并产生基础的物理坐标。

例如：

```python
S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
```

有四个 shard iters。它们的 extent 分别为 `8`、`2`、`4` 和 `2`。它们的 stride 把数据放置在 `laneid`、`warpid`、再次是 `laneid`，以及默认内存轴 `m` 上。

这推广了普通的 shape-and-stride 法则。区别在于 stride 是附着在具名硬件轴上，而不是附着在单一的扁平地址上。

### Replica

Replica，或称 `R`，描述了同一个逻辑元素的额外物理副本。Replica iters 独立于逻辑索引。它们枚举硬件空间中的额外偏移。

例如：

```python
R[2 : 4@warpid]
```

创建了两个副本，在 `warpid` 轴上相隔四个 warp。

Replication 并非权宜之巧。它描述的是真实的硬件行为。某些数据会被广播到多个 warp、lane 或内存区域。逻辑到物理的映射自然能够支持这一点，因为一个逻辑元素可以映射到一组物理坐标。

### Offset

Offset，或称 `O`，是一个固定的坐标，会被加到每一个结果上。

例如：

```python
5@warpid
```

将整个 placement 在 `warpid` 轴上平移五个单位。

Offset 用于把一个 tile 放置在选定的基坐标上、保留某一片区域供独占使用，或者描述一个在同一个资源中紧跟在另一个 tile 后面的 tile。

### 组合起来

一个 layout 按顺序应用这三个部分。

首先，shard 计算基础坐标。然后 replica 将该坐标扇出（fan out）为零个或多个额外的副本。最后，offset 平移每一个坐标。

对于逻辑坐标 `x`，结果是：

```text
L(x) = { D(x) + r + O | r in R }
```

如果没有 replica，`R` 只包含零偏移，因此结果是单元素集。如果有 replica，结果包含每个 replica 位置对应的一个坐标。

在 TIRx 语法中，一个完整的 layout 可以看起来像这样：

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

从左往右读：shard 放置逻辑 tile，replica 在相距四个 warp ID 的地方创建第二个副本，offset 将整个平移到以 `warpid = 5` 为起点。

如果 iters 已经作为对象构建好了，同一个 layout 也可以直接构造：

```python
TileLayout.from_iters(shard, replica, offset)
```

大多数用户代码使用 `S[...]` 和 `R[...]` 记法，因为它更接近数学形式。

## 具名轴

Layout 中的轴并非匿名维度。每一个轴都命名了一个真实的硬件坐标或编译器级的 placement 坐标。

例子包括：

```text
bx, by, bz
cbx, cby, cbz
tx
warpid
laneid
wgid
tid_in_wg
wid_in_wg
m
P, F
Bank
TLane, TCol
```

Grid 轴如 `bx`、`by`、`bz` 将工作分配到 CTA 之间。Cluster 轴如 `cbx`、`cby`、`cbz` 将工作分配到 CTA cluster 内部。线程轴如 `tx`、`warpid`、`laneid`、`tid_in_wg`、`wid_in_wg` 描述一个 CTA 或 warpgroup 内的所有权。轴 `m` 是默认的线性内存轴。`P` 和 `F` 用于二维 scratchpad 风格的 placement。`Bank` 命名 shared memory bank。`TLane` 和 `TCol` 是 TMEM Lane 和 Col 坐标在 TIRx layout 中的名称。

轴的名称是 layout 的一部分。这一点很重要，因为具有相同整数值的两个坐标可能代表不同的硬件含义。`1@tx` 和 `1@tid_in_wg` 不一样。`1@laneid` 和 `1@TLane` 不一样。Layout 让这些含义始终明确。

## 正向映射

评估一个 layout，意味着接受一个逻辑坐标并计算出它物理上落在哪里。API 方法是：

```python
layout.apply(*coord)
```

对于没有 replication 的 layout，结果是一个坐标字典。有 replication 时，结果是一个坐标字典的集合。坐标字典将轴名映射到整型位置，例如：

```python
{"laneid": 7, "warpid": 2, "m": 1}
```

评估规则分四步。

第一步，按 row-major 顺序展平逻辑坐标。对于逻辑坐标：

```text
x = (x0, x1, ..., xr-1)
```

在一个逻辑 shape 内：

```text
(S0, S1, ..., Sr-1)
```

其 flat index 为：

```text
flat = x0 * S1 * S2 * ... * Sr-1
     + x1 * S2 * ... * Sr-1
     + ...
     + xr-2 * Sr-1
     + xr-1
```

第二步，将该 flat index 按 shard extent 拆分。如果 shard extent 为：

```text
(e0, e1, ..., en-1)
```

则拆分产生分量：

```text
c0, c1, ..., cn-1
```

使用与 shard extent 相同的 row-major 顺序。

第三步，将每个分量以其 stride 累加到对应的轴上。如果 shard iter `k` 的 extent 为 `ek`、stride 为 `sk`、轴为 `ak`，那么分量 `ck` 贡献：

```text
ck * sk @ ak
```

所有对同一轴的贡献相加。然后加上 offset。

第四步，应用 replica iters。每个 replica iter 贡献一个独立于逻辑坐标的额外偏移。如果有多个 replica iters，layout 会枚举所有组合。

这条规则的一个有用推论是：layout 不需要硬编码输入 shape。它只需要逻辑 tile 的元素总数与 shard extent 的乘积相等。一旦满足这一点，展平与拆分就定义了该映射。

## 案例研究：Tensor Core 寄存器 Tile

考虑一个逻辑 `(8, 16)` tile 分布在两个 warp、每个 warp 32 个 lane 上。每个 lane 拥有一个小的寄存器 fragment。寄存器槽位由默认内存轴 `m` 表示。

```python
layout = TileLayout(
    S[(8, 2, 4, 2) : (4@laneid, 1@warpid, 1@laneid, 1)]
    + R[2 : 4@warpid]
    + 5@warpid
)
```

取 `(8, 16)` tile 中的一个逻辑元素 `(i, j)`。

Row-major flat index 为：

```text
flat = 16 * i + j
```

按 shard extent `(8, 2, 4, 2)` 拆分得到：

```text
c0 = i
c1 = floor(j / 8)
c2 = floor(j / 2) mod 4
c3 = j mod 2
```

Shard 的贡献为：

```text
laneid = 4 * c0 + c2
warpid = c1
m      = c3
```

加上 offset `5@warpid` 后，变为：

```text
laneid = 4 * i + floor(j / 2) mod 4
warpid = floor(j / 8) + 5
m      = j mod 2
```

Replica 项：

```python
R[2 : 4@warpid]
```

给 `warpid` 加上 `0` 或 `4`。因此完整的映射为：

```text
laneid = 4 * i + floor(j / 2) mod 4
warpid = floor(j / 8) + 5 + 4 * r, where r in {0, 1}
m      = j mod 2
```

Shard 将 tile 放置在 warp 5 和 6 上。Replica 再将其复制到 warp 9 和 10。因此同一个逻辑元素出现在两个 warp 位置上。

这个例子说明了为什么模型使用物理坐标的集合。Replication 很难自然地表示为一个从物理坐标到逻辑坐标的函数。它自然地表示为从一个逻辑坐标到多个物理坐标的函数。

## 案例研究：Blackwell Tensor Memory

同样的 layout 模型也适用于内存放置。轴不必是线程轴，可以是内存轴。

TMEM 通过硬件 Lane 和 Col 坐标来寻址。在 TIRx layout 记法中，这些轴写作 `TLane` 和 `TCol`。

考虑以下 layout：

```python
layout = TileLayout(
    S[(2, 128, 112) : (112@TCol, 1@TLane, 1@TCol)]
)
```

如果逻辑 tile shape 为 `(2, 128, 112)`，则拆分后的分量就是逻辑坐标本身。对于元素 `(a, l, c)`，映射为：

```text
TLane = l
TCol  = 112 * a + c
```

extent 为 128、stride 为 `1@TLane` 的 iter 填满了 128 个 TMEM Lane 行。extent 为 2、stride 为 `112@TCol` 的 iter 与 extent 为 112、stride 为 `1@TCol` 的 iter 一起覆盖了 224 列：

```text
TCol in [0, 224)
```

224 列的跨度是有意为之。TMEM layout 不必是 2 的幂。一个 block-scaled FP8 GEMM 可能选择 224 列的累加器，因为完整的 256 列 tile 不足以在 TMEM 中同时容纳两个累加器 stage 加上 scale factors。Layout API 能够直接表达这种形状。

## Scale Factor Layout

上面的累加器 layout 是一个纯 placement。每个逻辑累加器元素映射到一个 TMEM 坐标。Block-scaled MMA 的 scale factors 则不同，因为同一物理 group 可能需要在多个 warp 窗口上都可见。这正是 replication 发挥作用之处。

一个紧凑的 scale factor layout 可以写成：

```python
scale = TileLayout(
    S[(32, sf_per_mma) : (1@TLane, 1@TCol)]
    + R[4 : 32@TLane]
)
```

Shard 把一个 32 行的 scale-factor group 放置在 TMEM 中：

```text
TLane = r
TCol  = s
```

对于逻辑 scale 坐标 `(r, s)`。

Replica 项创建了四个副本，彼此相隔 32 个 lane：

```text
TLane = r + 32 * q, where q in {0, 1, 2, 3}
TCol  = s
```

因此这个 32 行的 group 在 TMEM lane 0-31、32-63、64-95 和 96-127 上都可见。这就是 `warpx4` broadcast 模式（{ref}`chap_layout_generations`）。四个 warp 大小的 TMEM lane 窗口各自都看到相同的 scale-factor group。

在完整的 block-scaled MMA layout 中，这个 atom 与 M 行和 K 个 scale-factor group 上的外层 iters 组合在一起。多个 scale factor 还可能被打包到一个 32 位的 `TCol` 单元格中，具体取决于 scale factor 的 dtype。例如，fp8 scale factors 可以把四个值打包到一个 32 位列单元格中。可选的 stride 为 0 的 reuse 以及 pipeline-depth iters 随后可以描述 scale 在多个 MMA 和 double buffering 间的复用。

关键在于，同一个 `TileLayout` 模型同时描述了这两种情况。累加器是 TMEM 中的单一 placement。Scale factors 是同一 TMEM 地址空间中的复制（replicated）placement。

## 预置 Layouts

大多数 kernel 并非手写每一个硬件布局。TIRx 为那些反复出现的布局提供了构造函数。

```python
tmem_datapath_layout(datapath, rows, cols)
```

返回 `tcgen05.mma` 所写的 TMEM 累加器 layout。`datapath` 参数选择行放置模式。例如，`"D"` 对应 `M = 128` 的恒等风格 placement，而 `"F"` 对应 `M = 64` 的分散 placement。

```python
tcgen05_atom_layout(instr_shape, tensor_shape, dtype)
```

返回由 `tcgen05.ld` 或 `tcgen05.st` atom 搬运的寄存器 tile layout。指令 shape 的例子包括 `.32x32b`、`.16x64b`、`.16x128b` 及相关形式。在 DSL 层面上这是一个 warpgroup-distributed tile。在下变换（lowering）过程中，它变成四条 warp-collective 的 `tcgen05.ld` 或 `tcgen05.st` 指令，每个 warp 一条，各处理自己的 32 个 TMEM lane。

```python
wg_local_layout(cols, rows=128)
```

返回一个 warpgroup-local 的寄存器 tile，通常在 `tid_in_wg` 上每线程一行。

这些辅助函数的存在是为了避免手写重复出现的常见硬件映射。它们并没有隐藏模型。每个辅助函数都返回一个普通的 `TileLayout`，它由上面描述的相同的 `S` 和 `R` 片段构建而成。

## SwizzleLayout 与 ComposeLayout

`TileLayout` 是 affine 的。它能够表达在具名轴上的 stride、replication 和 offset。这对于很多 placement——包括线程 fragment、TMEM tile 以及紧凑的 scale-factor layout——已经足够。

Shared memory swizzle 则需要别的东西。用于避免 bank conflict 的 swizzle 不是一个 affine stride 模式。它是基于 XOR 的线性 shared-memory 地址排列。

因此 TIRx 将 swizzle 作为一个单独的 layout 对象来维护：

```python
SwizzleLayout(...)
```

并将其与 tile layout 组合：

```python
ComposeLayout(swizzle, tile)
```

Tile layout 首先产生线性内存地址。然后 swizzle 对该地址进行置换。将这两层分开，比把 XOR 置换强行塞入 affine layout 模型更为干净。

## 为什么需要 Swizzle

Shared memory 被划分为 32 个 bank，每 bank 字宽为 4 字节。当一次访问的各 lane 触及同一个 bank 中不同地址时，该访问会因 bank conflict 而被串行化。

一个普通的 row-major tile 会结构性地产生这种冲突。考虑一个 `(8, 64)` float16 tile，row-major layout：

```python
TileLayout(S[(8, 64) : (64@m, 1@m)])
```

逻辑元素 `(i, j)` 的线性元素地址为：

```text
m = 64 * i + j
```

每行有 64 个 float16 值，即 128 字节。这正好是一个完整的 shared memory bank line。如果一个 warp 沿着固定 `j` 的列向下读，每步行进一个完整的 128 字节行。Bank 索引重复出现，因此列读取在跨行时塌缩到同一个 bank 上。

Swizzle 通过让低位地址依赖于更高的行位来改变这一点。本会反复落在同一 bank 上的列，被分散到了不同的 bank 上。

## Swizzle 变换

`SwizzleLayout` 由三个整型参数控制：

```text
per_element = M
swizzle_len = B
atom_len    = S
```

输入是线性元素地址 `m`。

`m` 的低 `M` 位保持不变。这保留了一个小型的连续元素组。较高位被下移到一个临时值：

```text
x = m >> M
```

然后 `x` 的 `[S, S + B)` 位置的位组与 `[0, B)` 位置的位组做 XOR。Swizzled 地址随后由不变的低 `M` 位拼回而成。

等价地：

```text
mask = (1 << B) - 1

low  = m & ((1 << M) - 1)
x    = m >> M
x2   = x ^ ((x >> S) & mask)

addr = (x2 << M) | low
```

为了使 layout 结构良好，`S` 必须不小于 `B`。

此变换的目的不在于改变 tile 中包含哪些逻辑元素。它改变的是这些元素在 shared memory 中的落点。MMA 仍然读取相同的逻辑 tile。Swizzle 让物理 bank 模式变得更优。

## 选择 Swizzle 参数

在常规使用中，swizzle 参数由 dtype 和 shared-memory swizzle mode 决定。常见的模式有 32 字节、64 字节和 128 字节 swizzle。

`per_element` 参数的选择使得一个小型的、向量大小的组保持连续。对于 float16，一个 16 字节的向量包含 8 个元素，因此：

```text
M = log2(8) = 3
```

对于 128 字节 swizzle，layout 使用：

```python
SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)
```

这保持了 16 字节向量组的完整性，同时仍然足以改变更大的 shared-memory 地址模式，以打破列方向的 bank conflict。

大多数代码不应手动推导这些参数。Dtype 和 descriptor mode 通常就已经决定了它们。对程序员而言重要的是，TIRx layout 中的 swizzle、TMA descriptor 以及 MMA 预期三者要一致。

因此，一个 swizzled shared memory 分配看起来像：

```python
tile = TileLayout(S[(8, 64) : (64@m, 1@m)])
swizzle = SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)

layout = ComposeLayout(swizzle, tile)
```

组合后的 layout 就是附加给 shared memory buffer 的那个对象。

## 元素的 Bank 与 Line

要判断一个 swizzle 是否有帮助，需要将 swizzled 后的元素地址换算回 shared memory bank。

设 `addr` 为 swizzled 后的元素地址，`b` 为元素大小（以字节计）。字节地址为：

```text
byte = addr * b
```

Bank 为：

```text
bank = floor(byte / 4) mod 32
```

128 字节的 bank line 为：

```text
line = floor(byte / 128)
```

对于 float16，`b = 2`，因此 bank 公式变为：

```text
bank = floor(addr / 2) mod 32
```

这就是下面算例中使用的公式。

## 算例：`(8, 64)` float16 Tile 上的 128B Swizzle

回到 row-major float16 tile：

```text
m = 64 * i + j
```

使用：

```python
SwizzleLayout(per_element=3, swizzle_len=3, atom_len=3)
```

变换变为：

```text
x    = m >> 3
addr = ((x ^ ((x >> 3) & 7)) << 3) | (m & 7)
```

由于：

```text
m = 64 * i + j
```

我们可以写出：

```text
q = floor(j / 8)
r = j mod 8
```

且 swizzled 地址为：

```text
addr = 64 * i + 8 * (q xor i) + r
```

现在看列 `j = 0`。那么 `q = 0`、`r = 0`，因此：

```text
addr = 72 * i
```

对于 float16，bank 为：

```text
bank = floor(addr / 2) mod 32
```

因此八行映射为：

```text
i = 0: bank 0
i = 1: bank 4
i = 2: bank 8
i = 3: bank 12
i = 4: bank 16
i = 5: bank 20
i = 6: bank 24
i = 7: bank 28
```

该列现在触及了八个不同的 bank。冲突消失了。

如果不做 swizzle，同一列的地址为：

```text
m = 64 * i
```

因此：

```text
bank = floor(64 * i / 2) mod 32 = 0
```

每一行都落在 bank 0 上，因此访问被串行化。Swizzle 仅仅改变了物理 placement，但这足以将列访问变为无冲突的。

这一保证依赖于按照设计方式来使用 swizzle。Dtype、swizzle width 和访问 shape 必须与 TMA 和 MMA descriptor mode 匹配。128 字节的 float16 swizzle 是针对相关的 16 字节行块和 Tensor Core 访问模式而设计的。它并非保证任意的 shared memory 访问都变得无冲突。本章开头的 demo 让这一点可视化：选择一个 dtype 和 swizzle mode，观察一列在没有 swizzle 时塌缩到一个 bank 上，然后在应用匹配的 swizzle 后散布到多个 bank 上。

## 设计原则

Layout API 遵循三个设计选择。

第一，它支持通用的形状。硬件 tile 不总是 2 的幂。Global tensor、shared memory stage、TMEM 累加器和 scale-factor buffer 的形状往往来自容量限制或算法选择。Layout 模型将这些形状视为正常情况。

第二，映射方向是从逻辑坐标到物理坐标。这个方向很重要，因为 replication 很常见。一个逻辑元素可能存在于多个物理位置。逻辑到物理的映射直接将其表示为一组坐标。

第三，硬件轴是显式的。Layout 不使用匿名维度再依赖上下文事后解释。`tx`、`tid_in_wg`、`laneid`、`warpid`、`TLane` 和 `TCol` 之间的区别被直接写入了 layout 本身。

合法性和可行性检查并非 layout 对象自身的职责。Layout 可以说明数据被放在哪里。更高级的 tile primitive 则决定给定操作能否合法且高效地使用该 placement。这一分离使 layout API 保持小巧，同时仍然为编译器提供足够的信息来调度真实的硬件操作。