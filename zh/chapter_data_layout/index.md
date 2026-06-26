(chap_data_layout)=
# 数据布局及其记法

:::{admonition} 概览
:class: overview

- **数据布局**（data layout）将张量的逻辑索引映射到物理位置，它决定了合并访问（coalescing）、bank conflict，以及一个引擎能否读取某个 tile。
- 本书使用统一的记法书写布局：`S[(shape) : (strides)]`，配合命名轴（named axes，如 `@laneid`、`@TLane` 等）以及表示广播或复制数据的 `R[...]` 复制项。
- Swizzle 是一种通过 XOR 运算重新映射地址的技术，用于消除 shared-memory 的 bank conflict。
:::

同样的数字，仅仅因为物理排列方式不同，在同一块 GPU 上的运行速度就能差出一个数量级。

原因在于，张量的逻辑索引对它的字节实际存放在哪里没有给出任何信息。硬件对摆放位置非常敏感：它决定了 32 个 lane 的 load 是合并（coalesce）成一次事务还是散开成 32 次，决定了它们的地址是落在不同的 memory bank 里还是碰撞在一起导致串行化，甚至决定了一个 tile 的字节排列是否能被 Tensor Core 读取。

机器学习程序通常用逻辑形状来描述张量。**数据布局**（data layout）补充了缺失的物理部分：它说明了逻辑索引为 `(i, j, …)` 的元素实际存放在哪里——无论是在 memory 中、在寄存器中，还是在其他某种硬件存储中。

本章介绍现代 GPU 编程中出现的主要布局。为了让讨论易于处理，我们开发了一种简洁的**记法**（notation），能够描述机器学习系统会遇到的各种场景下的布局。最后我们介绍 **swizzling**——一种让同一个 tile 的行访问和列访问同时变得高效的机制。

## 形状-步长模型

在讨论 GPU 特有的布局之前，不妨从最简单的一种开始，因为本章后续的所有内容都建立在它之上。布局的核心只有两个东西：一个**形状**（shape）和一组与之匹配的**步长**（strides）。我们将这对组合写作 `S[(shape) : (strides)]`，要找到某个逻辑索引对应的位置，只需取该索引与步长的点积。例如，一个按行优先存储的 4×4 矩阵看起来像这样：

```text
S[(4, 4) : (4, 1)]        addr(i, j) = i·4 + j·1
```

这不过是经典的 shape/stride 模型，只是写得更加紧凑（它是 CuTe 记法的行优先简化版本），后续的所有内容都建立在这之上。

事实上，你几乎肯定已经用过这个模型了。凡是写过 PyTorch 或 NumPy 的人都知道，因为这些库中的张量**就是**一个形状加上一段平坦存储上的步长（stride）：

```python
import torch
t = torch.arange(12).reshape(3, 4)
t.shape        # torch.Size([3, 4])
t.stride()     # (4, 1)        ← 正好是 S[(3, 4) : (4, 1)]
```

一旦你用这种眼光看张量，就会明白为什么那么多"重塑"操作根本不会碰数据。它们只是改写步长，然后返回一个指向同一段存储的**视图**（view）——最清楚的一个例子就是转置（transpose）或 permute：

```python
tt = t.permute(1, 0)               # 或 t.T
tt.shape                           # torch.Size([4, 3])
tt.stride()                        # (1, 4)        ← 步长交换了，没有数据移动
tt.data_ptr() == t.data_ptr()      # True，同一段字节
```

这里 `t.permute(1, 0)` 在**同一段** memory 上就是 `S[(4, 3) : (1, 4)]`：转置纯粹是步长的改变，一个字节都没有挪动。`reshape` 或 `view` 对一个连续张量也是同样的故事：新的形状和新的步长，仍基于旧的存储。（NumPy 的行为完全一致；唯一的区别是它的 `.strides` 以字节而非元素为单位计数。）

GPU 上的布局正是这样工作的，本章的其余部分实际上就是同一个思路的一系列变体：一个 tile 的映射（无论是映射到内存，还是——通过我们即将介绍的命名轴——映射到 lane 和寄存器）就是一段固定缓冲区上的步长规则，因此重新排列一个 tile 通常只是改变**布局**，而非复制。不过，我们需要小心这种推理的边界。零拷贝的故事在一个线性地址空间上的逻辑视图中是成立的；在 GPU 上，它只在新视图与现有的字节和所有权安排兼容时才成立。一旦你改变拥有某个元素的线程或寄存器，或者改变 SMEM 的 swizzle，通常就需要真正的数据搬移：load、store、shuffle、`ldmatrix`、transpose。

## Tile 布局

到目前为止，我们描述的都是整个张量的布局。然而 GPU kernel 很少同时操作整个矩阵；它们工作在较小的 tile 上，这些 tile 由硬件的不同部分负责加载、变换和计算。好消息是，分块（tiling）并不需要新的概念。它仍然只是一个布局，只不过多了几个维度。把一个 8×8 矩阵切成 2×4 的 tile，我们就得到一个 4D 布局，其坐标为 `(tile_row, row_in_tile, tile_col, col_in_tile)`，步长则选择使得每个 tile 保持连续：

```text
S[(4, 2, 2, 4) : (16, 4, 8, 1)]
```

一个逻辑索引 `(i, j)` 先变成 `(i//2, i%2, j//4, j%4)`，然后按步长求值。值得注意的是，这套记法无需任何特殊的"tile"概念就能表达分块：它还是之前的 shape–stride 模型，只不过把索引拆成了外层和内层坐标。

下面的交互可视化展示了逻辑矩阵索引如何被分解为 tile 坐标，然后映射到物理地址。

```{raw} html
<iframe src="../demo/tiled_layout.html" title="Tile layout: interactive address computation" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击一个格元即可看到其分块后的索引和地址。*

## 命名轴

到目前为止，`S[...]` 中的每个步长都代表线性 memory 中的一个偏移量，我们把地址当作该空间中的一个位置。然而在 GPU 上，数据可以存在于不止一个地方：除了 memory 之外，一个 tile 可能分布在 warp lane 之间、线程寄存器之间、或者 TMEM lane 和 column 之间。为了统一描述所有这些情况，我们为记法引入了**命名轴**（named axes）。其思路是让每个步长系数携带一个轴标签，指明它经过哪个空间：`@m` 表示普通 memory，`@laneid` 表示 warp lane，`@reg` 表示寄存器，`@warpid` 表示 warp，`@TLane` / `@TCol` 表示 TMEM 坐标。有了这些标签，单个布局不仅可以描述数据在 memory 中的位置，还可以描述数据如何在操作它的硬件资源上分布。

一旦 memory 标签变得显式，一个按行优先存储在 memory 中的 8×16 tile 就很简单了：

```text
S[(8, 16) : (16@m, 1@m)]
```

当一个布局描述的是**分布在各个线程上**而非放置在 memory 中的数据时，这些标签就开始体现其价值了。以 `S[(8, 4, 2) : (4@laneid, 1@laneid, 1@reg)]` 为例：它不再指向线性 memory，而是把行和列映射到 lane ID 和每个 lane 的寄存器。这里的 `laneid` 是指 warp 内的 lane 索引，即 `thread_index % warp_size`。这正是你在 {ref}`chap_layout_generations` 中会遇到的 tensor-core 寄存器 fragment。

下面的交互可视化展示了一个布局如何将张量元素分布在 warp lane 和每 lane 的寄存器上，而不是将它们放置在线性 memory 中。

```{raw} html
<iframe src="../demo/thread_register.html" title="Thread + register layout via named axes" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个基于 `@laneid` 和 `@reg` 的布局；点击格元查看它由哪个 lane/register 持有。*

## 分布式布局

命名轴之所以如此有用，是因为它们让我们能够在系统的多个层级上统一描述数据放置，包括**跨整个设备**的放置。我们刚刚在单个 GPU 内部用它们来描述 lane 和寄存器，但同样的思路可以向外延伸：`@gpuid_x` 和 `@gpuid_y` 这类轴可以指明数据在 GPU 网格中的位置，借助它们，这套记法能够捕获分布式训练和推理中出现的 sharding 模式。不过，这些轴还没有捕获**复制**（replication）——即数据被拷贝到多个地方的情况——因此我们增加了记法 `R[n : stride]`，其中 `R` 标记被复制的维度。例如，`R[2 : 1@gpuid_x]` 描述沿 `@gpuid_x` 轴的复制。把两者结合起来，一个表达式就可以同时实现张量在 2×2 GPU 网格上的 sharding 以及沿某一轴的复制：

```text
S[(2, 4, 8) : (1@gpuid_y, 8@m, 1@m)] + R[2 : 1@gpuid_x]
```

下面的 demo 展示了在一个小型 GPU 网格上的分区与复制组合模式。点击任意格元查看它由哪个设备持有，并观察 `@gpuid_x` 复制如何将一份相同的副本放置在配对的设备上；按钮可在完全 sharded、shard + replica 和 shard + offset 布局之间切换。

```{raw} html
<iframe src="../demo/tile_distributed.html" title="Distributed layout across a GPU mesh" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个分布在 2×2 GPU 网格上的布局；点击格元查看它由哪个设备持有。*

### Kernel 内复制模式：TMEM 中的 Scale Factor

我们刚才为 GPU 网格引入的复制维度 `R[...]` 并不仅限于多个设备。同样的构造也可以用来描述完全发生在单个 kernel 内部的事情：硬件**跨 lane 广播**的数据。Blackwell 的 block-scaled MMA（{ref}`chap_layout_generations`）就是一个很好的例子。它的 scale factor 存放在 TMEM 中：一个 128 行的 scale 向量只存放在 **32 个 TMEM lane** 上，逻辑行 `r` 映射到 TMEM lane `r % 32`，而 `r // 32` 沿着 column 方向排列。这 32 个已存储的 TMEM lane 随后沿着 TMEM `TLane` 轴**复制**，从 32 扩展到 128 个 TMEM lane，使得读取 warpgroup 中的四个 warp 各自在自己的 32-lane TMEM 窗口中看到一份副本。这是一个 `warpx4` 广播，我们用复制维度来表达它。读取操作则由这些 warp 中的线程执行：

```text
S[(32, …) : (1@TLane, …)] + R[4 : 32@TLane]
```

这就在 32 个 TMEM lane 的步长上得到了四个副本：TMEM lane `l`、`l+32`、`l+64` 和 `l+96` 持有相同的 scale factor。和之前一样，复制维度并不携带新的数据；它只是说"同一个值，出现在四个 TMEM-lane 位置上"，就像刚才 `@gpuid_x` 把一行广播到 GPU 网格上一样。

下面的交互 demo 同时展示了这两个步骤：先紧凑打包到 32 个 TMEM lane，然后 `warpx4` 广播到 128 个读取 lane。

```{raw} html
<iframe src="../demo/sf_tmem.html" title="Scale factors in TMEM: packing and warpx4 replication" loading="lazy"
        style="width:100%; min-width:1040px; height:560px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：点击一个 scale factor `SFA[m, sf]`；它先被打包到 TMEM 的 lane `m mod 32`、列 `(m // 32)·4 + sf` 位置，然后通过 `warpx4` 沿 `TLane` 轴广播到四个 lane 副本（`l`、`l+32`、`l+64`、`l+96`），每个 warp 一个 32-lane 窗口。*

每列内部的字节打包（`scale_vec` 1X/2X/4X 模式）以及 `cta_group::2` 拆分将在 {ref}`chap_layout_generations` 中详述。

已经了解 CuTe 的读者可以将本章的记法视为 CuTe 的行优先变体，并扩展了显式的硬件命名轴和专用的复制结构。

## Swizzle 布局

本章的最后一种布局是为了解决一个特定的硬件问题。GPU 上的 shared memory 被组织成 memory bank，当不同 lane 落在不同的 bank 上时，访问速度最快。当多个 lane 访问**同一个** bank 中的不同地址时，硬件别无选择，只能把它们串行化，我们就需要付出 **bank conflict** 的代价。

在张量程序中这很难避免，因为 memory 的访问并不是纯线性顺序。处理矩阵时，我们经常需要读取同一个 tile 的行切片和列切片，这就造成了一个真正的矛盾：对行访问高效的布局往往会在列访问时产生 bank conflict，而对列友好的布局又会伤害行访问。**Swizzling** 就是为打破这一矛盾而设计的技术。

Swizzle 背后的思路是对地址映射进行置换，通常是将列索引与行索引做 XOR 运算，从而使**行和列**的访问都分散到各个 bank 上。它提供的无冲突保证是特定情况下的：仅在匹配的元素宽度、swizzle 模式和访问模式（即某个引擎的描述符所期望的那种）下成立，而对于任意元素宽度或对齐方式则不保证。

下面的第一个交互 demo 让这一点变得具体。点击一个列索引，观察每个元素落在哪个 bank 上：在左侧纯行优先的 tile 中，一列会把所有八个元素都塞进同一个 bank，因此读取被串行化为八个周期；在右侧经过 XOR swizzle 的布局中，同一列分布在八个不同的 bank 上，只用一个周期就能读完。

```{raw} html
<iframe src="../demo/swizzle_8x8.html" title="8x8 XOR swizzle" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：一个 8×8 tile，在纯行优先布局中，按列访问会产生 bank conflict；经过 XOR swizzle 后则无冲突。*

这个小小的 8×8 例子抓住了核心思想，但真正的 GPU memory 的 bank 数量远比这个玩具图所暗示的要多。为了使 swizzling 在完整规模下工作，我们并不把整个 tile 当作一个整体来处理。相反，我们把 memory 切成小段，并在每个段内应用 swizzle 模式。实践中最常见的是 `SWIZZLE_128B`，它围绕 128 字节的段来组织，使得相同的行/列重映射技巧能自然地适配到 32-bank 的 memory 系统中。

下面的交互 demo 展示了这个具体的硬件 swizzle——`SWIZZLE_128B`——使得逐段重复的模式在泛化到各种格式之前就可见。

```{raw} html
<iframe src="../demo/swizzle_128B.html" title="SWIZZLE_128B layout" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：128 字节段内的 `SWIZZLE_128B` 模式；逐步点击读取周期，观察 `physical_sector = logical_sector XOR row` 如何将各列分散到不同的 bank 上。*

同样的思路超越了这个 128 字节的情况。为了简化可视化，我们接下来使用单一的色块来代表一个段，而不是绘制单个 bank。一般而言，硬件定义了一个很小的重复**原子**（atom），置换在其上施加，不同的 swizzle 模式选择不同的 atom 大小。`SWIZZLE_128B` 使用 8 × 128 B 的 atom，`SWIZZLE_64B` 使用 8 × 64 B 的 atom，`SWIZZLE_32B` 使用 8 × 32 B 的 atom；整个 tile 随后由所使用的 atom 来分块。

最后一个交互 demo 让你可以在这些格式之间切换（包括一个 16 B 交错模式），选择数据类型，并悬停在任意格元上以直接查看一个 atom 内的元素排列——这是推理某个 load/store 指令期望哪种 swizzle 时所需的恰当详细程度。

```{raw} html
<iframe src="../demo/swizzle_atom_general.html" title="Swizzle atom layout per format (128B/64B/32B)" loading="lazy"
        style="width:100%; min-width:1320px; height:640px; border:1px solid var(--pst-color-border, #d0d0d0); border-radius:6px;"></iframe>
```
*交互：选择一个 swizzle 格式（以及数据类型）来查看其 atom 形状（8 × N B）；悬停在格元上查看其元素如何被置换。*

那么你应该选哪种模式？经验法则：优先选择 tile 能填满的**最大** atom。一个 N 字节的 atom 需要 tile 的连续维度至少为 N 字节，且是它的倍数，因此 `SWIZZLE_128B` 只在某一行至少跨越 128 字节（即 64 个 `float16` 元素）时才适用。当条件满足时，它是默认选择，因为其 8 × 128 B 的 atom 覆盖了完整的 128 字节 bank line，从而将一列同时分散到全部 32 个 bank 上，在 fp16 下实现 8 行和 8 列同时无冲突访问。但当问题的形状迫使连续维度变得很小时，tile 不再能填满 128 B 的 atom，你就退而选择 `SWIZZLE_64B` 或 `SWIZZLE_32B`——即该行仍然能覆盖的最大 atom。

你永远不会手动去计算这些被置换的地址，而且有必要精确说明 swizzle 与 `S[...]` 记法的关系：它**不是**该仿射映射的一部分。它是一个独立的、非仿射的层，叠加在仿射映射之上。`S[...]` 布局将元素放在一个线性 memory（`@m`）地址上，然后 swizzle 对该地址进行置换——在 TIRx 布局 API 中写作 `ComposeLayout(swizzle, tile)`（{ref}`chap_tirx_layout_api`）。你的工作仅仅是选择一个与访问该 tile 的每个操作一致的 mode，然后让组合后的布局来完成剩下的事情。

这个组合后的布局也正是硬件所填充的布局，这正是 swizzling 和 tiling 结合在一起的地方。一个 TMA 描述符是多维的，单个三维盒子可以同时描述 tile 的 atom 分块以及每个 atom 内的 swizzle；一次 TMA load 随后逐个 atom 地布置 tile，并在写入 shared memory 时进行 swizzle（{ref}`chap_tma`），无需单独的 swizzle pass。每个引擎**要求**哪种 swizzle 是代际特定的，这正是下一章的主题。