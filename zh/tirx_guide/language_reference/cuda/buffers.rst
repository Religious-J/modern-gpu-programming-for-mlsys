..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

Buffer 与内存
==================

参数 buffer 通过 ``T.match_buffer`` 绑定；临时 buffer（scratch buffer）在函数体内通过下面两种声明 API 之一创建。用 ``A[i, j]`` 索引 buffer，用 ``A[m0:m0+BM, 0:BK]`` 切片（得到一个 ``BufferRegion`` ），用 ``A.ptr_to([i, j])`` 或裸数据指针 ``A.data`` 取指针。

声明 Buffer
-------------

创建 buffer 有两个基本 API：

- ``T.alloc_buffer(shape, dtype, scope=..., ...)``— **分配新存储** （产生一个 ``AllocBuffer`` 节点）并返回该 ``Buffer`` 。 ``T.alloc_shared``/``T.alloc_local`` 只是 ``alloc_buffer`` 分别传了 ``scope="shared"``/``scope="local"`` 。
- ``T.decl_buffer(shape, dtype, data=..., ...)``— **声明一个 view** 在已有指针 ``data`` 之上（不分配存储）；用于别名或重新解释存储——比如一个 pool 的子区域，或一个 tensor-memory 地址。如果传 ``data=None`` ，它也会分配，行为同 ``alloc_buffer`` 。

buffer 的 ``data`` 指针是一个不可变的 ``Var`` （ ``alloc_buffer`` 定义它； ``decl_buffer`` 接受一个）。要让 buffer 背后指向一个指针 **表达式** ，需要先绑定它——见 :doc:`data_types` 。

两者共享同一个描述符；最重要的参数如下：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 参数
     - 含义
   * - ``dtype``
     - 元素类型 — ``"float32"`` 、 ``"float16"`` 、 ``"float4_e2m1fn"`` 、……
   * - ``shape``
     - 逻辑形状（一个 extent 元组）
   * - ``layout``
     - 物理映射（:ref:`TileLayout <chap_tirx_layout_api>` ）； ``"default"`` = 密集行优先
   * - ``elem_offset``/``allocated_addr``
     - ``elem_offset`` （或 ``byte_offset`` ）在 ``data`` 之上放置一个带偏移的 **view** ； ``allocated_addr`` 携带预分配的地址（tensor memory）
   * - ``align``
     - 数据指针对齐，以字节为单位

``scope`` 参数选择内存空间：

.. list-table::
   :header-rows: 1
   :widths: 26 22 52

   * - Scope
     - 简写
     - 内存
   * - ``"global"``
     - （默认）
     - 设备全局内存（device global memory）
   * - ``"shared"``
     - ``T.alloc_shared``
     - 静态共享内存（static shared memory， ``__shared__`` ）
   * - ``"shared.dyn"``
     - （pool）
     - 动态共享内存（pooled — 见下文）
   * - ``"local"``
     - ``T.alloc_local``
     - 每线程寄存器（per-thread registers）
   * - ``"tmem"``
     - （TMEM pool）
     - Blackwell tensor memory（见下文）

.. code-block:: python

    A = T.match_buffer(A_ptr, (M, K), "float16", align=16)   # 参数 buffer
    As = T.alloc_shared((BM, BK), "float16")                 # 新建 shared tile
    acc = T.alloc_local((4,), "float32")                     # 寄存器累加器
    view = T.decl_buffer((BM, BK), "float16", data=As.data)  # As 的一个 view

**一个基于 ptr 的 buffer 本质上就是指针之上的元数据。** 对于任何非 tmem buffer，声明就是指针加 layout，索引解析为地址::

    addr(buffer[coord]) = buffer.data + elem_offset + layout.apply(coord, shape=shape)["m"]

（ ``layout.apply`` 返回每个轴的映射；它的 ``"m"`` 分量是元素偏移。）因此 **相同** 的逻辑访问，仅仅因为 buffer 的元数据不同，就会编译成不同的地址运算。对于 ``B[i, j] = A[i, j] + 1`` ，在一个 4×8 的区域上，声明 ``B`` 四种方式：

.. code-block:: python

    from tvm.tirx.layout import TileLayout, S

    B = T.match_buffer(p, (4, 8), "float32")                                       # 行优先
    B = T.match_buffer(p, (4, 8), "float32", layout=TileLayout(S[(4, 8):(1, 4)]))  # 列优先
    B = T.match_buffer(p, (4, 8), "float32", elem_offset=64)                       # 偏移 view
    B = T.match_buffer(p, (4, 8), "float32", layout=TileLayout(S[(4, 8):(16, 1)])) # 行 stride 16

每种声明下， ``B[i, j]`` 在生成 CUDA 中对应不同的索引（ ``A[i, j]`` 的加载保持不变 ``i*8 + j``——只有 ``B`` 的元数据变了）：

.. code-block:: c++

    B_ptr[((i * 8) + j)]        = ...;   // 行优先：        i*8 + j
    B_ptr[((j * 4) + i)]        = ...;   // 列优先：        j*4 + i
    B_ptr[(((i * 8) + j) + 64)] = ...;   // elem_offset=64： i*8 + j + 64
    B_ptr[((i * 16) + j)]       = ...;   // 行 stride 16：  i*16 + j

共享内存（Shared Memory）
---------------------------------

共享内存分为两种——**静态（static）** （编译时固定大小）和 **动态（dynamic）** （启动时确定大小）——另外还有一个 pool 辅助工具来管理动态情形。

静态（Static）
~~~~~~~~~~~~~~~~~~~~

最简单的共享 buffer 是 **静态** 的——``T.alloc_shared`` （即 ``scope="shared"`` ），编译时确定大小。先将数据暂存进去，再 ``cta_sync`` 使整个 block 能看到写入，然后读回来：

.. code-block:: python

    @T.prim_func
    def smem_demo(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (128,), "float32")
        B = T.match_buffer(B_ptr, (128,), "float32")
        T.device_entry()
        bx = T.cta_id([1])
        tx = T.thread_id([128])
        sm = T.alloc_shared((128,), "float32")   # 静态共享内存
        sm[tx] = A[tx]
        T.cuda.cta_sync()
        B[tx] = sm[tx] * T.float32(2.0)

它被 lower 为一个普通的 ``__shared__`` 数组（生成的 CUDA，省略模板代码）：

.. code-block:: c++

    extern "C" __global__ void __launch_bounds__(128)
    smem_demo_kernel(float* __restrict__ A_ptr, float* __restrict__ B_ptr) {
      int tx = ((int)threadIdx.x);
      __shared__ alignas(64) float sm_ptr[128];      // T.alloc_shared
      sm_ptr[tx] = A_ptr[tx];
      __syncthreads();                               // T.cuda.cta_sync()
      B_ptr[tx] = sm_ptr[tx] * 2.0f;
    }

动态（Dynamic）
~~~~~~~~~~~~~~~~~~~

**动态** 共享内存（ ``scope="shared.dyn"`` ）的大小在每次 launch 时指定（ ``sharedMemBytes`` 启动参数），而非编译时确定。一个 kernel 只能有 **一个** 动态共享分配——即所谓的 arena。因此你只需分配一次，然后用 ``decl`` 将每个 buffer 声明为 arena 中的 view：使用 ``T.decl_buffer`` ，传入 ``data=`` 指向 arena 指针，并给出 ``elem_offset`` ：

.. code-block:: python

    arena = T.alloc_buffer((128,), "float32", scope="shared.dyn")   # 唯一的 arena
    As = T.decl_buffer((64,), "float32", data=arena.data, scope="shared.dyn")                 # 偏移 0
    Bs = T.decl_buffer((64,), "float32", data=arena.data, elem_offset=64, scope="shared.dyn") # 偏移 64
    As[tx] = A[tx]
    Bs[tx] = B[tx]
    T.cuda.cta_sync()
    C[tx] = As[tx] + Bs[tx]

两个 view 共享同一个 ``extern __shared__`` arena（生成的 CUDA，省略模板代码；为清晰起见将 arena 命名为 ``smem`` ）：

.. code-block:: c++

    extern __shared__ __align__(64) float smem[];   // 唯一的动态共享 arena
    smem[tx]      = A_ptr[tx];                       // As — 偏移 0 处的 view
    smem[tx + 64] = B_ptr[tx];                       // Bs — 偏移 64 处的 view
    __syncthreads();
    C_ptr[tx] = smem[tx] + smem[tx + 64];

（两次独立的 ``alloc_buffer(scope="shared.dyn")`` 调用是错误的——*只允许一个动态共享内存分配*。）因此静态共享内存在编译时确定大小（ ``__shared__ T x[N];`` ）；动态共享内存则是唯一一个启动时确定大小的 arena，其内部各 view 通过偏移声明。

.. note::

   **TVM 如何标注动态共享大小。** arena 的大小在编译时已知（此处 ``128`` 个 float =``512`` 字节）。在 lower 过程中，TVM 向 device kernel 的 ``tirx.kernel_launch_params`` 追加一个 ``"tirx.use_dyn_shared_memory"`` 标签，host 端 launcher 计算总字节数并将其作为最后一个启动参数传入：

   .. code-block:: python

       # device kernel 属性：
       "tirx.kernel_launch_params": ["blockIdx.x", "threadIdx.x", "tirx.use_dyn_shared_memory"]

       # host 端 launch 调用 (..., gridDim.x, blockDim.x, dyn_shared_bytes)：
       T.call_packed("dyn_kernel", A.data, B.data, C.data, 1, 64, 512)

   运行时，这个 ``512`` 在 ``cuLaunchKernelEx`` 调用中成为 ``config.sharedMemBytes`` 。你无需手动设置——它由 ``shared.dyn`` 分配的大小自动推导得出。

Pool 语法糖
~~~~~~~~~~~~~~~~

``T.SMEMPool`` 将上述 arena 记账自动化——它用 bump-alloc 方式分配偏移，这样你就不用手动 ``decl`` 各 view。除了 ``alloc``/``commit`` ，它还提供了 per-buffer 的 ``align=`` 、一个自动构建 MMA 兼容 swizzle layout 的 ``alloc_mma`` 辅助函数，以及用于回退游标复用空间的 ``move_base_to`` ：

.. code-block:: python

    pool = T.SMEMPool()                          # 在 shared.dyn 上的 bump allocator
    As = pool.alloc((BM, BK), "float16", align=128)   # 分配一个 tile
    Bs = pool.alloc((BK, BN), "float16", align=128)
    Cs = pool.alloc_mma((BM, BN), "float16")     # MMA 兼容，自动推断 swizzle
    pool.commit()                                 # 最终确定 pool 的大小
    # pool.move_base_to(offset) 回退游标以复用空间

TMEM pool（ `Tensor memory`_，见下文）建立在 ``SMEMPool`` 之上。

寄存器（Registers）
------------------------

每线程临时变量存放在寄存器中。用 ``T.alloc_local(shape, dtype)`` （即 ``scope="local"`` ）分配：它对每个线程是私有的，被 lower 为寄存器中的局部数组。

.. code-block:: python

    r = T.alloc_local((4,), "float32")   # 每线程寄存器数组
    for k in T.unroll(4):
        r[k] = A[tx, k]
    # ... 在 r[0..3] 上计算 ...

.. code-block:: c++

    alignas(64) float r_ptr[4];          // 每线程，寄存器驻留
    r_ptr[0] = A_ptr[tx * 4 + 0];
    r_ptr[1] = A_ptr[tx * 4 + 1];
    // ...

.. note::

   这里的 ``alignas(64)`` 是 buffer 的*默认*对齐——buffer 的 ``data_alignment`` 默认值为 ``runtime::kAllocAlignment`` （64 字节），CUDA 代码生成会把它打在每次分配上，包括毫无意义的每线程 ``local`` 数组。对于这些寄存器驻留数组，它 **没有性能影响** ：一个线程局部且索引在编译时可确定的数组，会被 nvcc/ptxas 提升到寄存器中（scalar replacement of aggregates, SROA），因此它从不落在可寻址的 local memory 中，对齐属性是空操作。（一个动态索引、被溢出到 local memory 的数组确实会用到过度对齐，但那是不常见的情况。）这种寄存器局部变量的过度对齐是一个已知的粗糙边缘，我们计划修复（对 ``local`` scope 使用 dtype 的自然对齐）。

标量（Scalar）
~~~~~~~~~~~~~~~~~~~~

标量本质上就是一个 **只有一个元素** 的寄存器数组——严格来说，你不需要一个独立的概念。你可以分配一个 size-1 的 ``local`` buffer 并用 ``[0]`` 索引：

.. code-block:: python

    phase = T.alloc_local((1,), "int32")   # 1 元素寄存器数组
    phase[0] = 0
    while phase[0] < 4:
        acc = acc + A[tx, phase[0]]
        phase[0] += 1

但到处写 ``phase[0]`` 很繁琐，因此 **标量（scalar）** 正是这种用法的语法糖——一个单元素寄存器 buffer，你可以 **按名称** 读写：

.. code-block:: python

    phase: T.int32 = 0                 # 可变标量（上述用法的语法糖）
    while phase < 4:
        acc = acc + A[tx, phase]
        phase += 1

    s = T.local_scalar("int32")        # 显式形式；按名称赋值（s = ...，而非 s[0]）
    acc: T.float32 = 0.0               # 类型注解赋值也会创建一个

二者不只是相似——它们解析为 **结构完全相同的 TIRx** 。语法糖完全在 parser 中展开： ``phase: T.int32`` 实际上就是那个单元素 ``local`` buffer， ``phase``/``phase += 1`` 实际上就是 ``phase[0]``/``phase[0] += 1`` 。对两个 kernel 调用 ``tvm.ir.assert_structural_equal`` 会通过，printer 甚至会把显式的 ``alloc_local``+``[0]`` 形式 **还原** 为标量形式——所以一旦解析完成，两者完全没有区别。因此二者都 lower 为同样的 ``alignas(64) int phase_ptr[1];`` ；标量只是让你省略了 ``[0]`` 。（ ``T.local_scalar``/``T.shared_scalar``/``T.alloc_scalar`` 则显式选择 scope。）

.. note::

   **为什么不用** ``Var``\ **？** TIRx 的 ``Var`` 是*不可变的*——一个单一的静态绑定（它正是 ``T.let`` 所产生的东西，见下文）。标量必须是*可变的*——你在循环和累加器中反复赋值——因此它必须由一个单元素 buffer 来支撑，以便可以反复存入，而不能是一个 ``Var`` 。

``let``
~~~~~~~

``T.let`` 绑定是 **不可变的**——一个单独的 ``LetStmt`` （一个命名的值，而非 buffer）。用于派生常量：

.. code-block:: python

    n: T.let = M * K               # 不可变绑定（LetStmt）
    half: T.let[T.int32] = N // 2  # ... 带显式类型

它被 lower 为一个 **普通的标量 C 变量**——不是 buffer（没有数组，没有 ``[0]`` ）。对于 ``half: T.let = m * 2`` （其中 ``m`` 是运行时变量）：

.. code-block:: c++

    int half = m * 2;     // `let` -> 类似 const 的局部变量

由于该值不可变，simplifier 可以自由地传播和 CSE 它，因此在使用点你往往看到 ``m * 2`` 被直接替换（或通过公共子表达式临时变量共享），而非对 ``half`` 的引用。

.. note::

   **为什么需要不可变绑定？** 因为值不能改变，算术分析器会将 var 绑定到该值（simplifying 一个 ``LetStmt`` 时会调用 ``analyzer.Bind(var, value)`` ），因此关于该值证明出的性质——常量边界、模数集合（整除性/对齐性）、范围——**传播到每一个使用处** 。这为索引简化、边界检查消除以及对齐/向量化决策提供了依据。而一个*可变*标量则是一次内存加载（ ``buf[0]`` ）：分析器不能假设它保持不变，因此上述性质都不会被传递。 ``let`` 也是一个纯值——没有分配，可自由内联/替换/CSE——而标量是一个单元素 buffer，带有 load/store 语义。

Tensor Memory
-------------

Blackwell 的 *tensor memory* 并不是普通的临时 scope：它必须使用 warp-uniform 的 ``T.ptx.tcgen05.alloc``/``tcgen05.dealloc`` intrinsic 显式地分配和释放，每个 tensor 是其中的一个 view，通过 ``T.decl_buffer(..., scope="tmem", allocated_addr=<column>, layout=<tmem layout>)`` 声明。 ``allocated_addr`` （一个列偏移）是必须的——tensor-core dispatch 会断言它——因此 ``T.alloc_buffer(scope="tmem")`` （它 **不会** 设置 ``allocated_addr`` ）无法工作。与共享内存不同，tensor memory 不可直接寻址：只能通过 ``tcgen05`` 的 ``mma``/``ld``/``st``/``cp`` 进行读写。

手动使用时，一个 warp 将分配结果写入一个 shared slot，你为每个 tensor ``decl`` 为一个带列偏移的 view，最后由一个 warp 释放：

.. code-block:: python

    addr = T.alloc_shared((1,), "uint32")             # 存放分配基址的 slot
    if warp_id == alloc_warp:                         # tcgen05.alloc 是 warp-uniform 的
        T.ptx.tcgen05.alloc(T.address_of(addr), n_cols=512, cta_group=cta_group)
    acc = T.decl_buffer((CTA_M, 512), "float32", scope="tmem",
                        allocated_addr=0, layout=tmem_layout)   # 列 0 处的 view
    # ... 将 acc 用作 gemm_async / copy_async operand ...
    if warp_id == alloc_warp:
        T.ptx.tcgen05.relinquish_alloc_permit(cta_group=cta_group)
        T.ptx.tcgen05.dealloc(addr, n_cols=512, cta_group=cta_group)

你需要自行管理列偏移和 ``tmem_layout`` （一个 datapath D/F layout）。下面的 pool 所做的正是上述这一套流程。

Pool
~~~~

``T.TMEMPool`` 封装了上述所有逻辑——warp-uniform 的 alloc/dealloc、列 bump-alloc 以及 datapath layout：

.. code-block:: python

    tmem_addr = pool.alloc((1,), "uint32")          # pool = kernel 的 smem pool
    tmem_pool = T.TMEMPool(pool, total_cols=512, cta_group=cta_group,
                           tmem_addr=tmem_addr)
    acc = tmem_pool.alloc((CTA_M, 512), "float32")  # allocated_addr 自动设置
    tmem_pool.commit()                               # 发出 tcgen05.alloc（一个 warp）
    # ... 使用 acc ...
    tmem_pool.dealloc()                              # 发出 tcgen05.dealloc（一个 warp）

完整的示例见第三部分的 GEMM kernel。

Buffer API
----------

``Buffer`` 是指针之上的元数据（见上面的 *声明 Buffer*），因此它的多数方法是 **编译时** 的 reshape/reinterpret，只改变索引算术或返回指针——本身不产生任何运行时操作。常用的有：

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - 方法
     - 含义
   * - ``B.data``
     - 裸数据指针（一个 ``Var`` ）；打印为 ``B_ptr``
   * - ``B.ptr_to([i, j])``
     - 指向某个元素的类型化指针（ ``address_of`` ）；打印为 ``&B_ptr[…]``
   * - ``B.vload([i], dtype="float32x4")``/``B.vstore([i], v)``
     - 向量化 load / store；打印为 ``*(float4*)(B_ptr + …)``
   * - ``B.view(*shape, layout=…)``
     - 在新的 shape/layout 下重新解释同一份存储（无拷贝）
   * - ``B.local(*shape, layout=…)``
     - 当前线程在 ``local`` buffer 中的私有寄存器切片
   * - ``B.permute(*dims)``
     - 轴排列后的 view（一个转置 layout）
   * - ``B.access_ptr(mask, …)``
     - 带掩码的访问指针（ ``tvm_access_ptr`` builtin），用于向 intrinsic 传递一个区域

**指针 — ``ptr_to``/``data`` 。** ``ptr_to`` 用于将元素地址传给 intrinsic 或内联函数； ``data`` 是基指针：

.. code-block:: python

    B[tx] = T.cuda.func_call("ld", A.ptr_to([tx]), source_code=SRC, return_type="float32")

.. code-block:: c++

    B_ptr[tx] = ld(&A_ptr[tx]);          // ptr_to([tx]) -> &A_ptr[tx];  A.data -> A_ptr

**向量化访问 — ``vload``/``vstore`` 。** 将多个元素作为一次宽传输移动（另见 :doc:`data_types` ）：

.. code-block:: python

    B.vstore([tx * 4], A.vload([tx * 4], dtype="float32x4"))

.. code-block:: c++

    *(float4*)(B_ptr + tx * 4) = *(float4*)(A_ptr + tx * 4);

**Reshape / reinterpret — ``view``/``permute`` 。** 两者都只是元数据操作；数据指针不变，仅索引算术不同。 ``A.view(64, 4)`` 将 256 元素 buffer 视为 ``64×4`` ； ``A.permute(1, 0)`` 转置轴：

.. code-block:: python

    A2 = A.view(64, 4);     y = A2[tx, 0] + A2[tx, 3]   # A2[tx, j] -> A_ptr[tx*4 + j]
    At = A.permute(1, 0);   z = At[i, j]                # At[i, j]  -> A_ptr[j*4 + i]

.. code-block:: c++

    A2_ptr[tx * 4]  /* +3 */                 // view：行优先 64x4 索引
    At_ptr[(j * 4) + i]                       // permute：交换后的 stride

**寄存器 — ``local`` 。** 将 thread-axis``local`` layout 拆解为当前线程的平坦寄存器束（tile 原语广泛使用）：

.. code-block:: python

    R  = T.alloc_buffer((32, 8), "float32", scope="local", layout=TileLayout(S[(32, 8) : (1 @ laneid, 1)]))
    Rl = R.local(8)          # 当前 lane 的 8 个寄存器

.. code-block:: c++

    alignas(64) float Rl_ptr[8];             // 该 lane 的私有寄存器