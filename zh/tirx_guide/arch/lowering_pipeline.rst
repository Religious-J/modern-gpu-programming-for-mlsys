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

TIRx lowering 流水线
=======================

``tvm.compile(mod, target, tir_pipeline="tirx")`` 将编写的 TIRx 模块送入 **tirx pipeline**——一个有序的 TIR pass 序列，将你编写的高级结构（tile 原语、 ``TileLayout`` 类型的 buffer、执行作用域 ID）拆解为分离的 **host**+**device** 函数，再由 CUDA 后端渲染为源代码。该 pipeline 定义在 ``python/tvm/tirx/compilation_pipeline.py`` （ ``tirx_pipeline`` ）中；本文按顺序介绍各个 pass。

定位
--------

``tvm.compile`` 首先绑定 target，运行 **tirx pipeline** （即下面的 module 级 pass），然后分别对 host 和 device 函数应用 **finalization** pass，最后将每个 device 函数交给 CUDA 代码生成器：

.. code-block:: text

    authored TIRx  ──BindTarget──▶  tirx_pipeline  ──▶  host func  ──host finalize──▶  C/LLVM
                                          │
                                          └──────────▶  device func ──device finalize──▶  CUDA

各 Pass
----------

``tirx_pipeline`` 模块 pass 应用以下精确序列（少数通过 ``PassContext`` 配置控制是否启用）：

.. list-table::
   :header-rows: 1
   :widths: 6 32 62

   * - #
     - Pass
     - 功能
   * - 1
     - ``LowerTIRx``
     - 核心 lowering——参见下文 `LowerTIRx 内部`_
   * - 2
     - ``UnifyThreadBinding``
     - 合并等效的 thread-axis 绑定，使每个 ``threadIdx``/``blockIdx`` 轴只声明一次
   * - 3
     - ``StmtSimplify``
     - 语句级算术简化（arith analyzer）
   * - 4
     - ``LowerTIRxOpaque``
     - 将剩余的 opaque TIRx 结构降低为纯 TIR
   * - 5
     - ``FlattenBuffer``
     - 将多维 ``BufferLoad``/``BufferStore`` 展平为一维
   * - 6
     - ``BF16ComputeLegalize``
     - 将 ``bfloat16`` 计算重写为合法形式（f32 up-cast）
   * - 7
     - ``NarrowDataType(32)``
     - 在可证明安全的范围内，将 index/loop ``PrimExpr`` dtype 收窄为 32-bit
   * - 8
     - ``VectorizeLoop``
     - 将 ``T.vectorized`` 循环转为 vector 操作（若 ``tir.disable_vectorize`` 则跳过）
   * - 9
     - ``UnrollLoop``
     - 展开标记为 ``T.unroll`` 的循环（以及小常数循环）
   * - 10
     - ``StmtSimplify``
     - 再次简化，此时 vectorize/unroll 已暴露出常量
   * - 11
     - ``CommonSubexprElim``
     - 将重复子表达式提升为临时变量（若 ``tir.disable_cse_tir`` 则跳过）
   * - 12
     - ``FP8ComputeLegalize``
     - 将 ``float8`` 计算重写为合法形式
   * - 13
     - ``VerifyMemory``
     - 检查 host 端代码是否直接解引用 device 内存（安全门）
   * - 14
     - ``AnnotateEntryFunc``
     - 将单个 PrimFunc 标记为模块入口点
   * - 15
     - ``SplitHostDevice``
     - 在 ``launch_thread`` 边界处将每个 kernel 拆分为 **host** 函数和 **device** 函数
   * - 16
     - ``MakePackedAPI``
     - 将 host 函数重写为 packed-func ABI（即 TVM 调用的 launcher）
   * - 17
     - ``FP8StorageLegalize``
     - 合法化 ``float8`` 存储（打包到受支持的容器类型中）
   * - 18
     - ``BF16StorageLegalize``
     - 合法化 ``bfloat16`` 存储

**Finalization** 然后按函数类型分别运行：

- **host** ： ``LowerTVMBuiltin`` （lower``tvm_*`` 内建函数）、 ``LowerIntrin``
  （target 特定的 intrinsics）
- **device** ： ``LowerWarpMemory`` （warp 作用域 buffer → shuffle）、 ``StmtSimplify`` 、
  ``LowerIntrin``

LowerTIRx 内部
----------------

``LowerTIRx`` 本身是一个小序列（ ``src/tirx/transform/lower_tirx.cc`` ）：

.. code-block:: text

    LowerTIRx = Sequential([ TilePrimitiveDispatch, LowerTIRxCleanup ])

- **``TilePrimitiveDispatch``** 将每个 ``TilePrimitiveCall`` （ ``copy`` 、 ``gemm`` 、 ``reduction`` 等）替换为其选中后端 dispatch 发出的 body——即其变体选择与代码生成。
- **``LowerTIRxCleanup``** 运行 ``LayoutApplier`` ：将每个 ``TileLayout`` 类型的 buffer 访问解析为具体的物理地址算术（ ``addr = data + elem_offset + layout.apply(coord)`` ），展平 buffer，并将 execution-scope ID（ ``T.cta_id``/``T.thread_id``/ … →``blockIdx``/``threadIdx`` ，通过 ``launch_thread`` ）降低。

因此经过 ``LowerTIRx`` 后，module 成为纯 TIR：没有 tile 原语、没有 ``TileLayout`` 间接引用，作用域 ID 已解析为 thread axis。

一个工作示例
--------------------

以一个单行 scale kernel 为例：

.. code-block:: python

    @T.prim_func
    def scale(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), "float32")
        B = T.match_buffer(B_ptr, (256,), "float32")
        T.device_entry(); bx = T.cta_id([1]); tx = T.thread_id([256])
        B[tx] = A[tx] * T.float32(2.0)

**``LowerTIRx`` 之后** ，作用域 ID 变为真实 thread axis，layout 也已应用（ ``A_1``/``B_1`` 是展平后的一维视图）：

.. code-block:: python

    with T.launch_thread("blockIdx.x", 1) as blockIdx_x:
        threadIdx_x = T.launch_thread("threadIdx.x", 256)
        bx: T.let = blockIdx_x
        tx: T.let = threadIdx_x
        B_1[threadIdx_x] = A_1[threadIdx_x] * T.float32(2.0)

**``SplitHostDevice``+``MakePackedAPI`` 之后** ，一个函数变成了两个——一个 host launcher 和一个 device kernel：

.. code-block:: python

    @I.ir_module
    class Module:
        def main(...):          # host：packed-API launcher（计算 grid/block，启动 kernel）
            ...
        def scale_kernel(...):  # device：__global__ 函数体，在 GPU 上运行

然后 CUDA 后端将 ``scale_kernel`` 渲染为 ``__global__`` 函数（ ``B_ptr[threadIdx.x] = A_ptr[threadIdx.x] * 2.0f`` ）。

自行复现
------------

你可以手动运行 pipeline 的任意前缀来检查某个阶段——本文档中的 IR 片段就是这样生成的：

.. code-block:: python

    from tvm.tirx import transform as TT

    target = tvm.target.Target("cuda")
    mod = TT.BindTarget(target.with_host("llvm"))(tvm.IRModule({"main": scale}))
    mod = TT.LowerTIRx()(mod)         # tile 原语已 dispatch，layout 已应用
    print(mod.script())               # 检查 lowering 后的 TIRx IR

或者编译整个模块并查看生成的 CUDA：

.. code-block:: python

    exe = tvm.compile(tvm.IRModule({"main": scale}), target=target, tir_pipeline="tirx")
    print(exe.mod.imports[0].inspect_source())