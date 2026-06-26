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

CUDA C++/PTX 内建函数
=========================

当现有 tile 原语无法满足需求时，有两条旁路可以直接触及硬件： **调用后端内建函数** （来自 ``tvm.backend.cuda`` 的 ``T.cuda.*``/``T.ptx.*`` 命名空间），或 **内联原始 CUDA** 代码。

调用后端内建函数
----------------------------

``T.cuda.*`` 和 ``T.ptx.*`` 直接暴露出 CUDA 后端的设备内建函数——同步、mbarrier、reduction，以及 PTX 数据搬运 / MMA 系列：

.. code-block:: python

    T.cuda.cta_sync()                    # block barrier（__syncthreads）
    T.cuda.warp_sync()                   # __syncwarp
    T.cuda.warpgroup_sync(8)             # warpgroup barrier
    T.cuda.cta_sum(val, num_warps, scratch.ptr_to([0]))   # block 级 reduction

    bar = T.alloc_shared((1,), "uint64")
    T.ptx.mbarrier.init(bar.data, 1)     # 用于异步完成的 mbarrier
    T.ptx.mbarrier.try_wait(bar.data, phase)

一个完整、可运行的示例——通过 ``T.tvm_warp_shuffle_xor`` 实现的 warp all-reduce：

.. code-block:: python

    @T.prim_func
    def warp_reduce(A_ptr: T.handle):
        A = T.match_buffer(A_ptr, (32,), "float32", align=16)
        T.device_entry()
        cta_id = T.cta_id([1]); warp_id = T.warp_id([1]); lane_id = T.lane_id([32])
        v = T.alloc_local((1,), "float32"); i = T.alloc_local((1,), "int32")
        v[0] = T.float32(31 - lane_id)
        i[0] = 16
        while i[0] >= 1:
            v[0] += T.tvm_warp_shuffle_xor(0xFFFFFFFF, v[0], i[0], 32, 32)
            i[0] = i[0] // 2
        A[lane_id] = v[0]

shuffle 直接降低为 ``__shfl_xor_sync`` ：

.. code-block:: c++

    v_ptr[0] = v_ptr[0] + __shfl_xor_sync(0xFFFFFFFF, v_ptr[0], i_ptr[0], 32);

``T.ptx.*``/``T.cuda.*`` 下的其他系列包括： ``cp_async`` （LDGSTS）、
``cp_async.bulk.tensor`` （TMA）、 ``ldmatrix``/``stmatrix`` 、 ``tcgen05.*``
（Blackwell MMA）、 ``atomic_add`` 、 ``fence``……完整的 ``tvm.backend.cuda``
后端 API 参考见后。

同步语义
----------------------

在 GEMM 和 Flash Attention kernel 中，有四种同步机制会反复出现。由于它们控制的是异步引擎和并行线程组，任何误用通常都会导致静默数据损坏或死锁。

**Mbarrier 相位。** Mbarrier 使用一个内部相位位来追踪到达情况。 ``T.ptx.mbarrier.try_wait(bar, phase)`` 内建函数会阻塞，直到 barrier 的内部相位*不同于*调用者提供的 ``phase`` 参数。因此，当在循环迭代间复用 barrier 时，调用者必须在每次 wait 后翻转其本地相位追踪器（ ``phase ^= 1`` ）。否则会导致后续 wait 立即返回，让引擎读到只写了一半的内存。:ref:`chap_gemm_basics` 详细展示了完整的相位追踪表。

**选举。** ``T.ptx.elect_sync()`` 选举出 warp 内*一个活跃 lane*，不是 lane 0，也不是每个 CTA 一个线程。要将发起者精确地缩小到一个线程，必须将其与一个 warp 级 guard 组合使用。模式 ``if warp_id == 0:`` 后跟 ``if T.ptx.elect_sync():`` 用于在 :ref:`chap_gemm_basics` 中发起 ``Tx.gemm_async`` 和 ``tcgen05.commit`` 。

**具名 Warpgroup Barrier。** ``T.cuda.cta_sync()`` 映射到 ``__syncthreads()`` ，要求 CTA 中的*每一个*线程都到达。一旦 warpgroups 分化为不同的代码路径，在某个 warpgroup 分支内放置 ``cta_sync()`` 会导致 kernel 死锁，因为其他 warpgroup 永远到不了它。硬件提供了 16 个具名 barrier（ID 0 到 15）； ``T.cuda.warpgroup_sync(10)`` 仅同步一个 warpgroup 内的线程。不同的 warpgroup 使用不同的 ID（例如 ``warpgroup_sync(wg_id + 10)`` ），这样它们就不会碰撞在同一个硬件 barrier 上。参见 :ref:`chap_gemm_advanced` 。

**Fence。** Fence 确保生产者的写入在消费者（通常是异步引擎）读取之前有序完成：

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Fence
     - 作用
   * - ``T.ptx.fence.proxy_async("shared::cta")``
     - 线程写入的 shared memory，在异步代理（TMA store / MMA）读取之前
   * - ``T.ptx.fence.mbarrier_init()``
     - mbarrier 初始化，在后续 arrivals 或 waits 使用该 barrier 之前
   * - ``T.ptx.tcgen05.fence.after_thread_sync()``
     - 在 ``tcgen05`` 写回路径上的一个保守排序 fence（步骤 8 和 9 会添加它；在 TMA-to-MMA 路径上不需要）

内联原始 CUDA
-----------------------

对于完全没有内建函数的情形，可以通过 ``T.cuda.func_call(name, *args, source_code=..., return_type=...)`` 从源码字符串注入一个 ``__device__`` 函数：

.. code-block:: python

    SRC = r"""
    __device__ __forceinline__ float my_relu(float x) { return x > 0.f ? x : 0.f; }
    """

    @T.prim_func
    def k(A_ptr: T.handle, B_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), "float32")
        B = T.match_buffer(B_ptr, (256,), "float32")
        T.device_entry(); bx = T.cta_id([1]); tx = T.thread_id([256])
        B[tx] = T.cuda.func_call("my_relu", A[tx], source_code=SRC, return_type="float32")

源码被逐字发射，调用被接入代码中：

.. code-block:: c++

    __device__ __forceinline__ float my_relu(float x) { return x > 0.f ? x : 0.f; }
    // ...
    B_ptr[tx] = my_relu(A_ptr[tx]);