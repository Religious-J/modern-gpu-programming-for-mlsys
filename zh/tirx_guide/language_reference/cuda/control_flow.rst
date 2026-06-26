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

控制流
============

控制流包含 ``if`` 、循环族和 ``while``——每个都对应着直接的 CUDA。

if
--

Python 的 ``if``/``else`` 会被编译为 CUDA``if``/``else`` 。通过 thread/lane 比较来条件执行，或者用 ``T.ptx.elect_sync()`` 选出一个线程去发射：

.. code-block:: python

    if tx < 128:
        A[tx] = A[tx] * T.float32(2.0)
    else:
        A[tx] = A[tx] + T.float32(1.0)

    if T.ptx.elect_sync():
        ...                              # 一个被选中的 lane（例如用来发射 TMA/MMA）

.. code-block:: c++

    if (((int)threadIdx.x) < 128) {
      A_ptr[tx] = A_ptr[tx] * 2.0f;
    } else {
      A_ptr[tx] = A_ptr[tx] + 1.0f;
    }

对于表达式级别的选择（没有分支），使用 ``T.if_then_else(cond, a, b)`` 。它会被降级为三元表达式，因此不引入控制流分歧（divergence）：

.. code-block:: c++

    O_ptr[tx] = (A_ptr[tx] > 0.0f) ? A_ptr[tx] : 0.0f;

Uniform 与 divergent 控制流
----------------------------------------

像 ``if tx < 128`` 这样的 per-thread guard 对普通工作来说没问题，但 **collective（集合）** 操作必须被它所同步的每个线程 *uniformly（一致地）* 到达。

例如， ``T.cuda.cta_sync()`` 映射到 ``__syncthreads()`` ，它要求 thread block 中所有线程都参与。绝不能把它放在 thread 或 warpgroup divergent 的分支内：如果放在 ``if wg_id == 0:`` 内部，其他 warpgroup 永远不会到达，kernel 就会死锁。当只需要一个 warpgroup 同步时，使用 warpgroup 作用域（scope）的 ``T.cuda.warpgroup_sync(id)`` （详见 :ref:`chap_gemm_advanced` 和 :doc:`threads_sync` ）。

同样的注意事项也适用于 barrier 的初始化。 ``mbarrier`` 的 ``.init()`` 被降级为单线程保护（ ``if (threadIdx.x < 1)`` ）。如果把它嵌套在另一个 divergent 分支内部，barrier 可能会未被初始化，导致未指定的启动失败（launch failure）。

loop
----

循环有四种变体；普通的 Python ``range`` 变成 ``T.serial`` ：

- ``T.serial(n)``——一个串行循环（ptxas 仍然可能将其展开）。
- ``T.unroll(n)``——完全展开（展开为直线语句序列）。
- ``T.vectorized(n)``——一个向量化循环。
- ``T.grid(*extents)``——一个嵌套循环结构。

``break``/``continue`` 在循环内正常工作。

.. code-block:: python

    for i, j in T.grid(8, 8):
        B[i, j] = T.max(A[i, j], T.float32(0.0))

.. code-block:: c++

    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 8; ++j)
        B_ptr[i * 8 + j] = max(A_ptr[i * 8 + j], 0.0f);

而 ``T.unroll(4)`` 则会展开为四条直线语句，没有循环。

while
-----

``while`` 循环持续运行直到条件为假。使用一个可变的标量计数器（见 :doc:`buffers` ）：

.. code-block:: python

    i: T.int32 = 0
    while i < 64:
        A[i] = A[i] + T.float32(1.0)
        i += 1

它会被降级为一个带提前退出 ``break`` 的 ``while (1)`` （计数器是一个单元素寄存器 buffer）：

.. code-block:: c++

    int i_ptr[1];
    i_ptr[0] = 0;
    while (1) {
      if (!(i_ptr[0] < 64)) { break; }
      A_ptr[i_ptr[0]] = A_ptr[i_ptr[0]] + 1.0f;
      i_ptr[0] = i_ptr[0] + 1;
    }