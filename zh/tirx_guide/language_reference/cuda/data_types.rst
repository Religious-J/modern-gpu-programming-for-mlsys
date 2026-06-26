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

数据类型与表达式
========================

每个 TIRx 表达式都携带一个底层 **dtype** 和一个高层 **type** 。

表达式 dtype
---------------

``PrimExpr`` 的 ``.dtype`` 是其标量（或向量）元素类型——``float32`` 、 ``float16`` 、 ``bfloat16`` 、 ``int32`` 、 ``uint8`` 、 ``bool`` 、低精度 ``float8_e4m3fn``/``float4_e2m1fn``…、 ``handle`` （指针），以及 ``float32x4`` 等向量形式。每种类型都能打印为对应的 CUDA 类型。以下代码展示了在多种 dtype 上分配 local 与 shared buffer，以及向量化的 ``float32x4`` load/store：

.. code-block:: python

    @T.prim_func
    def dtypes(A_ptr: T.handle, O_ptr: T.handle):
        A = T.match_buffer(A_ptr, (256,), "float32")
        O = T.match_buffer(O_ptr, (256,), "float32")
        T.device_entry(); bx = T.cta_id([1]); tx = T.thread_id([64])
        f16  = T.alloc_local((1,), "float16")        # 寄存器标量...
        bf16 = T.alloc_local((1,), "bfloat16")
        i32  = T.alloc_local((1,), "int32")
        u8   = T.alloc_local((1,), "uint8")
        b1   = T.alloc_local((1,), "bool")
        sm   = T.alloc_shared((64,), "float16")      # ...以及 shared tile
        v    = T.alloc_local((1,), "float32x4")      # 一个向量 dtype 寄存器 (float4)
        v[0] = A.vload([tx * 4], dtype="float32x4")  # 向量化加载
        O.vstore([tx * 4], v[0])                     # 向量化存储
        # ... (使用 f16/bf16/i32/u8/b1/sm) ...

降级为（生成的 CUDA，省略部分内容）：

.. code-block:: c++

    half          f16_ptr[1];               // float16
    nv_bfloat16   bf16_ptr[1];              // bfloat16
    int           i32_ptr[1];               // int32
    uchar         u8_ptr[1];                // uint8
    signed char   b1_ptr[1];                // bool
    __shared__ alignas(64) half sm_ptr[64]; // shared float16
    float4        v_ptr[1];                 // float32x4  (向量)
    v_ptr[0]                  = *(float4*)(A_ptr + tx * 4);   // 向量化加载
    *(float4*)(O_ptr + tx * 4) = v_ptr[0];                   // 向量化存储

buffer 的 dtype 本身也可以是 **向量类型** ： ``T.alloc_local((1,), "float32x4")`` 声明了一个 ``float4`` 寄存器（以 ``v[0]`` 索引），而 ``float32x4`` 的 ``vload``/``vstore`` 将其作为一个 16 字节的访问整体搬运。向量 dtype 并不限于 ``vload``——任何 buffer 或标量都可以携带它。

因此 dtype 到 CUDA 的映射如下：

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - dtype → CUDA
     - dtype → CUDA
     - dtype → CUDA
   * - ``float32``→``float``
     - ``float16``→``half``
     - ``bfloat16``→``nv_bfloat16``
   * - ``int32``→``int``
     - ``uint8``→``uchar``
     - ``bool``→``signed char``
   * - ``float32x4``→``float4``
     - ``handle``→``T*`` (指针)
     - (向量 dtype → CUDA 向量类型)

dtype 与 type
--------------

``dtype`` 是 **底层** 的——它描述"什么比特"。除此之外，每个值还有一个高层 **type** ：标量为 ``PrimType(dtype)`` ，指针为 ``PointerType(PrimType(dtype), scope)`` 。大多数表达式是标量（ ``PrimType`` ）；类型系统主要用于 **指针** 。

指针（ ``handle`` ）
------------------------

buffer 的 ``data``——即其指针——是一个指针类型的 ``Var`` ，且是 **不可变的** （指针不会被重新赋值）。这决定了获取指针的方式：

- ``T.alloc_buffer(...)`` 分配存储 **并** 定义其 ``data`` 指针。
- ``T.decl_buffer(..., data=ptr)`` 在已有指针 ``Var`` ``ptr`` 之上声明一个 buffer。
- 要让一个 buffer 指向一个指针 **表达式**——例如 ``T.ptx.map_shared_rank`` （PTX``mapa`` ）返回另一个 cluster CTA 的 shared address——则必须先通过 ``T.let`` 将该表达式绑定到一个指针 ``Var`` （ ``data`` 必须是 ``Var`` ，而非表达式），类型指定为 ``PointerType`` ：

  .. code-block:: python

      from tvm.ir.type import PointerType, PrimType

      ptr: T.let[T.Var(name="ptr", dtype=PointerType(PrimType("uint64")))] = \
          T.reinterpret("handle", T.ptx.map_shared_rank(mbar.ptr_to([0]), 0))
      remote_mbar = T.decl_buffer([1], "uint64", data=ptr, scope="shared")