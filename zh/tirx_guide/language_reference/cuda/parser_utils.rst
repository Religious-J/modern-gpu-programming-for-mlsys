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

解析器工具
================

有若干辅助工具在 **解析时** （parse time，即 TVMScript 被转换为 TIRx 时）起作用，让你可以内联 Python 计算的值、提取可重用的代码片段，以及打包解析器端的状态。

``T.meta_var`` — 内联 Python 值
---------------------------------------

``T.meta_var(x)`` 告诉解析器将 ``x`` （一个在 **Python** 中计算的值）视为编译时的 *meta* 值，并将其直接内联到 IR 中，而不是将其解析为脚本变量。它避免了创建临时的局部变量，并驱动元编程（metaprogramming）：一个普通的 Python``for`` 循环作用于 meta 值时会在解析时展开。

.. code-block:: python

    n = T.meta_var(4)              # n 是 Python 整数，已内联
    for j in range(n):            # 在解析时展开
        acc[0] = acc[0] + A[tx, j]

``@T.inline`` — 内联函数
--------------------------------

``@T.inline`` 定义一个函数，其函数体在解析时被 **内联到每个调用点**——生成的代码中不会出现函数调用。它遵循 Python 的词法（LEGB）作用域规则并采用 late binding，因此参数会覆盖外层变量：

.. code-block:: python

    @T.inline
    def add_into(acc, x):
        acc[0] = acc[0] + x

    add_into(acc, A[tx, j])       # 内联 -> acc[0] = acc[0] + A[tx, j]

``@T.meta_class`` — 解析器端状态对象
------------------------------------------------

``@T.meta_class`` 标记一个普通 Python 类，其 **实例是解析器的 meta 值** ：它们的字段可以持有 buffer 和 scalar，从而你可以将相关的分配和状态打包到一个对象中，并在 kernel 体中使用它。

.. code-block:: python

    @T.meta_class
    class State:
        def __init__(self, smem):
            self.acc = T.alloc_local([1], "float32")
            self.buf = T.decl_buffer([64], "float16", smem, scope="shared.dyn")

    s = State(smem.data)
    s.acc[0] = T.float32(0.0)     # 像普通 buffer 一样使用其字段
    # ... s.buf[i] ...

这对将 kernel 的流水线状态（barrier、累加器、scratch view）分组很方便，而无需在函数体中传递许多独立的局部变量。

``T.constexpr``
----------------------

``T.constexpr`` 标记一个编译时的 kernel 参数，由 ``@T.jit`` 的 ``.specialize(...)`` 嵌入。详见 :ref:`chap_tirx_primer` 。