# 面向 MLSys 的现代 GPU 编程

机器学习系统是现代 AI 工作负载的核心。在这些系统中，性能往往取决于少数几个 GPU kernel 的质量。Attention kernel、LLM 的 prefill 与 decode kernel、低精度 block-scaled GEMM、融合的 MoE 层，以及其他大型融合 kernel，无一不在训练和推理两端直接决定着端到端的速度。

然而，要让这些 kernel 跑得快，仅凭一堆优化技巧清单是远远不够的。现代 GPU 早已不再是同一种老设计的简单变体。新近的架构引入了更丰富的存储空间、新的访问模式，以及日益专用的执行单元。要想把它们编程好，我们既需要对硬件建立清晰的心智模型，也需要切实践理解高性能 kernel 是如何搭建出来的。本书的目标正是同时培养这两者。

本书遵循一条简单的进路：先理解 GPU 硬件，再学习我们将要使用的编程模型，最后一步步构建 state-of-the-art 的 kernel。我们的主要目标是 Blackwell 这一代 GPU，主要的贯穿示例是快速矩阵乘法（GEMM）与 FlashAttention。沿途我们还会研究 GPU 优化背后的核心要素：数据布局（data layout）、异步数据搬运（asynchronous data movement）以及异步协调（asynchronous coordination）。

本材料源自卡内基梅隆大学（CMU）的 [Machine Learning Systems](https://mlsyscourse.org/) 课程系列。为了让这些思想更易学、更易运行，本书使用 **TIRx** 这一 Python DSL，一步步搭建真实的 GPU kernel 示例。TIRx 贴近硬件，让我们能在学习可运行代码的同时，依然对底层控制进行推理。

## 本书如何组织

- **第一部分，理解 GPU。** 这一部分介绍 GPU 的整体组织结构、编写快速 kernel 的一般方法，以及数据布局、异步内存操作与协调等关键概念。它为全书余下内容奠定了硬件直觉。
- **第二部分，TIRx 概览。** 这一部分介绍 TIRx 的核心要素，它们是全书代码示例的基础。
- **第三部分，GEMM：从分块到 SOTA。** 一份完整的分块 GEMM 优化指南，经由 TMA 流水线（pipelining）、persistent 调度、warp specialization 以及 2-CTA cluster 逐步搭建而成。
- **第四部分，Flash Attention 4。** 一个完整的 attention kernel，由第三部分的技术构建而成：两个 MMA 之间夹一个 softmax，外加 online-softmax 重缩放、causal masking 与 GQA。
- **参考。** TIRx 语言参考与编译器内部实现。

```{toctree}
:caption: 第一部分，理解 GPU
:maxdepth: 1

chapter_background/index
chapter_performance/index
chapter_data_layout/index
chapter_layout_generations/index
chapter_tma/index
chapter_tensor_cores/index
chapter_tmem/index
chapter_async_barriers/index
chapter_clc/index
```

```{toctree}
:caption: 第二部分，TIRx 概览
:maxdepth: 1

chapter_intro_tirx/index
chapter_tirx_layout_api/index
```

```{toctree}
:caption: "第三部分，GEMM：从分块到 SOTA"
:maxdepth: 2

chapter_gemm_basics/index
chapter_gemm_async/index
chapter_gemm_advanced/index
```

```{toctree}
:caption: 第四部分，Flash Attention 4
:maxdepth: 2

chapter_flash_attention/index
```

```{toctree}
:caption: 参考
:maxdepth: 1

appendix/index
appendix/debugging_warp_specialized
tirx_guide/arch/index
tirx_guide/language_reference/index
```
