(chap_warp_spec_debug)=
# 调试 Warp-Specialized Kernel

GEMM 第 7-9 步（见 {ref}`chap_gemm_advanced`）将 TMA load、`tcgen05` MMA 和 TMEM/SMEM writeback 重叠起来。同样的调试方法也适用于 Flash Attention 的交接：先识别角色，再识别每个角色所拥有的存储，然后对照该模型检查生成的 CUDA 代码。

不要一上来就重写 kernel。先确保运行本身是有效的，然后检查生成的 CUDA。在排除了环境和编译时问题之后，这些 kernel 的运行时失败通常都可以归因于交接出错：未初始化的 barrier、错误的 arrival count、隐藏在 role guard 中的 collective 操作、过期的 barrier phase，或者在 producer 尚未使其写入可见之前就被复用的存储。

## 在调试 Kernel 之前

优先排除运行时环境的问题：

```bash
python -c "import tvm, tvm.tirx; print(tvm.__file__, tvm.__version__)"
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

这些 kernel 面向 Blackwell（`sm_100a`）。如果 Python 导入的是过时的 TVM 版本，或者 GPU 不是 Blackwell 级别，那么先修正这些问题，再修改 kernel。然后运行 kernel 的最小正确性检查（例如 `run_correctness()`），再查看性能。

## 调试工作流程

1. 用仍能复现失败的最小 shape 复现问题。如果失败是非法内存访问，则在下次运行前重启 Python。
2. 如果编译失败，在阅读运行时同步代码之前，先检查已安装的 API、target、`dispatch=` 和 buffer scope。
3. 保存 `inspect_source("cuda")` 的输出。在再次阅读 Python 代码之前，先在其中搜索 role guard、`mbarrier_init`、`tcgen05`、`cp.async.bulk.tensor` 和 `cta_sync()`。
4. 为失败的 kernel 路径编写角色/存储/交接/生命周期表。
5. 对照该表检查生成的 CUDA：barrier 初始化出现在 role 分支之前，预期的 TMA producer、MMA issuer(s)、writeback group(s) 都正确，且没有 CTA 级别的 collective 操作被误放在 warpgroup-only 分支内。
6. 将运行结果归类为死锁、崩溃、结果错误或正确但缓慢，然后使用下方对应的小节。
7. 每次只修改一处交接：init count、arrive/wait phase、role guard、fence、TMA store drain、TMEM alloc/dealloc 或 tile-scheduler advance。
8. 在测量性能之前重新运行正确性检查。

## 需要记录哪些信息

对于任何异步 kernel，在修改代码之前先做一个小表格：

| 项目 | 需要记录的内容 |
|---|---|
| Roles | 确切执行每个异步操作的线程、warp、warpgroup 或 CTA。 |
| Storage | 每个 tile 在每一步的存放位置：GMEM、SMEM、TMEM 或寄存器。 |
| Handoff | producer、consumer、信号对象、arrival count、phase，以及使数据可见的 fence 或 drain 操作。 |
| Lifetime | 每个存储槽最早可以被重用、读回或释放的时间点。 |

然后对照此表检查生成的 CUDA：

- Role guard 与 roles 表一致。
- Barrier 初始化出现在受 guard 保护的 role 分支之前。
- Collective 操作没有被 lane、warp 或 warpgroup guard 意外缩小范围。
- Arrive/wait phase 与 handoff 表一致。
- TMA store drain、TMEM dealloc 和 SMEM reuse 仅在生命周期表允许之后才发生。

同样的表格也适用于 TMA->MMA->writeback GEMM 流水线和 Flash Attention 中的 score/softmax/value/correction 交接。

## 如果编译失败

在调试运行时同步之前，先修复编译时错误：

| 症状 | 可能区域 | 首要检查 |
|---|---|---|
| 未知的 TIRx API 或属性错误 | 安装的 wheel 与教程代码不匹配 | 打印 `tvm.__file__` 和 `tvm.__version__`；将 API 名称与 {ref}`chap_language_reference` 对照。 |
| 不支持的 `dispatch=` | 所选的 target 或 primitive 不支持该路径 | 检查 `dispatch` 参数和目标能力；本教程中的 `tcgen05` 路径需要 Blackwell。 |
| Buffer scope 不匹配 | buffer 正在通过错误的硬件路径被使用 | 检查工作表中的 storage 行：TMEM 必须通过 `tcgen05` 访问，TMA operand 必须使用兼容的 GMEM/SMEM layout。 |
| 编译成功但生成的 CUDA 缺少预期路径 | Dispatch 没有按预期 lower | 在修改算法之前，检查生成的 CUDA 中是否有 `tcgen05` 和 `cp.async.bulk.tensor`。 |

## 检查生成的代码

对于任何编译好的 kernel，保存 CUDA 以便搜索和比较差异：

```python
from pathlib import Path

cuda_source = ex.mod.imports[0].inspect_source("cuda")
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/my_kernel.cu").write_text(cuda_source, encoding="utf-8")
print(cuda_source)
```

生成的代码将 TIRx 结构映射到 CUDA 的方式如下：

| TIRx | 生成的 CUDA |
|------|-------------|
| `wg_id == 0` | `(warp_id_in_cta >> 2) == 0` |
| `wg_id == 1` | `(warp_id_in_cta >> 2) == 1` |
| `warp_id == 0` | `(warp_id_in_cta & 3) == 0` |
| `warp_id == 3` | `(warp_id_in_cta & 3) == 3` |
| `lane_id == 0` | `(((int)threadIdx.x) % 32) == 0` |
| `.init()` 内部 guard | `((int)threadIdx.x) < 1`（仅 CTA thread 0） |
| `elect_sync()` | `tvm_builtin_elect_one_sync_op()` |

在阅读完整 kernel 之前，先扫描这些字符串：

| 生成的 CUDA | 检查内容 |
|---|---|
| `if (threadIdx.x < 1)` | 单个 CTA-thread guard，通常用于 barrier 初始化 |
| `mbarrier_init` | Barrier 初始化存在且出现在 role 分支之前 |
| `tcgen05` | Tensor Core 路径已生成 |
| `cp.async.bulk.tensor` | copy 已 lower 为 TMA |
| `cta_sync();` | CTA 级别的 barrier；不能出现在 `wg_id` 分支内部 |

## 第 7 步参考骨架

一个正确编译的第 7 步 kernel 具有以下顶层结构。下面的 guard 中使用了角色名称以提高可读性；在生成的 CUDA 中，请在上面的表格中搜索对应的表达式。

```c
// (1) 初始化 barrier：顶层，仅 CTA thread 0
if (threadIdx.x < 1) {
  mbarrier_init(tma2mma[0..1], 1);
  mbarrier_init(mma2tma[0..1], 1);
  mbarrier_init(mma2ld, 1);
  mbarrier_init(ld2mma, 128);   // 由全部 128 个 WG0 线程到达
}

// (2) TMEM 分配：WG0 warp 0，发射 warp 的所有 lane
if (wg_id == 0 && warp_id == 0) tcgen05_alloc(..., 512);

// (3) Fence + cta_sync，然后是 phase 初始化：producer=1, consumer=0

// (4) Warp-specialized 循环
if (wg_id == 1 && warp_id == 3 && elect_sync) { /* TMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 1 && warp_id == 0 && elect_sync) { /* MMA  */ while(valid){ ... next_tile(); } }
if (wg_id == 0)                                { /* WB   */ while(valid){ ... next_tile(); } }

// (5) 清理：发射 warp，无 lane guard
cta_sync();
if (warp_id == 0) { tcgen05_relinquish_alloc_permit(); tcgen05_dealloc(..., 512); }
```

在修改算法之前检查以下几点：

- Barrier 初始化位于顶层，不在 `wg_id` guard 内部。
- `tcgen05_alloc` 和 `tcgen05_dealloc` 有 warp guard 但没有 lane guard；发射 warp 的所有 lane 都参与。
- TMA 和 MMA 循环都迭代 `K_TILES` 次。
- Phase 初始化为 producer=`1`，consumer=`0`。

## 症状映射表

从症状出发，但将其视为线索而非最终诊断：

| 线索 | 可能区域 | 首要检查 |
|---|---|---|
| Kernel 挂起，然后运行时报告未指明的启动失败 | 死锁 | Barrier init 的位置、arrival count、`cta_sync()` 的位置，以及 `next_tile()` 的参与情况 |
| 非法内存访问、XID，或后面无关的 CUDA 调用也失败 | 崩溃 / context 中毒 | 重启 Python，然后检查指针范围、存储生命周期和 collective 参与情况 |
| 在 128 行或 tile 大小的条带中出现错误行 | 同步竞态或 tile-index 不匹配 | Producer/consumer phase、scheduler advance，以及每个 warpgroup 拥有哪些行条带 |
| `NaN` 或明显无效的值 | Descriptor、operand 设置，或未初始化的累加器 | SMEM/TMEM descriptor 设置、swizzle/layout，以及累加器初始化 |
| 有限但呈规律性错误的值 | 过期或部分可见的数据 | 缺少 fence、缺少 TMA store drain，或在生命周期表允许之前复用了存储 |
| 输出正确但没有预期的加速 | Dispatch 或资源问题 | 生成的 CUDA 路径、pipeline 深度、occupancy 和寄存器溢出 |

## 何时重启 Python

CUDA 错误并不总能自行清理干净。在发生非法内存访问、XID 或"CUDA context poisoned"错误之后，后面无关的调用（如 `torch.randn`）可能也会持续失败。在测试下一个修复之前重启 Python 进程，否则你调试的可能仍然是上一次崩溃的问题，而不是当前代码。

## 死锁

按顺序检查以下各项：

- **Arrival count 与 init count 不匹配。** 常见情况：`MBarrier.init(128)` 但 `arrive` 被 `if warp_id == 0: if lane_id == 0:` 保护，因此只有 1 个线程到达，wait 永远无法返回。

  | Barrier | init(count) | 谁到达 | 到达数 |
  |---|---|---|---|
  | `TMABar`（tma->mma） | 1 | 通过 `arrive(stage, bytes)` 的 TMA 引擎 | 1 |
  | `TCGen05Bar`（mma->tma, mma->ld） | 1 | 通过 `tcgen05.commit` 的 MMA warp | 1 |
  | `MBarrier`（ld->mma） | 128 | 通过 `arrive` 的所有 WG0 线程 | 128 |

- **Barrier init 嵌套在 `wg_id` guard 内部。** `.init()` 会 lower 为 `if threadIdx.x < 1:`，即 CTA thread 0。CTA thread 0 位于 WG0 中，因此 `if wg_id == 1:` 会阻止所有线程运行 init。Init 必须在顶层；用 `inspect_source()` 中的 `grep mbarrier_init` 来验证。

- **`cta_sync()` 位于 warpgroup 分支内部。** `cta_sync` 就是 `__syncthreads()`，需要所有 CTA 线程参与。如果放在 `if wg_id == 0:` 内部，WG1 永远无法到达它。单 warpgroup 的 barrier 应使用 `T.cuda.warpgroup_sync(10)`。

- **某些 consumer-warpgroup 线程跳过了 `tile_scheduler.next_tile()`。** Scheduler 跟踪每线程状态；跳过它的线程可能永远循环下去。

- **TMA 和 MMA 在 K-tile 计数上不一致。** 如果 MMA 执行了 `K_TILES - 1` 次而非 `K_TILES` 次，barrier phase 就会漂移，第二个外部 tile 就会死锁。

- **`PipelineState` 初始 phase 错误。** Producer 从 `phase=1` 开始，这样第一次 wait 就能通过；consumer 从 `phase=0` 开始，这样第一次 wait 会阻塞。如果两者从同一 phase 开始，第一次交接就会立即死锁。

## 崩溃与 Context 中毒

常见原因：

- **在 `pool.commit()` 之后调用 `pool.alloc`。** Barrier 包装器会在内部调用 `alloc`。正确顺序：`tmem_addr -> barrier wrappers -> move_base_to(1024) -> Asmem / Bsmem / Dsmem -> commit()`。
- **`tcgen05.alloc` 或 `tcgen05.dealloc` 带有 lane guard。** 发射 warp 的所有 lane 都必须参与。`if lane_id == 0:` 只运行一个线程，这是未定义行为。
- **在 `tcgen05.dealloc` 之前缺少 `cta_sync()`。** TMEM 被释放时 writeback 可能还在读取。
- **GMEM 或 SMEM 越界访问。** 缩小到一个 tile，检查 scheduler 的 `m_idx` / `n_idx`，并确认当前 shape 是 kernel tile 或 cluster tile 的整数倍。

## 结果错误

在猜测之前先根据模式对错误输出进行分类。整行条带往往指向 producer/consumer phase、tile-index 或 role-ownership 不匹配。`NaN` 输出往往指向 descriptor 设置、operand 设置或未初始化的累加器。有限但呈规律性错误的值往往意味着 consumer 读取了一个过时的 tile、一个部分写入的 tile，或其 store 尚未 drain 的数据。

- **`tcgen05.commit` 位于 `elect_sync` 之外。** 所有 32 个线程都会创建 commit group；其中 31 个空 group 会立即向 mbarrier 发信号。TMA 可能在 MMA 读取之前就覆盖了 SMEM。
- **缺少 TMA store 前的 `fence.proxy_async("shared::cta")`。** TMA 引擎可能看不到线程写入 SMEM 的数据。
- **TMA store 后缺少 `cp_async.bulk.commit_group()` 加 `wait_group(0)`。** 下一个 tile 可能在 store 排空之前就复用了 Dsmem。
- **Persistent kernel 在小尺寸（如 1024x1024）下间歇性失败。** 较大的尺寸可能用更长的 K 循环掩盖了竞态。重新检查 tiles 之间的 phase 重置以及 TMA-store commit/wait。
- **`fence.after_thread_sync()` 通常不是正确的修复方式。** MMA-completion mbarrier 已经携带 release-acquire 语义。第 8 步和第 9 步在 writeback 边上保守地添加了它，在 `mma2ld.wait` 之后和第一次 `tcgen05.ld` 之前；不要在 TMA-to-MMA 边上例行添加。

## 正确但缓慢

如果输出正确但性能远低于预期，使用同样的检查循环：

| 线索 | 可能区域 | 首要检查 |
|---|---|---|
| 生成的 CUDA 中没有 `cp.async.bulk.tensor` | Copy 没有 lower 为 TMA | 检查 `dispatch="tma"`、目标能力和 operand layout |
| 生成的 CUDA 中没有 `tcgen05` 路径 | MMA 没有 lower 为 Blackwell Tensor Core 指令 | 检查 `dispatch="tcgen05"`、目标能力和 operand layout |
| TMA 和 MMA 没有重叠 | Pipeline 太浅或 phase 使 producer/consumer 串行化 | 检查生成的 CUDA 中 wait/arrive/advance 的顺序 |
| 小 shape 正确性良好但大 shape 速度差 | 寄存器溢出、occupancy 或 staging-buffer 压力 | 检查编译器资源报告；减小 tile 大小、分块执行 writeback，或降低 pipeline 深度 |

## 提交一个好 Issue

如果经过上述检查问题仍然存在，请在 [Apache TVM GitHub 仓库](https://github.com/apache/tvm/issues) 提交 issue 之前先做简化。包括：

- `tvm.__file__` / `tvm.__version__` 的输出以及 GPU 能力；
- 能复现问题的最小 shape；
- 问题是编译时错误、死锁、崩溃、结果错误还是正确但缓慢；
- 最小的 kernel 或 notebook cell 及其正确性检查代码；
- 保存的 `inspect_source("cuda")` 输出，或能显示可疑 guard、barrier 或 dispatch 路径的最小代码片段。