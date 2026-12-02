# SolidAttention-Lab

基于固定版本的 [llama.cpp](https://github.com/ggml-org/llama.cpp)，复现 FAST 2026 论文 **SolidAttention**，并研究 SSD 并发 I/O 负载下的推理优化。当前性能对照以 CUDA 后端为主。

[论文页面](https://www.usenix.org/conference/fast26/presentation/zheng) · [论文 PDF](https://www.usenix.org/system/files/fast26-zheng.pdf)

## 分支说明

| 分支 | 定位 | Solid 方法的主要调度方式 |
|---|---|---|
| **`main`** | **SolidAttention 论文方法复现** | 保留完整 Prefetch 收尾边界；正式 Load 的 SSD→CPU 整批完成后，才启动其 CPU→GPU 上传。 |
| **`optm`** | **我们针对 SSD 并发 I/O 负载场景所做的优化** | 选块结果就绪后接管未完成的 Prefetch，使 Prefetch 与正式 Load 重叠；所需块读好即可上传，允许 Load 的 SSD→CPU 与 CPU→GPU 流水执行。 |

`optm_attention` 的通用实现优化已合入 `optm`，后续 SSD 并发 I/O 优化在 `optm` 分支维护。`main` 也包含紧凑行号计划、原生 FP16 gather 和省去重复清零等实现优化，同时保留上述复现调度边界。

### `main`：复现 SolidAttention

围绕论文的三个模块实现：

- **KV Consolidator**：融合 K/V 投影权重，交织 KV 数据，减少分散搬运。
- **Speculative Prefetcher**：依据历史选块提前读取下一层可能需要的 KV。
- **SSD-aware Scheduler**：依据任务依赖安排计算、搬运和写回，实现细粒度重叠与同步点复用。

这里的 **Prefetch** 是正式选块前的预测读取与上传；**Load** 是正式选块结果就绪后，对实际工作集进行补齐的读取与上传。两者各自包含 SSD→CPU、CPU→GPU 两段。

`main` 的正式选块结果就绪后，先完成本层 Prefetch 的收尾，再处理缺失 KV。正式 Load 保留“SSD→CPU 全部读好，再 CPU→GPU 上传”的整批依赖；下一层 SSD Prefetch 仍可与本层计算重叠。

### `optm`：面向 SSD 并发 I/O 的优化

当正式选块已经完成、预测读取却仍在进行时，等待整批 Prefetch 结束会延后实际所需 KV 的补读。`optm` 针对这一场景调整交接与搬运时机：

1. **选块后立即接管。** 根据 CPU 已就绪块、已上传块及在途读取，确定正式工作集还缺什么，进入 Load 处理。
2. **复用在途读取。** 已提交的预测读保留原请求和接收缓冲区，不主动取消，也不重复读取；尚未提交且未被选中的预测块不再追加。
3. **重叠 Prefetch 与 Load。** 尚未结束的 SSD 预测读取可以与正式缺失块的补读同时推进，不再要求整批 Prefetch 收尾后才进入 Load。
4. **流水上传所需块。** 选块后停止继续盲目上传整个预测集合，后到的数据仅按正式需求交付。Load 中已就绪的所需块可以先上传，不必等全部 SSD 读取完成。

两分支均支持相邻块合并上传：在同一就绪批次内，仅当 CPU 源地址和 GPU 目标地址都连续时合并。`optm` 的变化主要在于哪些数据需要继续搬、何时提交，以及哪些阶段可以重叠。

## 数据布局与基线

两分支的 Solid 方法使用相同的 InfLLM 评分、代表向量和选块规则。当前 CUDA 对照中，Solid 总预算为输入长度的 25%、上限 1024 token，初始窗口、近期窗口和历史块共同计入预算；检索块为 32 token。

Solid 的 SSD、CPU 工作缓冲和 GPU 缓冲采用按 token 组织的多头 KV 交织布局：

```text
token 0: K_head0 V_head0 K_head1 V_head1 ...
token 1: K_head0 V_head0 K_head1 V_head1 ...
```

Qwen2.5-7B 的 4 个 KV 头、每头 128 维、FP16 KV，对应每个 token 2 KiB，一层的 32-token 完整物理块为 64 KiB。INT4 指模型权重量化，KV 缓存保持 FP16。

两个 SSD 基线分别为 **Offload** 和 **Offload＋Sparse**，保留 llama.cpp 启用 FlashAttention 时的 K/V 分离平面布局；Solid 的融合投影、KV 交织和推测性调度不用于这两个基线。三种方法均按层使用 32 KiB 写缓冲合并写回。

目前 Offload＋Sparse 的默认预算存在分支差异：`main` 为总量最多 2560 token、不足时保留全量；`optm` 沿用 25%／1K。显式设置 `attention.context_budget_tokens` 可以覆盖默认值，跨分支基线对照需对齐这项配置。

## 构建与运行

初始化依赖并构建 CUDA 后端：

```bash
git submodule update --init --recursive
cmake --preset cuda
cmake --build --preset cuda
```

运行入口为 `solid-baseline --config FILE`。模型和方法模板位于 [configs](configs)，实验配置生成与运行入口见 [scripts/experiments.py](scripts/experiments.py)。选择分支后需重新构建，使用该分支对应的二进制。

SSD KV 对照统一设置：

```json
{
  "attention": {
    "direct_decode_reads": true
  }
}
```

该选项让 Decode 的 KV 读取使用 `O_DIRECT` 绕过 Linux 文件缓存。实验记录同时保留读取模式与实际块设备读取量。

## 实验与实现记录

- **吞吐实验**：关闭 profiler、逐块 JSON 和选块调试记录；分别记录 Prefill 时间与 Decode TPS。
- **时间线诊断**：单独使用 Nsight Systems 采集计算、评分、SSD→CPU、CPU→GPU 和写回阶段，保存 `.nsys-rep`；采集轮次不混入正式 TPS 对照。
- **详细实现**：代码入口、功能说明、验证记录、CUDA／SYCL 构建细节及待处理问题见 [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)。
