# 实现记录

更新日期为 2026-11-30。

## 一、KV Consolidator

对应论文 §4、图 7、图 8。

1. **合并 K/V 投影权重**

   初始化时按 KV head 交错拼接 K/V 权重和 bias，用一次矩阵乘法生成交错结果。原始 K/V 权重和 bias 加载在 CPU 侧，融合权重按层放到计算设备。相同量化类型按 head 整段复制原始 GGUF 编码，兼容配置的混合类型逐行解码为 F32。CUDA 对照配置锁定 Qwen 官方 Q4_0 的两个文件哈希，模型加载后检查每层 K/V 投影权重均为 Q4_0。结果记录矩阵权重的类型分布，汇总核对融合后仍为 Q4_0。KV 数据保持 FP16。

   [projection.cpp](../src/projection.cpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[baseline.cpp](../src/baseline.cpp)、[config.hpp](../include/solid/config.hpp)、[config.cpp](../src/config.cpp)、[qwen2.5-7b-q4_0.json](../configs/qwen2.5-7b-q4_0.json)、[experiment_common.py](../scripts/experiment_common.py)。

2. **交错 KV 与 Attention 视图**

   设备批次采用 [token, KV head, K/V, D] 的 FP16 排列，SSD 单 head 块采用 [block token, K/V, D] 排列。已生成 K/V stride 视图，接入 attention，并保留 separate 布局供机制对照。

   [kv_store.cpp](../src/kv_store.cpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)。

3. **RoPE 写回与 FP16 转换**

   已实现 RoPE 后 K 写回交错投影结果，以及 CUDA、SYCL 上的 F32 K/V 到 FP16 交错写入。设备图操作包含当前 Q/KV 的依赖与保活标记。

   [projection.cpp](../src/projection.cpp)、[device_ops.cpp](../src/device_ops.cpp)、[device_ops.cuh](../include/solid/device_ops.cuh)、[sycl_device_ops.hpp](../include/solid/sycl_device_ops.hpp)。

4. **SSD 块存储**

   SolidAttention 的多头交织块按层和 token 区间定位。块内每个 token 按 `K0 V0 K1 V1 …` 排列。两个 SSD 基线沿用 llama.cpp 启用 FlashAttention 时的 K/V 分离布局，每层各有一张 K 平面和 V 平面，每行包含该 token 的所有 KV 头。连续 token 区间各读一笔 K 和 V，未落盘的尾部从写缓冲补齐。

   [kv_store.hpp](../include/solid/kv_store.hpp)、[kv_store.cpp](../src/kv_store.cpp)。

   Linux 文件初始化在设置容量后调用 `fallocate`，预分配完整 KV 文件空间。三种 SSD 方法使用同一文件准备接口。`attention.reuse_session_file=true` 配合 `keep_session_file=true` 重新打开已有 KV 文件，保留其 inode 和已分配的大容量；短上下文会话覆盖本轮使用的数据及文件头，逻辑层长度和写缓冲从零开始。复用入口核对 KV 文件标识，文件生命周期持有独占锁。预分配与文件检查均在会话初始化执行。

   `config.hpp`、`config.cpp` 定义并解析复用开关，`llama_adapter.cpp` 将配置传入文件创建接口。`core_test.cpp` 核对预分配空间、独占打开、大小容量切换、两种 KV 布局的逻辑重置和 O_DIRECT 新数据读取；`config_test.cpp` 核对 SSD 文件保留与复用的配置组合。

   `attention.session_file_capacity_tokens` 单独指定 SSD 的预留 token 容量。`KvGeometry` 分开计算逻辑块数和文件块数，连续 K/V 平面的跨度与块布局的层/头跨度由文件容量决定；位置边界、选择候选和设备工作区继续使用逻辑容量。文件头的容量字段记录物理预留容量，原有字段格式保持一致。省略配置时文件跨度跟随逻辑上下文。`core_test.cpp` 对两种布局核对固定层/头偏移、逻辑边界、内存分配与读写结果；`config_test.cpp` 核对文件容量的解析与范围。

5. **独立关闭 KV 交织的 CUDA 消融路径**

   `solid-no-interleaved` 从完整 `solid` 配置复制，只将 `attention.layout` 改为 `separate`。两组保留相同的融合投影、GPU 评分、预算、提前预取、细粒度重叠和同步复用。`config.cpp`、`session.cpp`、`device_cache.cpp` 允许分离布局接入原预取链路；`ggml_prefetch.cpp` 为设备槽位建立 K、V 两个平面，分别提交历史块和当前行的搬运，以同一完成票据保护两份数据。两组历史批量上传使用同一规则：按目标地址排序，仅在源地址与目标地址均连续时合并同层的多个 KV 块；槽位生命周期保持原样。`llama_adapter.cpp` 按布局选择 K/V 视图的 stride 与偏移，attention 算法和算子保持相同。

   `experiments.py` 增加上述单开关变体，`cuda-paper.json` 增加 16K、1K 预算的交织对照套件。`config_test.cpp` 与 `test_experiments.py` 检查分离布局保留融合投影和预取；`prefetch_graph_test.cpp` 覆盖分离布局的内存、SSD 及三种调度模式；`cuda_device_input_test.cu` 对照标量参考核对分离布局的真实 CUDA 输出、连续图复用及完成通知。服务器编译、54 项 CPU 检查、18 项实验脚本检查及 CUDA 数值核验通过，记录位于 `results/server5090/figure17-interleaving-check/`，CUDA 原始采集位于 `results/server5090/infllm-port-check-figure17.N1VYwkeX/nsys/figure17-layout-native.nsys-rep`。

   `ggml_prefetch.cpp` 用 Nsight 的 `Attention module` 区间标记统一 KV 适配器入口到 attention 完成回执，按层号与 token 位置关联。区间覆盖该入口后的读取、上传等待及 attention；耗时从 Nsight 导出数据提取。

   `1cd52d7` 完成三个模型、六组 CUDA 交织对照，16K WikiText-2 输入、512 输出、每组一次，开启 Nsight、8 GiB 显存限制、16 GiB 内存限制和 Decode O_DIRECT。Llama-3.2-3B、Llama-3.1-8B、Qwen2.5-7B 的关闭／开启交织 attention 延迟分别为 145.91／69.02、160.18／86.49、57.75／29.70 ms/步，归一化值为 0.473、0.540、0.514。六组使用同一提交与二进制，同模型的评分次数、候选块数、选中 token 数与层调用数相同；完成通知全部来自设备回执。数据、逐组配置、论文样式柱状图及六份原始采集保存在 `results/server5090/figure17a-cuda-three-models-1cd52d7.gtnrrhbp/`，其中 `capture/nsys/INDEX.tsv` 标明方法与文件对应关系。

   本轮 Nsight 离线分解覆盖全部 511 次 Decode。三个模型关闭／开启交织的 GPU kernel 并集分别为 5.298／5.296、7.646／7.647、6.087／6.090 ms/步；H2D 并集为 22.09／4.21、25.73／5.54、10.29／2.72 ms/步。分离布局的页锁定主机槽位按块保存 K、V，设备缓存采用整体 K、V 平面；现有上传合并要求源和目标同时连续。3B 两组历史上传范围数为 8,563,924／724,211，8B 为 9,784,042／1,061,194。交织组每个历史上传范围平均包含 5.31、4.39、3.01 个块，分离组均为每块两笔请求；三模型使用相同合并规则。逐项 GPU 活动、复制数量及 CPU 提交时间保存于同轮 `nsys-interleaving-analysis.json`。

## 二、动态稀疏 Attention

对应论文 §3.1、图 4。

1. **三类上下文与预算**

   两条稀疏实验路径共用 init、local 和 selected。init 之后的连续 token 构成逻辑历史块。当前步退出近期窗口且尚未进入候选块的尾部仍参与本步 attention，完整块从下一步进入候选。选中的整块按绝对位置映射到文件物理块。开头、近期及尚未成块的尾部先占用预算，其余向下取整为可选整块。短输入预算为输入长度的四分之一，达到 4096 token 后取 1024，长输入默认 init=32、local=480。两条路径都用 32 token 的检索块，并拒绝为同一对照套件里的稀疏基线单独改预算。

   [attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[session.cpp](../src/session.cpp)、[prefetch.cpp](../src/prefetch.cpp)、[experiments.py](../scripts/experiments.py)、[ranker_test.cpp](../tests/ranker_test.cpp)、[test_experiments.py](../tests/test_experiments.py)。

2. **代表向量构造**

   CUDA 对照配置下，两条稀疏路径按 query head 累加联合 softmax 中属于近期窗口的实际概率。同一组 query heads 映射到同一个 KV head 的待定 K 行。每批近期概率先转成 FP16，再加到 FP16 累计分数上，CPU 参考与 CUDA 设备更新遵循相同的两次舍入，沿用原版 `append_global` 的分数类型。历史块定稿时，每个 query head 取 4 个代表 Key 并求均值，设备排名只保存均值向量。多头分数汇总成一个块分数，块和代表同分时分别按逻辑块 ID 和绝对位置排序。原配置的局部点积建索引由低层兼容接口继续提供。运行结果记录代表评分与位置编码方式。

   [attention.cpp](../src/attention.cpp)、[representative_builder.cpp](../src/representative_builder.cpp)、[representative_math.hpp](../include/solid/representative_math.hpp)、[block_ranker.hpp](../include/solid/block_ranker.hpp)、[session.hpp](../include/solid/session.hpp)、[baseline.cpp](../src/baseline.cpp)。

3. **CUDA 代表构造和选块**

   设备维护代表 bank、pending K 环和 FP16 窗口分数。环容量为 `local + min(512, local) + block_tokens`；Key 按 KV head 保存，分数按 Query head 保存。完整块退出近期窗口后，每个“历史块、query head”对应一个 CUDA 线程块，独立执行块内 Top-K。32-token 实验块及不超过 128-token 的兼容块调用 CUB 稳定基数排序；更大的兼容块调用 CUB 并行归约选出代表。后续 gather/mean 内核并行读取代表 Key、计算各维均值，生成 FP16 块代表。待定环保留尚未完整退出窗口的块，代表构造按完整块提交，省去逐 token 插入及搬移代表 Key。

   正常 CUDA 推理只保留 GPU 代表表；CPU 按输入位置和完成块数量推进索引，接收有限值检查状态。`make_cuda_block_ranker` 默认关闭 `representative_diagnostics`，省去代表位置、分数 D2H 和逐块主机元数据。显式数值核对才返回位置及分数，同步、异步入口复用预分配的页锁定回执区。主机的块元数据按需分配；设备独占代表时释放主机块表和待定队列，主机占用保持为按层的固定计数数组。`score` 诊断按需读回一个 GPU 均值代表，`representative_positions` 仅在启用诊断的索引中提供。主机内存统计包含块表外层、待定队列容器和概率位置计数。

   两条稀疏实验路径使用相同的 CUDA 评分与 Top-K。检索 Q 保留 llama.cpp 的 F32 计算类型，组内均值、跨头块点积和排序分数使用 FP32；FP16 代表 bank 在计算时提升为 FP32。每个线程块并行归约一个历史块的跨头点积，共享 Top-K 只回传一份块编号。已就绪的全部候选放得进预算时直接使用。原有逐头 FP64 评分及增量代表构造接口继续提供给既有调用。各选块接口同分时按逻辑块 ID 排序。

   CPU 的 `mean_infllm_query` 和共享块评分使用相同的 F32 输入与累加规则；`session.cpp` 的主机输入 Prefill 与 `tiled_prefill.cu` 的设备输入 Prefill 分别接入对应均值入口。InfLLM CUDA 结果中的 ranker 名称为 `cuda_infllm_fp32_topk`。原版 `calc_block_topk` 跟随模型张量类型，上游 `benchmark/pred.py` 加载 BF16 模型。真实模型核验在第 0 层、位置 1024 确认过：有限的 FP32 块分数压成 FP16 后溢出。评分入口已去掉这项额外转换，KV、代表 bank 和近期概率累计仍为 FP16。

   共享选块且候选块 token 成本相同时，`block_ranker.cu` 复用上游 llama.cpp CUDA argsort 使用的 CUB `DeviceRadixSort::SortPairsDescending`，对完整跨头块分数排序后取足以覆盖预算的前缀。候选编号按递增顺序提交，稳定排序保留同分时较小编号优先的规则。排序输出和临时工作区按最大候选数一次分配，持续调用复用，释放时统一归还；显存统计包括这部分分配。逐头或不同 token 成本的兼容入口沿用既有预算归约。两条稀疏实验路径使用相同的 CUB 入口。

   InfLLM 的候选范围使用连续代表表的块数及固定块长表达，对应原版 `VectorTensor.data[:length]`。`BlockCandidates` 提供这项范围表示；`RepresentativeIndex` 在完整块定稿时更新每层连续块数并检查顺序，Prefill 和 Decode 共用。CUDA 路径按数量校验就绪范围，省去 CPU 枚举、逐项核对全部候选及编号/成本表 H2D。评分 kernel 直接读取第 i 个代表，写入逻辑编号 i；CUB 排序后的前缀直接回传，省去输出清零及额外 D2D 前缀复制。CPU 参考读取同一候选范围，外接评分后端由统一入口展开列表，选块和预算规则一致。完整块计数纳入主机内存统计。[block_ranker.hpp](../include/solid/block_ranker.hpp)、[attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)。

   `920f5a2` 的 8K、8 步 Decode 短核验中，两条稀疏路径各有 784 次 Prefill 评分和 224 次 Decode 评分。对照 `2d5232c`，评分队列的候选表 H2D 次数分别由 1,568、448 降为 0，GPU 内部前缀复制由 784、224 降为 0；编号、状态和代表回执的 D2H 次数与字节数保持一致。两条路径生成的 9 个 token 相同。稀疏基线 Prefill 为 1.394 秒、Decode 为 515.0 ms；SolidAttention 为 1.336 秒、348.9 ms，短测吞吐与上一提交接近。额外调试输出均关闭，保留 Nsight、8 GiB 显存和 16 GiB 主机内存限制及 Decode O_DIRECT。原始记录、时间线与评分队列搬运比较保存于 `results/server5090/nsys-infllm-8k-920f5a2.ipqpbcc7/`，逐阶段计数见 `bank-prefix-transfers.json`。

   `cuda_ranker_test.cpp` 用 31、513、4,096、8,192 个候选块，覆盖同分、正反评分、不同预算及等成本和变成本，与独立的稳定全排序结果核对，并检查持续选块无新增显存分配。等成本用例逐项核对连续代表表与显式列表结果；非法长度、块长、混用表示和非共享范围在提交前拒绝。`cuda_prefill_test.cpp` 核对范围表示的异步回执，并检查旧回执不能收取新的结果。服务器 CUDA 评分选块检查、15 组原版 InfLLM 检索对照及 54 项 CPU 检查通过。[block_ranker.cu](../src/cuda/block_ranker.cu)、[cuda_ranker_test.cpp](../tests/cuda_ranker_test.cpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)。

   [attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.cpp](../src/session.cpp)、[tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[block_ranker.hpp](../include/solid/block_ranker.hpp)。

   CUDA Prefill 的均值与排名之间采用设备事件衔接。`mean_sparse_query_async` 在 attention 队列生成 FP32 均值，记录完成事件，返回均值指针和事件；选块器在评分队列插入该事件依赖，随后执行块点积和 Top-K，在所选编号回传处收取结果。模型推理调用这条异步均值入口，省去均值阶段单独的 CPU 等待。输入 Q、均值缓冲和事件由生产者持有，覆盖排名使用期；候选直接全部采用时，后续同队列 attention 完成输入读取。`DeviceQueryWithEvent` 单独表达这项依赖，普通 `DeviceQuery` 继续要求输入已完成生产。异步入口借用输入的保留期延续至回执收取，`device_input.hpp` 和排名接口均记录这项约定。同步均值接口按均值事件收取结果。

   CUDA 评分新增提交与收取两个入口。提交时把候选编号和 token 成本复制到一次分配的页锁定缓冲，向独立评分队列提交打分、CUB Top-K 和编号回传，随后返回；收取时才等待评分队列并验证结果。编号、成本、输出和错误状态共用固定页锁定区，持续选块复用。每次仅允许一份在途回执，收取后释放工作区占用；重复收取及未收取时再次提交会报错。同步入口复用同一套评分与结果校验，选块规则保持一致。主机校验在同步入口借用候选表，异步入口才保存自己的候选副本；最终 token 组装通过移动接管固定位置表。

   `cuda_prefill_test.cpp` 用生产队列门闩阻止 Q 就绪事件完成，检查提交入口能在门闩打开前返回；提交后修改候选容器，仍得到原来的块编号，并检查工作区与回执的复用边界。服务器 CUDA Prefill、15 组原版检索对照、完整 CUDA 评分选块检查及 54 项 CPU 检查通过。

   结果中的 `prefill_mean_events`、`prefill_mean_host_waits` 分别记录均值事件和同步均值收取次数，`query_ready_event_waits` 记录插入评分队列的 GPU 事件依赖次数。CUDA 对照用例分别调用同步、异步均值排名，核对选块一致，并检查普通候选、空候选两条路径的事件依赖及 CPU 均值等待计数。代码和 CUDA 对照用例已编译，原版 CPU 对照及 54 项 CPU 回归通过。

   [device_input.hpp](../include/solid/device_input.hpp)、[block_ranker.hpp](../include/solid/block_ranker.hpp)、[tiled_prefill.hpp](../include/solid/tiled_prefill.hpp)、[attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.cpp](../src/session.cpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[baseline.cpp](../src/baseline.cpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)。

4. **SYCL 评分和选块**

   设备维护代表 bank、窗口更新、定稿和排名，接入图内 Q/K 及批量构造。按设备能力使用 FP64 或双 FP32 分量。共享选择模式先评分、聚合所有头的分数，再执行一份 Top-K。定稿前将累计分数除以 local，与 CPU、CUDA 的代表种子和分数回填使用同一规则。

   [block_ranker.cpp](../src/sycl/block_ranker.cpp)。

5. **稀疏 Decode**

   CUDA 对照配置下，两条稀疏路径保存 RoPE 前的 K，将 Query 固定旋转到窗口末尾。近期 Key 按距当前 token 的位置旋转，历史、初始和过期尾部的 Key 使用原值。GGML 矩阵乘法算 logits，联合 softmax 后通过矩阵乘法得到 attention 输出。设备槽位同时记录近期位置，输出完成后把近期 token 的概率交给代表索引。SolidAttention 的物理槽位和 SSD 预取仍由自身调度器管理。兼容配置继续使用原有 strided Flash Attention 接口。`generate_adapter.py` 生成的位置输入回调只向仍在图中、已经分配缓冲的绝对位置张量写入数据。

   两条稀疏路径的 K/V 在矩阵乘法中使用 FP16，累加精度设为 FP32。近期槽位索引按 query head 和时间顺序生成，设备上的 GET_ROWS 从概率表中只取近期分数。CPU 回执接收近期分数和一个 attention 完成标量，确认本层归档后更新代表索引。attention 输出通过带回执依赖的原地设备节点直接交给后续层。CPU、CUDA、SYCL 均实现该节点，数值回归覆盖解码图复用、近期索引和原生完成通知。

   CUDA 设备概率路径按原版 `_append` 拆分近期、历史两个 attention 分支。`device_input.hpp` 中的 `DeviceKeyWindow` 暴露既有代表构造 raw-K 环的只读视图；`local_keys.cuh` 按绝对位置聚集近期 Key 和本组新 Key，支持环绕、起始填零及 GQA 的 KV-head 存储。`device_ops.hpp`、`device_ops.cpp`、`device_ops.cuh`、`sycl_device_ops.hpp` 提供图内聚集操作，绑定保留 GGML 自定义回调参数。`llama_adapter.cpp` 在历史选块、补读的主机前沿之前展开局部 RoPE 和 QK；SolidAttention 先展开论文要求的 Q 前沿选块，再展开局部 QK。历史就绪后，按局部、历史顺序拼接 logits，执行一次联合 softmax，分别计算两部分 PV 后相加。局部概率直接交给代表更新；CPU attention 回执在两部分 PV 及输出整理完成后更新代表。分离缓存直接按物理行索引聚集所需的两部分，省去先构造全量逻辑 K/V 的中间副本。`attention.hpp`、`block_ranker.hpp`、`session.hpp`、`llama_adapter.hpp` 转发只读窗口及图入口。

   `tiled_prefill.hpp`、`session.cpp`、`tiled_prefill.cu` 将 CUDA Prefill 分为局部 QK 提交和历史检索后的联合计算。每组先从 raw-K 环和当前设备 K 构造局部 Key、提交局部 QK，再生成检索 Q 均值并提交历史块评分。局部 Key 工作区按 attention tile 容量分配，所有层复用；联合 softmax 后，已完成的 F32 logits 工作区复用为两部分 F16 概率矩阵，局部 Key 工作区复用为局部 V 矩阵。cuBLAS 先计算局部 PV，再累加历史 PV。近期概率仍按唯一 token 掩码汇总。`device_ops_test.cpp`、`cuda_device_input_test.cu` 核对起始填零、环绕及图重放；`cuda_prefill_test.cpp` 对照普通路径与先局部计算路径的输出、近期分数和检索结果。`trace.cpp` 将两部分计算保留在同一个 Attention 阶段中。

   `84792b8` 的服务器编译、54 项 CPU 检查、CUDA Prefill 和原版 5 组检索对照通过。`cuda_device_input_test.cu` 进一步对分离 K/V 的稀疏基线，以及 naive、overlap、sync_reuse 三种 Solid 调度的原生两分支 Decode 图做独立标量数值对照，覆盖两层、8 个连续位置和图复用；`247d2c5` 通过该检查。8K、8 步短核验记录于 `results/server5090/nsys-infllm-8k-local-first.44wa9yc9/`：Offload、Offload＋Sparse、SolidAttention 的 Prefill 为 1.627、1.432、1.359 秒，Decode 为 11.15、15.46、23.72 token/s。两条稀疏路径生成的 9 个 token 相同。Nsight 逐项核对两条路径各 784 次 Prefill 检索均排在局部 QK 后；224 次 Decode 中，稀疏基线先完成局部 QK 再评分，Solid 先评分再聚集局部 Key，历史 QK 均在选块完成后执行，局部 PV 先于历史 PV。核对明细为 `local-first-order-check.json`，原始采集为该目录下的三份 `.nsys-rep`；额外调试记录关闭，资源和读盘条件保持 8 GiB 显存、16 GiB 内存及 Decode O_DIRECT。

   `98b323f` 完成 1K、2K、4K、8K、16K 各三种方法的正式单轮采集；每组生成 512 个 token，511 步 Decode，无预热。资源、预算和直接读盘条件同上。16K 三组的 Prefill 分别为 4.266、2.822、2.654 秒，Decode 为 6.05、16.56、26.68 token/s。用户要求在 16K 停止，实际完成 15 组，32K–128K 的 9 组保持未启动。结果、图、逐项数据和实际采集索引位于 `results/server5090/figure12-native-infllm-1k-128k-98b323f.1qb64rhp/`，离线分析文件为 `nsys-16k-analysis.json`。16K 两条稀疏路径的评分与 Top-K 为 0.723、0.729 ms/token，GPU 总计算为 6.196、6.132 ms/token；Solid 的 H2D 与计算重叠为 0.764 ms/token，占 H2D 时间约 29.1%。本次两分支图的设备完成末端标记绑定在 CONT 输出整理节点，生成的 CUDA 适配器仅在矩阵乘法和 FlashAttention 节点触发设备通知；16K 的 14,308 次释放全部依靠 CPU attention 回执，设备完成事件计数为零。

   初始、历史和近期位置合并为唯一的 KV 位置列表。Prefill 按每个 query 的距离选择近期或历史 logits，同一位置在联合 softmax 和 V 累积中只计入一次；分组内已过期的临时近期行按掩码处理。

   CUDA 选块器启用设备概率累计时，近期分数和当前 FP16 Key 直接交给 GPU 的环形缓冲。每个 query head 独立累加分数，整块退出近期窗口时在 GPU 生成均值代表。CPU 接收完成块数量和状态。Prefill 的按 key 汇总分数与 Decode 的单 token 分数接入同一条更新路径。回归用例覆盖 96-token 输入组、逐 token 解码和环形缓冲周转；CPU 参考按同样的 Prefill 分组、Decode 单步边界累计 FP16 分数。[attention.cpp](../src/attention.cpp)、[attention.hpp](../include/solid/attention.hpp)、[block_ranker.hpp](../include/solid/block_ranker.hpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[session.cpp](../src/session.cpp)、[session.hpp](../include/solid/session.hpp)、[tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[tiled_prefill.hpp](../include/solid/tiled_prefill.hpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)。

   稀疏基线用设备 Q 直接评分，仅把所选块编号交给主机安排 SSD 读取。历史行直接读入与设备 bank 对应的页锁定主机位置。相邻目标行合并上传，每批上传共享一次完成等待，源缓冲在完成后复用。纯 Offload 的整层上传也使用页锁定缓冲。 [llama_adapter.cpp](../src/llama_adapter.cpp)、[dense_offload.cpp](../src/dense_offload.cpp)、[gather_test.cpp](../tests/gather_test.cpp)。

   近期位置表按 KV head 扫描一次，组内 Query head 复用这份位置映射，各自加上概率表的 head 偏移。CUDA Top-K 按候选块的最小有效 token 数计算结果个数上界，限制输出清零及回传的范围，兼容完整块、部分块和不同 token 成本。设备评分回归使用完整块和不同成本的候选，与 CPU 全量排序结果核对。 [llama_adapter.cpp](../src/llama_adapter.cpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[cuda_ranker_test.cpp](../tests/cuda_ranker_test.cpp)。

   GPU 代表更新按本步 Key 和分数元素数确定线程块数量。单 token Decode 只派发所需的线程块，多 token Prefill 保留网格步进处理。设备分数模式仅返回设备指针和元素数，省去同尺寸的 CPU 分数向量分配及清零。稀疏基线收到 attention 完成回执后先提交下一层 SSD 固定窗口读取，再更新本层代表分数。下一层读取和本层代表更新使用独立的数据。 [block_ranker.cu](../src/cuda/block_ranker.cu)、[tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[llama_adapter.cpp](../src/llama_adapter.cpp)。

   设备概率回执的就绪节点同时依赖 attention 输出和当前设备 KV，保证 CPU 使用设备指针前两者已完成。输出依赖节点持有设备 KV 和近期分数，覆盖代表更新的输入捕获过程。近期分数直接作为就绪节点输入，省去额外的连续副本。 [device_ops.hpp](../include/solid/device_ops.hpp)、[device_ops.cpp](../src/device_ops.cpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)。

   `baseline.cpp` 在 InfLLM 路径通过图内 attention 回执确认完成，关闭旧 FlashAttention 路径使用的额外 eval 观察回调。旧 FlashAttention 预取、纯卸载的完成通知及显式张量诊断保留所需回调。普通 InfLLM 推理避免触发 GGML 观察模式对每个 GPU 子图的强制同步。

   `9b3b4b0` 完成两条稀疏路径的 8K、8 步 Decode 短核验。配置中的 `selection_trace`、`prefetch_trace`、`schedule_trace`、`profile`、`dump_logits` 均关闭，保留 Nsight 关键阶段采集。稀疏基线 Prefill 为 1.376 秒、Decode 为 504.0 ms；SolidAttention 为 1.301 秒、349.9 ms。两条路径生成的 9 个 token 相同。SolidAttention 的流同步调用由上一提交的 6,122 次降为 5,442 次，224 层次调用全部使用 attention 原生完成事件与归档同步复用，独立归档完成点、显式 attention fence 和上传主机批次等待均为零。原始结果及 `.nsys-rep` 保存于 `results/server5090/nsys-infllm-8k-9b3b4b0.2qgc3e62/`。

   Decode 的 RoPE 位置表和近期概率索引合并为一个 I32 元数据张量，两段视图分别供旋转与概率 GET_ROWS 使用。`decode_metadata` 在选块及 KV 准备完成的主机边界统一生成两表，保留近期位置的范围、唯一性和完整性检查。模型图通过 `AttentionNode::metadata_node` 将该节点排在 K 复制、旋转、QK、softmax、PV 之前；概率提取复用已经生成的索引。`gather_test.cpp` 检查从 QK 到近期概率提取之间无 CPU 自定义节点插入，并对照流式 attention 输出；`prefetch_graph_test.cpp` 用相同顺序核对图复用与代表更新。服务器 54 项 CPU 回归通过。8K、8 步 Decode 的 Nsight 核验中，SolidAttention 的流同步调用由 7,018 次降为 6,122 次，稀疏基线由 7,010 次降为 6,562 次。[llama_adapter.hpp](../include/solid/llama_adapter.hpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[gather_test.cpp](../tests/gather_test.cpp)、[prefetch_graph_test.cpp](../tests/prefetch_graph_test.cpp)。

   同一提交 `138a486` 的短对照保留 Nsight 与两条路径的选块记录，分别核对逐块调度 JSON 开启和关闭的情况。关闭额外逐块 JSON 后，稀疏基线 8 步 Decode 为 516.2 ms，SolidAttention 为 356.5 ms；逐块 JSON 开启的 SolidAttention 为 640.2 ms。两组原始结果及 `.nsys-rep` 分别保存于 `results/server5090/nsys-infllm-8k-138a486.iokc6m03/` 和 `results/server5090/nsys-infllm-8k-138a486-nvtx.c8svfapi/`，配置文件记录各自日志开关。仓库实验生成器沿用默认关闭 `schedule_trace` 的配置。

   [device_ops.hpp](../include/solid/device_ops.hpp)、[device_ops.cuh](../include/solid/device_ops.cuh)、[sycl_device_ops.hpp](../include/solid/sycl_device_ops.hpp)、[device_ops.cpp](../src/device_ops.cpp)。

   [llama_adapter.cpp](../src/llama_adapter.cpp)、[llama_adapter.hpp](../include/solid/llama_adapter.hpp)、[device_cache.cpp](../src/device_cache.cpp)、[device_cache.hpp](../include/solid/device_cache.hpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[sycl_flash_decode.hpp](../include/solid/sycl_flash_decode.hpp)、[gather_test.cpp](../tests/gather_test.cpp)、[prefetch_graph_test.cpp](../tests/prefetch_graph_test.cpp)。

6. **原版 InfLLM 代表构造对照**

   `third_party/infllm` 保存 thunlp/InfLLM 提交 `12b70798f56e56ebb23c53c7018091a3f540a028` 的原始 Python 包及 MIT 许可证，`ORIGIN` 记录提交、来源和源码归档 SHA256。`infllm_reference_fixture.py` 直接调用这份源码的 `append_global`、`get_block_k`、GQA 展开及 `VectorTensor` 写入，生成 CPU 张量参考数据；初始化时只将存储放到 CPU，保留原函数。参考包含 32-token 检索块、28 个 query heads 对 4 个 KV heads、96/480/512-token Prefill、逐 token Decode、环形缓冲周转、未对齐 init 及 7/256-token 兼容块。每批输入均检查原版“组长不超过近期窗口”的前提。

   `infllm_reference_cases.hpp` 读取原版输出，逐批核对完整块发布边界、代表 Top-K 得分集合、选中的原始 Key 和 FP16 均值。分数唯一时核对原版代表集合；Top-K 边界同分时核对最优得分集合及实际所选 Key 的均值。随后直接调用原版 `calc_block_topk` 和 `VectorTensor.get_topk`，分别用 1、37 和最多 512 个 Q 生成检索参考；另加 Q 与块分数超过 FP16 有限范围的检索用例。检索候选使用代表边界无歧义的完整块，确保双方拥有相同的代表 bank。测试将 FP16 bank 的值无损提升为 FP32，与 llama.cpp 的 F32 Query 配对交给原版 matmul。参考格式 `IFLMREF3` 保存 F32 Query 均值和块分数，核对 GQA 返回列表及 Top-K 最优得分集合。

   `infllm_reference_test.cpp` 接入 CPU 索引及均值函数，`cuda_prefill_test.cpp` 接入真实 CUDA 代表 bank、检索内核和 Prefill Q 均值内核。`CMakeLists.txt` 添加独立的 CPU 对照程序。CPU 和 CUDA 均已通过 5 组、172 批、101 个完整块及 15 组检索的原版对照；服务器 54 项 CPU 回归通过，CUDA tiled Prefill 检查通过。同分代表的构造样例单独核对合法集合；检索比较使用拥有相同代表 bank 的样例。

   CUDA 对照的输入上传由 `upload_ready` 收取默认上传队列完成后，再交给独立计算队列，保证借用输入已就绪。`infllm_reference_cases.hpp` 的 F32 均值检查采用由输入绝对值和浮点精度计算的归约误差界，失败时报告样例、组长、元素及双方数值；选块继续严格核对原版最优得分集合。

   attention 另做过一次直接原版对照：在 CPU 分配频率表后，执行原版 `RotaryEmbeddingESM` 的旋转函数及 `TorchMultiStageDotProductionAttention.append/finalize`。按已约定的单 token 单次计入规则，为每个 Query 传入互不重复的近期与历史集合；缓存 FP16 K/V 提升为 F32 参与参考矩阵乘法。5 组样例覆盖全量因果前缀、组内滑出窗口、480-token Prefill、逐 token Decode、28 个 Query heads 对 4 个 KV heads，以及未成块尾部。CPU 输出与近期概率累计最大绝对差分别为 0.000068307、0.000035763；CUDA 为 0.000246644、0.000299931。参考使用 F32，CUDA GEMM 输入及概率含 FP16 舍入。结果和 Nsight 报告保存于 `results/server5090/infllm-original-attention-7fd2521/`。

   `7820c8d` 的服务器核验完成 Qwen2.5-7B Q4_0、8K 输入、8 步 Decode 的三方法短推理。三组均启用 Nsight、8 GiB 显存限制、16 GiB 主机内存限制及 Decode O_DIRECT。Prefill 分别为 Offload 1.575 秒、Offload＋Sparse 1.405 秒、SolidAttention 1.299 秒；两条稀疏路径均记录 784 个均值事件、0 次均值主机等待。结果、选块、逐阶段时间线及数值比较保存在 `results/server5090/nsys-infllm-8k-7820c8d/`，报告编号与方法由其中的 `capture/nsys/INDEX.tsv` 对应。

   [原版源码及许可](../third_party/infllm/)、[来源记录](../third_party/infllm/ORIGIN)、[infllm_reference_fixture.py](../scripts/infllm_reference_fixture.py)、[infllm_reference_cases.hpp](../tests/infllm_reference_cases.hpp)、[infllm_reference_test.cpp](../tests/infllm_reference_test.cpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)、[CMakeLists.txt](../CMakeLists.txt)。

## 三、Speculative Prefetcher

对应论文 §5.1、§5.2、图 10。

1. **历史选择预测**

   已按同层上一 decode 轮 selected 历史，加上当前 init/local 建立预测工作集。每个预测请求带块身份、所需版本和读取/上传派发键。

   [prefetch.cpp](../src/prefetch.cpp)、[prefetch.hpp](../include/solid/prefetch.hpp)。

   `attention.prefetch_ahead` 默认开启。关闭时不构造 init/local 和历史 selected 的提前读取请求，正式选块后仍按原预算补读和上传 KV。`config.hpp`、`config.cpp` 解析开关，`session.hpp`、`session.cpp`、`llama_adapter.cpp` 将它传到 `Prefetcher`，`baseline.cpp` 写出实际开关和预测块数。`prefetch_test.cpp` 检查跨层、跨解码步的提前读取为零、正式读取仍发生，以及待写 KV 与磁盘 KV 的拼接结果；`config_test.cpp` 检查关闭提前预取后保持原调度。

   `experiments.py` 增加 `solid-no-prefetch`，从完整 `solid` 配置复制后仅关闭 `prefetch_ahead`。两组保留同一 CUDA 评分、交织 KV、融合权重及同步复用调度。`cuda-paper.json` 的预取消融采用这对配置；`experiment_common.py` 核对结果中的实际开关，`test_experiments.py` 检查配置差异和结果匹配。`cuda_device_input_test.cu` 增加关闭提前预取的原生 InfLLM 解码图核验，逐值核对输出，并要求预测块数为零、正式解析 16 次和设备完成通知 16 次。

   服务器完成 54 项 CPU 检查、17 项实验脚本检查，以及开启/关闭提前预取的 CUDA 图复用数值与通知检查。编译和 CPU 记录位于 `results/server5090/prefetch-ahead-ablation-check/`，GPU 记录位于 `results/server5090/infllm-port-check-10d694c.uyfXf9xR/prefetch-ahead-isolation-v3.log`，同目录 `nsys/` 保存对应采集。

   `c7e3c4c` 完成 Qwen2.5-7B Q4_0、16K 输入、512 输出的预取开关对照，统计主线程等待 KV 任务、实际 GPU 计算和吞吐，两组各一次，均开启 Nsight、8 GiB 显存限制、16 GiB 主机内存限制及 Decode O_DIRECT。关闭/开启提前预取时，Prefill 为 2.544/2.559 秒，Decode 为 19.63/26.22 token/s；主线程每步等待正式 KV 任务为 30.95/13.02 ms，GPU 实际计算为 6.077/6.090 ms，H2D 与计算重叠为 0.008/0.768 ms。两组均评分 14,308 次、扫描 7,203,868 个候选块，选中 token 总数相同。开启组多读约 2.9% 的数据；容器物理读盘增量分别为 27.29/28.09 GiB，与 Decode 读请求数据一致。配置、原始结果、Nsight、图及逐项比较保存在 `results/server5090/prefetch-ablation-16k-c7e3c4c.0hKwLEjI/`，主线程等待口径在其中 `RESULTS.md` 说明。

2. **正式选择纠错**

   已实现命中块保留、在途请求提升、缺块补读和错误预测回收。尾块版本变化会处理在途旧前缀并补齐缺口。正式纠错优先于预测；同一前沿内先比较 critical 和 LST，相同时 selected 优先于 init/local。SSD 队列与上传派发使用同一组排序键。

   [prefetch.cpp](../src/prefetch.cpp)、[async_reader.hpp](../include/solid/async_reader.hpp)。

3. **物理槽位原地覆盖**

   已实现逻辑块到设备槽位映射、命中原槽保留、错误预测槽位回收和对应 mask。当前设备行支持 D2D、尾块前缀复用及主机缺口补齐。

   生成 attention mask 前，将本层使用的显存槽位按 KV head 和逻辑块号排序。每次切换到另一个选中块时二分查找槽位，块内各 token 复用查询结果，并逐行检查版本范围。后续固定、释放槽位使用同一份列表。

   [device_cache.cpp](../src/device_cache.cpp)、[device_cache.hpp](../include/solid/device_cache.hpp)。

4. **主机/设备缓冲保护**

   已维护 layer/head/block/version 身份及 slot/generation 租约。槽位记录写入者和读者数量，读取中、可用、被读取及待回收状态分别处理。取消 READ 后，槽位保持待回收，收到原请求完成回执并释放全部读者后才允许覆盖；取消操作自身的回执只更新取消结果。GPU 复制持有主机源和设备目标，attention 持有设备工作集；共享内存路径同时持有对应主机槽位。尾块更新递增 generation，保留已完成的旧前缀，只填入新增行。

   请求结束时先停止设备完成通知的后续推进，等待协调任务、计算与复制完成，再释放 attention 和历史块读者、完成已提交 WRITE。会话结束排空预测 READ 和取消请求，写出剩余聚合缓冲。

   [block_identity.hpp](../include/solid/block_identity.hpp)、[prefetch.cpp](../src/prefetch.cpp)、[device_cache.cpp](../src/device_cache.cpp)、[async_reader.cpp](../src/async_reader.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[session.cpp](../src/session.cpp)。

## 四、SSD-aware Scheduler

对应论文 §6.1、§6.2、图 11、算法 1。

1. **层与块微任务依赖**

   已建立 Q 前沿、选择、KV 生成、补读、历史上传、当前行安装、attention、归档、回写和下一层预取的层图。逐块建立 READ→H2D→汇合依赖，计算 critical/LST，记录开始、完成与同步证明。

   正式选择确认时顺序遍历已选 token，一次生成每块的读取优先级，并用有序块表查询在途及驻留块是否仍被选中。块调度器在读取完成时把该块加入就绪队列，上传开始时移出该块。就绪队列沿用 critical、LST、任务编号顺序。

   [scheduler.cpp](../src/scheduler.cpp)、[block_stage.cpp](../src/block_stage.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)。

2. **Q 前沿与提前补读**

   已将设备 Q 就绪标量和 CPU 前沿接入模型图。CUDA 的 overlap 与 overlap+sync_reuse 在 Q 就绪前沿直接提交评分与 Top-K，随后返回模型图继续 KV 投影和交错转换；持久协调线程收取块编号、完成历史补读及上传。CPU 和 SYCL 的异步入口由协调线程完成选择。KV 就绪处汇合工作结果。异步入口借用的 Q 由图依赖保留至 KV 汇合或排空结束，原同步设备入口在返回前消费 Q。选择异常在 KV 前沿传递。任务图保留 `q_ready → select_task → kv_projection` 的硬依赖，保证当前 Q 的选块先于 KV 投影启动。naive 保留串行路径。

   SolidAttention 的 InfLLM 路径直接用设备上的 Q 做评分和 Top-K，代表向量继续由实际的近期 attention 概率生成。当前 token 的 K 从归档的 FP16 K/V 中提取，归档完成后接收本层近期概率。Offload＋Sparse 和 SolidAttention 沿用同一套候选块、评分规则和 25%／1K 总预算。

   `2d5232c` 完成两条稀疏路径的 8K、8 步 Decode 短核验。额外逐块 JSON、选块记录和 logits 导出均关闭，保留 Nsight。稀疏基线 Prefill 为 1.454 秒、Decode 为 500.5 ms；SolidAttention 为 1.299 秒、346.7 ms，生成的 9 个 token 相同。剔除首步初始化后的 196 次层调用中，评分 kernel 晚于 KV 就绪标量完成的次数由 `9b3b4b0` 的 164 次降为 0；Q 就绪到评分 kernel 开始的中位间隔由 112.93 μs 降为 91.57 μs。评分已前移至 KV 投影之前，这批短输入中评分与投影 kernel 的实际重叠为零。SolidAttention 的 H2D 总时长为 25.40 ms，与 GPU kernel 重叠 5.81 ms。结果、原始时间线及逐层比较保存于 `results/server5090/nsys-infllm-8k-2d5232c.ifvsih6w/`，其中 `score-projection-timing.json` 记录判定边界和逐层时间。

   CUDA 的同步复用路径在主机有空槽时先批量提交缺块读取，再等待前一批显存上传归还槽位。暂时被上传占用的源槽保留租约。需要刷新已有块尾或等待槽位的请求随后处理。

   [llama_adapter.cpp](../src/llama_adapter.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.hpp](../include/solid/session.hpp)、[session.cpp](../src/session.cpp)、[prefetch.hpp](../include/solid/prefetch.hpp)、[prefetch.cpp](../src/prefetch.cpp)、[block_stage_test.cpp](../tests/block_stage_test.cpp)。

3. **当前行安装与主机归档**

   当前设备行装入显存 KV 缓冲区时保留尾块前缀，只复制缺口。CUDA 的 `overlap+sync_reuse` 模式从连续的 FP16 投影一次下载所有 KV 头。KV 投影就绪后立即提交下载，再等待历史补读和上传提交；下载在 attention 的计算流上排在等待历史 KV 上传之前，可与另一条流上的上传重叠。协调线程收到 attention 完成通知后读取已下载的当前行，将其追加到主机缓冲区，释放上一层显存槽位，推进下一层上传和当前层聚合回写。多层模型的下一层 SSD 读取可提前派发。普通 `overlap` 保留独立的归档完成点。上下文容量末尾照常完成当前 attention、归档和回写。

   实验结果记录共享 attention 完成点和单独确认归档的次数。调度轨迹核对脚本校验共享归档对应的投影依赖。CUDA 回归用例核对两种调度模式的完成次数及 attention 输出。

   设备 Q 提前选择入口支持同步、异步调用，并显式指定后续 KV 的归档方式。已下载到主机的 FP16 KV 采用“下载完成→追加→当前行安装”的依赖，进入 FP16 追加函数；CUDA 同步复用路径的设备 KV 采用“投影就绪→下载归档→attention 完成确认→追加”，CUDA 普通重叠路径从相同的连续投影下载，通过独立事件确认后追加。两种入口均保留选择位置、输入类型和归档方式的一致性检查。

   [ggml_prefetch.hpp](../include/solid/ggml_prefetch.hpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[session.cpp](../src/session.cpp)、[device_cache.cpp](../src/device_cache.cpp)、[scheduler.hpp](../include/solid/scheduler.hpp)、[baseline.cpp](../src/baseline.cpp)、[schedule_ablation.py](../scripts/schedule_ablation.py)、[cuda_device_input_test.cu](../tests/cuda_device_input_test.cu)。

4. **Attention 完成通知**

   attention 回执确认本层完成，后继 Q 就绪和整次计算结束分别触发协调任务交接。`AttentionEvents` 分别记录完成证明与交接标记。收到 attention 回执后，模型线程通过 `TaskWorker` 的进度通知等待本层归档和槽位释放；协调线程继续接收下一层 SSD 完成回执并上传已就绪的块。下一层 Q 到达时交接给正式选块，请求结束或取消时排空任务。`native_completion_test.cpp` 延迟下一层读取，检查 attention 回执先返回，随后解锁读取时仍能继续上传。

   [attention_events.hpp](../include/solid/attention_events.hpp)、[attention_events.cpp](../src/attention_events.cpp)、[scheduler.hpp](../include/solid/scheduler.hpp)、[scheduler.cpp](../src/scheduler.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[attention_events_test.cpp](../tests/attention_events_test.cpp)、[native_completion_test.cpp](../tests/native_completion_test.cpp)。

   三个语义同步点分别统计为 `selection_receipts`、`history_ready_receipts` 和 `attention_receipts`。`attention_device/query/process/boundary/backend/explicit_receipts` 只拆分 Sync 3 的证明来源，不额外计为同步点；设备事件、query/process 边界和整图完成证明都只产生一条 attention 回执。`prefetch_graph_test.cpp`、`schedule_ablation.py` 和 `test_schedule_tools.py` 按同一口径核对轨迹与程序计数。

   CUDA 已接入原生事件和图捕获/重放通知；SYCL 已接入结束事件和带 epoch 的独立队列通知。协调线程据此释放旧工作集读者并推进后继上传，后继 Q 与请求边界也具有完成证明。早于后继边界的上传次数，以上传开始派发时的边界状态为准。

   SolidAttention 的 CUDA InfLLM attention 在 QK 矩阵乘法前记录开始，在概率乘 V 后通知协调线程。下一层 SSD 预取可先发起，完成通知用于确认当前层上传依赖和当前 KV 回传，再推进当前层聚合写回及下一层显存上传。CPU 回执在归档完成后用近期概率更新代表索引。回归用例以相同输入核对重用解码图的输出、设备选块调用和 FP16 归档字节。 [llama_adapter.cpp](../src/llama_adapter.cpp)、[stream_completion.hpp](../include/solid/stream_completion.hpp)、[generate_adapter.py](../scripts/generate_adapter.py)、[prefetch_graph_test.cpp](../tests/prefetch_graph_test.cpp)、[representative_builder_cases.hpp](../tests/representative_builder_cases.hpp)。

   `generate_adapter.py` 将设备事件边界接入 FlashAttention、矩阵乘法、CONT 输出整理和 Softmax 四种实际执行节点。`CompletionPhase` 分别控制开始、结束或两端事件；两分支 Decode 图的末端 CONT 在两次 PV 与求和完成后记录结束事件并向协调线程通知，只含局部分支时由 Softmax 记录开始事件。带完成标记的节点保留独立派发，沿用原有 CUDA 事件及图捕获/重放接口。`cuda_device_input_test.cu` 的同步复用检查要求 16 次设备事件、零次 CPU 边界替代；`test_adapter_generator.py` 检查四类节点的事件顺序、覆盖结果可重复及上游文件保持原样。服务器 CUDA 编译、54 项 CPU 检查与两项生成器检查通过，记录位于 `results/server5090/attention-output-completion-check/compile-and-cpu.log`。

   `b7c0d85` 的 CUDA 图复用核验通过严格的 16 次设备通知、零次 CPU 替代检查。8K、512 输出的 Qwen 单点记录 14,308 次设备通知、零次 CPU 替代；修复前为零次设备通知、14,308 次 CPU 替代。Prefill 从 1.345 秒变为 1.314 秒，Decode 从 25.33 变为 25.10 token/s。结果位于 `results/server5090/attention-completion-8k-b7c0d85.415j2qhz/`。固定 88 个 Decode 输入的补充对照中，旧通知路径重复运行也在第 88 个输出发生贪心结果分歧；旧路径重复、新路径重复、跨路径对照的 logits 平均绝对差分别为 0.05337、0.06011、0.05443，逐步比较保存在 `results/server5090/completion-notification-replay-VfjhDvIK/verified-comparison.json`。

   当前层 KV 入口的主机等待保留 `CPU Wait KV` 阶段标记。计算流上的上传依赖由原有完成事件建立；CPU 等待、GPU 搬运与计算的实际区间分别从 Nsight 的 NVTX、CUDA API、memory 和 kernel 行读取。

   缓存加载阻塞分析使用 Nsight 的消费者等待、选块、SSD 读取、H2D 与计算流依赖记录。程序内部的逐层加载时钟、额外 CUDA 起止计时事件及缓存加载毫秒汇总字段已移除。

   服务器完成 54 项 CPU 检查及 CUDA 图复用核验，包含开启和关闭提前预取两种设置，分别要求 16 次主机统计、16 次设备统计、16 次设备完成通知及零次 CPU 通知替代。记录位于 `results/server5090/figure16-cache-blocking-check/`，原始 Nsight 位于 `results/server5090/infllm-port-check-10d694c.uyfXf9xR/nsys/figure16-cache-blocking-v1.nsys-rep`。

   `7f33d46` 完成图 16(b) 的三个模型、六组 CUDA 预取对照。全部采用同一代码和二进制、16K WikiText-2 输入、512 输出、1K 预算及 32-token 块，每组一次；开启 Nsight、8 GiB 显存限制、16 GiB 内存限制和 Decode O_DIRECT。Llama-3.2-3B、Llama-3.1-8B、Qwen2.5-7B 的有／无预取阻塞分别为 30.57／60.28、39.65／75.44、13.64／28.05 ms/步，对应延迟比为 1.97、1.90、2.06。主机与设备计时分别完整覆盖 14,308、16,352、14,308 个层调用，设备完成通知同样覆盖全部调用，CPU 通知替代均为零。六组均核对物理读盘增量与资源限制；输入、结果、图、Nsight 索引和来源记录保存在 `results/server5090/figure16-cuda-three-models-7f33d46.vaVFKOnb/`。

   本轮时间线离线统计中，三个模型有预取时每步 GPU kernel 并集为 5.29、7.65、6.09 ms，整步为 81.20、100.86、39.82 ms；H2D 并集为 4.28、5.73、2.88 ms，其中与 kernel 重叠为 0.31、0.53、0.79 ms。实际服务器 CPU 为 Core Ultra 9 285K，SSD 为 990 PRO 2TB，结果目录采用 ext4，内核为 6.8.0-146-generic。离线统计保存在同轮 `nsys-prefetch-hardware-analysis.json`，硬件核对为 `hardware-info.json`。

   本轮将 Llama-3.2-3B 和 Llama-3.1-8B 基础版的 Q4_0 GGUF 下载到 `/share/models/Llama-3.2-3B-GGUF-Q4_0/`、`/share/models/Llama-3.1-8B-GGUF-Q4_0/`，分别从 Hugging Face 的 `kaetemi/Llama-3.2-3B-Q4_0-GGUF` 和 ModelScope 的 `second-state/Meta-Llama-3.1-8B-GGUF` 获取，固定源版本并核验 SHA256。两款新增模型在 CPU 容器中完成分词与 GGUF 结构核对，K/V 的 56、64 张投影矩阵均为 Q4_0；Qwen 的 56 张 K/V 也按原有入口核对。三模型实际矩阵类型分别为 196／225／197 张 Q4_0 加各一张 Q6_K，记录于原始结果的 `matrix_weight_types`；融合 K/V 保持 Q4_0。模型来源、哈希和结构见本轮 `model-sources.json` 及输入来源文件。

   CUDA `overlap+sync_reuse` 的设备 KV 路径允许历史上传在构建掩码和提交当前行时继续执行。计算流统一等待最后一个上传事件，协调线程用 attention 完成回执确认整个上传批次并归还槽位。下一层 SSD 请求可以先排队，暂时被上传占用的页锁定槽位在写入方归还后才接收新数据。调度轨迹核对共同上传依赖，CUDA 回归用例检查计算流等待和主机批次等待的次数。 [device_cache.hpp](../include/solid/device_cache.hpp)、[device_cache.cpp](../src/device_cache.cpp)、[prefetch.hpp](../include/solid/prefetch.hpp)、[prefetch.cpp](../src/prefetch.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[schedule_ablation.py](../scripts/schedule_ablation.py)、[cuda_device_input_test.cu](../tests/cuda_device_input_test.cu)。

   CUDA 在已有代表块无需发布的解码步，将代表分数更新与动态选块排入同一条流，等 Top-K 回传时一起检查更新和评分状态。需要发布新代表块时，候选数投影到本次概率更新即将定稿的完整块；rank stream 用 `cudaStreamWaitEvent` 等待概率完成事件，Selected-ID 回传的那一次 `cudaStreamSynchronize` 同时收取两份回执，主机随后只提交概率元数据，不再单独同步概率事件。无需动态选块时仍在消费点确认概率更新。同步复用路径将当前 key 的追加放进 attention 计算流，共用 attention 回执，归档时验证相同 FP16 数据。结果分别记录概率事件主机等待、概率到 rank 的流等待、rank stream 主机等待及计算流追加次数。 [block_ranker.hpp](../include/solid/block_ranker.hpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.hpp](../include/solid/session.hpp)、[session.cpp](../src/session.cpp)、[baseline.cpp](../src/baseline.cpp)。

   [attention_events.cpp](../src/attention_events.cpp)、[attention_events.cu](../src/cuda/attention_events.cu)、[cuda_completion.cuh](../include/solid/cuda_completion.cuh)、[attention_events.cpp](../src/sycl/attention_events.cpp)。

   SolidAttention 的 CUDA `overlap+sync_reuse` 路径异步更新 InfLLM 代表。本层 attention 回执在模型计算流上捕获当前 FP16 K/V 和近期概率，随后代表队列等待捕获事件，执行原有 Key 追加、分数累加和代表生成内核。后续 FFN 只需排在输入捕获之后；CPU 在下一层 Q 前沿提交选块，由 rank stream 等待概率完成事件，并在 Selected-ID 回传时一并收取概率元数据。只有不发生设备 rank 的消费点才保留独立概率事件主机等待。异步任务最多一份，快照大小由单 token 的 K/V 和近期概率窗口决定；错误状态通过固定页锁定缓冲区回传。

   稀疏基线及其他调度模式沿用原版 InfLLM 的计算队列顺序：`llama_adapter.cpp` 取得本层 CUDA 计算队列，把代表更新排在后续 attention 结果节点和 FFN 之前；提交后返回 CPU，由下一次检索前沿收取回执。同队列更新直接读取借用的 K/V 和近期分数，省去独立输入快照及每层额外的 CPU 流同步。GPU 仍按代表更新、后续计算的顺序执行。会话和索引转发 `on_compute` 队列约定；ranker 销毁或失败排空时收取在途事件后释放缓冲。[llama_adapter.cpp](../src/llama_adapter.cpp)、[block_ranker.hpp](../include/solid/block_ranker.hpp)、[block_ranker.cu](../src/cuda/block_ranker.cu)、[attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.hpp](../include/solid/session.hpp)、[session.cpp](../src/session.cpp)。

   `cuda_prefill_test.cpp` 同时运行显式诊断索引和正常 GPU 索引，核对 96-token Prefill、逐 token Decode、代表值、发布边界及最终检索，检查正常索引的主机占用保持固定。门闩用例阻止 GPU 计算队列前进，要求同队列提交在门闩释放前返回；随后立即覆盖输入，核对代表与检索结果。原版 5 组、172 帧、101 个完整块、15 次检索对照和 54 项 CPU 检查通过。

   `fba7b76` 完成两条稀疏路径的 8K、8 步 Decode 短核验，额外调试输出关闭，保留 Nsight、8 GiB 显存与 16 GiB 主机内存限制及 Decode O_DIRECT。对照 `920f5a2`，两条路径的主机代表索引缓冲均由 36,553,672 字节降为 680 字节；Prefill 评分队列 D2H 由 4,144 次、12,143,040 字节降为 2,464 次、100,800 字节。稀疏基线的 224 次概率更新与 FFN 位于同一 GPU 队列，全部更新先于对应 FFN 归一化完成，流同步次数由 6,562 降为 6,338。SolidAttention 继续使用独立代表队列。两条路径生成的 9 个 token 相同；Prefill 分别为稀疏基线 1.381 秒、SolidAttention 1.279 秒，8 步 Decode 分别为 500.2 ms、342.5 ms。原始结果、时间线及逐层队列顺序保存在 `results/server5090/nsys-infllm-8k-fba7b76.wz1e_5xy/`，比较记录为 `representative-storage-check.json`。

5. **统一内存和复制队列**

   SYCL 已为支持共享 USM 的集成 GPU 分配共享 KV bank，SSD READ 与 dirty 数据转发直接填入该 bank 的历史槽位，attention 使用同一地址。主机释放独立块载荷，历史块安装只登记槽位和完成票据。共享内存的所有权随块视图保留，覆盖原 I/O 完成及排空过程。

   共享槽位在 attention 期间同时持有主机和设备读者。下一层预测先使用空闲槽位发起 SSD 读取；没有空位的块保留在有界预测计划中，原读者释放后继续派发。正式选择接管时清除尚未派发的预测，按纠错顺序加载所需块。每个 KV head 另保留一个当前块，写入当前设备行并复用尾块前缀。独立复制队列处理当前行及其历史缺口，具有事件查询和计算队列依赖。

   CUDA 及独立显存的异步复制路径将主机块直接绑定到上传所用的固定内存 bank，SSD READ 和 dirty 转发直接填充上传源。历史块与尾块前缀上传复用该地址，原复制票据持有源租约，省去普通内存到固定内存的中间复制。固定内存计入复制缓冲占用。

   CUDA 独立复制队列按当前就绪的一批历史块提交上传。新块优先占用与主机缓冲偏移相同的空闲显存槽。源、目标都连续的块通过一次 ggml 异步上传传输，离散区间也共用同批完成事件。命中块保留原槽，同批源和目标租约在完成事件到达后释放。正式选择先提交已就绪的一批，再等待尚未返回的补读。结果记录历史上传的块数、实际连续传输次数和完成事件批次数。

   [device_cache.hpp](../include/solid/device_cache.hpp)、[prefetch.hpp](../include/solid/prefetch.hpp)、[scheduler.hpp](../include/solid/scheduler.hpp)、[device_cache.cpp](../src/device_cache.cpp)、[prefetch.cpp](../src/prefetch.cpp)、[baseline.cpp](../src/baseline.cpp)。批次回归检查覆盖共享完成票据、失败后重试、源缓冲保护和命中槽位复用。[prefetch_test.cpp](../tests/prefetch_test.cpp)、[prefetch_fakes.hpp](../tests/prefetch_fakes.hpp)。

   [ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[copy_queue.cpp](../src/sycl/copy_queue.cpp)、[sycl_backend.hpp](../include/solid/sycl_backend.hpp)。

6. **Nsight 设备阶段与完成通知**

   GPU 计算、H2D、D2H 及事件依赖使用 Nsight Systems 采集。CUDA attention 保留关闭计时的结束事件和 stream 通知；SYNC 复用继续依靠该通知确认计算与当前 KV 归档完成。投影、逐块搬运、归档和消费者等待的独立计时事件已删除，设备完成回执只携带完成证明。

   [attention_events.cu](../src/cuda/attention_events.cu)、[cuda_completion.cuh](../include/solid/cuda_completion.cuh)、[attention_events.hpp](../include/solid/attention_events.hpp)、[attention_events.cpp](../src/attention_events.cpp)、[ggml_prefetch.cpp](../src/ggml_prefetch.cpp)、[generate_adapter.py](../scripts/generate_adapter.py)。

7. **CUDA 调度消融的公共搬运与计时**

   三种调度均保留 KV 交织、融合投影、GPU 评分、提前预取和相邻块合并。`ggml_prefetch.cpp` 为 CUDA `naive` 分配与其余模式相同的页锁定主机槽位，上传仍使用模型队列并等待完成；`overlap` 和 `overlap+sync_reuse` 保留独立复制队列。`device_cache.cpp` 在串行准备路径中也将缺失的历史块交给已有批量上传函数，沿用两端地址同时连续才合并的规则。三组通过调度模式控制提前选块、补读重叠和同步复用。

   三种调度模式在共同的 KV 适配器入口开启 `Attention module` Nsight 区间，收到本层 attention 完成回执时结束。`ggml_prefetch.cpp` 保留同一计量边界，程序内部的消费者毫秒计数已移除。

   `cuda-paper.json` 增加 16K、1K 预算的调度套件，使用已有 `prefetch`、`overlap`、`solid` 变体，分别对应 `naive`、`overlap`、`overlap+sync_reuse`。`test_experiments.py` 检查三组配置除 `attention.schedule` 外完全相同。

   `b891ce7` 完成三个模型、九组 CUDA 调度消融，配置为 16K WikiText-2、512 输出、每组一次，开启 Nsight、8 GiB 显存限制、16 GiB 内存限制和 Decode O_DIRECT。按 naive／+ol／+ol+sr 顺序，3B 的统一入口 attention 延迟为 53.37／67.67／72.73 ms/步，8B 为 69.91／78.79／86.86，Qwen 为 28.09／28.89／28.05；完整 Decode 吞吐分别为 14.02／11.02／11.54、10.72／9.43／9.58、25.36／23.35／25.61 token/s。九组计时覆盖全部层调用，GPU 评分规模和 token 预算相同。三组的 attention 完成、独立归档及归档同步复用次数按实际模式核对。原始结果、逐组配置、attention 与完整 Decode 的归一化图、九份采集保存在 `results/server5090/figure17b-cuda-three-models-b891ce7.bnhwmtdk/`。

   对该轮 Nsight 的离线分解显示：3B 三组的 H2D 为 3.148／4.089／4.963 ms/步，其中与 GPU kernel 重叠为 0／0.593／0.332 ms/步；每笔历史上传平均包含 13.75／7.54／4.32 个块。三模型的 +ol、+sr 比 naive 均多出每层 5 次 CUDA 流同步调用，+sr 的事件同步调用减少而流同步次数与 +ol 相同。完整分解保存在同轮 `nsys-scheduler-analysis.json`；报告将统一入口区间与完整 Decode 分别呈现。

8. **相邻上传合并的独立诊断开关**

   `AttentionConfig::coalesce_uploads` 默认开启，`config.cpp` 解析后由 `llama_adapter.cpp` 传入 `GgmlPrefetch` 与设备搬运器。关闭时仅跳过历史上传中连续地址范围的合并循环，保持就绪批次处理、页锁定缓冲、复制队列及完成票据规则；交织 K/V 的单块仍作为一个传输单元。当前行安装、预算、评分、预取和同步复用保持原样。`scheduler.hpp`、`ggml_prefetch.cpp` 保存实际开关，`baseline.cpp` 在 `schedule.coalesce_uploads` 输出实际值。

   `experiments.py` 的 `solid-no-coalescing` 复制完整 SolidAttention 配置后只关闭上述开关；`experiment_common.py` 核对实际运行模式。`config_test.cpp` 检查解析与适用范围，`test_experiments.py` 检查两组配置只有该开关不同；`cuda_device_input_test.cu` 在关闭合并时要求每个交织历史块恰好对应一笔上传，并逐值核对 CUDA 输出与参考结果。服务器编译、54 项 CPU 检查、20 项实验脚本检查及 CUDA 核验通过。记录位于 `results/server5090/upload-coalescing-check/`，CUDA 采集为 `results/server5090/infllm-port-check-coalescing.821puqfR/nsys/upload-coalescing-native.nsys-rep`。对应接口文件为 `config.hpp`、`ggml_prefetch.hpp`，实现文件为 `config.cpp`、`llama_adapter.cpp`、`ggml_prefetch.cpp`、`baseline.cpp` 及上述实验脚本和检查文件。

   固定 Decode 输入的诊断使用 `replay_token_ids`，评分和选块仍在 GPU 实时执行。`experiments.py` 核对其 `replay_length` 正常结束标记、完整输出长度、实际输入模式及全部 Decode 输入 token；自由生成继续要求 `length` 结束。`test_experiments.py` 检查正常记录、输入不一致和结束标记不一致三种情况，服务器 21 项实验脚本检查通过，记录为 `results/server5090/upload-coalescing-check/fixed-input-audit.log`。

   `f807642` 完成 3B、16K 提示、128 输出位置的两组相邻上传合并诊断。两组固定相同的 127 个 Decode 输入，评分与 Top-K 均在 GPU 实时执行，配置仅合并开关不同；两组各一次，均采集 Nsight，启用原资源限制和 Decode O_DIRECT。合并／同批逐块提交的完整 Decode 为 79.82／87.94 ms/步，吞吐为 12.53／11.37 token/s；异步复制 API 的 CPU 累计用时为 6.53／19.70 ms/步，GPU H2D 为 4.95／11.52 ms/步，GPU kernel 为 5.294／5.286 ms/步。两组 H2D 为约 2091／8353 笔/步，平均大小为 64.71／16.22 KiB；Decode 读量为 15.654／15.655 GiB，上传量为 15.836／15.853 GiB。逐块组历史上传范围数与块数完全相同，计时、设备回执和 GPU 评分覆盖全部 3556 次层调用。

   两组原始结果、固定输入及来源哈希、资源记录、Nsight 文件、耗时对照图，以及输入位置 16410 的完整 Decode 和前 4 ms 实际时间线保存在 `results/server5090/upload-coalescing-3b-16k-f807642.8jdiwgje/`。报告分别列出统一入口区间、完整 Decode、实际复制活动和无计算/复制活动区间；CPU 复制调用用时按各线程累计，GPU 复制与计算用时分别求并集。图表分析代码随结果保存。

9. **按 SSD 完成逐块上传的诊断路径**

   `attention.per_completion_uploads` 默认关闭。开启后，`io_worker.cpp` 在发布每条原始 I/O 完成结果后立即发送通知，再继续收取下一条结果。`prefetch.cpp` 在一个完整 KV 块的所有读取分段完成后、消费下一条完成结果之前调用上传入口；分离布局等待该块 K、V 两段均完成。正式补读通过块身份和槽位版本定位本次所需数据，上传期间持续持有主机源缓冲。异常路径释放临时引用，并由现有排空逻辑保护仍在进行的读写。

   `ggml_prefetch.cpp` 将上述入口接入正式补读和下一层预测读取。当前 attention 释放显存读者后，`device_cache.cpp` 先整理可复用槽位，将此前已经读好的积压块逐块提交；随后新读好的块直接进入单块上传。每块沿用原页锁定主机槽位、设备槽位选择、独立复制队列和完成票据。逐完成入口在已准备好的显存 bank 中提交单块复制，完成查询集中在读回执处理边界和原有消费者边界，源缓冲继续由票据持有。`solid-per-completion` 从完整 SolidAttention 配置复制，只开启逐完成上传并关闭相邻块合并；预算、评分、交织、预测及同步复用沿用原配置。`scheduler.hpp` 和结果中的 `schedule.per_completion_uploads` 记录实际派发模式。

   `attention.measure_upload_ready_time` 默认关闭。诊断开启时，`async_reader.hpp` 的完成结果记录 I/O 线程观察到完成回执的单调时钟时间；`prefetch.hpp` 按槽位保存完整块最后一段回执的时间，槽位重新读取时重置。`device_cache.hpp`、`device_cache.cpp` 在实际进入上传器前累计样本数、总等待及最大等待，`baseline.cpp` 写出 `ready_time_measured`、`ready_upload_samples`、`ready_upload_delay_sum_ms`、`ready_upload_delay_max_ms`。该区间包含线程交接、程序处理及显存槽位依赖等待；计时只保存汇总数据。

   `config.hpp`、`config.cpp`、`llama_adapter.cpp`、`ggml_prefetch.hpp` 贯通配置与实际读取器、上传器，逐完成模式要求开启预取、关闭相邻合并并使用重叠调度。`experiments.py` 接入变体，`experiment_common.py` 核对实际派发模式和计时开关。`io_worker_test.cpp` 阻塞第二次完成检查，核对第一次通知已送达；`prefetch_test.cpp` 核对每块在下一条可用回执被消费前开始上传、分离 K/V 完整性及失败清理；`cuda_device_input_test.cu` 对照原生 CUDA 输出，并要求逐块上传的批次数与历史块数一致。配置与变体检查位于 `config_test.cpp`、`test_experiments.py`。服务器编译、54 项 CPU 检查、22 项实验脚本检查及原生 CUDA 数值核验通过，记录保存于 `results/server5090/completion-dispatch-check/`；CUDA 采集为 `results/server5090/infllm-port-check-completion.2H2PnXkQ/nsys/completion-dispatch-native.nsys-rep`。

   `0bbdd74` 完成 3B、16K、相同 127 步输入的两组逐完成上传诊断。合并／逐完成的完整 Decode 为 78.77／170.00 ms/步，实际 GPU H2D 为 4.879／13.060 ms/步，GPU kernel 为 5.294／5.316 ms/步，H2D 请求为约 2010／8380 笔/步；读盘回执至上传器入口的块平均等待为 0.411／1.117 ms。原始结果、固定输入、两份 Nsight、逐项 CPU/GPU 分解和时间线保存于 `results/server5090/completion-upload-3b-16k-0bbdd74.las8w2mc/`。这轮逐块路径按块执行上传完成扫描，单块搬运还沿用调度成本估计的首尾 GPU 计时事件。

   后续调整将逐完成上传接到 `DeviceCache::stage_ready_completion`，在已准备好的显存 bank 中直接提交单块复制，在完成结果处理边界统一收割票据。`prefetch_fakes.hpp` 增加完成查询计数，`prefetch_test.cpp` 核对逐块提交期间查询数为零，并继续检查源缓冲生命周期。该调整通过服务器编译、54 项 CPU 检查与 22 项脚本检查，记录为 `completion-dispatch-check/refined-compile-and-cpu.log`。

   `c027329` 完成上述查询调整后的 CUDA 数值核验及同输入两组重测。合并／逐完成的 Prefill 为 3.211／3.213 秒，完整 Decode 为 80.24／163.52 ms/步，吞吐为 12.46／6.12 token/s。GPU kernel 为 5.293／5.318 ms/步，H2D 为 4.955／12.734 ms/步，H2D 为约 2072／8382 笔/步。CPU 异步复制调用累计为 6.218／22.036 ms/步，读盘完成回执至上传器入口的块平均等待为 0.458／0.840 ms。两组评分次数、候选块数量和选中 token 总数完全一致，Decode 读量为 15.657／15.655 GiB。

   本轮单块上传沿用 GPU 首尾计时事件，为调度器更新块搬运成本；多块批次通常省略单块计时。合并／逐完成的 `cudaEventRecordWithFlags` 为约 616／16982 次/步，对应 CPU 累计 0.826／24.353 ms/步。报告将这项管理与计时成本单列，分别呈现完整 Decode、复制调用、实际 H2D、GPU 计算、完成回执至上传器入口等待，以及相同输入位置的时间线。原始 Nsight、配置、固定输入、资源与结果校验、绘图和离线分析源码保存于 `results/server5090/completion-upload-3b-16k-c027329.nrcd418i/`；`job-000000` 为逐完成上传，`job-000001` 为集中合并上传。

10. **OL/SR 的后端搬运同步归因**

   `generate_adapter.py` 在现有后端复制作用域中增加诊断用 NVTX 区间。仅当 `SOLID_SYNC_AUDIT_TRACE=1` 且已开启 Nsight 标记时记录，区间包含张量名、源后端、目标后端和字节数，便于将 CUDA 同步调用对应到具体的跨后端输入复制。标记沿用 `trace::Scope`；复制、预取、同步及缓冲区生命周期沿用原代码。`Adapter.cmake` 为生成的 `ggml-base` 接入已有追踪实现。服务器编译、54 项 CPU 检查及两项覆盖生成器检查通过，记录保存于 `results/server5090/ol-sr-sync-audit-check/compile-and-cpu.log`。

   `35d8f46` 完成 3B、16K、相同 8 步 Decode 的 naive、+OL、+OL+SR 同步归因。每组覆盖 224 次层调用；两条优化路径均比 naive 多出 1120 次流同步，即每层 5 次。其中 Q 就绪标记的 GPU→CPU 复制从每层 4 次同步增为 6 次，`solid_early_selection_device` 的 4 字节 CPU→GPU 控制结果复制额外引入每层 3 次同步。索引、mask 和 attention 回执的复制同步次数三组一致。逐项归因、配置和原始 Nsight 保存于 `results/server5090/ol-sr-sync-audit-35d8f46.zx3r990i/`。

   `llama_adapter.cpp` 将设备 KV 整合节点的就绪依赖改为已有 GPU Q token，保留 Q 的设备内存生命周期。CPU 提前选块节点仍由模型接入层显式展开在 KV 子图之前；其标量结果省去回传 GPU。`prefetch_graph_test.cpp` 核对 GPU KV 节点引用原 Q token、无 CPU 控制值输入，并检查 CPU 选块节点在最终图中排于 KV 整合之前。服务器 54 项 CPU 检查与原生 CUDA 数值核验通过，记录为 `ol-sr-sync-audit-check/control-fix-compile-and-cpu.log`、`control-fix-cuda.log`；原生采集位于 `infllm-port-check-control-fix.4CVOCqOz/nsys/ol-control-fix.nsys-rep`。

   `0549556` 完成相同输入的三组 8 步同步归因复核。两条优化路径的 CPU 控制值回传区间消失，每组减少 672 次流同步，即每层 3 次；相对 naive 的额外流同步从每层 5 次降为 2 次。剩余差额全部位于 Q 就绪标记的 GPU→CPU 复制区间。其余共同索引、mask、attention 回执和非复制区间的同步次数保持一致。复核脚本严格检查同步差额与区间消失，原始采集、配置与结果位于 `results/server5090/ol-sr-sync-audit-0549556.zn__4omh/`。

11. **Attention 完成后的推理放行与预取提交并行**

   `ggml_prefetch.cpp` 将 attention 完成处理拆为读者与归档确认、后续预取和写回提交两部分。同步复用路径在现有 attention 完成回执确认历史上传依赖、本层当前 KV 已完成归档、设备读者已释放后，立即发布 `released_epoch` 并唤醒推理线程，再由协调线程执行剩余预取上传及写回提交。推理线程可继续提交设备概率更新和 FFN。普通重叠路径在已有 CPU attention 完成边界确认后，将同样的后续处理交给协调线程；naive 路径保持原处理顺序。

   下一次 Q 入口和请求结束沿用 `worker.join()`，在新一层正式选块及状态复用前检查并等待协调任务。上传源仍由完成票据持有；当前 KV 归档和 attention 读者释放继续先于推理放行。Nsight 增加 `CPU Wait Attention Release` 与 `CPU Schedule Next Prefetch` 两个阶段，分别记录推理等待当前层释放、协调线程提交后续工作的区间。服务器 54 项 CPU 检查及原生 CUDA 数值核验通过，记录位于 `results/server5090/attention-release-followup-check/`；原生采集为 `infllm-port-check-attention-release.tFfGXIc8/nsys/attention-release-followup.nsys-rep`。

12. **CUDA OL 协调线程的原生完成通知**

   `ggml_prefetch.cpp` 为 CUDA 的 OL 与 SR 路径共同创建已有的 attention 完成通知。OL 的协调线程由此在 attention 运行期间持续处理 I/O 完成回执，并在 attention 完成后释放设备读者和推进预取；原先 OL 缺少通知对象，`progress_after_attention` 会直接返回。当前 KV 独立归档完成票据、历史上传等待及 SR 的归档同步复用仍由各自调度模式决定，OL 继续保留独立同步。

   `cuda_device_input_test.cu` 在原有 OL 独立归档检查外，要求 16 次原生 attention 完成回执、零 CPU 边界替代，并继续逐值核对输出与参考结果。服务器 54 项 CPU 检查和原生 CUDA 检查通过，记录保存于 `results/server5090/ol-native-progress-check/`；原生采集为 `infllm-port-check-ol-native.3kgVa2bb/nsys/ol-native-progress.nsys-rep`。

13. **I/O 待发索引与关键完成回执优先处理**

   `io_worker.cpp` 为待发请求维护按原 `ReadDispatch::before` 规则及提交序号排序的索引。提交时直接取首项；内核队列暂满时按请求当前优先级重新入队。请求提升同步更新索引，同等优先级保持 FIFO。取消时立即从待发索引移除，用独立的取消 ID 列表交给 I/O 所有者处理；已进入内核的请求继续等待原始完成回执。请求身份表、队列容量、READ/WRITE 规则和排空回执沿用原实现。该索引省去每次提交前遍历全部活动及待发请求，取消处理也省去每轮全表扫描。

   `io_worker_test.cpp` 新增混合请求提升、较弱重复提升、重复取消、同优先级顺序及取消目标零写入的核验。`ggml_prefetch.cpp` 在后台推进循环中先处理 attention 完成和已到达的正式 Q 交接，再收取预测 I/O 完成结果，保留缓冲区读者及上传票据的原释放条件。服务器 54 项 CPU 检查和原生 CUDA 核验通过，记录位于 `results/server5090/io-ready-index-check/`；原生采集为 `infllm-port-check-priority-progress.50j5wyxn/nsys/priority-progress.nsys-rep`。

   优化依据来自 `4330d1c` 的独立三组 CPU 栈诊断：3B、16K、固定 32 步，I/O 线程的请求表迭代占 naive、OL、SR 运行样本的约 55.4%、55.5%、57.3%。采样按 Decode 时间窗与实际推理、协调和 I/O 线程 ID 过滤，分别保存栈顶和调用链计数。诊断使用自建容器的 PERFMON 能力及进程树 DWARF 采样；原始记录和分析源码位于 `results/server5090/ol-sr-cpu-stacks-retry-4330d1c.s7vpqyby/`。正常对照单独保存于 `ol-sr-fixed-input-b002582.t_p8x8cv/` 和 `ol-sr-release-4330d1c.fitisqx1/`，各含三模型九组、相同 127 步输入与标准 Nsight 采集。

   `51e2664` 的三模型九组对照位于 `results/server5090/ol-sr-priority-51e2664.52o3aepk/`。16K 输入、同模型固定相同的 127 个 Decode 输入，GPU 实时评分，每项一次，标准 Nsight、8 GiB 显存、16 GiB 主机内存及 Decode O_DIRECT。Naive／OL／OL+SR 的完整 Decode 分别为：3B 67.61／90.04／80.71 ms/步，8B 85.40／95.18／84.98 ms/步，Qwen 38.38／39.40／39.67 ms/步。三个配置的评分次数、候选块数和选中 token 数逐模型一致；九项均有物理读盘，记录及模型、输入哈希核对通过。该轮 3B 的 OL/SR 仍有退化。逐项表格、归一化图和分析源码保存在该目录的 `RESULTS.md`、`OL_SR_DATA.json`、`ol-sr-progress.png`、`report-source.py`。

14. **逐块调度的状态查询与关闭记录后的运行开销**

   `scheduler.hpp`、`scheduler.cpp` 增加只含运行状态、时间和优先级字段的 `TaskSnapshot`，`block_stage.cpp`、`ggml_prefetch.cpp` 在调度与完成处理中使用该接口，省去复制任务名称及依赖数组。完整任务记录仍用于显式记录查询。DAG 建立时用一份标记数组检查重复依赖，并预留任务、拓扑序和队列空间；拓扑次序、关键路径、最晚启动时间与优先级规则保持原样。

   `ScheduleTrace` 提供建立后固定的开启状态。关闭逐块记录时，`BlockStage` 使用简短任务名称，省去逐块拼接 head、block、version；DAG 不再进入关闭的记录器及其互斥锁。开启记录时保留完整名称、任务身份、依赖和事件。`scheduler_test.cpp` 对照轻量状态与完整记录的状态、时间、优先级及 GPU 计时；`block_stage_test.cpp` 对照记录开关两种情况的调度顺序和关键路径优先级，并检查开启后的块身份。服务器编译、54 项 CPU 检查及原生 CUDA 数值和生命周期核验通过，记录位于 `results/server5090/dag-runtime-check/`；原生采集为 `infllm-port-check-dag-runtime.bXyh4Z39/nsys/dag-runtime.nsys-rep`。

15. **当前 KV 回传与历史补读独立推进**

   `ggml_prefetch.cpp` 在 CUDA 同步复用路径的当前 KV 就绪处，先按层图的投影依赖启动当前行回传，再进入历史补读、上传提交的消费者等待。历史块仍由协调线程沿独立复制队列处理。当前行使用独立的页锁定缓冲，在调度器建立时分配；回传只操作归档状态，后续归档收取继续由 attention 完成回执确认。入口检查当前张量为连续 FP16、字节数等于一层当前 token 的全部 K/V。缓存加载阻塞仍以提交回传前的原 KV 消费者入口计时。

   `cuda_device_input_test.cu` 新增实际 CUDA 下载门控：暂缓历史读盘结果，等待本层 FP16 KV 的真实下载完成后才放行读取；核对 8 个连续 Decode 步、两层共 16 次下载、历史读取及 attention 数值。`CMakeLists.txt` 为该核验提供 GGML 后端接口头文件。旧版回传顺序在首层明确报出等待错误，退出码为 1；修复版通过并能正常排空。旧版仅在自己的构建容器内挂载单个源码文件，核验后恢复当前源码构建。服务器 54 项 CPU 检查通过，正反核验、构建日志和源码哈希位于 `results/server5090/archive-frontier-check/`；修复版原始采集为 `infllm-port-check-archive-restored.Vi36Z5oc/nsys/archive-restored.nsys-rep`。

16. **CUDA OL 与 SR 的当前行回传来源对齐**

   `ggml_prefetch.cpp` 将 CUDA OL 的当前行回传改为与 SR 相同的连续 FP16 投影，一次回传该层全部 KV 头，并在历史补读等待前提交。归档的数据来源与完成确认方式分别记录：OL 在计算队列记录独立归档事件并收取该事件；SR 继续由 attention 完成回执确认。CPU、SYCL 及旧的显存槽位归档入口保留原数据路径。层图的投影归档直接依赖 KV 投影，独立确认使用 `kv_projection_archive_complete`，区分槽位归档和共享 attention 确认。

   `cuda_device_input_test.cu` 将当前 KV 真实下载先于历史读取的门控覆盖到 OL、SR 两种模式，并保留独立／共享确认计数检查。`schedule_ablation.py` 按归档证明核对对应依赖，允许 OL 使用原生 attention 完成通知，继续拒绝 OL 使用 SR 的共享归档证明。`test_schedule_tools.py` 检查独立投影归档、错误共享证明及错误的当前行安装依赖。服务器 54 项 CPU 检查通过，记录位于 `results/server5090/archive-ol-align-check/compile-and-cpu.log`。

17. **同步复用写回的 attention 依赖**

   `ggml_prefetch.cpp` 的共享归档层图为 CPU→SSD 写回加入 attention 完成依赖，使图 11(c) 的同步复用约束进入 critical/LST 计算。正常写回继续在 attention 回执处理后派发。中断排空时，真实归档完成后直接提交并排空待写数据，保留该帧的中断状态；这条清理路径不记作成功完成 attention 或写回微任务。`schedule_ablation.py` 和 `test_schedule_tools.py` 核对该依赖，并拒绝缺少 attention 前驱的共享写回记录。上述依赖与工具检查包含在同目录的 54 项 CPU 检查中。

18. **固定块依赖的紧凑状态与预取优先级计算**

   `block_stage.hpp`、`block_stage.cpp` 为固定的并行 `READ→H2D→join` 依赖直接计算关键路径和最晚开始时间，使用连续数组保存读盘与上传状态。块身份通过排序索引查询，上传优先级预先排序，读盘完成时只更新就绪状态。完整通用 DAG 在开启详细调度记录时建立。`prefetch.cpp` 的预测阶段直接取得读盘和上传优先级，省去单独建立预测状态图。`io_worker.cpp` 用现有就绪索引和完成回执计数判断待提交请求与排空条件。

   `block_stage_test.cpp` 的 48 组对照覆盖不同块数、耗时、同分、乱序完成和分批上传，核对与通用 DAG 相同的关键路径、LST、读盘与上传顺序。服务器编译和 54 项 CPU 检查通过，记录位于 `results/server5090/flat-block-dispatch-check/`。同目录 CPU 调度测量的 128 块样例中，预测阶段中位耗时从 25.894 降至 0.633 微秒，正式阶段从 54.194 降至 16.076 微秒；每次动态分配分别从 528／817 次降至 1／139 次。测量对象为 CPU 调度代码，当前 CUDA 核验见本节第 19 项。

19. **静态 DAG 优先级与推理计时清理**

   `scheduler.hpp`、`scheduler.cpp` 将排序成本命名为 `cost_units`，推理层图每个微任务固定取 1。先按依赖求关键路径，再反向计算 LST；执行时从前驱已满足的任务中优先取关键路径任务，其次 I/O，各自取 LST 最小者。固定 1 是本次讨论确定的 ComputeLST 计算口径。`ggml_prefetch.cpp` 删除逐层和逐块实测耗时的滑动更新，`prefetch.hpp`、`prefetch.cpp`、`session.hpp`、`session.cpp` 删除预测耗时参数，正式块计划沿用固定排序单位。`async_reader.hpp` 的请求类别仅在关键路径与 LST 均相同时用于选择，I/O 所有者沿用该比较顺序。`block_stage.hpp`、`block_stage.cpp` 的紧凑状态去掉逐块时刻和设备耗时存储，仅保留依赖状态。

   `session.cpp`、`dense_offload.cpp`、`llama_adapter.cpp`、`kv_store.cpp`、`async_reader.cpp`、`io_worker.cpp`、`prefetch.cpp`、`device_cache.cpp` 删除评分、聚集、归档、每笔读写、读完到上传等待等计时及相应缓冲。对应头文件移除耗时字段和计时选项，写回回执用完成标志表示结果。`baseline.cpp` 移除这些分项毫秒输出，保留请求及 Prefill/Decode 的基准测量、I/O 字节、资源与完成计数。关闭详细诊断记录时，调度时刻入口返回 0；Nsight 阶段标记和原有完成通知继续工作。

   `ggml_prefetch.cpp` 删除投影、复制、归档和计算流等待的额外设备计时事件。`cuda/attention_events.cu` 的完成事件使用 `cudaEventDisableTiming`；`cuda_completion.cuh` 跳过空的开始事件。`attention_events.hpp`、`attention_events.cpp` 的回执只保存完成证明。`llama_adapter.hpp`、`llama_adapter.cpp`、`device_ops.hpp`、`device_ops.cuh`、`sycl_device_ops.hpp` 和 `generate_adapter.py` 移除投影计时绑定及执行钩子。SYCL 的 `attention_events.cpp`、`copy_queue.cpp`、`sycl_backend.hpp` 删除 profiling tag、复制计时与队列 profiling 开关，保留数据依赖事件。

   删除 `include/solid/device_timing.hpp`、`include/solid/profile.hpp`、`src/profile.cpp` 和专用的 `tests/profile_test.cpp`。`CMakeLists.txt` 移除内部 profiler 目标，`config.hpp`、`config.cpp` 移除对应配置。`experiments.py`、`layout_ablation.py`、`schedule_ablation.py`、`experiment_common.py` 更新配置生成与汇总；离线审计继续核对依赖和完成计数，取消与已删除的在线计时字段比较。`projection.hpp`、`projection.cpp` 和适配器移除融合初始化的内部计时字段。

   CUDA SR 在计算流提交历史上传等待后，登记历史与当前 KV 的依赖已建立，并将 attention 置为运行中；后续 attention 回执只完成本层计算、释放读者及归档。`llama_adapter.hpp`、`llama_adapter.cpp` 增加已初始化 CUDA 原生完成能力查询，`baseline.cpp` 用于旧 FlashAttention 观察器的启用判断。`ggml_prefetch.cpp` 保留 KV 消费入口的原有互斥保护，并通过 `Attention module` NVTX 区间表示统一入口到完成回执。

   `scheduler_test.cpp` 核对算法 1 的关键路径优先、I/O 优先、最小 LST、前驱就绪及实测时长不影响静态排序。`block_stage_test.cpp`、`io_worker_test.cpp` 检查固定块图和实际 I/O 队列顺序；`attention_events_test.cpp`、`native_completion_test.cpp`、`prefetch_graph_test.cpp`、`cuda_device_input_test.cu`、`gather_test.cpp` 保留完成协议和数值检查，去掉计时断言。`config_test.cpp`、`test_adapter_generator.py`、`test_layout_ablation.py`、`audit_schedule_graph.py` 核对配置、生成结果和离线审计。服务器 CUDA 编译、53 项 CPU 检查和 CUDA 连续图数值核验通过，记录在 `results/server5090/static-dag-profiling-cleanup/`；原始 CUDA 核验采集为 `infllm-port-check-static-dag.xJDxnQf8/nsys/static-dag-native.nsys-rep`。

20. **Naive 的整批通信边界**

   `prefetch.hpp`、`prefetch.cpp` 增加 `wait_reads()`，收齐当前批次全部预测读取后返回。`ggml_prefetch.cpp` 的 Naive 预取工作在原有协调线程执行，依次完成整批 SSD 读取、整批 H2D 提交与上传等待；CUDA 使用独立复制 backend，保留与模型 Q/KV 投影的粗粒度并行。同层、同位置的启动入口沿用已准备的预取，避免重复投递任务。

   `ggml_prefetch.hpp`、`llama_adapter.cpp` 增加 Naive 专用的预取完成入口与主机图节点。图沿用现有 query-token 算子建立阶段依赖，整批预取上传完成后才回传当前 FP16 KV。正式选块后的缺失 KV 继续通过整批 `resolve()` 读完，再交给设备工作区上传。

   Naive 的 `next_layer_prefetch` 前驱改为本层 attention 完成，下一层预取从完成回执入口启动。Naive 的 `buffered_ssd_store` 只依赖 `append_and_selection`（GPU→CPU Store/追加），不依赖 attention；OL 与 OL+SR 的 Store 仍依赖 attention 和当前 KV 追加，以对齐图 11(c) 中 attention 后与 Prefetch 并行写回的边界。当前 KV 进入每层写缓冲后，通过原有 `store_full_layer()` 提交满缓冲的异步写回，并收取真实写入完成回执。写缓冲仍按每层 32 KiB 合并。`schedule_ablation.py`、`test_schedule_tools.py` 对齐这两种 Store 依赖；`prefetch_test.cpp` 检查整批读完成边界，`prefetch_graph_test.cpp` 检查下一层读取启动位置、当前 KV 图依赖、连续解码输出与异步写入字节数。

   服务器独立构建目录 `build/naive-serial-check/` 完成 17 项 CPU 图、预取、生命周期及调度记录检查，InfLLM 三种调度的连续输出对照通过；10 项 Python 调度工具检查通过。三个修改的 C++ 文件使用现有 CUDA 配置单独编译通过，产物保存在 `build/naive-cuda-objects/`；检查日志位于 `results/server5090/naive-serial-fix/`。

21. **连续 DAG 的入度推进与完成回收**

   `scheduler.hpp`、`scheduler.cpp` 为节点维护未完成前驱数。前驱收到完成证明后，将每个后继的入度减一；处于待执行状态且入度为零的节点进入就绪集合。连续图随后删除该完成节点及其相邻边，释放任务名称、依赖数组和状态记录。节点编号继续递增，存储只保留在途任务。

   就绪集合按关键路径、I/O、最小 LST 排序。优先级按当前图的拓扑正向与反向遍历计算，仅在图发生变化且需要比较时刷新；构图校验与排序复用工作区。共享完成证明按拓扑顺序逐个放行微任务。失败节点保留失败状态，其后继继续等待。

   `ggml_prefetch.cpp` 为连续图开启完成即删除。新层通过 `next_id()` 分配编号；已完成的上一层 attention 和各层上一 token 归档不再保留前沿记录，也不再加入新任务的前驱。仍在执行的预测读取保留到下一层补读前沿的依赖边，完成时通过入度释放后继。局部层图保存本层完成状态供回调查询，随该层工作对象结束释放。

   `ggml_prefetch.cpp` 在提交设备选块前记录 Q 已就绪的观察时间，并将其传入本层入口；选块提交与 Q 前沿使用同一时间，构图不推迟 Q 的就绪记录。

   `scheduler_test.cpp` 检查前驱完成前后入度、共享完成证明、可选任务跳过、失败阻断及节点编号。每次删除完成节点后，与独立建立的剩余任务图核对关键路径、LST 和就绪排序。长解码检查累计追加 200,704 个任务，故意保留一笔未完成旧 I/O，同时在图中保留的节点峰值为 15，最后一笔 I/O 完成后图为空。

   `prefetch_failure_test.cpp` 为同步 CPU 计算补充事件记录回调，使当前 KV 归档事件与独立复制队列的延迟上传分别验证。该回调表示 CPU 计算已同步完成，延迟上传仍由复制事件或队列排空完成。

   服务器通过 4 项 CPU 核心检查和 16 项 CPU 模型图、同步复用及失败清理检查，CUDA runner 编译完成并更新服务器程序。检查日志保存在 `results/server5090/dag-retire-check/`。

22. **下一层 SSD 预取与本层 attention 重叠**

   `ggml_prefetch.cpp` 将图 11(c) 的两段预取分开处理：本层历史 KV 上传后，下一层的 SSD→CPU 预测读取可先执行；下一层 CPU→GPU 上传继续等待本层 attention 释放显存读者。同步复用路径先回收已完成的上传票据，仍在途的票据共用最后一笔上传的完成事件，随后释放 CPU 源缓冲。CPU 缓冲不再等到 attention 完成通知才回收，主机与显存工作区容量保持原配置。

   `prefetch_test.cpp` 增加两层共用工作缓冲的检查：旧上传未完成时禁止覆盖 CPU 源数据；上传完成后，下一层 SSD 读取能在本层 attention 未完成时启动；这时显存中的本层 KV 保持原值，下一层上传在 attention 完成后放行。

   `ggml_prefetch.cpp` 将主机端从 KV 入口到完成确认的范围改名为 `KV load + attention completion`，等待历史 KV 的范围命名为 `CPU Wait History KV`。当前 KV 回传的提交范围为 `GPU->CPU Store submit`，带层号和 token 位置；Nsight 根据范围内 CUDA 调用的关联号显示实际复制。`scheduler.cpp` 中跨线程等待归档证明的范围改名为 `KV archive completion`，独立于调度 JSON 开关，连续图不重复产生该范围。完成和中止均结束范围。`trace_test.cpp` 检查 JSON 关闭时的标记及中止清理。

   `scripts/schedule_ablation.py` 的离线核对保留 Naive 在 attention 完成后启动下一层预取的依赖，OL 与 OL+SR 允许下一层 SSD 读取提前执行；单层归档路径保留追加当前 KV 的依赖。`test_schedule_tools.py` 增加下一层 SSD 预取发生在本层 attention 期间的记录检查，同时修正写回前驱的样例。11 项 Python 检查、3 项 CPU 核心检查与 16 项模型图及记录检查通过，CUDA runner 编译通过。

   Qwen2.5-7B、16K 输入和 32 个输出 token 的 CUDA 短核验保存在 `results/server5090/next-layer-overlap-check/labels/`，使用 8 GiB 显存、16 GiB 主机内存、零 swap 和 `O_DIRECT`。Decode 请求读取 2,088,828,928 字节，容器块设备读取增量 2,088,861,696 字节。810 对能关联 CUDA 计算图的相邻层均观测到本层 attention 计算段与下一层 SSD 预取阶段重叠，重叠中位数 203.582 微秒。首个解码步另有 27 对采用非图执行，未计入这项计算图统计。token 16392 的第 22 层 GPU 计算段长 231.741 微秒，第 23 层 SSD 预取提前 269.612 微秒启动、在计算段结束后 472.903 微秒完成。GPU 时间取自 CUPTI 计算图活动，SSD 阶段取自主机请求批次的提交与回执；原始采集和逐层核对数据分别为 `nsys/short-sync-reuse.nsys-rep`、`overlap-proof.json`。

23. **Prefetch 尾部持续上传**

   `device_cache.cpp` 的 `finish_prefetch()` 先上传已经就绪的预测块，再像正式 Load 一样，收取当前可用的 SSD 回执后继续上传。读盘过程中不先等待已有 H2D，也不再等所有预测读完成才提交尾部；最后统一收取上传完成回执，保留完整 Prefetch 结束后才进入正式 Load 的边界。默认路径继续按原有就绪批次合并相邻块，逐块对照开关仍在每块读完后提交上传。

   `ggml_prefetch.cpp` 的 OL/SR 正式选块入口改用该收尾函数。Naive 的整批串行路径、DAG 依赖、显存槽位读者、完整预测集合与正式选择均保持原样。`prefetch_test.cpp` 检查分离／交织布局、已有就绪块／后续就绪块、批量／逐块上传：第一个完整块在后续 SSD 读取之前提交 H2D，读盘期间不阻塞等待该上传，返回前完整预测集合全部上传完成，KV 内容逐块一致。

   本地 Windows 预取回归及服务器 8 项预取、共享缓冲与 OL/SR 模型图检查通过。GPU 时序验证采用独立 16K 短 Nsight 采集，吞吐另在关闭 profiler、NVTX 和逐块日志的运行中测量。

   Qwen2.5-7B、16K、512 输出的修复前后各一次无 profiler 对照，Decode 为 29.79／31.95 token/s，生成 token 与 30,165,434,368 字节的解码 KV 读取量一致。短 Nsight 各取相同的 572 个层样本，H2D 最后一笔活动相对 SSD 批次回执的滞后中位数从 73.51 降到 21.95 微秒，均值从 74.10 降到 41.12 微秒。预测上传总量均为 1,199,570,944 字节；因为更早交付就绪批次，实际 H2D 笔数从 12,052 增至 14,682，相邻块合并规则本身未变。SSD 批次回执含主机处理时间，不能视为 NAND 硬件完成时刻。原始对照保存在 `results/server5090/prefetch-tail-check-1796036309/`。

## 五、论文系统的工程接入

对应论文 §7。

1. **llama.cpp 模型图接入**

   `generate_adapter.py` 在启用自定义 attention 的模型图中，为每层新增的聚集、相对 RoPE 视图、两分支 attention 和概率回执预留额外的主机节点元数据，按每层 128 个对象加全图 128 个对象计入上游容量估算，并检查整数范围。该容量同时用于构图上下文与图节点上限。固定上游的原版路径沿用原容量估算。

   服务器完成该覆盖生成后的 CUDA 编译、54 项 CPU 检查及两项生成器检查。编译记录位于 `results/server5090/llama-graph-capacity-check/`。首次 Llama-3.1-8B 构图中，原元数据池在需要 997,072 字节、可用 996,704 字节时退出；该次日志与 Nsight 保存在 `results/server5090/figure16-cuda-llama-7b18b73.pzwmonZt/`。

   已在固定上游接入 Llama/Qwen2 单序列的自定义 KV、attention、选择和预取。模型输出投影、残差、FFN 及量化矩阵乘法继续使用上游实现。构建目录生成适配图与设备后端文件。连续单 token decode 接入上游计算图复用：各层保持固定 bank、mask 和节点，输入阶段更新位置并启动预取；复用检查覆盖逐层连续位置、单序列与容量边界。prefill 切换到 decode 时重新构图。

   [llama_adapter.hpp](../include/solid/llama_adapter.hpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[generate_adapter.py](../scripts/generate_adapter.py)、[Adapter.cmake](../cmake/Adapter.cmake)。

2. **liburing 与独立线程**

   已实现 READ/WRITE、CQE、完成通知、请求提升、取消排空及提交深度控制。I/O 所有者与协调线程持久化，支持有界队列、错误传播和物理核心预留。

   [async_reader.cpp](../src/async_reader.cpp)、[io_worker.cpp](../src/io_worker.cpp)、[scheduler.cpp](../src/scheduler.cpp)、[thread_affinity.cpp](../src/thread_affinity.cpp)。

3. **每层聚合写**

   已实现默认 32 KiB 每层写缓冲、dirty 数据转发、异步 WRITE 打包区和提交版本更新。源数据持有至全部原 WRITE 完成。

   [kv_store.cpp](../src/kv_store.cpp)、[prefetch.cpp](../src/prefetch.cpp)。

4. **长输入 Prefill**

   密集路径按一段历史行读入有界 tile，分离布局分别读 K、V，交织布局中相邻且无填充的物理行一次读取。当前批直接使用设备侧 K/V。CUDA 大批次使用 cuBLAS 批量矩阵乘法及跨 tile FP32 在线 softmax，纯卸载配置采用 512 token 微批和 1024 token 历史 tile。

   Offload＋Sparse 和 SolidAttention 共用 InfLLM 稀疏预填充。每组长度上限取 `min(512, local)`，同时受模型微批剩余长度和 attention 工作区容量限制；跨越稀疏预算边界时先结束当前组。SolidAttention 默认 1K/2K/至少 4K 输入分别采用 96/224/480-token 分组上限，保留 25%／1K 总预算。solidattention 分支的 SSD Offload＋Sparse 基线默认只受 2560-token（2.5K）总上限约束：预算为 min(请求容量, 2560)，请求容量包含后续生成的 KV；未达到该上限时保留全量上下文。初始/近期/历史的预算划分及 32-token 检索块沿用原实现。超出预算后按组内 Q 的均值检索一次历史 KV 块。预算内的起始前缀使用全量因果 attention。每组读取并上传一次历史工作集，组内各 token 共用初始位置和检索结果，各自应用因果掩码和滑动近期窗口。CUDA softmax 屏蔽已滑出窗口的临时位置，每个 token 可见的 KV 数按总预算限制。 [attention.hpp](../include/solid/attention.hpp)、[attention.cpp](../src/attention.cpp)、[session.cpp](../src/session.cpp)、[tiled_prefill.hpp](../include/solid/tiled_prefill.hpp)、[tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[ranker_test.cpp](../tests/ranker_test.cpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)。

   CUDA attention、Q 均值、CPU 参考及设备代表更新入口均检查组长约束。设备环形缓冲按 `local + 分组上限 + block_tokens` 分配，代表回执工作区按分组上限估算本次最多完成的块数。`llama_adapter.cpp` 用相同上限创建 CUDA attention 工作区。`session.hpp`、`session.cpp` 记录实际组长上限、总组数和进入稀疏阶段的组数；`baseline.cpp` 将其写入 `prefill_group_token_limit`、`prefill_groups`、`prefill_rank_groups`。CPU 回归用均匀 attention 独立核对分组边界变化后的输出及检索组数。

   cuBLAS 分别对可能参与历史 attention 的行和近期窗口的行计算 QK，CUDA 依据每个 token 的因果和窗口位置做联合 softmax 与 V 累积。GPU 上按 key 和 query head 汇总本组近期分数。设备代表模式在 GPU 环形缓冲中追加 Key、累加分数并生成代表，CPU 记录追加位置和已发布块的元数据。CPU 代表模式接收近期分数并累加，发布离开近期窗口的代表块。

   设备代表模式的 Prefill 直接使用设备 K/V 和分数，主机归档 KV 写入按层写缓冲后，省去当前检索组的额外 KV 副本及逐 token 提取 Key。设备 Key 的有限值检查由 GPU 代表更新完成，归档前检查主机 KV 的有限值。CPU Query、均值和 Key 临时数组按实际计算路径分配。`attention.hpp`、`attention.cpp`、`session.cpp` 接入此路径；`cuda_prefill_test.cpp` 对照 CPU 参考，检查多组 Prefill 转单 token Decode 后的代表位置和发布边界。

   CUDA 设备选块路径直接从模型图接收设备 Q，均值向量在 GPU 生成后交给设备评分器，attention 输出直接写入下一层可用的设备缓冲。新 K/V 就地参与 attention，并回传一次 FP16 副本供 SSD 写入。工作集上传仅拷贝历史行。统计分别记录设备 Q/KV 数量、SSD 归档字节和近期分数回传字节。`scatter_sparse_output` 检查 V 累积结果。`baseline.cpp` 的 `EvaluationBridge` 支持采集首个多 token 批次的前两层投影和 attention 输出。

   [tiled_prefill.cu](../src/cuda/tiled_prefill.cu)、[tiled_prefill.hpp](../include/solid/tiled_prefill.hpp)、[tiled_prefill.cpp](../src/sycl/tiled_prefill.cpp)、[session.cpp](../src/session.cpp)、[session.hpp](../include/solid/session.hpp)、[attention.cpp](../src/attention.cpp)、[attention.hpp](../include/solid/attention.hpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[config.cpp](../src/config.cpp)、[baseline.cpp](../src/baseline.cpp)、[experiments.py](../scripts/experiments.py)、[experiment_common.py](../scripts/experiment_common.py)、[test_experiments.py](../tests/test_experiments.py)、[ranker_test.cpp](../tests/ranker_test.cpp)、[cuda_prefill_test.cpp](../tests/cuda_prefill_test.cpp)。

   CUDA 稀疏预填充的分数工作区支持最多 64 Mi 个分数元素，容纳 512-token 检索组的历史块与滑动窗口并集。密集预填充沿用原工作区上限。

   `baseline.cpp` 的可选 attention 张量诊断增加 InfLLM Decode 捕获，`SOLID_DIAGNOSTIC_PHASE` 区分 Prefill 和 Decode。Decode 在 PV 节点完成时记录每层 Q、旋转后 K、V、mask、联合概率及输出，连同类型、形状和 stride 保存；捕获使用同步调度保护被读取的 KV bank。8K 单步诊断用拆开的 K/V 投影对照两条稀疏路径：前 26 层 Q 逐值相同，实际有效 KV 集合相同，attention 输出最大差异约为 5.96×10⁻⁷。后两层的 Q 和当前 KV 随后产生差异。原始 8 步短核验中，两条稀疏路径生成 token 相同，896 条选块记录有 348 条不同，logits 最大绝对差为 2.216；这些数据与逐层诊断分别保存。

5. **Offload 全量 Decode**

   `dense_offload.cpp` 用一份对齐的主机缓冲和一份显存缓冲逐层交换分离的 FP16 K/V。解码输入就绪时启动第 0 层读取，当前层 FlashAttention 完成时启动下一层读取。`kv_store.cpp` 一批提交该层各头的连续 K/V 读请求，直接读对齐区间并从待写缓冲补齐尚未落盘的行。

   `llama_adapter.cpp` 将历史上传与当前 K/V 回传拆成两个图节点。Q 留在计算设备，K/V 投影完成后上传整层历史、回传本步 K/V，再用 GGML `SET_ROWS` 填入当前行，由 llama.cpp 的 FlashAttention 计算。当前层写缓冲达到容量时，后台线程在 attention 执行期间提交写回。`session.cpp` 管理历史读取与归档，`baseline.cpp` 记录读取和上传量，等待耗时从 Nsight 提取。`gather_test.cpp` 检查两个连续解码步的输出，`uring_test.cpp` 核对批读后的 K/V 和待写尾部。

6. **运行与结果记录**

   `llama_adapter.cpp` 的 `SparseBaselineLookahead` 在解码输入就绪时准备首层初始和近期窗口，在当前层 attention 回执后准备下一层同类窗口。读取线程在 SSD 读取完成后立即提交固定窗口上传，等待这批上传完成后归还主机源缓冲；GGML 固定窗口消费节点收取该后台任务。CUDA 上传使用同一设备上的独立 GGML backend，队列命名为 `sparse.kv.H2D`，与模型计算队列分开。后台线程通过既有队列接口选择正确的 CUDA 设备；上传出错及工作区销毁时排空复制队列。

   所有层共用一份显存工作缓冲，每次切换层或解码步时重新从 SSD 读取所需的历史 KV。正式选块后再批量补读、上传剩余历史 KV。本步 K/V 直接取自回传的投影结果，已满的写缓冲在选块期间后台落盘。GGML 按逻辑位置聚集分离的 K、V 并计算原有 InfLLM attention。解码回归检查连续两步均读取历史 KV，并与参考 attention 对照。 [llama_adapter.hpp](../include/solid/llama_adapter.hpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[gather_test.cpp](../tests/gather_test.cpp)。

   `kv_store.hpp`、`kv_store.cpp` 的分离 KV 区间批读按队列深度提交 `io_uring`，从待写缓冲补齐尚未落盘的行。`session.hpp`、`session.cpp` 提供读取入口，`llama_adapter.hpp` 将预取及缓存绑定到解码节点，`baseline.cpp` 记录上传、命中和淘汰计数。`gather_test.cpp` 对照连续解码两步的输出和读请求计数。

   Offload 和 Offload＋Sparse 同步读入 ggml 的目标缓冲区，纯卸载取当前层完整历史，稀疏卸载取相邻选中行组成的区间。两者分别填充每个 query head 的有效 mask。SolidAttention 的交织、推测性预取及 SSD 调度由对应模块执行。[session.hpp](../include/solid/session.hpp)、[session.cpp](../src/session.cpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[gather_test.cpp](../tests/gather_test.cpp)。

   SSD 三组支持在解码开始前启用 Linux `O_DIRECT` 读取，预填充结束后先提交现有 KV 数据。对齐的请求直接写入目标缓冲区，未对齐的请求扩展到文件系统要求的边界，并在同步读取或异步回执后复制有效区间。异步取消保留临时缓冲直到原始请求完成。结果记录并核对 I/O 模式。 [kv_store.hpp](../include/solid/kv_store.hpp)、[kv_store.cpp](../src/kv_store.cpp)、[prefetch.hpp](../include/solid/prefetch.hpp)、[prefetch.cpp](../src/prefetch.cpp)、[session.hpp](../include/solid/session.hpp)、[session.cpp](../src/session.cpp)、[llama_adapter.hpp](../include/solid/llama_adapter.hpp)、[llama_adapter.cpp](../src/llama_adapter.cpp)、[config.hpp](../include/solid/config.hpp)、[config.cpp](../src/config.cpp)、[baseline.cpp](../src/baseline.cpp)、[experiments.py](../scripts/experiments.py)、[experiment_common.py](../scripts/experiment_common.py)、[uring_test.cpp](../tests/uring_test.cpp)。

   CUDA 对照配置启用解码 `O_DIRECT`，cgroup 主机内存上限 16 GiB、swap 上限为零。批量运行器确认当前环境有单个 MPS 服务，为 CUDA 客户端设置 8 GiB 分配上限并记录实际传给 runner 的环境值。内存结果分列 KV 工作区、按层写缓冲以及 cgroup 文件缓存采样峰值。[cuda-paper.json](../configs/experiments/cuda-paper.json)、[experiment_runtime.py](../scripts/experiment_runtime.py)、[experiments.py](../scripts/experiments.py)、[run_baseline.py](../scripts/run_baseline.py)。

   已写模型和源码哈希、配置检查、固定 token/选择回放、运行监控、数值输出和分项内存/I/O 统计。可通过 `SOLID_DIAGNOSTIC_ATTENTION` 在同步路径和 naive 预取路径导出首个 decode 的逐层 Q、K、V、mask 和 attention 输出，同时记录类型、形状、步幅和所在缓冲；导出发生在完成观察器释放缓存之前，入口限制调度模式以保留导出期间的缓存读者。已写实验矩阵、准确率接口、结果核查及绘图工具。

   [baseline.cpp](../src/baseline.cpp)、[config.cpp](../src/config.cpp)、[run_baseline.py](../scripts/run_baseline.py)、[experiments.py](../scripts/experiments.py)、[accuracy.py](../scripts/accuracy.py)、[plot_experiments.py](../scripts/plot_experiments.py)。

7. **Nsight 论文阶段标记**

   `trace.hpp`、`trace.cpp` 接入 NVIDIA NVTX v3.3.0，运行时由 `SOLID_NVTX_TRACE=1` 开启。`third_party/nvtx` 保存官方头文件、许可和来源校验值，`CMakeLists.txt`、`Adapter.cmake` 接入构建。统一放在 `Stages` 分组，外层仅记录 Prefill 和逐步 Decode；层内记录 Q 投影、KV 投影、评分选块、完整 Attention、SSD→CPU 预取与补读、CPU→GPU 预取与装入、GPU→CPU 当前 KV 回传、CPU→SSD 写回。标签保留层号和适用的 token 位置。

   `generate_adapter.py`、`trace.cpp` 在模型计算入口只标记 Q 投影、合并的 K/V 投影或融合 KV 投影，将 InfLLM 的 QK、softmax、PV 合为一个 Attention 区间。`llama_adapter.cpp` 为该区间边界和融合 KV 张量设置层号名称。`block_ranker.cu` 每次检索记录一个评分选块阶段，`session.cpp` 每层 Prefill attention 记录一个阶段。`baseline.cpp` 记录整体 Prefill 和逐步 Decode。逐算子、逐函数、逐块的 NVTX 条均已移除；`scheduler.cpp` 仅保留当前层 KV 回传的跨线程阶段。

   `prefetch.hpp`、`prefetch.cpp` 将同层、同用途的异步 SSD 请求绑定到一个共享批次标记。预取和正式补读分别记录，从第一笔请求接受提交开始，到最后一笔回执及规划持有者释放时结束；取消中的原请求继续持有标记至回执。异步写回从实际提交开始，到该层写批次完成时结束。`device_cache.hpp`、`device_cache.cpp` 将同层、同用途的并发上传票据合为一个阶段，按预取和正式装入区分，最后一个票据收割后结束。标记持有者仅保存追踪元数据。

   `dense_offload.cpp`、`llama_adapter.cpp` 分别记录两条基线的整层或固定窗口预取，以及正式选中 KV 的补读、上传。`kv_store.cpp` 在写缓冲有数据且实际执行同步写回时记录 Store。三组保留原有 32 KiB 每层聚合写规则，缓冲攒满和请求结束排空时产生实际写盘阶段。

   CPU 线程职责名为 `sa.infer`、`sa.coordinator`、`sa.ssd-io`、`off.ssd-read`、`sp.window-io`；后者执行稀疏基线固定窗口的 SSD 读取与上传。`sa.infer` 只用于实际推理进程，配置检查和构建信息查询保留原进程名。Python 调度与监控分别为 `sa.matrix`、`sa.monitor`，GGML 持久 CPU worker 按编号命名。CUDA stream 保留模型计算、KV 上传、评分与代表更新、Prefill attention 的职责名。对应实现位于 `scheduler.hpp`、`scheduler.cpp`、`llama_adapter.hpp`、`llama_adapter.cpp`、`ggml_prefetch.cpp`、`io_worker.cpp`、`process_lifetime.py`、`experiments.py`、`run_baseline.py`、`tiled_prefill.cu`。

   `scripts/solid-nsys.sh` 开启 CUDA、NVTX、系统库调用与 CUDA Graph 节点采集。`scripts/profile_matrix.sh` 为每个任务生成独立 `.nsys-rep` 和 `INDEX.tsv`，记录方法、输入长度、模型、任务 ID、配置文件；续跑按执行清单跳过已有任务，并核对采集对应任务已完成。`run_baseline.py` 在运行清单记录标记开关。CPU 阶段条记录主机观察到的区间，GPU kernel 和 memory 行记录实际计算与传输。

   `tests/trace_test.cpp` 检查线程职责名、完整 Attention 的合并、批次标记共享、跨线程结束及上下文释放。`tests/test_adapter_generator.py` 检查生成结果可重复、上游源码保持原样，以及 FlashAttention 和 InfLLM 两个完成通知入口。

8. **文件职责与主要函数注释**

   为 `include/solid/`、`src/`、`scripts/`、`tests/`、`cmake/`、构建入口及 OpenCompass 配置入口共 144 个文件补充中文文件说明；为 153 处主要函数和类型补充职责注释。重点说明基线路径、稀疏评分、Prefill 分组、SSD 读取、H2D 上传、当前 KV 归档、等待位置、槽位占用与完成回执。共增加 297 行注释，与添加前的文件逐行核对，全部差异为注释插入；35 个 Python 文件的语法树一致。

   `src/scheduler.cpp` 的全部 30 个函数均补充中文用途说明，包括辅助函数、日志记录、DAG 状态推进、统计和工作线程。构图部分说明拓扑顺序、关键路径与 LST 的计算；就绪排序、共享完成证明和中间进度等待分别说明各自作用。该次补充共 40 行注释，逐行核对执行代码保持一致。

## 2026-12-01：缩短历史 KV 上传到 attention 的提交空档

- 下一层 SSD 预取的 CPU 规划移到已有 worker，和当前层计算图提交并行；不改变当前/下一层的槽位占用、Load 读完再上传（main）及选块后接管（optm）规则。
- CUDA Solid 的近期/历史索引由设备算子生成，复用已上传 mask 的 marker 尾部。两条基线继续使用原来的索引入口。算子按 KV 头并行处理槽位，保留原来的历史 rank、近期顺序与 padding 规则。
- 16K Qwen、第14层、24个解码步的独立 Nsight 短采集：Load H2D 最后一笔完成到 attention 图第一个 kernel 的中位数，main 252.575→101.518 μs，optm 244.736→83.679 μs。所看 token 的后续辅助 H2D 从4笔188416字节降为1笔143360字节。
- 两分支各53项 CPU/调度回归检查通过，CUDA 索引数值及短解码检查通过；各33个生成 token 与各自修复前一致。没有重跑正式1K–128K吞吐扫描，不据短采集推算TPS收益。
- 剩余空档仍包括 CPU mask/槽位准备、一次 mask 上传和计算图提交，尚未全部隐藏。证据：results/server5090/load-attention-fix-1796124858/GAP-VERIFICATION.json。
