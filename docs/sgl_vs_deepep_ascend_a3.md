# SGL 与 DeepEP-Ascend 的 910C 适配对比

## 结论

**跨节点优先看 [EP16 的 profiler 分析与 EP16 至 EP128 复测](a3_window_benchmark.md)。** `window` 后端直接用 SGL 的源索引和计数构造 `EPHandle`，按需生成 HCCL 回退计划。四个规模的普通 Dispatch 均值比上一轮窗口实现低 18.3% 至 33.5%，仍比同轮 SGL 高 7.9% 至 24.5%。下文第 7 节保留 HCCL 行重排优化前的数据。

**[八卡与历史扩展性对照](a3_sgl_benchmark.md)覆盖 7 档 token 数、均匀与倾斜路由、EP8 至 EP128。** EP8、16,384 token/rank、对齐 128 的均匀路由下，SHMEM 普通 Dispatch 的均值为 **13.485 ms**，SGL 为 **13.350 ms**。两轮 200 样本的 P95 先后相差 −0.083 和 +0.095 ms，接近持平。直接加权 Combine 的均值比 SGL 低 **19.3%**，延迟归约时低 **4.2%**。

本仓复用了 SGL 的分核计数、前缀归约、搬运时写入元数据和按 top-k 槽顺序执行 FP32 乘加。SHMEM 仍保留自己的窗口协议、接收布局、`EPHandle` 和显式缓存重放。第 4 至 11 节按优化过程保留历史数据，便于追溯每次改动。[接收阶段分析](#5-普通-dispatch-接收阶段同节点复测) · [按轮就绪与收发重叠](#11-16384-tokenrank-的-按轮就绪与收发重叠)

对照对象是 `sgl-kernel-npu` 固定提交 `fb399e86` 的 **A3 默认 Normal 分支**，以及本仓 `c6f1477` 加当前工作区的 **A3 SHMEM 和 HCCL 实现**。256/4096 token/rank 的八卡复测用于分析接收与长尾，16,384 token/rank 的复测用于观察 EP 扩展。下文涉及 Low Latency 和量化时，分别注明源码支持或已有验证范围。[SGL 源码快照](https://github.com/sgl-project/sgl-kernel-npu/tree/fb399e86f378e6fce52ad4f548f6ac925c705c0a) · [本仓迁移与实测记录](sgl_kernel_npu_910c_migration.md) · [大容量 BF16 对照](#7-readme-大容量规格复测)

## 1. 普通 Dispatch 的数据怎么走

Dispatch 把每条 `token → expert` 路由送到对应专家。一条路由最后对应一个专家行。两边这一步的最大区别，是先把数据放在哪一端的通信窗口，以及接收后还要生成什么。

```mermaid
flowchart LR
    subgraph SGL["SGL 默认 Normal"]
        direction LR
        SL["设备计算布局和多轮偏移"] --> SW["发送端写本地 HCCL 窗口"]
        SW --> SR["接收端等就绪后读取对端窗口"]
        SR --> SO["写出专家行和源路由三元组"]
    end
    subgraph A3["本仓 A3 SHMEM"]
        direction LR
        AL["设备计数、HCCL 交换、生成搬运计划"] --> AW["发送端直写远端 SHMEM 专家槽"]
        AW --> AR["按轮或整批等待全组写入完成"]
        AR --> AO["生成 EPHandle 槽表并复制独立输出"]
    end
```

| 环节 | SGL 默认 Normal | 本仓 A3 SHMEM | 差异的影响 |
| --- | --- | --- | --- |
| 路由计数和槽位 | `DispatchLayout` 生成各核专家计数、逐 rank 的 token 统计和专家内位置。`NotifyDispatch` 通过 HCCL 窗口交换计数并计算各轮收发位置 | 已复用分核计数与稳定前缀。HCCL `all_gather` 交换专家计数，设备据此计算对齐槽位和 MTE 搬运条目 | 两边都把头部读回 Host 用于分配输出。本仓还用全组计数判定是否超出 SHMEM 工作区 |
| 激活搬运 | 在搬运核里从原始激活取行，与 `(源 rank, 源 token, top-k 槽)` 一起写入发送端窗口。接收端跨卡读取，再写出专家输出 | 激活连续且行宽符合对齐时，MTE 核直接取原始 BF16 行。发送端向远端最终专家槽发起 put，另传包含全局 token、top-k 槽、FP32 权重位模式的记录 | 两边都有窗口暂存和输出写回。SGL 将远端读取与输出落槽合在接收循环，本仓的远端写入完成点与输出生成分开 |
| 接收布局 | 按专家连续写有效行，每行输出一条源路由三元组，供 Combine 使用 | 输出按专家展开，可按专家填充对齐。将记录组装成每个源 token 的 top-k 槽表、最后一个有效槽的 `master_idx` 和逐 rank 前缀。常见无填充形状由设备核生成槽表，并让其他 AIV 同时复制输出 | 同一 token 命中本 rank 的多个专家时，两边都保留多条专家行。本仓的 `EPHandle` 还需要去重后的 token 视图，供现有调用方按 token 查找这些行 |
| 同步 | 写入窗口后发布状态，接收核等待相关状态。多轮时会切换轮次状态 | 16,384 的指定无填充配置按轮同步并重叠 DMA 与下一轮发送，其他路径在整批 post-barrier 后读取。流内前置模式开启、对齐为 1 且重算布局时，接收区清理排在计数交换前，可省掉单独的 pre-barrier | 对齐填充和缓存重放仍需保护工作区。SGL 的就绪标志与 HCCL 窗口地址、清理和轮次协议绑定 |

本仓 **HCCL 基线** 是第三条数据路径。它按目标 rank 打包，通过 AlltoAllV 分别交换路由元数据、激活和可选权重，接收后再把有效行放入按专家对齐的布局。SHMEM 设备布局超出核的形状上界时会改用 Host 计算布局。所需展开行超过对称区容量时，整组回退到 HCCL。这两类回退的通信成本不同。[SGL 布局](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/dispatch_layout.h#L149-L225) · [SGL 通知核](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/notify_dispatch.h#L113-L149) · [SGL 接收写出流程](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L689-L787) · [本仓 SHMEM 布局与接收](../deep_ep/buffers/ep_a3_fused.py#L264) · [本仓 HCCL 布局](../deep_ep/buffers/ep_a3.py#L364)

## 2. Combine 已对齐的计算和仍不同的同步

两边都把专家输出送回原 token 的 top-k 槽。在 SGL 中，发送核写完一条路由后发布其状态，接收核等当前 token 的有效槽到齐，再在同一个算子内归约。本仓通过 SHMEM 把结果写入源 rank 的对称区，经全组 post-barrier 确认可见后再启动归约。直接归约可以在当前 stream 读取工作区。延迟归约需要保留独立快照，因为下一次通信可能在当前回调执行前复用这块内存。[SGL Combine 写入与等待](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_combine_normal.h#L236-L368) · [本仓 Combine 与快照](../deep_ep/buffers/ep_a3_fused.py#L577)

| 调用方式 | 权重从哪来 | 如何归约 |
| --- | --- | --- |
| SGL 默认 Normal | 从 Dispatch handle 取原始 FP32 路由权重 | 按原始 top-k 槽跳过无效专家，FP32 乘加，最后转回 BF16 |
| 本仓 `combine(..., routing_weights=...)` | 显式传入原始 `[本 rank token 数, top_k]` 的 FP32 权重，专家输出应尚未乘 gate | 原生核复用上述 FP32 乘加顺序。HCCL 回退以及带 bias 或要求 FP32 输出的调用由 PyTorch 实现对应计算 |
| 本仓原有 `combine(...)` | 调用方可预先给专家输出乘权重。`topk_weights` 用于单独回传专家侧 FP32 数据 | 先按拥有专家的 rank 分组，再按槽累加，保留原有 BF16 中间舍入规则 |

在 256 token/rank 下，用含负值和 BF16 无法精确表示的 FP32 gate、按槽变化的专家输出对拍，SGL、SHMEM 和 HCCL 的八个 rank 的 BF16 输出逐位一致。调用方迁移时应检查 gate 乘法放在哪一步。直接对已经乘过 gate 的专家输出再指定 `routing_weights`，会重复加权。[SGL 从 handle 取权重](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L376-L402) · [A3 加权归约核](../deep_ep/include/deep_ep/impls/a3/weighted_reduce.hpp) · [本仓数值回归](../tests/ep/test_ep_a3.py)

## 3. 调用方会遇到的其他差异

| 接入点 | SGL 默认 Normal | 本仓 A3 | 迁移时的检查 |
| --- | --- | --- | --- |
| 切换路由和复用 handle | 默认 Normal 的 Dispatch 收到已有 handle 会抛错。SGL 的布局调用还更新 Buffer 内的发送位置，Dispatch 更新 `real_max_bs`，Combine 会读取它 | 显式 Cached Dispatch 从当前 Buffer 的 handle 复用位置，允许替换激活和权重。可选隐式缓存依据路由张量身份、版本和全组命中结果 | 按 SGL 的顺序配对布局、Dispatch 和 Combine。多个不同形状的在途 handle 需要单独验证。本仓重放时遵守原 handle 的路由和容量约束 |
| 输出、计数和专家对齐 | 默认窗口分支按实际有效行输出，零接收时激活会分配占位行。`MOE_EXPERT_TOKEN_NUMS_TYPE` 可以返回逐专家计数或前缀和。该分支虽然接收 `expert_alignment`，实际分配和算子参数按有效行数处理 | 返回按专家展开的行、对齐后的计数和实际计数。需要填充时保留专家段中的空行 | 换后端时按计数确定有效行并核对 grouped GEMM 的对齐约定。固定 SGL 分支分配了 `recv_topk_idx` 和 `recv_topk_weights`，但实际 Dispatch 核只写激活、scale 和路由三元组，校验路由来源应读取 handle 中的三元组 |
| Stream 与事件 | 固定提交的 Python `EventOverlap.current_stream_wait()` 是空方法。默认 Normal 在当前流提交算子，设备窗口管理依赖算子协议 | `EventOverlap` 连接设备事件，支持等待后再触发延迟归约。跨流等待与工作区复用由事件、张量寿命及设备同步共同保护 | 使用事件语义的调用方需验证真实的完成点。同时覆盖先发两次 Combine 再等待、不同流、空路由和不等 token 数 |
| 构建与覆盖范围 | Python 通过 Host 扩展加载自定义 OPP。A3 默认策略有 BF16、INT8 和 Low Latency，亦有独立的 DispatchFFNCombine 融合入口 | SHMEM 用 DeepJIT 启动 Ascend C 核并加载 SHMEM 库。A3 适配覆盖 BF16 Normal 及现有训练通信接口。SHMEM 用于单节点，HCCL 用于跨节点并承担容量回退 | INT8、Low Latency、融合 FFN 或 Graph 需要各自的验收数据。跨节点对照使用 BF16 Normal，见[大容量复测](#7-readme-大容量规格复测) |

[SGL Normal 分发与 handle](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L162-L243) · [SGL 输出分配与计数](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L318-L432) · [SGL Combine 的 `real_max_bs`](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L570-L624) · [SGL EventOverlap](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/utils.py#L14-L39) · [本仓 EventOverlap](../deep_ep/utils/event.py) · [本仓后端与跨节点验证](deepep_ascend_910c_port_report.md)

## 4. 性能差异和证据

本节保留加权 Combine 移植完成时的同节点 BF16 八卡结果。普通 Dispatch 的后续优化和更新的数据见下一节。两轮均为 hidden 7168、均匀 top-6、256 专家、对齐 1。每组预热 10 次、采样 30 次，每次取八个 rank 中最慢者。表中时间为均值 / P95，单位为 ms，越低越好。普通 SHMEM Dispatch 关闭隐式路由缓存。加权 Combine 从未加权的专家输出开始，包含回传和 FP32 乘加。[benchmark 脚本](../scripts/a3_port/bench_sgl_comparison.py) · [详细结果与复现](sgl_kernel_npu_910c_migration.md#复用-sgl-的-bf16-combine-加权归约)

| 项目 | 256 · SGL | 256 · SHMEM | 4096 · SGL | 4096 · SHMEM |
| --- | ---: | ---: | ---: | ---: |
| 普通 Dispatch | 1.738 / 3.466 | 1.904 / 2.025 | 4.094 / 4.484 | 5.330 / 5.740 |
| Cached Dispatch | 不适用 | 0.949 / 1.473 | 不适用 | 4.280 / 7.495 |
| 加权 Combine，直接归约 | 0.529 / 0.579 | **0.429 / 0.463** | 4.307 / 4.439 | **3.253 / 3.299** |
| 加权 Combine，延迟归约 | 未测同等语义 | 0.619 / 0.543 | 未测同等语义 | 3.806 / 3.828 |

- **普通 Dispatch 的稳定差距主要看 4096。** SHMEM 的均值延迟多约 1.24 ms，有效带宽为 66.11 GB/s，SGL 为 86.06 GB/s。256 时，SHMEM 均值高 9.5%，本轮 P95 反而较低。两种形状的尾延迟需要与各自的中位数和样本一起解读。
- **接收路径比单独提速搬运核更值得先测。** 4096 的 SHMEM 分段 profile 中，布局约 0.993 ms、搬运核约 2.685 ms、接收槽表与输出处理约 1.298 ms。此前 SGL 的 `CamMoeDispatchNormal` 约 2.974 ms，已经包含窗口等待和接收写出。SGL 的这一份 Dispatch profile 与本仓最终的 profile 来自不同节点、不同轮次。可以用来定位候选阶段，精确归因仍需同节点并按两边相同的计时边界重采。
- **Combine 的收益主要来自归约融合。** 256 的 SHMEM profile 显示，优化前 Python 权重准备约 187 µs，分组和排序的调用区间约 366 µs。优化后两段消失，归约核从 50.4 µs 降到 18.7 µs，搬运核维持约 160 µs。正式计时的直接归约在两个形状都领先。256 的延迟归约在一次复测中有一个 4.478 ms 样本，均值被抬高，P95 和中位数仍低于同轮 SGL 的直接归约。跨流延迟归约应按自己的完成语义验收。

此处带宽是每 rank 的逻辑 BF16 字节数除以平均延迟。正向和回传的计时都包含 API 规定的相关工作，因此这组数字适合比较通信阶段的端到端效率。Cached Dispatch 复用已有布局，计时起点与普通 Dispatch 不同。整层 MoE 还包括专家计算、路由准备和调度，需另行测量。[普通 Dispatch 分段数据](sgl_kernel_npu_910c_migration.md#复用-sgl-的前缀归约和搬运内元数据) · [Combine 分段数据](sgl_kernel_npu_910c_migration.md#256-tokenrank-的分段-profile)

## 5. 普通 Dispatch 接收阶段同节点复测

2026-12-18 在同一台空闲八卡 910C（`kcs-pcnlcbi-s-mmfsk`）和 `hyper-parallel-cann9.1-env` 容器上，串行采集 SGL 和本仓。形状为 4096 token/rank、BF16、hidden 7168、top-6、256 专家、对齐 1，普通 Dispatch 关闭隐式缓存。每次 profile 预热 5 次、采集 8 次，每个样本选端到端最慢的 rank，再对该 rank 的阶段时间取中位数。正式 benchmark 另行采集，计时不带 profiler。

| 接收相关环节 | SGL 默认 Normal | 本仓 SHMEM 修改前 |
| --- | --- | --- |
| 槽表或路由记录 | 由窗口核按专家行写出源路由三元组 | 单独启动槽表核约 0.657 ms。设备核结束后，Host 拼接各源 rank 的槽表约 0.324 ms |
| 计数读回 | `NotifyDispatch` 结束后，接收头的 D2H 调用约 0.035 ms | 接收核结束到状态读回返回还需约 0.084 ms。读回调用的总时间约 3.167 ms，包含在同一条流上等待发送、barrier 和接收核 |
| 输出复制 | 在 `CamMoeDispatchNormal` 的接收循环里，从远端窗口直接读取并写出 expert 行与路由记录。整核约 2.957 ms，同时含发送和等待 | 单独用 TensorMove 复制输出约 0.578 ms。正式路径在同一接收核中并行生成槽表和复制输出，整核约 0.726 ms |
| 带采集的端到端 Dispatch | 4.608 ms | 5.832 ms |

单独测槽表和输出复制时，诊断配置把原来并行的工作拆成两个核。这两个时间不能相加当作正式路径的耗时。SGL 的公开时间线只能看到整个 `CamMoeDispatchNormal`，它也不构造 `EPHandle` 的去重槽表，因此表中没有把 SGL 的整核时间当成单独的拷贝耗时。[SGL 接收循环](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L689-L787)

本仓采用 SGL `DispatchLayout` 的做法，在发送端按目的 rank 统计去重后的 token 数，并随专家计数一起通过 HCCL 交换。接收端由此前缀得出每段槽表的写入区间。EP8 及更小的组在配置容量达到 2048 token/rank 时，将每个源 rank 的槽表工作再按连续 token 分成两段。设备直接按原顺序写紧凑的 `EPHandle`，第二次读回只校验实际接收状态。BF16 输出仍来自独立分配，复制阶段按 SGL 的接收队列方式用双缓冲重叠读写。显式 Cached Dispatch 继续复用已有布局和搬运计划，并允许更换激活和权重。[设备计数和接收核](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp) · [SHMEM Dispatch 和 Cached Dispatch](../deep_ep/buffers/ep_a3_fused.py)

| 本仓 4096 token/rank 的 profile | 接收设备核 | 核结束后的状态读回 | Host 槽表拼接 | post-barrier 后到返回 | 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 修改前 | 0.726 | 0.084 | 0.324 | 1.963 | 5.832 |
| 紧凑槽表＋双缓冲 | 0.767 | 0.072 | — | 1.509 | 5.347 |
| 紧凑槽表＋双缓冲＋按 token 分两段 | **0.576** | **0.065** | — | **1.295** | **5.093** |

表中单位为 ms。最终版将接收尾段的 profile 中位数从 1.963 降至 1.295 ms，缩短约 **34%**。搬运 kernel 约为 2.659–2.692 ms。双缓冲单独对复制阶段的收益无法从混合核时间中拆出，当前数据确认的是去掉 Host 拼接和分段后的整体收益。

正式八卡对照每组预热 10 次、采样 30 次。延迟为均值 / 中位数 / P95，单位为 ms，有效带宽为每 rank 的 BF16 逻辑字节数除以平均延迟，单位为 GB/s。表中区分普通 Dispatch 和复用布局的 Cached Dispatch。

| Token/rank | 路径 | 普通 Dispatch | Dispatch GB/s | Cached Dispatch | 含权重直接 Combine |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | SGL Normal | 1.277 / 1.271 / 1.383 | 17.25 | 不适用 | 0.815 / 0.556 / 3.598 |
| 256 | A3 SHMEM，修改前 | 2.799 / 1.706 / 10.305 | 7.87 | 0.881 / 0.874 / 0.943 | 0.622 / 0.431 / 0.639 |
| 256 | A3 SHMEM，修改后 | **1.577 / 1.534 / 1.759** | **13.96** | 1.747 / 0.917 / 7.646 | 0.469 / 0.467 / 0.544 |
| 4096 | SGL Normal | 4.365 / 4.028 / 6.520 | 80.72 | 不适用 | 4.355 / 4.365 / 4.517 |
| 4096 | A3 SHMEM，修改前 | 6.142 / 4.981 / 13.511 | 57.36 | 3.957 / 3.876 / 4.066 | 3.262 / 3.242 / 3.301 |
| 4096 | A3 SHMEM，修改后 | **5.747 / 4.642 / 14.645** | **61.30** | 3.846 / 3.835 / 4.017 | 3.302 / 3.226 / 3.724 |

普通 Dispatch 中位数在 256 和 4096 token/rank 分别下降 **10.1%** 和 **6.8%**，仍比同轮 SGL 高 **20.7%** 和 **15.2%**。4096 的 P95 在这轮从 13.511 升至 14.645 ms。256 的 Cached Dispatch 中位数仅多 0.043 ms，但尾部样本抬高了均值。中位数改善和尾部波动需要分别看待。

4096 在同一节点再各采 30 次，SGL 的均值 / 中位数 / P95 为 **4.983 / 4.039 / 12.878 ms**，SHMEM 修改前为 **5.294 / 5.014 / 8.286 ms**，修改后为 **4.857 / 4.542 / 7.121 ms**。第二轮中位数下降 **9.4%**，修改后仍比 SGL 高 **12.5%**。两轮都保留长尾样本，P95 变化方向不同。

验证覆盖了设备与 Host 布局对拍、`EPHandle` 槽表和 rank 前缀、固定容量下的填充、显式缓存重放换输入及权重、对齐 1/128、不等 token 数和容量回退。4096 的对齐 1 另测了倾斜路由，最大 rank 的有效路由数达到平均的 **2.72 倍**。也用不同的 AIV 上限验证了同组内的计数交换和输出一致性。所有正式结果均先检查节点空闲，运行中采样进程，结束后再核对空闲状态。[回归断言](../tests/ep/test_ep_a3.py) · [八卡同口径脚本](../scripts/a3_port/bench_sgl_comparison.py)

## 6. 4096 token/rank 的 P95 长尾与发送重叠

在同一台空闲八卡 910C（`kcs-pcnlcbi-s-mmfsk`）上重新采集，使用 `hyper-parallel-cann9.1-env` 容器和 CANN 9.1.0。配置为 BF16、4096 token/rank、hidden 7168、top-6、256 专家、对齐 1，普通 Dispatch 关闭隐式缓存。SGL、修改前 SHMEM、修改后 SHMEM 各预热 12 次并采集 40 个 profiler 样本。另采 32 个修改前 SHMEM 拆分样本，分别测槽表核和 BF16 输出复制。每次选端到端最慢的 rank 查看阶段时间，同时记录该样本八个 rank 的集合通信时长和到达时间差。表中为 P50 / P95，单位 ms，各行不能相加。

| 量测项 | SHMEM 修改前 | SHMEM 修改后 | 说明 |
| --- | ---: | ---: | --- |
| HCCL 计数交换设备核 | 0.121 / 0.234 | 0.091 / 0.385 | 同一样本中先取八个 rank 的最大时长，修改前后分别为 0.180 / 0.291 和 0.236 / 0.442 |
| 计数核结束到发送核开始 | 0.570 / 0.721 | 0.387 / 0.534 | 包含生成槽位和发送描述符、头部传输以及内核入队的间隔 |
| SHMEM 后置 stream barrier | 0.129 / 0.256 | 0.089 / 0.356 | 先取八个 rank 的最大时长，修改前后分别为 0.226 / 0.365 和 0.323 / 0.550，包含等待较晚的发送端 |
| 正常路径接收核 | 0.578 / 0.599 | 0.577 / 0.594 | 同一核内并行生成索引和复制 BF16 输出 |
| 单独 BF16 输出复制 | 0.578 / 0.581 | — | 来自修改前拆分诊断。槽表核为 0.386 / 0.386，两段顺序执行 |

修改前最慢的 SHMEM profile 样本耗时 **10.865 ms**，八个 rank 到达计数交换的时间跨度为 **3.363 ms**，最长 HCCL 核 **3.374 ms**，最长后置 barrier **1.732 ms**，关键 rank 的接收核约 **0.573 ms**。SGL 的 `NotifyDispatch` 为 **0.357 / 1.940 ms**，融合搬运核为 **3.013 / 3.080 ms**。SGL 最慢的样本中，八个 rank 到达通知核的时间跨度达到 **11.053 ms**，融合搬运核仍为 **3.112 ms**。计数交换时长包含等待晚到的 rank。独立复制样本的 P50 和 P95 只差约 **0.003 ms**。

普通 Dispatch 使用设备侧布局、专家对齐为 1、数据行按 32 字节对齐并启用 stream 前置同步时，可以进入新的发送流水。计数继续经 HCCL 交换。头部异步复制到可复用的固定页 Host 内存，然后在同一设备流上排入 SHMEM 发送和后置 barrier。发送核直接读取设备上的计划条数和全组容量判定。Host 等到头部就绪即可分配最终输出，接收核沿用 SGL 式双缓冲。超出容量时，所有 rank 跳过 SHMEM put，完成统一同步后回退到 HCCL。`EPHandle` 继续保存同样的槽表和发送计划，供显式 Cached Dispatch 重放。[发送顺序和容量回退](../deep_ep/buffers/ep_a3_fused.py) · [设备端计划检查](../deep_ep/include/deep_ep/impls/a3/shmem_plan.hpp)

```mermaid
flowchart LR
    C["HCCL 计数交换"] --> P["设备生成发送计划"]
    P --> H["复制头部并记录事件"]
    H --> S["SHMEM 发送"] --> B["后置 stream barrier"]
    H --> A["Host 读取头部并分配输出"]
    B --> R["接收核填槽表和输出"]
    A --> R
```

计数核结束到发送核启动的 P50 和 P95 分别缩短 **0.183 ms** 和 **0.187 ms**。最终版最慢的 profile 样本耗时 **11.854 ms**，关键 rank 的计数核、后置 barrier 和接收核分别耗时 **0.018、0.008 和 0.577 ms**。接收核结束后到 Dispatch 返回仍有 **7.512 ms**，时间线中接收状态读回的 Host 范围内有一次 **8.374 ms** 的 `aclrtSynchronizeStream`，它在接收核启动前就已开始等待。另一个长尾样本则有 **1.796 ms** 的计数核到达时间差和最长 **0.773 ms** 的 barrier。Profiler 能定位空档所在的调用范围，现有采样无法进一步量化运行时、Host 调度和测量扰动各自的影响。

### 八卡 BF16 复测

正式测试关闭 profiler，4096 档每组预热 15 次、采集 100 次，256 档为 10 次预热、30 次采样。每次先用组 barrier 对齐，并在计时前清空设备队列。计时从调用入口到设备执行完成，再从八个 rank 取最大值。有效带宽用平均延迟计算，分子为每个 rank 的 `token × top-k × hidden × 2` 字节，包含本地路由和跨 rank 路由。P95 取排序后第 `ceil(0.95 × 样本数)` 个值，保留长尾样本。每轮开始和结束均检查八卡空闲，运行中轮询进程占用。[同口径 benchmark 脚本](../scripts/a3_port/bench_sgl_comparison.py)

**4096 token/rank 普通 Dispatch。** 区间是各轮统计量的最小值和最大值。延迟越低越好，有效带宽越高越好。

| 后端或实现 | 轮数 | 均值（ms） | P50（ms） | P95（ms） | 有效带宽（GB/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGL Normal | 3 | 4.140–4.407 | 4.002–4.134 | 4.578–5.441 | 79.95–85.11 |
| A3 SHMEM，修改前 | 4 | 4.753–5.211 | 4.630–4.754 | 4.906–7.160 | 67.61–74.12 |
| A3 SHMEM，发送流水与固定页头部复用试验 | 2 | 4.620–4.686 | 4.454–4.484 | 4.879–5.224 | 75.18–76.26 |
| A3 SHMEM，发送流水与逐次分配固定页头部试验 | 3 | 4.850–4.961 | 4.478–4.653 | 6.732–7.934 | 71.02–72.64 |
| A3 SHMEM，最终版本 | 2 | 4.766–4.806 | 4.495–4.534 | 5.504–5.814 | 73.30–73.93 |
| A3 HCCL AlltoAllV | 1 | 24.722 | 24.160 | 27.657 | 14.25 |

最终两轮的 P50 都低于修改前四轮，P95 落在修改前的波动范围内，两轮仍高于 SGL。本次采用复用固定页头部的实现，正式数据保留各轮结果。A3 HCCL 行测的是走 AlltoAllV 搬运完整 payload 的后端。上方 profiler 表中的 HCCL 计数交换是 SHMEM 路径里的控制阶段。

**Cached Dispatch 与加权 Combine。** Cached Dispatch 用同一 `EPHandle` 重放。SGL 的 Normal 接口不支持这项重放。加权 Combine 从未加权的专家输出开始，包含通信与权重归约。表中为 P50 / P95（ms），以及按均值换算的有效带宽（GB/s）。4096 的 SHMEM 取最终版本首轮，SGL 取最后一轮。256 取各自本次的正式复测。

| token/rank | 后端 | 普通 Dispatch P50 / P95（ms） | Cached Dispatch P50 / P95；GB/s | 加权 Combine P50 / P95；GB/s |
| ---: | --- | ---: | ---: | ---: |
| 256 | SGL Normal | 1.229 / 1.297 | — | 0.489 / 5.618；25.97 |
| 256 | A3 SHMEM | 1.609 / 1.670 | 0.911 / 1.592；20.74 | 0.486 / 0.537；40.91 |
| 4096 | SGL Normal | 4.134 / 5.441 | — | 4.379 / 4.538；79.70 |
| 4096 | A3 SHMEM | 4.495 / 5.814 | 3.810 / 4.142；90.27 | 3.789 / 3.987；92.29 |
| 4096 | A3 HCCL AlltoAllV | 24.160 / 27.657 | 15.547 / 15.652；22.62 | 20.936 / 21.015；16.81 |

正式测试前已通过八卡 payload、路由、专家计数、权重和结果对拍。补测含空 rank 的全组容量溢出，验证 HCCL 回退、回退 handle 的缓存重放，以及同一 buffer 上下一轮恢复 SHMEM。子组测试覆盖了 `EPHandle` 槽表、跨流等待、输出生命周期及非连续输入。[回归断言](../tests/ep/test_ep_a3.py)

## 7. README 大容量规格复测

双方统一使用 **16,384 个有效 token/rank**、容量 16,384、hidden 7168、top-6、256 专家、专家对齐 128、无 bias。每轮预热 10 次、正式采样 50 次。路由在各专家间均匀分配，每个专家实际收到的行数是 128 的倍数，所以该工作负载无需填充。SGL Normal 使用 4 轮、每轮 4096 token，并启用长序列 Combine。本仓普通 Dispatch 关闭隐式路由缓存，显式 Cached Dispatch 另计。

本轮以接收优化后的工作区为准，在同一超节点内的空闲 910C 上复测，使用 CANN 9.1.0、PyTorch 和 torch_npu 2.14。每节点 8 个 rank，每个 EP 档的 SGL 与本仓 HCCL 使用相同节点，EP128 共 16 台，在原测试组全部空闲后启动。两台节点使用相同 CANN 镜像启动临时容器。SHMEM 覆盖单节点 EP8，使用该 910C 的 48 个 AIV。测速前在每个 rank 对拍路由、专家计数、逐元素 BF16 payload 和 Combine 输出，本仓额外对拍显式缓存重放。每次启动前后检查设备空闲，运行时采样设备进程。

910C 统一以 BF16 做 Dispatch 和 Combine。每次正式采样前清零 8 GB 设备缓冲区以冲刷缓存，再对齐各 rank。延迟从调用入口计到设备执行完成，含布局、通信同步、输出与归约。有效带宽分子是每 rank **1,409,286,144 字节**的 BF16 专家路由数据，计入本地路由，不计权重、索引与填充。下表的全 rank 区间先按各 rank 自己的 50 次平均延迟换算，再取最小和最大值，越高越好。它表示逻辑业务吞吐。

[README 的 950DT 数据](../README.md#performance)采用 FP8 Dispatch、BF16 Combine、外部 Clos 网络，以及包含 issue 和 drain 的通信阶段计时。其 benchmark 按每个目标 rank 去重后的 token 计字节，排除最终 epilogue。SGL Normal 把接收搬运和输出写回放在同一个设备核内，本节采用完整调用作为双方一致的计时边界。950DT 的表继续采用原始口径，两个表之间的比值无法用作硬件带宽比。[950DT 计时和计字节实现](../tests/ep/test_ep.py)

### 全 rank 逻辑带宽

Dispatch 为普通 Dispatch。Combine 使用未加权的 BF16 专家输出，计入回传和 FP32 加权归约。表中单位为 GB/s，越高越好。

| EP 规模 | SGL Dispatch | SGL Combine | 本仓 HCCL Dispatch | 本仓 HCCL Combine |
| --- | ---: | ---: | ---: | ---: |
| EP8 | 103.31–103.60 | 94.47–95.34 | 14.71–14.73 | 16.74–16.77 |
| EP16 | 88.97–89.94 | 79.05–79.29 | 13.83–13.88 | 16.06–16.12 |
| EP32 | 83.38–83.62 | 77.48–77.84 | 13.80–13.83 | 16.31–16.35 |
| EP64 | 52.76–53.00 | 50.37–50.95 | 13.53–13.58 | 16.21–16.26 |
| EP128 | 32.09–32.20 | 34.19–34.73 | 13.19–13.24 | 16.14–16.23 |

### 端到端延迟

每个样本先取该次最慢 rank 的延迟，再对 50 个样本计算均值和 P95。表中为均值 / P95，单位 ms，越低越好。

| EP 规模 | SGL Dispatch | SGL Combine | 本仓 HCCL Dispatch | 本仓 HCCL Combine |
| --- | ---: | ---: | ---: | ---: |
| EP8 | 13.679 / 14.969 | 14.983 / 15.322 | 95.842 / 97.437 | 84.239 / 84.296 |
| EP16 | 15.940 / 16.799 | 17.860 / 17.973 | 101.971 / 103.199 | 87.842 / 87.921 |
| EP32 | 16.933 / 17.348 | 18.249 / 18.663 | 102.265 / 105.454 | 86.513 / 86.562 |
| EP64 | 26.890 / 28.479 | 28.043 / 28.810 | 104.329 / 108.110 | 87.094 / 87.619 |
| EP128 | 44.323 / 48.022 | 41.554 / 43.313 | 106.965 / 109.905 | 87.416 / 87.997 |

EP128 上，SGL 普通 Dispatch 和加权 Combine 的平均延迟分别为本仓 HCCL 的 **41.4%** 和 **47.5%**。SGL 的 EP128 平均延迟约为其 EP8 的 **3.24 倍**和 **2.77 倍**。

### EP8 SHMEM

本表与上方 EP8 SGL 和 HCCL 在同一台八卡节点上采集。按最慢 rank 换算的有效带宽使用本节端到端均值，与各 rank 单独换算后取范围是两种统计口径。

| SHMEM 操作 | 全 rank 区间（GB/s） | 均值 / P95（ms） | 按最慢 rank 换算（GB/s） |
| --- | ---: | ---: | ---: |
| 普通 Dispatch | 92.99–94.17 | 15.357 / 17.212 | 91.77 |
| Cached Dispatch | 100.96–101.52 | 13.974 / 14.098 | 100.85 |
| 加权 Combine，延迟归约 | 98.18–98.41 | 14.371 / 14.617 | 98.06 |
| 加权 Combine，立即归约 | 116.49–116.79 | 12.150 / 12.526 | 115.99 |

本轮采用第 8 节的接收优化。与同机 SGL 相比，本仓 SHMEM 普通 Dispatch 的平均延迟高 **12.3%**，加权 Combine 的延迟归约版本平均延迟低 **4.1%**。Cached Dispatch 使用原 `EPHandle` 显式重放，单独计时。[接收优化与分段数据](#8-16384-tokenrank-的-ep8-接收优化)

### 复现

在包含所选后端的独立 Python 环境中运行。下例为单节点 EP8。跨节点把 `--standalone` 换成相同的 `--nnodes`、`--master-addr`、`--master-port` 和逐节点的 `--node-rank`，使用节点间可达的 HCCL 初始化网卡。

```bash
export OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0 EP_AVOID_RECORD_STREAM=1
export HCCL_BUFFSIZE=3500 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180

# SGL Normal 的 16,384-token 长序列配置。
export DEEPEP_NORMAL_LONG_SEQ_ROUND=4 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1

# backend 也可设为 hccl。EP8 可以在本仓环境运行 shmem。
backend=sgl
torchrun --standalone --nproc-per-node=8 scripts/a3_port/bench_sgl_comparison.py \
  --backend "$backend" --tokens 16384 --expert-alignment 128 \
  --warmups 10 --samples 50 --flush-l2
```

本仓 SHMEM 还需已构建的 A3 扩展及匹配的 SHMEM 库，测试使用 4 GiB 对称堆、`DEEP_EP_A3_LOCAL_EXPERTS=32`、`DEEP_EP_A3_EXPERT_ALIGNMENT=128` 和 `DEEP_EP_A3_STREAM_BARRIER=1`、`DEEP_EP_A3_STREAM_PRE_BARRIER=1`。[SHMEM 安装与容量配置](deepep_ascend_910c_port_report.md#shmem-容量与运行约束)

## 8. 16,384 token/rank 的 EP8 接收优化

沿用第 7 节的 BF16、hidden 7168、top-6、256 专家、专家对齐 128、无 bias 和均匀路由。所有采集均在同一台空闲八卡 910C（`kcs-pcnlcbi-s-mmfsk`）的 `hyper-parallel-cann9.1-env` 容器内进行。SGL 使用 `fb399e86` 的 Normal 默认实现，配置为 4 轮 × 4096 token。本仓关闭隐式路由缓存。每组用 `torch_npu.profiler` Level1 采集 CPU 和 NPU 时间线，预热 10 次并采样 25 次，采样前清零 8 GB 设备缓冲。表中按每次端到端最慢的 rank 计算 P50 / P95。阶段百分位统计各自独立。

### Profiler 分段

| 阶段 | SGL Normal（ms） | SHMEM 修改前（ms） | SHMEM 接收优化后（ms） |
| --- | ---: | ---: | ---: |
| 路由布局 | 0.197 / 0.198 | 0.361 / 0.362 | 0.358 / 0.363 |
| SGL 通知 / SHMEM HCCL 计数交换 | 0.386 / 4.029 | 0.136 / 0.451 | 0.096 / 0.242 |
| SHMEM 前置 stream barrier | — | 0.162 / 0.293 | 0.124 / 0.225 |
| SHMEM 发送核 | — | 10.866 / 10.990 | 10.885 / 11.123 |
| SHMEM 后置 stream barrier | — | 0.112 / 0.379 | 0.121 / 0.294 |
| SHMEM 槽表及输出准备 | — | 3.579 / 3.852 | 并入融合接收 |
| SHMEM 单独 BF16 输出复制 | — | 2.259 / 2.269 | 并入融合接收 |
| SHMEM 融合接收 | — | — | 2.362 / 2.372 |
| SGL 搬运、等待和输出写回融合核 | 12.701 / 12.894 | — | — |

SHMEM 路由布局包含计数、专家偏移与发送计划三个设备核，SGL 在 `DispatchLayout` 后通过 `NotifyDispatch` 交换计数并准备搬运位置。SHMEM 修改前，从后置 barrier 结束到输出复制启动的中位间隔为 **3.579 ms**，包含槽表构建和内核间隔，其中通用 scatter 算子本身约 **1.553 ms**。随后还要复制约 1.409 GB 的 BF16 输出，复制的中位耗时为 **2.259 ms**。SGL 在同一轮内向窗口写入 payload、发布并等待就绪状态，再按预计算的专家位置写回输出。常规时间线把这一段呈现为单个 `CamMoeDispatchNormal`，复制包含在其 **12.701 ms** 的中位时长内。[SGL Normal 设备循环](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L768-L786)

本仓沿用 SGL 的做法，将收到的路由记录按源 rank 和 token 范围分段，在设备上直接构建 `EPHandle` 槽表，同时用独立的 AIV 双缓冲复制 BF16 输出。16,384 × 6 的槽位拆成三个 token 段，每段的槽表放在 UB 内。设备端仍按对齐后的专家偏移读取，填充槽的 BF16 payload 和权重保持为零。已验证显式 Cached Dispatch 可用原 handle 换输入和权重重放。输出仍拥有独立存储，后续通信可继续复用对称窗口。[A3 接收路径](../deep_ep/buffers/ep_a3_fused.py) · [Ascend C 接收核](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp)

另采 20 个 SHMEM 拆分样本，只在接收核执行槽表生成，并单独执行 BF16 复制。槽表核的 P50 / P95 为 **1.167 / 1.169 ms**，输出复制为 **2.259 / 2.264 ms**，融合时两项在同一设备核内并行完成。SGL 另用内置的 `dispatch_wait_recv_cost_stats` 采样 25 次，每次取八个 rank 和各 peer 的最大累计等待，上报的 P50 / P95 为 **1.246 / 1.476 ms**。这个指标累加各轮的就绪状态等待，开启诊断也会改变轮询，无法从融合核的时长直接扣减。SGL 核内单独的输出复制在公开时间线中没有独立事件。[SGL 等待计数实现](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L583-L621)

### 八卡同口径复测

关闭 profiler，按第 7 节脚本预热 10 次并采样 50 次。延迟按每次最慢 rank 汇总，带宽按其均值换算。延迟越低越好，带宽越高越好。下表保留各轮 P95，以便观察轮间波动。

| 实现 | 普通 Dispatch 均值 / P50 / P95（ms） | 普通 Dispatch（GB/s） | Cached Dispatch 均值 / P95（ms） | 加权 Combine 均值 / P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| SGL Normal | 14.008 / 13.759 / 15.340 | 100.61 | — | 15.054 / 15.420 |
| SHMEM 修改前 | 17.994 / 17.816 / 18.741 | 78.32 | 14.138 / 15.643 | 14.387 / 14.582 |
| SHMEM 接收优化，首轮 | 15.073 / 14.923 / 15.780 | 93.50 | 13.995 / 14.260 | 14.365 / 14.428 |
| SHMEM 接收优化，复跑 | 15.075 / 14.895 / 16.013 | 93.48 | 13.920 / 14.082 | 14.463 / 15.194 |
| SHMEM 最终工作区 | 15.183 / 14.951 / 16.638 | 92.82 | 14.013 / 14.185 | 14.384 / 14.600 |

三轮接收优化的普通 Dispatch 均值下降 **15.6%–16.2%**，P95 下降 **11.2%–15.8%**。最终工作区的平均延迟仍比本次 SGL 高 **8.4%**。发送侧还试验了将同一 put 的多行读入合并为一次同步，八卡对拍通过，普通 Dispatch 均值为 **15.359 ms**，因此最终沿用原发送方式。

测速前对拍了完整形状，以及一张卡无发送 token、其余卡 token 数不同、部分路由屏蔽且出现实际填充的八卡场景。对拍检查了 payload、权重、槽表、专家计数、固定容量 handle、缓存重放和加权 Combine。子组回归和 4096 token/rank、对齐 128 的补测也通过。[八卡对照脚本](../scripts/a3_port/bench_sgl_comparison.py) · [A3 子组回归](../tests/ep/test_ep_a3.py)

## 9. 16,384 token/rank 的 EP8 发送核与 P95

本轮在同一台空闲八卡 910C（`kcs-pcnlcbi-s-mmfsk`）的 `hyper-parallel-cann9.1-env` 容器内运行。双方使用 16,384 个有效 token/rank、hidden 7168、top-6、256 专家、专家对齐 128、BF16 和无 bias。均匀路由下，每个专家接收 3072 行，正好是 128 的整数倍。SGL 使用 `fb399e86`，配置为 4 轮 × 4096 token。本仓关闭普通 Dispatch 的隐式路由缓存。另用非均匀路由覆盖实际填充。

### 常态慢在发送，长尾还要看计数交换和调用返回

用 `torch_npu.profiler` Level1 采集 CPU 和 NPU 时间线。每组预热 10 次并采样 50 次，每次采样前清零 8 GB NPU 缓冲。表中按每次端到端最慢的 rank 计算 P50 / P95，单位为 ms，越低越好。各阶段的百分位独立计算。

| 阶段 | SGL Normal | SHMEM 修改前 | SHMEM 提前发送 |
| --- | ---: | ---: | ---: |
| 普通 Dispatch 端到端 | 13.674 / 14.677 | 15.276 / 16.424 | 14.833 / 16.987 |
| 设备布局 | 0.196 / 0.199 | 0.355 / 0.358 | 0.362 / 0.363 |
| SGL 通知或 SHMEM HCCL 计数交换 | 0.322 / 0.860 | 0.174 / 0.459 | 0.159 / 1.888 |
| 计数交换结束至发送核启动 | — | 0.793 / 0.937 | 0.271 / 0.373 |
| 前置 stream barrier | — | 0.209 / 0.323 | 已省去 |
| SHMEM 发送核 | — | 10.839 / 11.098 | 10.813 / 11.051 |
| 后置 stream barrier | — | 0.201 / 0.359 | 0.261 / 0.468 |
| 接收融合核（槽表和 BF16 输出复制） | — | 2.364 / 2.373 | 2.374 / 2.389 |
| 接收融合核结束至调用返回 | — | 0.570 / 1.479 | 0.558 / 0.636 |
| SGL 融合核（发送、等就绪、输出写回） | 12.301 / 12.478 | — | — |

前置 barrier 已包含在“计数交换结束至发送核启动”的间隔内。SGL 在每轮内准备路由数据、搬运 payload、发布并等待就绪状态，然后写回输出。时间线只能看到融合核总时长。[SGL 设备侧搬运循环](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L768-L786)

SHMEM 发送核占常态耗时的大头，修改前 P95 比 P50 仅高 **0.259 ms**。计数交换在较慢样本中会等待晚到的 rank，接收后的返回时间也有明显波动。例如，修改前一次 Dispatch 用时 **20.430 ms**，发送核用时 **10.755 ms**，接收核结束后仍过了 **5.754 ms** 才返回。时间线的 `Free` 来自 Overlap Analysis，表示设备空闲时段。改后一次 Dispatch 用时 **16.987 ms**，各 rank 到达计数交换的跨度为 **2.041 ms**，发送核用时 **10.771 ms**。首次 profiler 样本还出现了百毫秒级分配开销，保留在 50 个样本内。下面的正式 benchmark 单独关闭 profiler。

另用临时核内计数采集 20 次，取每个 rank 最慢的 AIV。两个 payload 行的读入和索引准备中位数约为 **360 个计数器 tick**，路由记录组装和发出约为 **16 tick**，一次 `aclshmem_quiet` 排空约为 **483 tick**。按批次数估计，排空约占该 AIV 核内时长的 **30%**。put 的发出计时只覆盖调用发出，实际写出还需等待完成。尝试过按槽回收、分块异步读入、每次 put 扩大到 3–4 行，以及把接收状态读回提前到事件同步。八卡对拍通过，这些试验均未带来稳定的 P95 改善。

### 让无需填充的对齐 128 路径提前发送

参考 SGL 在通知阶段完成接收准备的顺序，本仓先清空对称窗口的路由记录，通过 HCCL 计数交换保证所有 rank 都完成准备。设备根据全组专家计数决定是否能提前发送。启用 stream 前置同步、数据行按 32 字节对齐且容量至少为 8192 token/rank 时，若全组所有专家均满足 128 对齐，发送核可以在 Host 读取头部计数前启动，接收仍等待后置 barrier。超过对称窗口容量时，全组回退至 HCCL。容量足够时，只要任一 rank 需要实际填充，所有 rank 的提前发送核都会跳过写入，随后按原顺序清零填充区并同步，再发送和接收。显式 Cached Dispatch 继续使用原 `EPHandle` 的槽表和计划。[A3 流水与回退](../deep_ep/buffers/ep_a3_fused.py) · [设备侧发送条件](../deep_ep/include/deep_ep/impls/a3/shmem_plan.hpp)

```mermaid
flowchart LR
    A[清理路由记录] --> B[HCCL 交换全组计数]
    B --> C[设备生成布局和搬运计划]
    C --> D{全组在容量内且无需填充}
    D -->|是| E[提前启动 SHMEM 发送]
    D -->|需要填充| F[清零填充区并同步后发送]
    D -->|容量不足| G[HCCL 回退]
    E --> H[后置 barrier 后接收并生成槽表]
    F --> H
```

修改后在所有 rank 的 50 次采样中均只看到后置 barrier。计数交换结束到发送核启动的 P50 减少 **0.522 ms**，发送核本身的中位数只减少 **0.026 ms**。省下的时间主要来自减少发起发送前的等待。本轮 profile 中计数交换到达偏差更大，端到端 P95 仍比修改前高 **0.563 ms**。

### 八卡 BF16 正式复测

关闭 profiler，仍按第 7 节命令预热 10 次、清缓存后采样 50 次。每次计时覆盖完整调用和设备流完成，按八个 rank 中最慢的延迟汇总。带宽用每 rank 的 1,409,286,144 字节逻辑 BF16 payload 除以该轮端到端均值，单位为 GB/s。延迟越低越好，带宽越高越好。SGL 的 Normal 接口无显式缓存重放项。

| 实现 | 普通 Dispatch 均值 / P50 / P95（ms） | 普通 Dispatch（GB/s） | Cached Dispatch 均值 / P95（ms）；GB/s | 加权 Combine 均值 / P95（ms）；GB/s |
| --- | ---: | ---: | ---: | ---: |
| SGL 第 1 轮 | 13.861 / 13.638 / 15.502 | 101.67 | — | 14.902 / 15.239；94.57 |
| SGL 第 2 轮 | 13.357 / 13.502 / 13.803 | 105.51 | — | 14.932 / 15.216；94.38 |
| SHMEM 修改前第 1 轮 | 14.876 / 14.849 / 15.008 | 94.74 | 14.094 / 14.401；99.99 | 14.348 / 14.414；98.22 |
| SHMEM 修改前第 2 轮 | 15.122 / 14.899 / 16.048 | 93.19 | 14.076 / 14.537；100.12 | 14.362 / 14.495；98.13 |
| SHMEM 提前发送第 1 轮 | 14.731 / 14.631 / 15.303 | 95.67 | 14.000 / 14.557；100.67 | 14.361 / 14.463；98.13 |
| SHMEM 提前发送第 2 轮 | 14.597 / 14.539 / 15.304 | 96.54 | 13.938 / 13.985；101.11 | 14.318 / 14.403；98.43 |

两轮 SHMEM 的普通 Dispatch P50 各下降 **0.219 ms** 和 **0.360 ms**。两轮均值等权汇总后，从 **14.999 ms** 降至 **14.664 ms**，下降 **2.2%**，仍比 SGL 的 **13.609 ms** 高 **7.8%**。P95 相对修改前第一轮上升、相对第二轮下降，本轮证据支持常态延迟改善，P95 仍有轮间波动。

正式复测前先在八卡上对拍了 BF16 payload、权重、专家计数、槽表、显式缓存重放和加权 Combine，覆盖了真实填充、各 rank token 数不同、一张卡无发送 token 和部分路由屏蔽。补充的八卡边界测试验证了无需填充时只执行一次 barrier、需要填充时先清零再同步、容量不足时回退 HCCL 且下一次调用能恢复 SHMEM。两卡子组回归以及 200 组布局用例通过。每轮启动前后检查八张设备空闲，运行时约每秒采样一次设备进程。[八卡复测脚本](../scripts/a3_port/bench_sgl_comparison.py) · [A3 子组回归](../tests/ep/test_ep_a3.py)

## 10. 16,384 token/rank 的 EP8 计数到达与接收返回

复用第 9 节的 BF16、对齐 128、均匀路由和空闲八卡环境。SGL 固定在 `fb399e86`，使用 4 轮 × 4096 token 的 Normal 长序列路径。先用 `torch_npu.profiler` Level1 各采 50 次，再关闭 profiler 运行正式 benchmark。每轮预热 10 次，正式采样前清零 8 GB 设备缓冲。本仓普通 Dispatch 关闭隐式路由缓存。

### 两类长尾出现在不同阶段

表中时间为 P50 / P95（ms），越低越好。到达跨度为同一次采样中八个 rank 的计数或通知核启动时间之差。其余阶段取该次端到端耗时最长的 rank。运行时同步一行取单次同步调用与返回区间的最大重叠时长。

| 阶段 | SGL Normal | SHMEM 修改前 | SHMEM 修改后 |
| --- | ---: | ---: | ---: |
| 计数或通知核到达跨度 | 0.320 / 1.606 | 0.240 / 0.410 | 0.146 / 0.264 |
| 通知或 HCCL 计数交换 | 0.418 / 1.748 | 0.205 / 0.308 | 0.101 / 0.209 |
| SHMEM 发送核 | — | 10.809 / 10.985 | 10.853 / 10.995 |
| SHMEM 后置 barrier | — | 0.263 / 0.631 | 0.189 / 0.392 |
| SHMEM 接收融合核 | — | 2.383 / 2.391 | 2.279 / 2.287 |
| 最后一个融合核结束至调用返回 | 0.053 / 0.139 | 0.588 / 0.872 | 0.359 / 0.430 |
| 上述返回区间内的运行时同步 | 0.027 / 0.051 | 0.022 / 0.028 | 0.019 / 0.025 |
| 端到端 | 13.724 / 15.218 | 14.928 / 15.457 | 14.539 / 14.814 |

SHMEM 一个慢样本在接收核结束后 **3.085 ms** 才结束调用，运行时同步在接收核结束后约 **0.024 ms** 即返回。其余时间覆盖了状态读回、handle 张量复制和事件操作之间的 Host 间隔。另一个样本的 rank 到达跨度为 **0.856 ms**，接收后返回用时 **0.658 ms**。SGL 也出现过到达跨度 **2.054 ms** 的样本，其融合核时长仍为 **12.039 ms**。首次 profiler 样本两边均观察到百毫秒级开销，原样保留。

SGL 每轮把 token 搬到共享窗口，发布专家就绪状态，接收侧等计数就绪后写回输出。末尾按轮次匹配状态，之后才复用窗口。本仓先试验按源 rank 发布就绪，再评估接收核内的输出流水和 Host 返回前的调度。[SGL 分轮处理](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L768-L786)

修改后，接收核 P95 缩短 **0.104 ms**，接收核结束到调用返回的 P95 缩短 **0.442 ms**，与提前排入快照的改动一致。HCCL 计数交换和后置 barrier 的算法沿用此前版本，对应阶段的百分位仍随各 rank 的到达时间波动。阶段百分位各自独立。

### 选中的接收流水

| 试验 | 普通 Dispatch P50 / P95（ms） | 试验观察 |
| --- | ---: | --- |
| 异步发起 HCCL 计数交换 | 14.642 / 14.792 | 在交换期间分配后续张量，常态延迟与基线接近 |
| 复用布局暂存 | 14.520 / 14.823 | 减少 Host 临时分配，普通 Dispatch 中位数变化较小 |
| 按源 rank 发布就绪 | 14.530 / 15.279 | 槽表核可按源 rank 等待，端到端均值与基线接近 |
| 接收 AIV 分担复制 | 14.560 / 14.737 | 生成槽表的 AIV 提前完成后继续搬运输出 |
| 提前排入输出准备 | 14.317 / 15.044 | 避免 Host 读取状态后才开始排入权重和字段快照 |
| 接收复制与输出准备合并 | 14.332 / 14.654 | 采用这两个改动进入最终复测 |

最终实现沿用 HCCL 交换计数和 SHMEM 后置 barrier。本次 EP8 每张 910C 的 48 个 AIV 平分为槽表组和复制组。当两组 AIV 数相等且输出至少为 512 MiB 时，复制组先搬运前三分之二，槽表组完成各自的槽表与状态写回后并行搬运余下的数据。两组写入互不重叠的输出区间，搬运沿用 SGL 式双缓冲。对齐 128 且全组无需填充时，状态异步复制到固定页 Host 内存，Host 在等状态事件前先排入权重和 `EPHandle` 字段快照。状态校验通过后才交付结果，需重试时从接收窗口重新生成输出。显式 Cached Dispatch 继续用原 handle 的计划重放。[A3 接收核](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp) · [接收状态与输出准备](../deep_ep/buffers/ep_a3_fused.py)

```mermaid
flowchart LR
    S[后置 barrier 完成] --> A[复制组搬运前段]
    S --> B[槽表组生成槽表]
    B --> C[槽表组接着搬运后段]
    A --> D[接收核完成]
    C --> D
    D --> E[异步读回状态并记录事件]
    E --> F[设备执行已排入的权重和字段快照]
    E --> G[Host 等状态事件并校验]
    F --> H[输出可用]
    G --> H
```

### 八卡 BF16 正式对照

同一台空闲 910C 节点在每轮开始前和结束后检查八张设备，运行中约每秒采样一次设备进程。先通过 BF16 payload、权重、专家计数、槽表、显式 Cached Dispatch 和加权 Combine 对拍，再关闭 profiler 计时。边界对拍覆盖真实填充、空发送 rank、屏蔽路由、设备侧状态校验失败后的重试，以及容量不足回退 HCCL 后恢复 SHMEM。两卡子组和 200 组布局回归通过。

按每次最慢 rank 的延迟汇总。带宽按每 rank 的 1,409,286,144 字节逻辑 BF16 payload 除以本轮均值，单位为 GB/s。延迟越低越好，带宽越高越好。Cached Dispatch 单独重放原 handle，SGL Normal 无这项指标。[复现命令](#复现) · [八卡对照脚本](../scripts/a3_port/bench_sgl_comparison.py)

| 实现 | 样本数 | 普通 Dispatch 均值 / P50 / P95（ms） | 普通 Dispatch（GB/s） | Cached Dispatch 均值 / P95（ms）；GB/s | 加权 Combine 均值 / P95（ms）；GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGL 第 1 轮 | 50 | 13.304 / 13.372 / 13.546 | 105.93 | — | 15.186 / 16.105；92.80 |
| SGL 第 2 轮 | 50 | 13.719 / 13.746 / 15.227 | 102.72 | — | 14.903 / 15.122；94.57 |
| SHMEM 修改前第 1 轮 | 50 | 14.644 / 14.545 / 15.382 | 96.24 | 13.961 / 14.227；100.95 | 14.347 / 14.441；98.23 |
| SHMEM 修改前第 2 轮 | 50 | 14.666 / 14.596 / 15.036 | 96.10 | 13.983 / 14.193；100.78 | 14.326 / 14.475；98.37 |
| SHMEM 修改后第 1 轮 | 50 | 14.267 / 14.255 / 14.406 | 98.78 | 14.046 / 14.783；100.33 | 14.358 / 14.556；98.15 |
| SHMEM 修改后第 2 轮 | 50 | 14.329 / 14.324 / 14.434 | 98.35 | 13.986 / 14.519；100.76 | 14.338 / 14.440；98.29 |
| SGL 长采样 | 200 | 13.603 / 13.631 / 14.233 | 103.60 | — | 15.056 / 15.290；93.61 |
| SHMEM 修改前长采样 | 200 | 14.734 / 14.577 / 15.429 | 95.65 | 13.973 / 14.126；100.86 | 14.348 / 14.407；98.22 |
| SHMEM 修改后长采样 | 200 | 14.320 / 14.250 / 14.721 | 98.41 | 13.958 / 14.144；100.97 | 14.385 / 14.503；97.97 |

两轮各 50 个样本的普通 Dispatch P95 都低于修改前两轮。200 样本对照中，普通 Dispatch 均值下降 **2.8%**，P95 下降 **4.6%**。超过 15 ms 的样本由 **16/200** 降到 **5/200**。修改后普通 Dispatch 的 P95 仍比 SGL 高 **0.488 ms**。Cached Dispatch 与加权 Combine 的结果见同表。

## 11. 16,384 token/rank 的按轮就绪与收发重叠

沿用第 10 节的 16,384 个有效 token/rank、hidden 7168、top-6、256 专家、专家对齐 128、BF16 和均匀路由。继续使用同一台八卡 910C（`kcs-pcnlcbi-s-mmfsk`）和 `hyper-parallel-cann9.1-env`。第 10 节的 200 样本中，SHMEM 和 SGL 的普通 Dispatch P95 相差 **0.488 ms**。本轮改动前重新采样 200 次，P95 分别为 **14.865 ms** 和 **14.010 ms**，差距为 **0.855 ms**。端到端的尾部差值会随运行轮次变化。

### 差距在时间线上出现在哪里

两边各用 `torch_npu.profiler` Level1 采 50 次。表中为 P50 / P95（ms），阶段取每次端到端最慢的 rank，计数到达跨度跨八个 rank 计算。各阶段的百分位独立计算。

| 阶段 | 本仓 SHMEM 基线 | SGL Normal |
| --- | ---: | ---: |
| HCCL 计数核或 SGL 通知核到达跨度 | 0.181 / 0.523 | 0.396 / 0.815 |
| SHMEM 发送核 | 10.823 / 10.973 | — |
| SHMEM 后置 barrier | 0.265 / 0.604 | — |
| SHMEM 接收融合核 | 2.283 / 2.293 | — |
| SGL 发送、等待和写回融合核 | — | 12.223 / 12.307 |
| 最后一个融合核结束至调用返回 | 0.367 / 0.743 | 0.049 / 0.103 |
| 端到端 | 14.605 / 15.937 | 13.724 / 14.098 |

SHMEM 一次慢样本中，发送核仍为 **10.891 ms**，接收结束后用时 **2.855 ms**，该区间内最长的运行时同步调用仅覆盖 **0.029 ms**。另一个样本的后置 barrier 达到 **0.901 ms**，接收后的返回用时 **0.332 ms**。SGL 的融合核时间包含其分轮等状态和写回。两边既有计数到达波动，也有稳定的设备路径差异，单个阶段的百分位无法直接分解端到端 P95 差值。

### 按轮协议试验

SGL 使用 token 轮次、每轮专家计数和设备就绪状态。试验版 SHMEM 按目标专家区间分轮，让每轮在同一输出上拥有连续且互不重叠的行区间。每轮先发送该区间的 BF16 payload 和路由记录，再发布就绪。接收复制使用独立的流，后一轮发送可以在它等待或搬运时排入。接收仍保持专家对齐 128，并生成原有 `EPHandle` 槽表。[SGL 分轮设备循环](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L768-L786)

```mermaid
flowchart LR
    A[发送第 1 轮] --> B[发布第 1 轮就绪]
    A --> C[发送第 2 轮]
    B --> D[接收流复制第 1 轮]
    C --> E[发布第 2 轮就绪]
    D --> F[接收流复制第 2 轮]
    E --> F
    F --> G[交付完整输出]
```

下表是各方案独立的 50 样本筛选结果。两轮和四轮 barrier 试验都在独立流执行每轮全组 barrier。逐源 rank 标志试验在每轮发送核排空后写入该轮标志，接收核在设备侧等标志。每项先对拍完整形状，并覆盖有实际填充、各 rank token 数不同和空发送 rank 的场景。

| 试验 | 普通 Dispatch P50 / P95（ms） |
| --- | ---: |
| 两轮 barrier | 15.372 / 15.525 |
| 四轮 barrier | 14.828 / 14.987 |
| 两轮逐源 rank 标志 | 15.046 / 15.181 |
| 单次同步后独立流复制 | 14.121 / 15.144 |
| 单次同步后直接 DMA | 13.925 / 14.537 |
| 四轮 barrier 加直接 DMA | 13.412 / 13.841 |

四轮 barrier 的时间线确认发生了设备侧重叠。最慢 rank 每次各段复制与后续发送相交时长的 P50 为 **3.053 ms**，但这些复制由 `TensorMove` AIV 核执行。相比基线，计数结束到第一个发送核启动的 P50 由 **0.273 ms** 升至 **0.853 ms**，末轮后的槽表核为 **2.653 ms**。四轮 barrier 的核时长和还随 rank 到达差变化。与发送有重叠仍可能得到更慢的端到端结果。

直接设备到设备 DMA 让复制流直接搬运每轮已就绪的连续区间。发送流可继续下一轮，单独的同步流按轮发布完成事件。试验结果显示，单次同步后用 DMA 已可降低中位数，四轮 DMA 的中位数和 P95 进一步下降。最终代码通过现有 A3 C++ 扩展提交 DMA，并在返回结果前把复制流接回调用流。

最终版另采 50 次时间线。每次取最慢 rank，将各轮 DMA 与后续发送的相交时长相加，P50 为 **2.086 ms**。DMA 与末轮后的槽表核还重叠 **0.536 ms**，槽表核 P50 为 **1.119 ms**。Profiler 下端到端 P50 从 **14.605 ms** 降至 **13.869 ms**，P95 从 **15.937 ms** 升至 **17.020 ms**。该 P95 样本的四轮 barrier 合计 **1.703 ms**，最后一段 DMA 或槽表核结束后又过 **3.566 ms** 才完成调用。阶段时间可解释单个慢样本，下方关闭 profiler 的 200 样本用于评价正式延迟。

新路径用于本节 16,384 token/rank、EP8、hidden 7168、top-6、256 专家、对齐 128 的普通 Dispatch，要求启用 SHMEM stream 同步且全组无需专家填充。每轮覆盖每个目标 rank 的 8 个本地专家。需要补齐时，沿用先清零再同步的路径。超过对称窗口容量时回退到 HCCL。最终版通过八卡逐位对拍，覆盖一张卡持有输入、接收为空的 rank、空轮次、晚到的 rank、接收校验失败后重试、HCCL 回退和恢复，以及先在另一条 stream 等待结果，再用原 `EPHandle` 执行 Cached Dispatch。[Host 调度](../deep_ep/buffers/ep_a3_fused.py) · [设备布局](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp) · [DMA 提交](../csrc/port/a3_api.hpp)

### 八卡 BF16 200 样本对照

各实现预热 10 次，随后关闭 profiler，每次清缓存再计时。运行前后检查同一台 910C 的八卡空闲，运行中采样设备进程。每个样本取最慢 rank，带宽按平均延迟和每 rank 的 1,409,286,144 字节逻辑 payload 换算。延迟越低越好，带宽越高越好。复现时使用第 7 节命令并将 `--samples` 改为 200。[复现命令](#复现)

| 实现 | 普通 Dispatch 均值 / P50 / P95（ms） | 普通 Dispatch（GB/s） | Cached Dispatch 均值 / P95（ms）；GB/s | 加权 Combine 均值 / P95（ms）；GB/s |
| --- | ---: | ---: | ---: | ---: |
| SHMEM 单次同步基线 | 14.393 / 14.306 / 14.865 | 97.91 | 13.974 / 14.185；100.85 | 14.318 / 14.390；98.42 |
| SHMEM 四轮就绪与 DMA | 13.502 / 13.390 / 13.927 | 104.37 | 13.787 / 13.932；102.22 | 14.339 / 14.394；98.29 |
| SGL Normal | 13.443 / 13.379 / 14.010 | 104.83 | — | 14.895 / 15.128；94.62 |

最终版的普通 Dispatch 均值下降 **6.2%**，P95 下降 **6.3%**。此轮最终版的 P95 比 SGL 低 **0.083 ms**，均值比 SGL 高 **0.059 ms**。差值落在前几轮观察到的波动范围内。SGL Normal 无显式 Cached Dispatch 指标。

## 12. 剩余差异与后续优先级

| 优先级 | 可以继续借鉴的 SGL 做法 | 本仓实施边界与验收 |
| --- | --- | --- |
| 1 · 计数到达与调用返回长尾 | `NotifyDispatch` 将计数和每轮搬运位置关联，在设备侧检查收到的行与就绪状态 | 跟踪各 rank 到达 HCCL 的时间以及接收核结束后的运行时同步。保留 `EPHandle` 的去重视图、输出独立寿命和记录不全时的重试 |
| 2 · 发送和接收流水 | 在设备核内按轮搬运、发布和等待就绪状态，再写回输出 | 评估各轮更细粒度的就绪状态时，同时验证发布顺序、轮次隔离和缓冲区复用，覆盖慢 rank、空分片、跨 stream 和连续调用 |
| 3 · Combine 的延迟完成 | 在一次设备调用中完成窗口读取和 FP32 归约 | 对允许立即归约的调用，本仓已有更低的实测延迟。对需要真正推迟归约的调用，优先定位 256 的长尾及接收快照成本。任何减少快照的实现都要覆盖回调前发起下一次 Combine 的情况 |

后续对照应把**变动路由的普通 Dispatch**、**显式 Cached Dispatch** 和**加权 Combine 的两种完成时机**分开记录。这能看清同一项优化省掉的是布局、搬运、同步还是归约，也能保留现有调用方赖以正确运行的接口语义。
