# 910C 超节点 BF16 通信实测与窗口适配

**本轮把普通 Dispatch 的平均延迟降低了 18.3% 至 33.5%，P95 降低了 16.9% 至 34.0%。** EP16、32、64、128 每次节省 9.5 至 10.7 ms。窗口后端现在直接用 SGL 的源索引和计数构造 `EPHandle`，按需生成 HCCL 回退计划。Cached Dispatch 沿用原接口。

同轮对比 SGL Normal，窗口普通 Dispatch 的均值仍高 7.9% 至 24.5%，直接加权 Combine 高 1.9% 至 3.4%。**需要完整 EPHandle 和直接加权 Combine 时，EP16 至 EP64 优先考虑窗口，EP128 优先考虑 HCCL。** 如果大量重放同一路由，应单看缓存结果。

[计时 CSV](benchmarks/a3_window_src_20261219.csv) · [EP16 profiler CSV](benchmarks/a3_window_src_profile_20261219.csv) · [后端选择](#如何选择后端) · [复测步骤](#如何复测) · [八卡对照](a3_sgl_benchmark.md)

## 跨节点 BF16 实测

以下延迟为**均值 / P95，单位 ms，越低越好**。每次先取所有 rank 中的最大值，50 次均值反映整体速度，升序第 48 个样本是 P95。相对差按未舍入均值计算，正值表示窗口后端耗时更长，负值表示更短。本轮 HCCL 与 SGL 都在同一批机器重新运行。

### 去掉重复布局带来的变化

对比[上一轮窗口后端](benchmarks/a3_window_20261219.csv)和本轮普通 Dispatch，形状、路由、节点顺序与计时方式相同。表中变化是本轮相对上轮的延迟百分比，负值代表降低。跨轮差异包含运行时波动。

| 规模 | 上一轮均值 / P95 | 本轮均值 / P95 | 均值变化 | P95 变化 | 均值节省（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 28.350 / 30.695 | 18.855 / 20.252 | -33.5% | -34.0% | 9.495 |
| EP32 | 30.576 / 33.996 | 20.704 / 23.573 | -32.3% | -30.7% | 9.872 |
| EP64 | 41.247 / 46.698 | 31.099 / 35.444 | -24.6% | -24.1% | 10.149 |
| EP128 | 58.378 / 61.471 | 47.699 / 51.107 | -18.3% | -16.9% | 10.679 |

### 普通 Dispatch

各次都重建布局。本仓还返回训练接口需要的逐行 FP32 权重和完整 EPHandle，SGL 按默认 Normal 接口返回，两者的输出契约有差别。

| 规模 | SGL | HCCL | 本仓窗口 | 窗口相对 SGL | 窗口相对 HCCL |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 15.526 / 17.984 | 30.690 / 32.666 | 18.855 / 20.252 | +21.4% | -38.6% |
| EP32 | 16.630 / 19.122 | 31.088 / 34.035 | 20.704 / 23.573 | +24.5% | -33.4% |
| EP64 | 26.583 / 28.064 | 32.685 / 35.850 | 31.099 / 35.444 | +17.0% | -4.9% |
| EP128 | 44.193 / 47.073 | 34.162 / 38.344 | 47.699 / 51.107 | +7.9% | +39.6% |

### 直接加权 Combine

三者都输入未经加权的 BF16 专家行，使用 FP32 gate，立即归约后返回 BF16。本仓调用 `routing_weights=weights, defer_epilogue=False`，SGL 从 handle 取得权重。

| 规模 | SGL | HCCL | 本仓窗口 | 窗口相对 SGL | 窗口相对 HCCL |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 17.825 / 17.960 | 45.650 / 46.213 | 18.430 / 18.379 | +3.4% | -59.6% |
| EP32 | 18.219 / 18.361 | 44.664 / 44.688 | 18.694 / 19.243 | +2.6% | -58.1% |
| EP64 | 27.782 / 28.463 | 45.305 / 46.525 | 28.313 / 30.075 | +1.9% | -37.5% |
| EP128 | 41.300 / 41.956 | 45.068 / 45.765 | 42.336 / 44.046 | +2.5% | -6.1% |

EP16 窗口直接加权 Combine 的最大值为 27.876 ms。50 个样本全部保留，因此均值略高于第 48 个样本对应的 P95。

### Cached Dispatch 和延迟加权 Combine

两项只在本仓比较。Cached Dispatch 显式复用上一轮的 handle，仍传输新输入与权重。延迟加权 Combine 两列都使用 HCCL，计时包含等待和最终归约。计时前的正确性检查已触发回退，下表不含首次生成计划的成本。SGL Normal 在该版本未提供同等的缓存重放和延迟归约接口。

| 规模 | HCCL 缓存 | 窗口缓存 | 缓存相对 HCCL | HCCL 延迟归约 | 窗口模式下延迟归约 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 19.732 / 19.796 | 14.857 / 15.196 | -24.7% | 45.601 / 45.683 | 46.058 / 46.438 |
| EP32 | 18.895 / 19.413 | 16.085 / 17.365 | -14.9% | 44.632 / 44.687 | 45.148 / 46.048 |
| EP64 | 19.486 / 20.447 | 26.103 / 27.705 | +34.0% | 45.119 / 45.396 | 45.919 / 47.228 |
| EP128 | 19.877 / 21.635 | 43.732 / 46.029 | +120.0% | 45.140 / 46.316 | 45.707 / 47.434 |

### 逻辑带宽

单位 GB/s，越高越好。每 rank 的逻辑数据量为 16,384 × 6 × 7168 × 2 = 1,409,286,144 字节，除以最慢 rank 的逐次延迟均值。包含本地路由，不计权重与元数据。表内 Combine 是直接加权。CSV 另列每个 rank 单独换算后的最小值和最大值。

| 规模 | SGL Dispatch | HCCL Dispatch | 窗口 Dispatch | SGL Combine | HCCL Combine | 窗口 Combine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EP16 | 90.77 | 45.92 | 74.74 | 79.06 | 30.87 | 76.47 |
| EP32 | 84.74 | 45.33 | 68.07 | 77.35 | 31.55 | 75.39 |
| EP64 | 53.01 | 43.12 | 45.32 | 50.73 | 31.11 | 49.77 |
| EP128 | 31.89 | 41.25 | 29.55 | 34.12 | 31.27 | 33.29 |

[README 的 950DT 表](../README.md#performance)使用 FP8 Dispatch、按目标 rank 去重的有效字节和不同的计时边界。这里两个方向都用 BF16，按展开行计量且计入最终输出，不能用两表带宽之比推断硬件差距。

### 如何选择后端

下面用普通 Dispatch 和直接加权 Combine 的均值之和估算一发一收的通信时间（ms，越低越好）。这两项分别测量，未计专家计算，也未测流水重叠。P95 不能用这种方法相加。

| 规模 | SGL | HCCL | 本仓窗口 | 窗口相对 SGL | 窗口相对 HCCL |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP16 | 33.351 | 76.340 | 37.284 | +11.8% | -51.2% |
| EP32 | 34.849 | 75.752 | 39.398 | +13.1% | -48.0% |
| EP64 | 54.365 | 77.991 | 59.412 | +9.3% | -23.8% |
| EP128 | 85.493 | 79.230 | 90.035 | +5.3% | +13.6% |

- **EP16、EP32** 的窗口普通 Dispatch、缓存重放和直接加权 Combine 均比本仓 HCCL 更快。若只需 SGL Normal 的接口，SGL 仍有更低的普通 Dispatch 延迟。
- **EP64** 的窗口普通 Dispatch 比本仓 HCCL 低 4.9%，但缓存重放高 34.0%。重放较多时要结合 Combine 的调用方式选择。
- **EP128** 的 HCCL 普通 Dispatch 和缓存重放更快。窗口直接加权 Combine 仍有优势，但不足以抵消普通 Dispatch 的额外耗时。EP16 的 profiler 不能定位 EP128 的具体瓶颈。
- 窗口 Combine 依赖对应 Dispatch 产生的源索引。不能将两种后端各自最快的操作相加，当作实际可用的一发一收延迟。

## EP16 profiler 分析

两台空闲 910C、16 个 rank，torch_npu profiler Level1，每组预热 5 次后交替采 8 次普通 Dispatch 和 8 次直接加权 Combine。每次选择从调用到设备同步完成最慢的 rank，再取 8 次中位数。表中单位为 ms，越低越好。各阶段分别统计，可能重叠，不能直接相加。正式对照使用关闭 profiler 的 50 个样本。

[上一轮窗口和 SGL](benchmarks/a3_window_profile_20261219.csv)使用同一对节点。本轮先采[直接构造 handle 的初版，再采最终版](benchmarks/a3_window_src_profile_20261219.csv)。初版仍单独检查形状，且用索引赋值写回权重。最终版在组建好后合并检查和计数交换，按逆排列读取权重，并合并无重复 token 时的元数据写入。

| 阶段 | 上一轮窗口 | 本轮初版 | 本轮最终版 | SGL |
| --- | ---: | ---: | ---: | ---: |
| 普通 Dispatch 总耗时 | 29.761 | 20.882 | 19.297 | 15.566 |
| 调用开始至 DispatchLayout 开始 | 12.497 | 0.988 | 0.354 | 0.206 |
| DispatchLayout | 0.208 | 0.207 | 0.207 | 0.209 |
| NotifyDispatch | 0.258 | 0.310 | 0.266 | 0.391 |
| 调用开始至搬运核开始 | 13.172 | 2.462 | 1.949 | 1.219 |
| CamMoeDispatchNormal | 14.187 | 14.098 | 14.282 | 14.158 |
| 搬运核结束至同步返回 | 1.659 | 4.276 | 3.109 | 0.085 |
| 直接加权 Combine 总耗时 | 18.415 | 18.561 | 18.381 | 17.850 |
| CamMoeCombineNormal | 17.600 | 17.604 | 17.470 | 17.426 |

**主要收益在搬运之前。** 调用开始至搬运核启动从 13.172 ms 降至 1.949 ms。上一轮在 DispatchLayout 之前先完成本仓布局，包含 3 次 Bincount 和 2 次 AlltoAll 系列操作。本轮稳态在 DispatchLayout 后用一次 AllGather 汇总计数，中位数 0.268 ms。带权重时唯一一次 AlltoAllV 用于 FP32 gate。已从 16 个 rank 的跟踪中核对每次调用的通信类型。

**接收后的工作仍有成本。** 搬运核结束至返回从 1.659 ms 增至 3.109 ms，源三元组只有在接收后才能使用。这里还包括生成槽表、重排权重和等待。初版到最终版，IndexPut 合计从 1.060 ms 降到 0.532 ms，排序核合计从 0.348 ms 增至 0.526 ms。后续可尝试把源索引解码、去重和槽位写入合并到一个核里。EP16 的分段结论仅适用于本次采集，不能据此断定 EP128 的瓶颈相同。

## EPHandle 如何复用 SGL 的返回值

本仓的 [window 适配器](../deep_ep/buffers/ep_a3_window.py) 调用 [SGL 固定版本的原生绑定](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp)。同一 HCCS 超节点内，SGL 将所有 A3 rank 放在一个高速互联域，跨主机也使用名称中带有 `intranode` 的 Normal 接口。本次未验证跨超节点 RDMA。

上一轮先用 HCCL 交换每条路由的元数据，再用 SGL 计算一次布局。本轮由 SGL 生成计数和源索引，本仓保留训练接口需要的槽位、FP32 权重、统计信息与显式重放能力。

```mermaid
flowchart TD
    A["普通 Dispatch"] --> B["SGL DispatchLayout 生成计数和发送位置"]
    B --> C{"AllGather 汇总计数，整组满足窗口条件？"}
    C -->|否| H["原 HCCL 布局和 AlltoAllV"]
    C -->|是| D["NotifyDispatch 和四轮 BF16 窗口搬运"]
    D --> E["源三元组和专家计数 → EPHandle"]
    E --> F["可选 FP32 权重交换，返回专家行和 handle"]
    R["同宽 Cached Dispatch"] --> S["复用发送位置，重新通知和搬运"]
    S --> F
    F --> G{"下一次调用"}
    G -->|直接加权 Combine| J["全组确认后用 SGL 回传与归约"]
    G -->|延迟归约、变宽重放等| K["首次按需生成 HCCL 回退计划，后续复用"]
```

### 普通 Dispatch

1. **先判断是否能走窗口。** 固定 EP16/32/64/128、BF16、实际和最大 token 数均为 16,384、hidden 7168、top-6、256 专家、对齐 128。首次建组前全组确认形状。之后每个 rank 用一次 AllGather 发出 256 个专家计数和 EP 个按目标 rank 去重的 token 计数。形状不符的 rank 发全零。若有掩码、越界路由、额外填充，或任一 rank 的展开接收量不等于 98,304 行，整组走 [HCCL 路径](../deep_ep/buffers/ep_a3.py)。性能表只包含均匀路由。
2. **直接沿用专家行。** 固定版本的 [DispatchLayout](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/dispatch_layout.h) 按原 token、槽位计数，[接收核](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h) 按专家、源 rank、轮次写入，顺序与本仓参考实现一致。无需再复制整块 BF16 数据。更换 SGL 版本时应先重新核对行序。
3. **从源索引生成槽表。** 每行都有源 rank、token 和 top-k 槽号。本仓只排序这些小索引，用原始行号填入 `recv_src_metadata`。同一 token 落到同一 rank 的多条路由共用一个元数据行，保留每个槽号，最大的槽号为 master。发送端的 `dst_buffer_slot_idx` 只标记每个远端目标的首槽。FP32 排序键最大值为 12,582,911，未超过精确整数范围。
4. **区分三类计数。** 专家计数形成专家前缀和累计统计，按来源去重的 token 计数形成 rank 前缀。每个源到目标的展开行数决定可选 FP32 权重的 AlltoAllV 分片。SGL 此接口没有提供可用的逐行 gate，仍由本仓交换并恢复到专家行序。无 gate 时跳过该交换。

### Cached Dispatch 和按需回退

| 场景 | 执行方式 |
| --- | --- |
| 同宽重放 | 每个 handle 持有自己的 SGL runtime，复用发送位置、源索引和排列。仍执行通知、窗口搬运和必要的权重交换。可换输入和 gate，不能修改原路由。 |
| 直接加权 Combine | 传入未经加权的专家行和 `routing_weights`，返回 BF16。所有 rank 一致同意后调用 SGL，未使用完整 HCCL 回退计划。 |
| 变宽重放，或 Combine 需要 bias、FP32 输出、延迟归约、额外权重返回或预加权输入 | 首次从已有的发送和接收排列构造 `_HcclPlan` 并缓存。生成计划本身无需重发路由或重算 HCCL 布局，实际数据仍经 HCCL 传输。之后仍能使用原 handle 恢复同宽窗口重放。 |
| 隔离与生命周期 | 每个 buffer 单独建立窗口通信组，常规集合通信走原组。独立组增加显存占用，首次建组不计入稳态样本。各 rank 按相同顺序调用，跨流使用事件建立依赖，结束时先 `buffer.destroy()` 再销毁默认组。 |

缺少原生扩展、窗口容量或环境配置有误时需修复依赖或选择 `hccl`。纯 HCCL、单机 SHMEM 和 A5 后端不需要 SGL。

## 验证范围和数据

**本轮共 12 组，720 次 rank 级对拍，48 行操作统计，2,400 个计时样本。** 正式运行共采集 1,221 次节点占用快照，未发现外部 NPU 进程。

- 2026-12-19，基于本仓 `c6f1477` 加本地改动。所有实验均在 910C 上执行。使用 `hyper-parallel-cann9.1-env`，EP128 的两台节点使用同镜像临时容器。每个规模的三组对照使用相同节点和 rank 顺序，组间串行。启动和结束检查每台机器的 8 个设备健康、利用率及进程，运行中定期抽查进程归属。这是占用采样，不等同于预留整个超节点的网络。
- 每 rank 实际 16,384 个 token、hidden 7168、256 专家、top-6、均匀路由、对齐 128、无 bias。每操作预热 10 次、采样 50 次。计时包含调用、同步和返回结果所需的归约，不包含清零 8 GB 缓冲、起跑 barrier 和正确性检查。普通 Dispatch 关闭隐式路由缓存，Cached Dispatch 单独测量。
- [对照脚本](../scripts/a3_port/bench_sgl_comparison.py)逐 rank 检查路由唯一性、目标专家所属 rank、计数、BF16 行数据和 Combine。SGL 多轮按源三元组检查。本仓还核对专家行序、FP32 权重、替换输入和权重后的缓存结果、直接与延迟加权结果，以及计时期间的 Dispatch 后端标记。
- [EP16 专项对拍](../tests/ep/test_ep_a3_window.py)在正式计时前以独立 HCCL buffer 为参照，核对专家和 rank 前缀、累计计数、收发槽表、BF16 行以及含正负值且不能以 BF16 精确表示的 FP32 权重。覆盖双 handle 交错、换流重放、多槽同目标、首发无 gate、变宽后恢复原宽度、仅一个 rank 延迟归约、单 rank 掩码和短批次。普通 Dispatch、同宽重放和直接加权 Combine 均验证了没有提前创建完整回退计划。另在 EP16 补测每个源 rank 只向两个目标发送、每个接收端有三个空专家的布局，并检查单个接收 rank 需要补齐时的全组回退和随后恢复窗口。结果与 HCCL 一致。
- [A3 回归测试](../tests/ep/test_ep_a3.py)的布局、Gloo 子组和 HCCL 子组 3 项通过。另用 NumPy 对照 40 组随机布局，覆盖 EP16 至 EP128、重复目标、全本地路由和最大索引附近的源三元组。这些 CPU 检查不计入设备性能样本。
- [正式计时 CSV](benchmarks/a3_window_src_20261219.csv)中 `weighted_combine_eager` 为直接加权，`weighted_combine` 为延迟加权，`combine` 为本仓预加权接口，乘法在计时外。SGL 的同一个 Combine 只列一次。
- [EP16 profiler CSV](benchmarks/a3_window_src_profile_20261219.csv)每行是一轮中最慢的 rank。`first_pass` 和 `window` 分别指本轮初版和最终版。`hccl0` 是 FP32 权重交换，`count_gather` 是计数汇总，`vote` 是单独的全组判定。`layout_start` 和 `native_start` 是相对调用起点的偏移，`native_tail` 是搬运或归约核结束至返回的间隔。空白表示没有对应设备核。

## 如何复测

使用 CANN 9.1.0、Python 3.12、PyTorch 和 torch_npu 2.14。按 [910C 构建说明](deepep_ascend_910c_port_report.md#构建)准备本仓，并按 [SGL 构建步骤](sgl_kernel_npu_910c_migration.md)用提交 `fb399e86f378e6fce52ad4f548f6ac925c705c0a` 构建 A3 wheel。两个 Python 包都叫 `deep_ep`，请分目录放置。窗口后端用本仓 Python 包和 SGL 的原生模块。旧版 A3 宿主扩展会与 SGL 重复注册 `EventHandle`，需重新构建。

在各节点准备相同的代码和依赖。下面从本仓根目录开始，`SGL_WHEEL` 指向本次构建的单个 wheel。多机共享目录只需安装一次。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export A3_ROOT="$PWD"
export SGL_ROOT=/path/to/isolated-sgl
export SGL_WHEEL=/path/to/deep_ep-A3.whl
export DEEP_EP_PORT_CANN91=1
python setup.py build_ext --inplace --force
python -m pip install --no-deps --target "$SGL_ROOT" "$SGL_WHEEL"
```

每台节点先用 `npu-smi info` 确认八个设备健康、利用率为零、没有其他进程。选择同一 HCCS 超节点内的 2、4、8、16 台机器。将 `NNODES`、`MASTER_ADDR`、`MASTER_PORT` 设为本组统一值，`NODE_RANK` 为每台从 0 开始的编号。按机器实际配置设置通信网卡。在每组机器上依次用独立进程测试 `hccl`、`window` 和 `sgl`，每次启动前重新确认空闲。

```bash
export OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0 EP_AVOID_RECORD_STREAM=1
export HCCL_BUFFSIZE=3500 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
export DEEPEP_NORMAL_LONG_SEQ_ROUND=4 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export MOE_EXPERT_TOKEN_NUMS_TYPE=1 MOE_SHARED_EXPERT_RANK_NUM=0
launcher=(torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8
          --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
backend=window
(
  cd /tmp
  case "$backend" in
    hccl) export PYTHONPATH="$A3_ROOT" ;;
    sgl) export PYTHONPATH="$SGL_ROOT:$SGL_ROOT/deep_ep" ;;
    window)
      export PYTHONPATH="$A3_ROOT:$SGL_ROOT/deep_ep"
      opp="$SGL_ROOT/deep_ep/vendors/hwcomputing"
      export ASCEND_CUSTOM_OPP_PATH="$opp:${ASCEND_CUSTOM_OPP_PATH:-}"
      export LD_LIBRARY_PATH="$opp/op_api/lib:${LD_LIBRARY_PATH:-}"
      # 首次使用时先在两台节点执行专项对拍，成功后再单独跑下面的 benchmark。
      # "${launcher[@]}" "$A3_ROOT/tests/ep/test_ep_a3_window.py"
      ;;
  esac
  "${launcher[@]}" "$A3_ROOT/scripts/a3_port/bench_sgl_comparison.py" \
    --backend "$backend" --tokens 16384 --expert-alignment 128 \
    --warmups 10 --samples 50 --flush-l2
)
```

要复采 EP16，将最后一行参数换为 `--warmups 5 --samples 8 --flush-l2 --profile-dir "/path/to/traces/$backend"`，每次选新的输出目录。脚本只采普通 Dispatch 和直接加权 Combine。按 `trace_view.json` 中的 `EP16_dispatch`、`EP16_combine` 标记选取每次最慢 rank，在对应的 `kernel_details.csv` 中按设备核开始时间归入该次调用。优化前的采集来自当时的工作区，当前代码可复测优化后的路径。
