# DeepEP-Ascend 910C（A3）适配与验证指南

## 选择后端

在 910C 上先用 **HCCL** 建立正确性基线，通过后再切换到 **SHMEM** 验证性能。在启动 Python 进程前设置 `DEEP_EP_PORT_A3`，各 rank 使用相同的后端设置。

| 场景 | 设置 | 数据路径 |
| --- | --- | --- |
| 首次部署、参考对拍和排错 | `DEEP_EP_PORT_A3=hccl`，别名 `1` | HCCL AlltoAllV 传输不等分片，PyTorch 负责布局和归约 |
| 同一超节点上的 EP16 至 EP128 大批量通信 | `DEEP_EP_PORT_A3=window` | [SGL 设备窗口与 HCCL 混合路径](a3_window_benchmark.md)，需要匹配的 SGL 原生扩展和独立通信组 |
| 单机通信优化 | `DEEP_EP_PORT_A3=fused`，别名 `shmem` | Ascend C AIV 通过 MTE 写入对端 expanded 槽位，满足条件时用 AIV 归约 |

BF16 专家并行支持 expanded dispatch、combine、Cached Dispatch 和反向通信。这些后端都通过 HCCL 完成专家权重预取和冗余专家 FP32 梯度归约。HCCL 可用于跨节点 EP，SHMEM 用于单节点 EP。FP8、PP、Bucket 和 Engram 需要单独适配。 [A3 接口说明](../README.md#ascend-910c-a3-expert-parallelism)

910C 的实测卡间链路为 HCCS/SIO。A5 原生 EP 路径依赖 UBMEM、UBC_CTP/URMA 和对应的 SIMT 能力。A3 在 `deep_ep.EPBuffer` 下选择独立的数据路径。 [HCCL 实现](../deep_ep/buffers/ep_a3.py) · [SHMEM 实现](../deep_ep/buffers/ep_a3_fused.py)

## 构建

2026-12-17 的验证使用每节点 8 张 Ascend 910C，容器为 `hyper-parallel-cann9.1-env`，软件栈为 CANN 9.1.0、Python 3.12.13、PyTorch 2.14.0+cpu 和 torch_npu 2.14.0。先克隆 A3 仓库，再在仓库根目录执行构建和测试命令。

### 公共环境

```bash
git clone https://github.com/jianzhnie/DeepEP-Ascend-A3.git
cd DeepEP-Ascend-A3
git submodule update --init third-party/deep_jit
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export DEEP_EP_PORT_CANN91=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TASK_QUEUE_ENABLE=0 EP_AVOID_RECORD_STREAM=1
```

`DEEP_EP_PORT_CANN91=1` 构建面向 910C 的 A3 宿主绑定，并将 `third-party/port_deps` 加入编译器的头文件搜索路径。CANN 9.1 缺少 V1.1 原生 A5 后端所需的多组 HComm API，因此该构建不注册 A5 的 EP、PP、Bucket 和 Engram C++ 后端。CANN 9.2 的默认构建仍注册全部 V1.1 后端。`port_deps` 提供 GCC 11 环境所需的 `<format>` 兼容头，以及 DeepJIT 异常回溯所需的 ELF/DWARF 头文件。 [构建配置](../setup.py) · [兼容头文件](../third-party/port_deps)

### HCCL

```bash
unset DEEP_EP_A3_SHMEM_ROOT
export DEEP_EP_PORT_A3=hccl
bash develop.sh
python -c 'import deep_ep; print(deep_ep.EPBuffer.__name__)'
```

最后一行应输出 `EPBufferA3`。

### SHMEM

将 `/path/to/shmem` 替换为本机的 A3 SHMEM 安装目录。host 库与设备头文件须来自同一套构建。

```bash
export DEEP_EP_A3_SHMEM_ROOT=/path/to/shmem
export LD_LIBRARY_PATH="$DEEP_EP_A3_SHMEM_ROOT/lib:${LD_LIBRARY_PATH:-}"
export DEEP_EP_PORT_A3=fused
bash develop.sh
python -c 'import deep_ep; from deep_ep._C import A3Shmem; print(deep_ep.EPBuffer.__name__)'
```

最后一行应输出 `EPBufferA3Fused`，同时确认宿主扩展包含 SHMEM 绑定。实际建堆和设备内核编译由后续 NPU 测试验证。库文件或设备头的安装位置有差异时，可分别配置 `DEEP_EP_SHMEM_LIBRARY` 和 `DEEP_EP_A3_SHMEM_INCLUDES`。 [JIT 包含路径](../csrc/runtime/jit.hpp)

## 验收顺序

先跑 CPU 回归，再做双卡参考对拍、NPU 子组回归和八卡对拍。对每个后端分别执行 NPU 命令。回归环境需要 pytest 和 NumPy。

| 验收项 | 可用设备 | 检查内容 |
| --- | ---: | --- |
| CPU 回归 | 0 张 NPU | 200 组随机布局、Gloo 子组和训练接口 |
| 双卡 BF16 对拍 | 2 张 NPU | alignment 1/128 与无偏置、单偏置、双偏置的六组组合，以及 Cached Dispatch |
| NPU 子组回归 | 3 张 NPU | 两张卡组成 EP 子组，覆盖空分片、跨流等待、缓存重放、预取和梯度归约。fused 额外覆盖容量回退与重建 |
| 八卡 BF16 对拍 | 8 张 NPU | 扩大规模，覆盖容量形状的接收 metadata |

```bash
# CPU 回归，预期 2 passed
DEEP_EP_PORT_A3=hccl DEEP_EP_TEST_A3_NPU=0 python -m pytest -q tests/ep/test_ep_a3.py

# 双卡 BF16 参考对拍
DEEP_EP_A3_LOCAL_EXPERTS=8 python tests/ep/test_ep.py \
  --num-processes 2 --num-tokens 128 --hidden 1024 --num-topk 4 \
  --num-experts 16 --dispatch-dtype bf16 --skip-perf-test

# NPU 子组回归，预期 3 passed
DEEP_EP_TEST_A3_NPU=1 python -m pytest -q tests/ep/test_ep_a3.py

# 八卡 BF16 参考对拍
DEEP_EP_A3_LOCAL_EXPERTS=8 python tests/ep/test_ep.py \
  --num-processes 8 --num-tokens 512 --hidden 1024 --num-topk 4 \
  --num-experts 64 --do-cpu-sync 0 --dispatch-dtype bf16 --skip-perf-test
```

参考对拍以进程成功退出为准。CPU 回归命令中的 HCCL 设置只对该条命令生效，后续 NPU 命令沿用构建时导出的 `DEEP_EP_PORT_A3`。 [BF16 对拍](../tests/ep/test_ep.py) · [布局和训练回归](../tests/ep/test_ep_a3.py)

本轮 HCCL 与 SHMEM 的子组回归各通过 3 项（含 CPU/Gloo），双卡和八卡 BF16 参考对拍均通过。

## SHMEM 容量与运行约束

`num_experts` 是 EP 组内的专家总数，须能被组大小整除。同一 fused EP 组的各 rank 使用相同的 `num_max_tokens_per_rank`、`hidden`、`num_topk` 和对称区配置。组内按相同顺序调用通信接口，并一致地传入或省略权重。每个进程同时最多持有一个 fused buffer，组内各 rank 都要调用 `destroy()`。Cached Dispatch 必须在创建 handle 的 buffer 上使用，组内各 rank 传入同一次 dispatch 生成的 handle，原路由保持不变。显式 handle 保存 SHMEM 搬运布局，`DEEP_EP_A3_ROUTE_CACHE` 只控制未传 handle 时的路由复用。

| 参数 | 作用 |
| --- | --- |
| `DEEP_EP_A3_LOCAL_EXPERTS`、`DEEP_EP_A3_EXPERT_ALIGNMENT` | 估算 expanded 区域的对齐填充。通常按每 rank 的本地专家数和实际专家对齐设置 |
| `DEEP_EP_A3_EXPAND_SLACK` | expanded 区域的容量系数，默认 `1.6`。路由集中时可提高 |
| `DEEP_EP_A3_SHMEM_BYTES` | 每 rank 的对称堆大小，单位为字节，默认 2 GiB |

构造阶段会检查工作区所需的堆容量。运行阶段如果新路由超出 expanded 区域，整组走 HCCL，并继续用该调用返回的 handle 做 combine 或 Cached Dispatch。带偏置、形状未通过 UB 或向量对齐检查的 combine 使用 PyTorch 归约。设置 `DEEP_EP_A3_FUSED_EPILOGUE=0` 可在保留 SHMEM 搬运的同时强制使用 PyTorch 归约。 [容量分配与回退逻辑](../deep_ep/buffers/ep_a3_fused.py)

## 性能复现与解读

下表来自 2026-12-17 对 V1.1 A3 后端的复测，使用保存 SHMEM 搬运布局的显式 handle。同组 HCCL 与 SHMEM 对比在同一台八卡机器上顺序采样，固定路由和容量测试与倾斜扫描分别使用不同节点。

脚本默认逐位核对 dispatch 的 token ID、路由掩码、载荷和权重，再用修改后的输入检查 Cached Dispatch，并与参考 combine 对拍。`--bias` 启用 BF16 偏置。`--num-tokens` 指每 rank 容量，实际输入为 `max(1, 容量 - 全局 rank)`。 [基准脚本](../scripts/a3_port/bench_ep_a3.py)

每轮在组同步后开始计时，计入调用、延迟 epilogue 和设备完成等待，取该轮最慢 rank 的耗时计算均值和 P95。`payload AlltoAllV` 按相同的对端分片传输 BF16 载荷。逻辑带宽用全组 BF16 路由载荷除以 rank 数和平均耗时，含本地路由，每条路由计一次。使用 `--flush-l2` 时，每个计时样本前在计时区间外清零 8 GB 缓冲区。

### 八卡固定路由

```bash
DEEP_EP_PORT_A3_PROFILE=0 DEEP_EP_A3_LOCAL_EXPERTS=112 \
  python scripts/a3_port/bench_ep_a3.py \
  --num-processes 8 --num-tokens 8192 --hidden 3584 --num-topk 8 \
  --num-experts 896 --expert-alignment 128 --unbalanced-ratio 1.0 \
  --seed 0 --warmups 3 --iters 6
```

普通 Dispatch 每轮接收同一个路由张量。SHMEM 的 `DEEP_EP_A3_ROUTE_CACHE=0` 每轮重建布局，`1` 允许复用固定路由布局。Cached Dispatch 和 Combine 都传入预先取得的 handle。用 `DEEP_EP_PORT_A3=hccl` 测基线，切换到 `fused` 后分别测两种缓存设置并追加 `--require-shmem`。

在 `hyper-parallel-cann9.1-env` 中按上述八卡参数重跑。所有 rank 均通过正确性校验。表中每格为均值 / P95，单位 ms，P95 基于 6 次采样。

| 后端 | Dispatch | Cached Dispatch | Combine | Payload AlltoAllV |
| --- | ---: | ---: | ---: | ---: |
| HCCL | 43.366 / 44.032 | 23.139 / 23.794 | 37.297 / 37.329 | 4.219 / 4.460 |
| SHMEM，路由缓存关闭 | 25.095 / 32.030 | 7.305 / 7.334 | 7.347 / 10.944 | 4.379 / 5.090 |
| SHMEM，固定路由缓存开启 | 9.621 / 13.533 | 7.367 / 7.398 | 6.381 / 6.429 | 4.150 / 4.193 |

开启隐式路由缓存后，SHMEM 普通 Dispatch 的均值从 25.095 ms 降到 9.621 ms。两组显式 Cached Dispatch 分别为 7.305 ms 和 7.367 ms，均复用了 handle 中保存的布局。

### 双卡带偏置

两种后端均通过逐位对拍。使用 128 token/rank 容量、hidden 1024、top-k 4、16 个专家、alignment 128，预热 3 次、采样 10 次。表中为均值 / P95，单位 ms。

```bash
DEEP_EP_A3_LOCAL_EXPERTS=8 python scripts/a3_port/bench_ep_a3.py --num-processes 2 \
  --num-tokens 128 --hidden 1024 --num-topk 4 --num-experts 16 \
  --expert-alignment 128 --warmups 3 --iters 10 --bias
```

| 后端 | Dispatch | Cached Dispatch | Combine | Payload AlltoAllV |
| --- | ---: | ---: | ---: | ---: |
| HCCL | 6.831 / 10.992 | 1.153 / 1.201 | 2.929 / 3.268 | 0.261 / 0.275 |
| SHMEM | 2.296 / 2.319 | 1.832 / 2.186 | 2.772 / 2.814 | 0.248 / 0.250 |

### 八卡 token 容量与倾斜扫描

两种后端用同一 seed、形状和参数扫描 `512 / 2048 / 8192` token 容量及目标倾斜系数 `1 / 2`。每个组合先过逐位对拍，再预热 3 次、采样 10 次。目标系数控制路由生成，实际倾斜以输出的 `rank_max_mean`（最大 rank 接收路由行数 ÷ rank 平均值）和 `expert_max_mean`（最大专家接收路由行数 ÷ 专家平均值）为准。

```bash
export DEEP_EP_A3_LOCAL_EXPERTS=112 DEEP_EP_A3_ROUTE_CACHE=1
export DEEP_EP_A3_EXPAND_SLACK=5 DEEP_EP_A3_SHMEM_BYTES=4294967296

bench_sweep() {
  python scripts/a3_port/bench_ep_a3.py \
    --num-processes 8 --hidden 3584 --num-topk 8 --num-experts 896 \
    --expert-alignment 128 --seed 0 --warmups 3 --iters 10 "$@"
}
DEEP_EP_PORT_A3=hccl bench_sweep --token-sweep 512 2048 8192 --ratio-sweep 1 2
for tokens in 512 2048 8192; do
  for ratio in 1 2; do
    if [ "$tokens" -eq 8192 ] && [ "$ratio" -eq 2 ]; then
      continue
    fi
    DEEP_EP_PORT_A3=fused bench_sweep --num-tokens "$tokens" --unbalanced-ratio "$ratio" --require-shmem
  done
done
DEEP_EP_PORT_A3=fused DEEP_EP_A3_EXPAND_SLACK=4 DEEP_EP_A3_SHMEM_BYTES=3221225472 \
  bench_sweep --num-tokens 8192 --unbalanced-ratio 2 --require-shmem
```

`--require-shmem` 将容量回退视为该场景失败。省略时，脚本用 `hccl-fallback` 显式标记回退结果。

两种后端的逐 rank 接收行数完全一致，12 个场景均通过逐位对拍。实测倾斜列依次给出 rank 和专家的最大值 / 均值。延迟列为均值 / P95，单位 ms。

| Token 容量 | 目标倾斜 | 实测倾斜（rank / 专家） | HCCL Dispatch | HCCL Cached Dispatch | HCCL Combine | SHMEM Dispatch | SHMEM Cached Dispatch | SHMEM Combine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1.050 / 2.863 | 9.250 / 13.209 | 1.870 / 1.934 | 4.224 / 4.379 | 3.311 / 4.557 | 2.331 / 2.404 | 2.014 / 2.091 |
| 512 | 2 | 3.576 / 5.727 | 10.241 / 11.484 | 4.177 / 5.134 | 4.274 / 4.907 | 3.507 / 3.574 | 3.282 / 5.221 | 2.764 / 4.060 |
| 2048 | 1 | 1.034 / 2.246 | 13.317 / 15.207 | 5.433 / 5.628 | 6.717 / 6.861 | 3.803 / 3.909 | 3.371 / 4.329 | 2.767 / 2.790 |
| 2048 | 2 | 3.470 / 4.492 | 31.055 / 31.798 | 16.806 / 17.476 | 10.543 / 10.703 | 6.043 / 6.166 | 5.608 / 6.868 | 4.580 / 4.948 |
| 8192 | 1 | 1.017 / 1.368 | 43.107 / 44.706 | 23.720 / 24.346 | 37.305 / 37.375 | 8.162 / 8.484 | 7.576 / 8.195 | 7.163 / 10.466 |
| 8192 | 2 | 3.474 / 3.953 | 96.514 / 99.767 | 57.194 / 58.171 | 45.733 / 46.020 | 18.255 / 18.314 | 17.702 / 17.750 | 13.978 / 14.735 |

SHMEM 各场景独立启动进程。8192 token、目标倾斜 2 的场景使用 3 GiB 对称堆和容量系数 4。其余场景使用 4 GiB 对称堆和容量系数 5。此前 4 GiB 堆的连续扫描在 8192 token、目标倾斜 2 时曾出现向量核异常（507035）。

### README 性能规格的 910C 复测

本节保留原有 A3 测试口径。当前工作区与 SGL 的同机、同路由 BF16 对照使用每 rank 16,384 个有效 token，另见[大容量规格复测](sgl_vs_deepep_ascend_a3.md#7-readme-大容量规格复测)。

下列命令沿用 README 的 EP8 形状，容量 16,384 token/rank、hidden 7168、top-k 6、256 个专家、alignment 128、无偏置，每 rank 预热 10 次并测量 50 次。按当前 A3 后端使用 BF16 dispatch 和 combine。SHMEM 使用 910C 的 48 个 AIV 和单机链路。

```bash
export DEEP_EP_A3_SHMEM_BYTES=4294967296 DEEP_EP_A3_LOCAL_EXPERTS=32
export DEEP_EP_A3_ROUTE_CACHE=1
python scripts/a3_port/bench_ep_a3.py --num-processes 8 \
  --num-tokens 16384 --hidden 7168 --num-topk 6 --num-experts 256 \
  --expert-alignment 128 --warmups 10 --iters 50 --flush-l2
```

按所选构建设置 `DEEP_EP_PORT_A3=hccl` 或 `fused`，后者追加 `--require-shmem`。本节测量 910C 的 BF16 EP8 端到端耗时。README 的 950DT 表采用 FP8 dispatch、外部 Clos 网络和通信阶段计时。

两个后端的各 rank 接收路由行数一致，八个 rank 均通过逐位对拍。SHMEM 全程使用对称堆，未触发 HCCL 容量回退。表中延迟为均值（P95），带宽为 BF16 逻辑带宽。

| 后端 | Dispatch | Cached Dispatch | Combine |
| --- | --- | --- | --- |
| HCCL | 97.746 ms（98.542 ms），14.41 GB/s | 69.276 ms（69.347 ms），20.34 GB/s | 107.437 ms（107.561 ms），13.11 GB/s |
| SHMEM | 19.443 ms（20.959 ms），72.47 GB/s | 18.612 ms（18.918 ms），75.70 GB/s | 17.130 ms（17.689 ms），82.25 GB/s |

### 跨节点 EP 扩展复测

每节点 8 张 910C，使用 HCCL 后端。各节点使用相同的 CANN 9.1、torch_npu 2.14 和宿主扩展。在各节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、`NNODES`，并为 `NODE_RANK` 分配从 0 起的唯一序号。依次将 `NNODES` 设为 1、2、4、8、16，对应 EP8、EP16、EP32、EP64、EP128。

```bash
export DEEP_EP_PORT_A3=hccl HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
# HCCL_SOCKET_IFNAME 和 GLOO_SOCKET_IFNAME 使用节点间可达的网卡。
python -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=8 \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --max-restarts=0 scripts/a3_port/bench_ep_a3.py \
  --num-tokens 16384 --hidden 7168 --num-topk 6 --num-experts 256 \
  --expert-alignment 128 --warmups 10 --iters 50 --flush-l2
```

使用 `torchrun` 时，每节点进程数由 `--nproc-per-node` 指定，专家划分、路由统计和计时汇总均使用全局进程组大小。扩展测试与单机容量测试采用同一计时口径。

下表保留此前的 HCCL 验证结果。行重排优化后各规模的同口径对照见[跨节点复测报告](a3_window_benchmark.md)。

五档 HCCL 复测均通过全 rank 逐位对拍。下表为 BF16 逻辑带宽，括号内为端到端延迟的均值 / P95。EP128 首轮有一张卡在分配参考张量时显存不足，换入空闲节点后按原规格重跑通过。

| EP 规模 | 节点数 | Dispatch | Cached Dispatch | Combine |
| --- | ---: | ---: | ---: | ---: |
| EP8 | 1 | 14.43 GB/s（97.641 / 98.099 ms） | 20.34 GB/s（69.262 / 69.314 ms） | 13.07 GB/s（107.837 / 107.959 ms） |
| EP16 | 2 | 13.74 GB/s（102.504 / 103.739 ms） | 19.48 GB/s（72.309 / 72.590 ms） | 12.65 GB/s（111.350 / 111.759 ms） |
| EP32 | 4 | 13.29 GB/s（105.960 / 108.067 ms） | 19.27 GB/s（73.068 / 73.272 ms） | 12.71 GB/s（110.805 / 111.109 ms） |
| EP64 | 8 | 12.86 GB/s（109.338 / 111.538 ms） | 18.64 GB/s（75.460 / 75.628 ms） | 12.67 GB/s（111.027 / 111.112 ms） |
| EP128 | 16 | 7.11 GB/s（197.346 / 202.433 ms） | 9.01 GB/s（155.892 / 157.973 ms） | 7.44 GB/s（188.600 / 190.377 ms） |

## 常见问题

| 现象 | 排查 |
| --- | --- |
| 后端检查输出 `EPBuffer` | 在启动 Python 前设置 `DEEP_EP_PORT_A3`。用 `python -c 'import deep_ep; print(deep_ep.__file__)'` 核对导入路径 |
| 导入失败或缺少 `A3Shmem` | 启用 CANN 环境并确认宿主扩展构建成功。使用 fused 时，在构建阶段设置 `DEEP_EP_A3_SHMEM_ROOT` |
| SHMEM 配置错误 | 先看错误报告中的 group rank 和原因。检查该 rank 的 `libshmem.so`、运行时库路径和对称区参数 |
| 初始化报 `A3 symmetric regions need ...` | 确认本地专家数和对齐配置，再依据报错中的所需字节数调整 `DEEP_EP_A3_SHMEM_BYTES` |
| 路由倾斜时频繁回退到 HCCL | 提高 `DEEP_EP_A3_EXPAND_SLACK` 以扩大 expanded 区域，并确保对称堆容纳扩大的工作区 |
| 容量测试报 NPU OOM | 检查每个 rank 的可用 HBM。参考对拍会分配额外张量，`--flush-l2` 在计时阶段还会分配 8 GB 缓冲区 |
| 小规模通过，扩大规模后超时 | 检查 `npu-smi info`、组内参数和集合通信顺序，并确认本轮进程使用未被占用的 `MASTER_PORT` |
