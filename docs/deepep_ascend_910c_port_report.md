# DeepEP-Ascend 910C（A3）适配与验证指南

## 选择后端

在 910C 上先用 **HCCL** 建立正确性基线，通过后再切换到 **SHMEM** 验证性能。在启动 Python 进程前设置 `DEEP_EP_PORT_A3`，各 rank 使用相同的后端设置。

| 场景 | 设置 | 数据路径 |
| --- | --- | --- |
| 首次部署、参考对拍和排错 | `DEEP_EP_PORT_A3=hccl`，别名 `1` | HCCL AlltoAllV 传输不等分片，PyTorch 负责布局和归约 |
| 单机通信优化 | `DEEP_EP_PORT_A3=fused`，别名 `shmem` | Ascend C AIV 通过 MTE 写入对端 expanded 槽位，满足条件时用 AIV 归约 |

已验证范围为单机 BF16 专家并行，覆盖 expanded dispatch、combine、Cached Dispatch、反向通信、专家权重预取和冗余专家 FP32 梯度归约。两个后端的专家权重预取和梯度归约均使用 HCCL。FP8、跨机 SHMEM、PP、Bucket 和 Engram 需要单独适配。 [A3 接口说明](../README.md#ascend-910c-a3-专家并行)

910C 的实测卡间链路为 HCCS/SIO。A5 原生 EP 路径依赖 UBMEM、UBC_CTP/URMA 和对应的 SIMT 能力。A3 在 `deep_ep.EPBuffer` 下选择独立的数据路径。 [HCCL 实现](../deep_ep/buffers/ep_a3.py) · [SHMEM 实现](../deep_ep/buffers/ep_a3_fused.py)

## 构建

2026-12-17 的验证环境为容器 `hyper-parallel-cann9.1-env`，单机 8 × Ascend 910C，CANN 9.1.0，Python 3.12.13，PyTorch 2.14.0+cpu，torch_npu 2.14.0。以下命令从仓库根目录运行。

### 公共环境

```bash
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

## SHMEM 容量与运行约束

`num_experts` 是 EP 组内的专家总数，须能被组大小整除。同一 fused EP 组的各 rank 使用相同的 `num_max_tokens_per_rank`、`hidden`、`num_topk` 和对称区配置。组内按相同顺序调用通信接口，并一致地传入或省略权重。每个进程同时最多持有一个 fused buffer，组内各 rank 都要调用 `destroy()`。Cached Dispatch 使用创建 handle 的 buffer，并保持原路由不变。

| 参数 | 作用 |
| --- | --- |
| `DEEP_EP_A3_LOCAL_EXPERTS`、`DEEP_EP_A3_EXPERT_ALIGNMENT` | 估算 expanded 区域的对齐填充。通常按每 rank 的本地专家数和实际专家对齐设置 |
| `DEEP_EP_A3_EXPAND_SLACK` | expanded 区域的容量系数，默认 `1.6`。路由集中时可提高 |
| `DEEP_EP_A3_SHMEM_BYTES` | 每 rank 的对称堆大小，单位为字节，默认 2 GiB |

构造阶段会检查工作区所需的堆容量。运行阶段如果新路由超出 expanded 区域，整组走 HCCL，并继续用该调用返回的 handle 做 combine 或 Cached Dispatch。带偏置、形状未通过 UB 或向量对齐检查的 combine 使用 PyTorch 归约。设置 `DEEP_EP_A3_FUSED_EPILOGUE=0` 可在保留 SHMEM 搬运的同时强制使用 PyTorch 归约。 [容量分配与回退逻辑](../deep_ep/buffers/ep_a3_fused.py)

## 性能复现与解读

正确性验收通过后，在同一台空闲八卡机器上采集端到端耗时。保持形状、路由参数、预热次数和采样次数一致，并保留基准的参考校验。

```bash
DEEP_EP_PORT_A3_PROFILE=0 DEEP_EP_A3_LOCAL_EXPERTS=112 \
  python scripts/a3_port/bench_ep_a3.py \
  --num-processes 8 --num-tokens 8192 --hidden 3584 --num-topk 8 \
  --num-experts 896 --expert-alignment 128 --unbalanced-ratio 1.0 \
  --seed 0 --warmups 3 --iters 6
```

用 `DEEP_EP_PORT_A3=hccl` 测基线。切换到 `fused` 后分别设置 `DEEP_EP_A3_ROUTE_CACHE=0` 和 `1`，测每轮重建布局与固定路由缓存命中两种情况。基准每轮 dispatch 都传入同一个路由张量，combine 复用预先取得的 handle。接口层的 Cached Dispatch 由正确性用例验收。 [基准脚本](../scripts/a3_port/bench_ep_a3.py)

基准默认逐位核对 dispatch 的 token ID、路由掩码、载荷和权重，再用修改后的输入检查 Cached Dispatch，并与参考 combine 对拍。加 `--bias` 可复测带偏置的 combine。空分片、反向通信与训练接口由独立回归覆盖。

每次采样在组同步后开始，计入调用、延迟 epilogue 和设备完成等待。取该轮最慢 rank 的耗时，再计算均值和 P95。`payload AlltoAllV` 按真实路由的逐对端分片传输 BF16 载荷。带宽统一采用全组 BF16 逻辑载荷除以 rank 数与耗时，含本地路由且每行计一次。此前基于 NPU 事件和跨 rank 平均值的结果使用另一套计时口径。

在 `hyper-parallel-cann9.1-env` 中按上述八卡参数重跑。所有 rank 均通过正确性校验。表中每格为均值 / P95，单位 ms，P95 基于 6 次采样。

| 后端 | Dispatch | Cached Dispatch | Combine | Payload AlltoAllV |
| --- | ---: | ---: | ---: | ---: |
| HCCL | 44.218 / 45.572 | 24.013 / 24.874 | 37.254 / 37.303 | 4.207 / 4.298 |
| SHMEM，路由缓存关闭 | 24.645 / 27.575 | 23.363 / 24.840 | 6.574 / 7.169 | 4.128 / 4.157 |
| SHMEM，固定路由缓存开启 | 9.700 / 15.028 | 7.979 / 8.162 | 7.248 / 10.265 | 4.151 / 4.179 |

双卡 SHMEM 带偏置用例也通过逐位对拍（128 token 容量，hidden 1024，top-k 4，16 个专家）。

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
DEEP_EP_PORT_A3=fused bench_sweep --token-sweep 512 2048 --ratio-sweep 1 2 --require-shmem
DEEP_EP_PORT_A3=fused bench_sweep --num-tokens 8192 --unbalanced-ratio 1 --require-shmem
DEEP_EP_PORT_A3=fused DEEP_EP_A3_EXPAND_SLACK=4 DEEP_EP_A3_SHMEM_BYTES=3221225472 \
  bench_sweep --num-tokens 8192 --unbalanced-ratio 2 --require-shmem
```

`--require-shmem` 将容量回退视为该场景失败。省略时，脚本用 `hccl-fallback` 显式标记回退结果。

实测均值如下，单位 ms。两种后端的逐 rank 接收行数完全一致，12 个场景均通过逐位对拍。设备上有其他进程驻留，以下为共享环境结果。

| Token 容量 | 目标倾斜 | Rank 最大 / 均值 | 专家最大 / 均值 | HCCL dispatch | HCCL cached | HCCL combine | SHMEM dispatch | SHMEM cached | SHMEM combine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1.050 | 2.863 | 21.345 | 3.552 | 4.423 | 3.379 | 3.111 | 2.644 |
| 512 | 2 | 3.576 | 5.727 | 19.949 | 8.605 | 4.165 | 4.241 | 3.610 | 7.977 |
| 2048 | 1 | 1.034 | 2.246 | 21.190 | 20.258 | 11.354 | 11.909 | 6.250 | 3.504 |
| 2048 | 2 | 3.470 | 4.492 | 53.646 | 28.732 | 21.469 | 7.871 | 12.889 | 13.611 |
| 8192 | 1 | 1.017 | 1.368 | 86.819 | 42.452 | 65.560 | 20.952 | 11.894 | 11.143 |
| 8192 | 2 | 3.474 | 3.953 | 155.073 | 84.955 | 81.218 | 18.586 | 18.223 | 14.136 |

8192 token、目标倾斜 2 的 SHMEM 用例在 4 GiB 堆的连续扫描中出现向量核异常（507035）。表中这一行来自独立进程复测，使用 `DEEP_EP_A3_EXPAND_SLACK=4` 和 `DEEP_EP_A3_SHMEM_BYTES=3221225472`，逐位对拍通过且未回退。

### README 性能规格的 910C 复测

下列命令沿用 README 的 EP8 形状，容量 16,384 token/rank、hidden 7168、top-k 6、256 个专家、alignment 128、无偏置，每 rank 预热 10 次并测量 50 次。按当前 A3 后端使用 BF16 dispatch 和 combine。SHMEM 使用 910C 的 48 个 AIV 和单机链路。

```bash
export DEEP_EP_A3_SHMEM_BYTES=4294967296 DEEP_EP_A3_LOCAL_EXPERTS=32
export DEEP_EP_A3_ROUTE_CACHE=1
python scripts/a3_port/bench_ep_a3.py --num-processes 8 \
  --num-tokens 16384 --hidden 7168 --num-topk 6 --num-experts 256 \
  --expert-alignment 128 --warmups 10 --iters 50 --flush-l2
```

按所选构建设置 `DEEP_EP_PORT_A3=hccl` 或 `fused`，后者可加 `--require-shmem` 检查回退。每轮在计时区间外清零 8 GB 缓冲区来刷 L2。带宽按 BF16 逻辑载荷及该轮最慢 rank 的端到端耗时计算。950DT 表采用 FP8 dispatch、外部 Clos 网络和通信阶段计时。本节比较单机 EP8，跨节点 HCCL 结果见下一节。

EP8 实测均值如下，括号内为 P95 延迟。两个后端的接收路由行数一致，八个 rank 均通过逐位对拍，SHMEM 未发生容量回退。测量时存在其他驻留进程。

| 后端 | Dispatch | Cached Dispatch | Combine |
| --- | --- | --- | --- |
| HCCL | 98.193 ms（99.609 ms），14.35 GB/s | 69.293 ms（69.409 ms），20.33 GB/s | 107.931 ms（108.089 ms），13.05 GB/s |
| SHMEM | 19.170 ms（19.678 ms），73.50 GB/s | 19.149 ms（20.139 ms），73.58 GB/s | 17.020 ms（17.329 ms），82.78 GB/s |

### 跨节点 EP 扩展复测

每节点 8 张 910C，使用 HCCL 后端。各节点使用相同的 CANN 9.1、torch_npu 2.14 和宿主扩展。在各节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、`NNODES`，并为 `NODE_RANK` 分配从 0 起的唯一序号。依次将 `NNODES` 设为 1、2、4、8、16，对应 EP8、EP16、EP32、EP64、EP128。

```bash
export DEEP_EP_PORT_A3=hccl HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=180
# HCCL_SOCKET_IFNAME 和 GLOO_SOCKET_IFNAME 使用节点间可达的网卡。
python -m torch.distributed.run --nnodes="$NNODES" --nproc-per-node=8 \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --max-restarts=0 scripts/a3_port/bench_ep_a3.py --num-processes 8 \
  --num-tokens 16384 --hidden 7168 --num-topk 6 --num-experts 256 \
  --expert-alignment 128 --warmups 10 --iters 50 --flush-l2
```

`--num-processes` 对应每节点的进程数。跨节点的专家划分、路由统计和计时汇总均使用全局进程组大小。以下跨节点数据与上节单机数据采用同一计算口径。

2026-12-17 五档 HCCL 复测均通过全 rank 逐位对拍。下表为 BF16 逻辑带宽，括号内为每轮最慢 rank 的平均端到端延迟。EP8 的 SHMEM 结果见上节。

| EP 规模 | 节点数 | Dispatch | Combine | Cached Dispatch |
| --- | ---: | ---: | ---: | ---: |
| EP8 | 1 | 14.25 GB/s（98.866 ms） | 13.10 GB/s（107.591 ms） | 20.33 GB/s（69.311 ms） |
| EP16 | 2 | 13.71 GB/s（102.765 ms） | 12.68 GB/s（111.078 ms） | 19.53 GB/s（72.143 ms） |
| EP32 | 4 | 13.37 GB/s（105.314 ms） | 12.71 GB/s（110.753 ms） | 19.23 GB/s（73.226 ms） |
| EP64 | 8 | 12.82 GB/s（109.756 ms） | 12.68 GB/s（110.912 ms） | 18.61 GB/s（75.573 ms） |
| EP128 | 16 | 7.27 GB/s（193.203 ms） | 7.78 GB/s（180.458 ms） | 9.27 GB/s（151.467 ms） |

## 常见问题

| 现象 | 排查 |
| --- | --- |
| 后端检查输出 `EPBuffer` | 在启动 Python 前设置 `DEEP_EP_PORT_A3`。用 `python -c 'import deep_ep; print(deep_ep.__file__)'` 核对导入路径 |
| 导入失败或缺少 `A3Shmem` | 启用 CANN 环境并确认宿主扩展构建成功。使用 fused 时，在构建阶段设置 `DEEP_EP_A3_SHMEM_ROOT` |
| SHMEM 配置错误 | 先看错误报告中的 group rank 和原因。检查该 rank 的 `libshmem.so`、运行时库路径和对称区参数 |
| 初始化报 `A3 symmetric regions need ...` | 确认本地专家数和对齐配置，再依据报错中的所需字节数调整 `DEEP_EP_A3_SHMEM_BYTES` |
| 路由倾斜时频繁回退到 HCCL | 提高 `DEEP_EP_A3_EXPAND_SLACK` 以扩大 expanded 区域，并确保对称堆容纳扩大的工作区 |
| 小规模通过，扩大规模后超时 | 检查 `npu-smi info`、组内参数和集合通信顺序，并确认本轮进程使用未被占用的 `MASTER_PORT` |
