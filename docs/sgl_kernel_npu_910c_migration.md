# 从 Ascend 950 迁移到 910C（A3）的 DeepEP 指南

本文对照 sgl-project/sgl-kernel-npu 的 `deep_ep`（`fb399e86`）与本仓库 DeepEP-Ascend V1.1 的 A3 适配，并在同一台 910C 上比较两套实现的 BF16 Normal 通信。[SGL 源码快照](https://github.com/sgl-project/sgl-kernel-npu/tree/fb399e86f378e6fce52ad4f548f6ac925c705c0a) · [本仓库的 A3 验证记录](deepep_ascend_910c_port_report.md)

[跨节点窗口复测](a3_window_benchmark.md)给出了 EP16 至 EP128 的 BF16 结果和依赖配置。[八卡对照](a3_sgl_benchmark.md)涵盖均匀与倾斜路由。两套 A3 实现的数据路径、接口和优化过程见[910C 适配对比报告](sgl_vs_deepep_ascend_a3.md)。4096 token/rank 的计数交换、stream barrier、输出复制和八卡复测数据见[长尾分析](sgl_vs_deepep_ascend_a3.md#6-4096-tokenrank-的-p95-长尾与发送重叠)。

## 先选迁移路线

| 现有系统 | 迁移办法 |
| --- | --- |
| SGLang 在 950 上用 `deep_ep.Buffer` | 继续用 SGL 版接口，在 910C 上构建 A3 wheel。先用 BF16 分别跑通 Normal 和 Low Latency，再恢复量化、算子融合和 NPU Graph。 |
| 训练或推理代码使用 DeepEP-Ascend V1.1 的 `deep_ep.EPBuffer` | 继续使用本仓库的 A3 后端。先用 HCCL AlltoAllV 对拍，单节点需要优化时再切 SHMEM。Cached Dispatch、训练反向通信及专家负载均衡接口可以沿用本仓库已验证的契约。 |
| 计划把 SGL 版接进现有 `EPBuffer` 调用方 | 同一 HCCS 超节点内，满足[窗口后端条件](a3_window_benchmark.md)时可选 `DEEP_EP_PORT_A3=window`。保留本仓 `deep_ep`，仅额外加载 SGL 的原生扩展和算子。 |

EP 通信的任务是把每条 token→expert 路由送到拥有该专家的 rank，专家计算完成后再把结果送回 token 所在 rank 并归约。下面的流程图只画通信与数据依赖，专家计算放在两次通信之间。

```mermaid
flowchart LR
    R["路由器给出专家 ID 和权重"] --> D["Dispatch 将 token 送到专家"]
    D --> E["本地专家计算"]
    E --> C["Combine 送回并归约"]
    D --> H["Handle 保存路由与接收布局"]
    H --> C
```

## SGL 版如何同时支持 950 和 A3

### 共用入口，分别选择模式、策略和设备实现

`Buffer` 从 PyTorch 的 NPU 进程组取得 HCCL 通信域名称，交给 `deep_ep_cpp.Buffer`。Python 负责选择策略，编译目标和 Host tiling 共同决定设备内核。**Normal / Low Latency 是工作模式，`default` / `ops` / `alltoall` 是策略，A3 / A5 是硬件目标。** [Buffer 初始化](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/buffer.py#L25-L137) · [策略映射](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/ep_strategy.py#L61-L89)

| `DEEP_USE_MODE` | Normal，适合训练前向通信或 prefill | Low Latency，适合 decode |
| --- | --- | --- |
| `default` | `deep_ep_cpp` 自定义 Normal 算子 | `deep_ep_cpp` 自定义 V2 算子 |
| `ops` | 同 `default` | `torch_npu.npu_moe_distribute_dispatch_v2` / `npu_moe_distribute_combine_v2` |
| `alltoall` | PyTorch 分布式 AlltoAllV 加 NPU 路由和重排 | PyTorch 分布式 AllToAll 加定容、填充和重排 |

若设置了 `DEEP_USE_MODE`，它会覆盖构造器传入的策略。`ops` 的 Low Latency 会补齐到 token 容量、构造 active mask，且 dispatch 需要 `topk_weights`。当前 `Buffer` 初始化它时使用 `hierarchy` 默认值。具体 `comm_alg` 由策略和相应 CANN 算子约束，不能把自定义 V2 路径的算法配置直接当成 `ops` 的支持矩阵。[Normal 策略](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py) · [Low Latency 策略](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/low_latency_strategy.py#L183-L459)

### Normal 的主链路

1. `get_dispatch_layout` 计算每个 rank、每个专家的 token 统计和路由标记。
2. 默认路径在 HCCL 全互通域内调用 `NotifyDispatch`，准备发送与接收计数、偏移和专家布局。Host 将接收头一次读回 CPU，以便分配输出，然后启动 `CamMoeDispatchNormal` 搬运 token。
3. `CamMoeCombineNormal` 读取 dispatch handle 中的位置元数据和原始路由权重，把专家输出送回原 rank 并进行加权归约。该默认路径的本地分支使用 handle 中的权重，迁移时要检查模型 runner 的加权位置，避免乘两次或漏乘。

A3 与 950 在上述流程中复用 Python API 和算子入口。两者都可经 HCCL 全互通路径执行，即使 EP 组跨物理节点，代码也可能走名为 `intranode_dispatch` 的函数。当前 Host 只有 910B 分支显式按节点拆分为 NVL/RDMA 子组，所以跨节点部署应核对实际 HCCS 拓扑与连通域。[HCCL 域划分与 Normal Host 流程](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L42-L105) · [Notify、读回与 Dispatch](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L318-L432) · [Combine 使用的权重与索引](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L376-L402)

### 设备侧差异

HCCL 窗口是一段供 EP 组内 rank 按约定访问的设备内存。可以把窗口中的数据区理解为存放 token 的位置，把状态区理解为标记数据是否到齐的位置。AIV 在设备上执行数据搬运和状态检查。

| 对比项 | Ascend 910C（A3） | Ascend 950（A5） |
| --- | --- | --- |
| 构建目标 | `deepep Ascend910_9382`，设备包走 `ops`；`ascend910_93` 是注册用的计算单元名 | `deepep Ascend950`，设备包走 `ops` 的 `ascend950` 分支；Host 启用 `__DAV_C310__`，融合路径另启用 `DEEPEP_USE_MX_FUSED_MOE` |
| HCCL 窗口地址 | `HcclOpResParam`。本端取 `localWindowsIn/Exp`，对端经 `remoteRes` 找对应窗口 | `HcclCombinOpParam`。以 `windowsIn[rank]` 定位，设备代码保留独立的 4 MiB MTE/状态前缀 |
| Normal kernel | Dispatch 选择 A3 的 `13000/13002` BF16/INT8 分支；Combine 有单轮和多轮 | Dispatch 选择 `150xx` 分支，增加标量 FP8、MXFP8 和 MXFP4；Combine 同样区分单轮和多轮，窗口地址与状态布局按 A5 处理 |
| 默认 Low Latency | `aclnnMoeLowLatencyDispatchV2` / `CombineV2` 使用 A3 V2 设备分支，常规通路为 `fullmesh_v1` | 相同的 Host 调用名，设备选择 A5 V2 分支。可用 A5 量化格式；选配的 CCU 或 Combine 通信量化有额外约束 |
| Normal 与 Low Latency 共用通信域 | 设置 `DEEPEP_HYBRID_DEPLOYMENT=1`，让两种模式的控制区彼此隔离 | 也有独立的 A5 hybrid 窗口布局，前缀和 selector 容量与 A3 不同 |

两个平台的默认 SGL 路径都用 HCCL 通信域和设备侧窗口。AIV 负责搬运和发布或检查状态。迁移内核时，窗口基址、状态地址、每轮偏移和同步顺序都属于协议的一部分。Hybrid 布局隔离的是控制区，两种模式仍共享 payload 区，所以切换模式前应完成上一轮通信，不能据此假定可以并发写同一个窗口。[构建目标](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/build.sh#L332-L409) · [A3/A5 地址解析](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/moe_distribute_base.h#L439-L513) · [Normal Dispatch tiling key](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.cpp#L10-L96) · [Normal Combine tiling key](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_combine_normal.cpp#L16-L51) · [V2 kernel](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/moe_low_latency_dispatch_v2.cpp) · [Hybrid 窗口定义](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/window_layout.h)

**与本仓库的 A3 路径对照。** 本仓库上游的 950 原生 `EPBuffer` 使用 HCOMM、UBMEM、UBC_CTP/URMA 和 DeepJIT 内核。迁到 910C 时，HCCL 版本以 AlltoAllV 和 PyTorch 布局及归约作为基线，SHMEM 版本在单节点让 Ascend C AIV 通过 MTE 直写对端 expanded 槽，形状超出工作区时全组回退到 HCCL。SGL 版默认走自定义 HCCL 窗口算子。SGL 的 `DispatchFFNCombine` 内部也有名为 `HcclShmem` 的封装，其窗口所有权来自 HCCL，和本仓库由 `DEEP_EP_A3_SHMEM_ROOT` 加载的 SHMEM 库是两套实现。[本仓库 A3 数据路径](deepep_ascend_910c_port_report.md#选择后端) · [本仓库 Cached Dispatch 和回退](deepep_ascend_910c_port_report.md#shmem-容量与运行约束) · [SGL 的 HCCL 窗口封装](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/dispatch_ffn_combine_kernel/utils/hccl_shmem.hpp)

## 迁移步骤

### 1. 按设备重新构建 wheel

使用与目标驱动匹配的 CANN、PyTorch 和 torch_npu，在单独的 Python 环境构建并安装。上游 CI 对 A3/A5 均配置了 CANN 9.1.0 和 9.2.0 的矩阵。`Ascend910_9382` 是该构建脚本接受的 A3 目标，`910C` 会被规范化为它。若设备查询显示 `Ascend910_9392`，仍使用脚本接受的 A3 目标，先在实际设备上做导入和通信对拍。CI 的硬件配置与这台机器的拓扑、固件和算子支持需要分别核对。[上游构建检测](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/build.sh#L193-L242) · [目标别名](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/build.sh#L248-L296) · [A3 CI](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/.github/workflows/pr-test-deepep-npu.yml#L54-L111) · [A5 CI](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/.github/workflows/pr-test-deepep-npu.yml#L731-L778)

```bash
git clone https://github.com/sgl-project/sgl-kernel-npu.git
cd sgl-kernel-npu
git checkout --detach fb399e86f378e6fce52ad4f548f6ac925c705c0a

# 使用本机 CANN 的实际安装路径。
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 在 910C 的独立构建目录和环境执行。
bash build.sh -a deepep Ascend910_9382

# 在 950 的独立构建目录和环境中，将上一条构建命令替换为：
# bash build.sh -a deepep Ascend950

# 选择本次生成的 A3 wheel；新 checkout 的 output/ 应只有一份 DeepEP wheel。
python -m pip install output/deep_ep*.whl
site_dir=$(python -m pip show deep-ep | awk '/^Location:/{print $2}')
(
  cd "$site_dir"
  ln -s deep_ep/deep_ep_cpp*.so .
)
python -c 'import deep_ep, deep_ep_cpp; print(deep_ep.__file__); print(deep_ep_cpp.__file__)'
```

构建产物包含 Python、pybind Host 扩展和 `vendors/hwcomputing` 自定义算子。950 的 Host CMake 日志也可能显示 `Ascend910_9382`，这是该脚本复用的 Host 配置。判定 950 包时应同时查看请求的 `Ascend950`、`DEEPEP_IS_A5_BUILD`、算子编译的 `ascend950` 以及实际运行的设备。若报 ACLNN 算子找不到，先查实际导入的 `deep_ep_cpp` 路径、同一 wheel 中的 `libcust_opapi.so`、`ASCEND_CUSTOM_OPP_PATH` 和 CANN 版本。[构建及打包](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/build.sh#L518-L633) · [wheel 的加载逻辑](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/__init__.py)

本次在共享目录构建时，生成的 `CMakePresets.json` 无法解析。把同一份源码放到容器本地目录后，原构建命令成功生成了 A3 wheel。

### 2. 先跑通 BF16，再改量化和 runner

按固定提交的 **公开 `Buffer` 签名** 配置。直接调用 `Buffer.dispatch(quant_mode=...)` 会因为缺少这个形参报错。README 和 API 文档中的部分样例使用了该写法，但策略层接受的参数并未暴露到这个公开方法。`fused_deep_moe(quant_mode=...)` 是另一条接口。 [Normal 公开参数和量化解析](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/buffer.py#L296-L403) · [量化参数校验](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/utils.py#L41-L79)

| 调用或配置 | 910C（A3） | 950（A5） |
| --- | --- | --- |
| Normal，三个量化开关都为 `False`，取消旧 INT8 环境变量 | BF16，默认 | BF16，默认 |
| Low Latency，显式 `use_fp8=False`，另外两个开关也为 `False` | 默认策略 BF16 | 默认策略 BF16 |
| 默认策略 `use_fp8=True` | **INT8 动态量化**，每 token 一个 FP32 scale | **E4M3 FP8**，每 token 一个 FP32 scale |
| `use_mxfp8=True` 或 `use_mxfp4=True` | 当前量化表拒绝 | A5 默认策略对应 MXFP8 或 MXFP4。每 32 元素一个 E8M0 scale，FP4 为打包数据 |

Low Latency 的直接 API 默认 `use_fp8=True`，因此 BF16 冒烟必须显式关闭。三个量化开关最多打开一个。选 MX 时显式设 `use_fp8=False` 并打开目标 MX 开关。固定提交的默认 Low Latency 量化解析未将 `use_ue8m0` 作为 MXFP8 别名传给 resolver，也没有 Normal 的旧 INT8 环境变量回退。`ops` 则另走 torch_npu 的旧布尔组合，需单独验证。收到 `(data, scale)` 时，专家 GEMM 要按实际 dtype、scale 类型及粒度读入。迁移 W8A8 和 FP8 模型时，通信激活量化、专家权重格式和 runner 要一起对拍。 [设备量化映射](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/device_info.py) · [Low Latency 公开传参](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/buffer.py#L633-L712) · [默认策略和 ops 策略](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/low_latency_strategy.py)

### 3. 对齐路由、handle 和同步

- **布局与计数。** Normal 先调 `get_dispatch_layout(topk_idx, num_experts)`。使用连续的 BF16 token、有效且连续的整型路由与 FP32 路由权重，所有 rank 使用相同的专家数和专家分片规则。`MOE_EXPERT_TOKEN_NUMS_TYPE=1` 表示逐专家计数，`0` 表示前缀和。下游 grouped GEMM 按其接口选择计数或端点。Decode 只对 `recv_count` 指出的有效行做专家计算。
- **Handle。** SGL 默认 Normal 可把 dispatch 返回的 handle 交给 combine。传入非空 handle 再做 Normal dispatch 会抛出异常。现有 `EPBuffer` 的 Cached Dispatch 要保留原实现或在 SGL 侧另做布局缓存。不同策略和模式的 handle 分开保管。适配前先用恒等专家验证 combine 与原 token 上各条有效路由权重和相乘的参考结果。
- **完成语义。** 先让通信、专家计算和 combine 在同一条 stream 顺序执行。固定提交里的 `EventOverlap.current_stream_wait()` 是空实现，默认 V2 Host 返回的接收 hook 也是空函数。移植依赖异步 hook、跨 stream 或 NPU Graph 的代码时，应独立验证真实的完成点、张量生命周期和缓冲区复用。现有 `EPBuffer` 的延迟 epilogue 由该实现自己的 `.wait()` 契约驱动。
- **窗口容量。** 每个 rank 在建通信域前统一配置实际 HCCL buffer、EP 大小、每 rank token 上界和 shared expert 设置。用 tiling 报错中的所需大小校验容量，保留对齐、控制区和多轮双缓冲空间。`DEEPEP_HCCL_BUFFSIZE` 对 SGL 版库主要是预检参数，实际窗口以框架建立的 HCCL 进程组为准。先使两种模式各自通过，再在同一通信域开启 hybrid 测交替调用。

[Normal 默认 handle](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L172-L241) · [权重归约与恒等专家测试](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/tests/python/deepep/test_common.py#L23-L82) · [EventOverlap 实现](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/utils.py#L14-L35) · [V2 返回值](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L1003-L1035) · [HCCL 窗口容量检查](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_host/cam_moe_dispatch_normal_tiling.cc#L638-L673)

### 4. 最后恢复 fused MoE

| SGL 融合模式 | A3 迁移时要核对的契约 |
| --- | --- |
| `FUSED_DEEP_MOE`，`fuse_mode=1` | A3 和 A5 共用入口名，设备包内是不同算子版本。A3 legacy 走既有置换权重，Host 将 scale 转 FP32，返回的第二项是每本地专家×来源 rank 的接收计数。A5 MX 路径使用自己的权重及 scale 规格，第二项是本地逐专家 token 计数。A5 的 SiTU 迁到 A3 时，评估 A3 MegaMoE 或拆分 FFN。 |
| `DISPATCH_FFN_COMBINE`，`fuse_mode=2` | A3 的单独融合路径。当前 A5 的 MX 构建从自定义算子包中移除了该算子的 Host/op API，不能据 Python 枚举存在来推定 950 wheel 可以执行。 |
| `MEGA_MOE`，`fuse_mode=3` | 经 `cann_ops_transformer.ops.mega_moe` 调用，上游要求 CANN 9.2.0。A3 用 BF16/INT8 模式和容量填充、active mask；A5 用指定 MX 格式和实际 token 长度，仍在各 rank 保持一致的容量上界。重新准备权重布局、scale 和所需 bias。 |

SGLang 部署时先验证 `--moe-a2a-backend deepep`。Prefill 和 Decode 分离时，分别选择 `--deepep-mode normal` 与 `low_latency`。同进程用 `auto` 前，检查是否会在同一 EP 组调用两种模式，并据此启用 hybrid 窗口。融合开关、模型量化和 NPU Graph 单独验收。[融合模式与张量契约](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/doc/FUSED_DEEP_MOE.md) · [A5 Host 选包](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_host/CMakeLists.txt#L4-L46) · [SGLang Ascend EP 配置](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/expert_parallelism.mdx#ascend-npu-guidance)

### 5. 哪些 SGL 实现值得复用

本节比较实测用的 `fb399e86` 与本仓库当前 A3 代码。另核对了 SGL 主分支 `8b2fa19`，其 DeepEP Host、设备内核和 Python 实现与实测版本相同，变化集中在测试和说明文档。[SGL 主分支提交](https://github.com/sgl-project/sgl-kernel-npu/commit/8b2fa19c12068404edba6ec0d5c79723b95cf00f)

#### 三条路径的实现差异

| 环节 | SGL 默认 Normal | 本仓库 A3 HCCL | 本仓库 A3 SHMEM |
| --- | --- | --- | --- |
| 生成路由布局 | `DispatchLayout` 在 AIV 上计算逐专家计数、去重后的逐 rank 计数和每条路由在发送专家段内的位置 | PyTorch 按目标 rank 排序，交换 split 与路由元数据，接收端按专家重排 | 读回路由 ID，Host 用 NumPy 稳定排序，HCCL 汇总计数，再计算对齐槽位和 MTE 计划 |
| 交换计数并写出激活 | `NotifyDispatch` 在 HCCL 窗口交换计数和偏移，Host 一次读回接收头。Dispatch 核把激活写入发送端窗口，接收端读取各源 rank 的窗口，写入按专家连续排列的输出 | 按 split 执行 AlltoAllV，再 scatter 到对齐后的专家槽 | 将展开后的发送行以 MTE put 直写远端对称区。接收端依据记录构建 handle，并复制有效输出区间 |
| 接收索引与 Cached Dispatch | 用逐行 `(源 rank, 源 token, top-k slot)` 和算子私有 handle 做默认 Combine。默认 Dispatch 接口传入 handle 会抛出错误 | handle 保存通信 split 和收发行映射。Cached Dispatch 可重新发送激活和权重 | handle 保存 MTE 计划、逐 token 的 expanded 槽以及逐 rank 和专家的计数。Cached Dispatch 支持换激活和权重 |
| Combine | 通过原始路由把专家输出送回，核内按原 top-k 权重做 FP32 乘加，最终转回输出 dtype | 反向 AlltoAllV，按槽归位，按目标 rank 分组归约 | 回写源 token 的 top-k 槽，再用 A3 epilogue 或 PyTorch 归约。两条本仓库路径的 `topk_weights` 参数表示另行回传的权重数据 |
| 同步与输出生命周期 | 状态位、发送端窗口、轮次和写读顺序构成协议。当前 Python `EventOverlap.current_stream_wait()` 是空实现 | 进程组通信加 `EPBuffer` 事件和延迟 epilogue | pre-barrier 保护接收区清理，post-barrier 保证远端写入可见，`record_stream` 和设备事件管理工作区与数据寿命 |

[SGL 布局与接收头](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L287-L346) · [SGL 写入发送窗口并读取远端窗口](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L722-L787) · [SGL Combine 乘加](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_combine_normal.h#L356-L416) · [本仓库 HCCL 路径](../deep_ep/buffers/ep_a3.py) · [本仓库 SHMEM 路径](../deep_ep/buffers/ep_a3_fused.py) · [EPHandle 字段](../deep_ep/buffers/ep.py)

#### 建议复用的边界与顺序

1. **优先移植 `DispatchLayout` 的分核计数和前缀算法。** 每个 AIV 按连续 token 分块，在核内计数。各核的专家计数形成前缀后，按原 token 和 top-k slot 顺序生成 `sendTokenIdxSmall`。同一专家的接收槽都可拆成三个部分。

   ```text
   接收槽 = 目标 rank 内对齐后的专家起点 + 此专家内此前源 rank 的计数 + 本源 rank 内的路由序号
   ```

   SGL 的 `NotifyDispatch` 另外处理多轮偏移。本仓库的 `compute_layout` 已计算前两项，适合先提取 SGL 的核内局部计数和有序位置生成，再补本仓库的有效路由掩码、对齐、同 token 同目标 rank 的首槽标记及 MTE 计划。可以沿用本仓库的 A3 DeepJIT 编译和启动方式，单独验证布局核。SGL 的整段 OPP 实现还绑定了专用 tiling、UB 和 workspace 规格。只替换直方图而把排序、槽位和计划继续留在 Host，仍会经过现有的路由往返。第一版可保留 HCCL 计数交换，让设备生成槽位和计划，Host 只读一次容量判定或输出分配所需的统计。Profiler 中本仓库优化后发送布局仍为 **5.478 ms**，SGL 的发送布局调用区间为 **0.275 ms**，另有 **0.473 ms** 的路由通知核。不同字段和通信协议决定了这两段耗时的适用范围。 [SGL 分核计数与位置生成](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/dispatch_layout.h#L149-L225) · [本仓库布局与容量检查](../deep_ep/buffers/ep_a3_fused.py) · [A3 JIT launch 示例](../csrc/kernels/a3/fused.hpp)

2. **复用接收侧就地产生索引的方式。** SGL 接收 MTE 在写出专家行时，同时写出三元组。本仓库在搬运时已经带上源 token、top-k slot 和权重，接收后仍要扫描、排序、scatter 和压缩成 `recv_src_metadata`，本轮约 **2.527 ms**。可先做一个 NPU 接收 epilogue，直接从 `(global_token, k, expanded_row)` 生成槽表、去重 token、`master_idx` 和逐源 rank 前缀。每条有效路由的键为 `global_token * top_k + k`，同 token 路由到同一 rank 的多个专家依靠不同 k 保持独立。公开 handle 继续提供现有 metadata 与权重字段，接收区哨兵、合法行数及空专家填充也纳入对拍。后续可让专用回传计划直接消费紧凑记录，再衡量减少重排能节省多少时间。 [SGL 同时写出 token 和索引](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L734-L764) · [本仓库接收 metadata](../deep_ep/buffers/ep_a3_fused.py#L305)

3. **再考虑融合发送重排与 MTE。** SGL 在设备核里按路由直接从原始激活取行，并写入发送窗口。本仓库先用 `index_select` 物化发送行，再由通用 SHMEM MTE 核读取。可将 SGL 的核内取行思路用到专用 SHMEM Dispatch 核，将源 token 索引作为计划输入。保留现有连续分块计划作为基线，测量减少中间大张量的收益与随机读造成的开销。此轮 SGL 搬运核约 **2.974 ms**，本仓库约 **2.682 ms**，按完整 Dispatch 结果决定是否采用。 [SGL 核内取行](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h#L432-L477) · [本仓库 MTE 内核](../deep_ep/include/deep_ep/impls/a3/shmem_plan.hpp)

4. **SGL 整套路径适合做独立推理后端。** 若目标为 BF16 推理且调用方能接受 packed 专家行，可直接用独立构建的 SGL wheel。若接到现有 `EPBuffer`，须从可信的逐专家计数和 `expand_idx_out` 重建 expanded 槽。固定提交的 C++ 会为 `recv_topk_idx` 和 `recv_topk_weights` 分配 `empty`，这条 `CamMoeDispatchNormal` 调用没有写入这两个张量。零接收时还会为 payload 分配一行，需要按真实计数裁剪。每次 Dispatch 会更新 Buffer 的 `real_max_bs`，Combine 读取该值，跨形状多 handle 重叠要单独验收。适配层还需核对加权与 BF16 舍入、跨 stream 完成点、Cached Dispatch 和训练梯度语义，并将这些转换计入端到端结果。 [SGL 输出分配及索引](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L333-L432) · [SGL Combine Host 实现](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/deep_ep.cpp#L570-L626) · [SGL 默认策略的 handle 和权重](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L376-L402)

移植 SHMEM 局部算子时沿用两道 barrier 作为正确性基线。若后续试验每个对端独立发布就绪状态，应同时覆盖 MTE 写入可见性、空分片、连续调用的状态轮换与工作区重用。验收从槽位对拍开始，覆盖空 token、非法专家 ID、同目标 rank 多路由、跨 rank token 数不等、对齐 1/128、容量回退、显式 handle 重放和跨 stream，再跑 256 / 4096 token 的八卡 BF16 对照。把 SGL 源文件引入时，保留适用的 MIT 版权与许可证声明，逐文件核对随迁的 CANN 或其他第三方依赖。 [本仓库子组与缓存回归](../tests/ep/test_ep_a3.py) · [SGL 顶层 MIT 许可证](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/LICENSE)

## 验证与 benchmark

下面命令在空闲、已分配给测试的节点上运行。两个单模式脚本由自身启动 worker，先用 2 个本地 rank，再按实际可见设备数改成 8。环境示例中的 HCCL buffer 为冒烟测试起点，若 tiling 提示容量不足，以实际形状和进程组的所需值调整。两个单模式脚本省略量化选项时采用 BF16，混合脚本内置一段 `use_fp8=True` 的 Decode，用于检测模式交替，A3 上该段实际走 INT8。

```bash
export DEEP_USE_MODE=default
export MOE_EXPERT_TOKEN_NUMS_TYPE=1
export HCCL_BUFFSIZE=2300
unset DEEP_NORMAL_MODE_USE_INT8_QUANT MOE_ENABLE_CCU DEEPEP_HYBRID_DEPLOYMENT

# Normal，BF16
python tests/python/deepep/test_intranode.py --num-processes 2 --num-tokens 128

# Low Latency，BF16。加 --use-fp8 则测试 A3 INT8 / 950 标量 FP8。
python tests/python/deepep/test_low_latency.py --num-processes 2 --num-tokens 32

# 同一进程交替调用两种模式，单独验收窗口与状态切换。
DEEPEP_HYBRID_DEPLOYMENT=1 HCCL_BUFFSIZE=3000 \
  python tests/python/deepep/test_normal_and_low_latency.py \
    --num-processes 2 --normal-num-tokens 128 --low-latency-num-tokens 32 --test-loop 10
```

| 阶段 | 验收内容 |
| --- | --- |
| BF16 正确性 | 比对逐专家接收数、token 源 rank 和位置、combine 的数值。加入空专家、路由倾斜、不同 rank 的 token 数。`-1` 先按目标策略确认是否支持，再覆盖掩码路由。 |
| 量化和融合 | 按策略确认返回 dtype、scale 形状和有效 slot；量化输出与 BF16 参考对拍，融合输出与分阶段输出对拍。分别记录误差、溢出和 NaN。 |
| 长稳和拓扑 | 先单节点，再验证跨节点的 HCCL 通信域；在动态 token 下多轮交替 Normal / Low Latency，检查窗口复用、超时与进程同步。 |
| 性能归因 | 同一批路由、token/容量、hidden、top-k、EP 大小、量化和计时边界下分别测 dispatch、combine 和完整 MoE，记录最慢 rank 的中位数 / P95。Cached Dispatch 作为本仓库 A3 的独立场景计时。 |

SGL README 的 A3 Normal 数据来自 384 SuperPOD 上的 INT8 dispatch、BF16 combine，配置为 4096 token、hidden 7168、top-8。Low Latency 表对应 128 token 和相同精度组合。其测试辅助函数有 NPU event 计时，本仓库 A3 benchmark 还计端到端调用、延迟 epilogue 和设备等待。公开 950DT 的 BF16 combine 与 FP8 dispatch 又使用不同的容量、拓扑与计时边界。以这些公开数字了解各自的场景，同口径实测后再比较硬件或实现收益。[SGL 发布数据](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/README.md#deepep-ascend-performance) · [SGL 计时实现](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/tests/python/deepep/utils.py#L72-L115) · [SGL 混合模式测试](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/tests/python/deepep/test_normal_and_low_latency.py) · [本仓库 910C benchmark](deepep_ascend_910c_port_report.md#性能复现与解读) · [本仓库 950DT 发布数据](../README.md#performance)

### 单机八卡 BF16 同口径对照

测试日期为 2026-12-18。三条路径在同一台 Ascend 910C（`Ascend910_9392`，八个逻辑设备）的 `hyper-parallel-cann9.1-env` 容器串行运行。环境为 CANN 9.1.0、Python 3.12.13、PyTorch 2.14.0 和 torch_npu 2.14.0。SGL 固定为 `fb399e86`，本仓库固定为 `c6f1477b`。六个用例开始前和结束后均确认 NPU 空闲，运行中的设备进程采样均只记录到本次 benchmark 的 worker。六个用例的逐路由 BF16 对拍和 Combine 对拍均通过，SHMEM 各次调用均使用 SHMEM 后端。

- 三条路径使用同一组输入和路由。每 rank 分别使用 256、4096 个有效 token，容量等于有效 token 数。hidden 7168、top-6、共 256 个专家、每 rank 32 个专家、对齐 1、无偏置。路由均匀，每 rank 收到 1536 或 24576 条 token→expert 路由。Dispatch 和 Combine 的有效载荷均为 BF16。六个路由权重为四个 1/8 和两个 1/4，便于对拍加权结果。
- 每个阶段预热 10 次，采样 30 次，复用已分配的通信区，采样间不主动清 L2。采样前在计时区外做 EP barrier 和设备同步，用主机单调时钟计入 API 调用、延迟 epilogue 和返回后的设备同步。每个样本取八个 rank 中的最长耗时，再统计均值、中位数和 P95。
- 普通 Dispatch 包含路由布局。SGL 每次都调用 `get_dispatch_layout`，本仓库 SHMEM 关闭隐式路由缓存。Cached Dispatch 使用首次 Dispatch 的 handle 和给定的激活、权重，单独计时。该 SGL 默认路径在收到 Dispatch handle 时会抛出 `NotImplementedError`。[SGL 默认 Dispatch 分支](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/python/deep_ep/deep_ep/strategies/normal_strategy.py#L162-L226)
- 主表中的 Combine 从未加权的 BF16 专家输出开始，计入权重乘法、回传和归约。SGL 在算子内乘原始路由权重，本仓库在调用 Combine 前显式乘权重，两种实现都把乘法计入这一列。本仓库还补测以已加权的 BF16 专家输出为起点的 Combine API 延迟。专家 FFN 与端到端 MoE 的耗时需要另测。
- 有效带宽按 `token/rank × top-k × hidden × 2 字节 ÷ 平均延迟` 折算，256 和 4096 token 对应每 rank 22,020,096 和 352,321,536 字节。分子包含八分之一的本地路由，每条路由计一次。物理链路流量还取决于各实现的去重、聚合和元数据。延迟越小越好，有效带宽越大越好。

#### Dispatch 与 Combine 实测

延迟列依次为均值、中位数和 P95，单位为毫秒。带宽以十进制 GB/s 表示，由延迟均值折算。

| Token/rank | 后端 | Dispatch 延迟（ms） | Dispatch 有效带宽（GB/s） | Combine 含加权延迟（ms） | Combine 有效带宽（GB/s） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | SGL Normal | 1.519 / 1.238 / 2.538 | 14.50 | 0.502 / 0.499 / 0.550 | 43.84 |
| 256 | A3 HCCL | 5.909 / 5.779 / 6.022 | 3.73 | 2.537 / 2.537 / 2.574 | 8.68 |
| 256 | A3 SHMEM | 8.227 / 7.762 / 10.866 | 2.68 | 0.863 / 0.845 / 0.988 | 25.52 |
| 4096 | SGL Normal | 4.438 / 4.001 / 6.392 | 79.39 | 4.262 / 4.286 / 4.450 | 82.67 |
| 4096 | A3 HCCL | 25.345 / 24.443 / 29.656 | 13.90 | 23.337 / 23.332 / 23.384 | 15.10 |
| 4096 | A3 SHMEM | 14.398 / 13.227 / 23.130 | 24.47 | 4.878 / 4.808 / 4.999 | 72.23 |

两种形状下，SGL Normal 的普通 Dispatch 和含加权 Combine 均值最低。4096 token/rank 时，SHMEM 的普通 Dispatch 和含加权 Combine 分别耗时 14.398 ms 和 4.878 ms，约为 SGL 的 3.24 倍和 1.14 倍。256 token/rank 时，本仓库 HCCL 的普通 Dispatch 比 SHMEM 更快，SHMEM 的含加权 Combine 更快。本轮测量了完整调用，布局、搬运和归约各自的耗时需要分段 profile 才能确定。

下表从已加权的专家输出开始计时，测量本仓库 Combine API 的回传和归约。以 4096 token/rank 为例，SHMEM 的该项均值为 4.186 ms，将权重乘法计入后为主表的 4.878 ms。

| Token/rank | 后端 | Combine API 延迟（ms，均值 / 中位数 / P95） | 有效带宽（GB/s） |
| ---: | --- | ---: | ---: |
| 256 | A3 HCCL | 2.607 / 2.461 / 3.703 | 8.45 |
| 256 | A3 SHMEM | 0.749 / 0.750 / 0.780 | 29.40 |
| 4096 | A3 HCCL | 22.739 / 22.734 / 22.793 | 15.49 |
| 4096 | A3 SHMEM | 4.186 / 4.181 / 4.242 | 84.17 |

#### Cached Dispatch 实测

表中倍数为同后端、同形状下普通 Dispatch 均值除以 Cached Dispatch 均值。

| Token/rank | 后端 | 延迟（ms，均值 / 中位数 / P95） | 有效带宽（GB/s） | 普通 / Cached 延迟比 |
| ---: | --- | ---: | ---: | ---: |
| 256 | SGL Normal | 不适用 | — | — |
| 256 | A3 HCCL | 1.498 / 1.498 / 1.534 | 14.70 | 3.94× |
| 256 | A3 SHMEM | 1.374 / 1.359 / 1.417 | 16.03 | 5.99× |
| 4096 | SGL Normal | 不适用 | — | — |
| 4096 | A3 HCCL | 15.679 / 15.578 / 16.317 | 22.47 | 1.62× |
| 4096 | A3 SHMEM | 4.650 / 4.631 / 4.837 | 75.76 | 3.10× |

### 4096 token/rank 普通 Dispatch 分段优化

沿用上节 BF16、hidden 7168、top-6、256 专家和对齐 1 的配置，在同一台空闲八卡 910C 上重新测量 SGL Normal、A3 HCCL 和修改前后的 A3 SHMEM。普通 Dispatch 继续关闭 SHMEM 隐式路由缓存。先用 `torch_npu.profiler` Level 1 采集每个 rank 的 CPU 和 NPU 时间线，再关闭 profiler 做正式计时。

#### Profiler 分段

每条路径预热 5 次，采集 8 次。每次选端到端调用最慢的 rank，再对该 rank 的各段耗时取中位数，单位为 ms。发送布局使用调用区间，算子和 barrier 使用设备执行区间。接收 metadata 从 post-barrier 完成后起算，避免重复计入等待搬运的时间。各列中位数可来自不同样本，端到端列也包含表中未展开的输入重排、输出复制和调用开销。

| 路径 | 发送布局 | SGL 路由通知核 | 搬运核 | SHMEM 前 / 后 barrier | SHMEM 接收 metadata | 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGL Normal | 0.275 | 0.473 | 2.974 | — | — | 4.390 |
| A3 SHMEM 修改前 | 8.267 | — | 2.687 | 0.009 / 0.032 | 2.531 | 15.503 |
| A3 SHMEM 优化后 | 5.478 | — | 2.682 | 0.106 / 0.027 | 2.527 | 13.083 |

SGL 的 `DispatchLayout` 核本身约 0.057 ms，`NotifyDispatch` 交换接收计数，`CamMoeDispatchNormal` 核的时间包含核内等待。修改前 A3 SHMEM 的主要开销来自发送布局，包括 NPU 索引、排序和计数、跨 rank 的计数交换、动态形状读回及生成 MTE 搬运计划。两条路径的搬运核都约为 3 ms，SHMEM 优化后发送布局中位数减少 2.789 ms，接收 metadata 约为 2.53 ms。

修改前最慢 rank 的两道显式 barrier 合计中位数为 0.044 ms。按所有 rank 统计，两道 barrier 的合计 P95 在优化前后分别为 3.627 ms 和 6.425 ms，等待主要出现在 pre-barrier。该时间包含先到的 rank 等待其余 rank，且来自每组 8 次带采集开销的运行。Host 同步等待也覆盖已提交的搬运及其他操作，直接将 Host 等待时间相加会重复计时。

#### 优化内容

将发送布局中的路由筛选、整数稳定排序、对齐偏移和 MTE 计划生成改为批量 NumPy 运算。4096 token/rank 下复制约 192 KiB 的路由 ID 到 Host，BF16 激活留在 NPU。跨 rank 的专家计数继续通过 HCCL 交换，保留容量检查和整组回退。前置 barrier 仍在清理接收区之后、写入之前，后置 barrier 仍在接收端读取之前。对齐、同一专家内的路由顺序和 Cached Dispatch 的显式 handle 契约保持一致。[SHMEM 布局与搬运实现](../deep_ep/buffers/ep_a3_fused.py)

#### 优化后八卡复测

每个阶段预热 10 次、采样 30 次，采用上节相同的八卡最大值计时和逻辑带宽口径。延迟列分别给出均值和 P95，单位为 ms。Combine 含权重乘法。各次运行前后检查设备空闲，运行期间检查 NPU 进程。

| 路径 | Dispatch 延迟 | Dispatch GB/s | Combine 延迟 | Combine GB/s |
| --- | ---: | ---: | ---: | ---: |
| SGL Normal | 4.261 / 5.476 | 82.68 | 4.462 / 5.183 | 78.97 |
| A3 HCCL | 24.715 / 28.344 | 14.26 | 23.368 / 23.463 | 15.08 |
| A3 SHMEM 修改前 | 13.966 / 15.938 | 25.23 | 4.825 / 4.858 | 73.03 |
| A3 SHMEM 优化后 | 11.911 / 15.661 | 29.58 | 4.781 / 4.821 | 73.68 |

| 路径 | Cached Dispatch 延迟 | Cached Dispatch GB/s |
| --- | ---: | ---: |
| SGL Normal | 不适用 | — |
| A3 HCCL | 15.669 / 15.609 | 22.49 |
| A3 SHMEM 修改前 | 4.668 / 5.017 | 75.47 |
| A3 SHMEM 优化后 | 4.625 / 4.670 | 76.18 |

4096 token/rank 下，SHMEM 普通 Dispatch 均值下降 14.7%，有效带宽从 25.23 升到 29.58 GB/s。同轮 SHMEM 与 SGL 的普通 Dispatch 延迟比从 3.28 倍降到 2.80 倍。256 token/rank 的补测中，SHMEM 普通 Dispatch 均值从 8.740 降到 4.928 ms。小形状的 Cached Dispatch 均值从 1.311 变为 1.471 ms，单轮尾延迟也有波动。

最终代码通过了 200 组随机布局核对、空路由和空 token 输入、跨 stream 的 Cached Dispatch、容量回退，以及 256 / 1024 token 容量下均匀和倾斜路由的八卡对拍。后四组使用专家对齐 128，各 rank 的实际 token 数不同。[布局和子组回归](../tests/ep/test_ep_a3.py) · [倾斜路由验证](../scripts/a3_port/bench_ep_a3.py)

### A3 SHMEM 的设备侧 Dispatch 布局

设备侧布局借鉴 SGL 的分核计数和稳定前缀方法，并由本仓库的 DeepJIT 编译 Ascend C 内核。各 AIV 在连续 token 分块内统计逐专家路由数，HCCL 继续交换各源 rank 的专家计数。收到计数后，设备按专家对齐和来源顺序求起点，再把本核的专家内序号加到此前各核的计数前缀上。目标槽和打包位置按 token 分块写出，MTE 计划按连续专家区间分块写出。设备端一次 `index_copy_` 将打包位置反转为发送索引。[设备布局内核](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp) · [DeepJIT 启动](../csrc/kernels/a3/dispatch_layout.hpp) · [HCCL 交换和布局接入](../deep_ep/buffers/ep_a3_fused.py)

普通 Dispatch 只读回容量判定、输出尺寸和逐专家计数所需的头部。以 EP8、256 专家为例，头部为 552 字节。路由矩阵、槽位和计划留在设备侧。每 rank 都使用同一份全组计数判断对称区是否足够，超容时整组进入 HCCL 负载后端。设备布局的 UB 配额由 rank、专家和形状上界决定，超出该配额时使用 Host 布局生成器。Cached Dispatch 从已有 handle 取得计划，允许替换激活和权重。搬运仍由同一 MTE 内核和两道 stream barrier 完成。

设备布局在八卡上与 Host 布局逐字段对拍，核对计划、打包索引、远端槽、专家计数、专家端点和展开容量。场景包含 256 和 4096 token/rank、不同 rank 的 token 数、非连续输入、无效专家和全空路由。子组回归覆盖已保存的 handle、跨 stream 等待和容量回退。256 / 1024 token 容量、对齐 128 的均匀和倾斜路由四组对拍也均通过。[布局对拍断言和子组回归](../tests/ep/test_ep_a3.py) · [倾斜路由验证](../scripts/a3_port/bench_ep_a3.py)

#### 256 和 4096 token/rank 八卡复测

2026-12-18 在同一台空闲 910C 节点的 `hyper-parallel-cann9.1-env` 容器内串行复测。节点检查覆盖运行前、运行中和运行后。所有用例采用相同的 BF16 输入、均匀 top-6 路由、hidden 7168、256 专家、对齐 1 和无偏置配置。普通 Dispatch 关闭隐式路由缓存。每阶段预热 10 次、采样 30 次，每个样本取八个 rank 中最长的延迟。延迟为均值 / P95（ms），带宽为按每 rank BF16 有效载荷折算的 GB/s，Combine 含加权。

| Token/rank | 路径 | Dispatch 延迟 | Dispatch GB/s | Combine 延迟 | Combine GB/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | SGL Normal | 1.376 / 1.589 | 16.00 | 0.546 / 0.605 | 40.35 |
| 256 | A3 HCCL | 6.958 / 12.402 | 3.16 | 2.699 / 4.444 | 8.16 |
| 256 | A3 SHMEM Host 布局 | 4.647 / 5.960 | 4.74 | 0.928 / 1.071 | 23.73 |
| 256 | A3 SHMEM 设备布局 | 4.940 / 8.746 | 4.46 | 0.808 / 0.857 | 27.26 |
| 4096 | SGL Normal | 4.151 / 6.467 | 84.88 | 4.435 / 5.660 | 79.43 |
| 4096 | A3 HCCL | 24.480 / 27.221 | 14.39 | 23.408 / 23.799 | 15.05 |
| 4096 | A3 SHMEM Host 布局 | 11.872 / 14.044 | 29.68 | 4.790 / 4.819 | 73.56 |
| 4096 | A3 SHMEM 设备布局 | 8.950 / 11.151 | 39.37 | 4.785 / 4.816 | 73.63 |

4096 token/rank 下，设备布局使普通 Dispatch 均值下降 **24.6%**，有效带宽从 **29.68** 升至 **39.37 GB/s**，对 SGL 的延迟比从 **2.86** 降至 **2.16**。256 token/rank 下，设备布局普通 Dispatch 的均值高 **6.3%**，P95 从 **5.960** 升至 **8.746 ms**。

| Token/rank | 路径 | Cached Dispatch 延迟（ms，均值 / P95） | Cached Dispatch GB/s |
| ---: | --- | ---: | ---: |
| 256 | SGL Normal | 不适用 | — |
| 256 | A3 HCCL | 1.527 / 2.293 | 14.42 |
| 256 | A3 SHMEM Host 布局生成的 handle | 1.279 / 1.336 | 17.21 |
| 256 | A3 SHMEM 设备布局生成的 handle | 1.544 / 1.620 | 14.27 |
| 4096 | SGL Normal | 不适用 | — |
| 4096 | A3 HCCL | 15.624 / 16.193 | 22.55 |
| 4096 | A3 SHMEM Host 布局生成的 handle | 4.607 / 4.642 | 76.47 |
| 4096 | A3 SHMEM 设备布局生成的 handle | 4.720 / 5.066 | 74.65 |

两条 SHMEM Cached Dispatch 都复用已生成的 handle，布局生成发生在计时区外。

### 复用 SGL 的前缀归约和搬运内元数据

本轮基于 SGL `fb399e86` 移植 A3 Normal Dispatch 的前缀归约和发送记录生成，通过 DeepJIT 接入现有 SHMEM 路径，也复用了 SGL 将接收端准备合入计数交换的顺序。各段的接口由 `EPBuffer` 的 expanded 行、handle 和权重格式决定。

| SGL 实现 | 迁入 A3 SHMEM 的部分 |
| --- | --- |
| `DispatchLayout::Process` | 每核统计连续 token 分片，将专家计数原子累加到后续核的前缀行和总计数行。槽位计算直接读取该核的前缀，HCCL 直接交换总计数行。 |
| `NotifyDispatch` | 启用流内前置 barrier 且普通 Dispatch 使用对齐 1 时，先清理本 rank 的接收记录，再通过 HCCL 交换专家计数。计数交换完成后可以开始搬运，省去一道独立的前置 barrier。 |
| `CamMoeDispatchNormal::InputToShare` 和 `FillTriple` | MTE 使用原始 BF16 激活和路由索引取行，同时在 UB 生成接收记录。记录包含全局 token、top-k 槽和 FP32 权重的原始位模式，省去单独打包激活和用 PyTorch 组装记录。Cached Dispatch 从 handle 取路由索引，按当次输入重建记录。 |
| `CamMoeDispatchNormal::ShareToOutputLongSeq` | 沿用同一设备阶段生成接收索引、写出输出的顺序。按源 rank 生成 `EPBuffer` 的去重槽表，并在同一核启动中用其余 AIV 把 BF16 数据复制到独立输出，避免输出被下一轮复用的窗口覆盖。 |

SGL 的 `NotifyDispatch` 和 `CamMoeDispatchNormal` 共同管理 HCCL 窗口地址、就绪状态和轮次。本仓库按 SHMEM 的传输接口适配这一顺序。需要填充专家行时，接收端要等计数交换完成才能清理对齐区。复用 handle 时会跳过计数交换。这两种情况下仍经过前置 barrier，所有路径都在读取接收区前等待后置 barrier。[SGL `DispatchLayout`](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/dispatch_layout.h#L149-L225) · [SGL `NotifyDispatch`](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/notify_dispatch.h) · [SGL 普通 Dispatch 设备核](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_dispatch_normal.h) · [本仓库的设备布局](../deep_ep/include/deep_ep/impls/a3/dispatch_layout.hpp) · [本仓库的 SHMEM 搬运](../deep_ep/include/deep_ep/impls/a3/shmem_plan.hpp) · [SGL MIT 声明](../deep_ep/include/deep_ep/impls/a3/sgl-dispatch-layout.LICENSE)

#### 同口径八卡结果

本轮在同一台空闲 910C 的 `hyper-parallel-cann9.1-env` 容器内重新跑了 SGL、上一节的设备布局基线和本轮优化版。每个组合预热 10 次并采集 30 次。每个样本取八个 rank 中的最大值。两种形状均使用 BF16、hidden 7168、均匀 top-6、256 专家、对齐 1。表中延迟顺序为均值 / 中位数 / P95，单位为 ms，越低越好。有效带宽按每 rank 的逻辑 BF16 负载除以平均延迟折算，单位为 GB/s，越高越好。Combine 含专家权重乘法。

| Token/rank | 路径 | 普通 Dispatch 延迟 | Dispatch GB/s | Combine 延迟 | Combine GB/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | SGL Normal | 1.511 / 1.303 / 1.403 | 14.57 | 0.531 / 0.527 / 0.608 | 41.44 |
| 256 | A3 SHMEM 设备布局基线 | 4.726 / 4.133 / 10.775 | 4.66 | 0.851 / 0.810 / 1.387 | 25.89 |
| 256 | A3 SHMEM 本轮优化 | **1.892 / 1.646 / 4.100** | **11.64** | 0.833 / 0.832 / 0.881 | 26.44 |
| 4096 | SGL Normal | 4.437 / 4.127 / 5.178 | 79.41 | 4.311 / 4.299 / 4.529 | 81.73 |
| 4096 | A3 SHMEM 设备布局基线 | 8.791 / 8.767 / 8.973 | 40.08 | 4.806 / 4.805 / 4.848 | 73.30 |
| 4096 | A3 SHMEM 本轮优化 | **5.074 / 4.994 / 6.017** | **69.43** | 4.812 / 4.797 / 4.857 | 73.22 |

相对本轮重跑的设备布局基线，普通 Dispatch 均值下降 **60.0%**（256 token/rank）和 **42.3%**（4096 token/rank）。对 SGL 的均值延迟比分别为 **1.25 倍**和 **1.14 倍**，中位数比分别为 **1.26 倍**和 **1.21 倍**。256 token/rank 的 P95 仍有明显差距。含加权 Combine 的均值分别是 SGL 的 **1.57 倍**和 **1.12 倍**。

Cached Dispatch 单独计时。计时区内复用已有 handle 并搬运当前输入。SGL 默认 Normal 的该项不适用。

| Token/rank | 设备布局基线延迟 | 基线 GB/s | 本轮优化延迟 | 本轮 GB/s |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 1.451 / 1.331 / 2.683 | 15.17 | **0.859 / 0.856 / 0.902** | **25.64** |
| 4096 | 4.688 / 4.688 / 4.732 | 75.16 | **3.899 / 3.853 / 4.049** | **90.36** |

4096 token/rank 的分段 profile 另采 8 次。与上文相同，每次取最慢 rank，再按阶段取中位数，单位为 ms。接收阶段含 metadata 和输出复制，统计从 post-barrier 完成后起算。

| 路径 | 发送布局 | 搬运核 | 前 / 后 barrier | 接收阶段 | 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A3 SHMEM 设备布局基线 | 1.551 | 2.686 | 0.161 / 0.041 | 2.603 | 9.587 |
| A3 SHMEM 发送记录融合版 | 0.996 | 2.699 | 0.156 / 0.126 | 1.451 | 6.205 |
| A3 SHMEM 本轮优化 | 0.993 | 2.685 | — / 0.101 | 1.298 | 5.832 |

从设备布局基线到本轮优化，发送布局少了约 0.56 ms，接收阶段少了约 1.31 ms，搬运核仍约 2.7 ms。合并前置同步后，4096 token/rank 的普通 Dispatch 正式计时均值从 5.443 ms 降至 5.074 ms。256 token/rank 时，同一改动的中位数从 1.753 ms 降至 1.646 ms，均值接近，P95 从 2.278 ms 升至 4.100 ms。profile 的端到端还包括输入准备、返回值构造等开销。各列为独立中位数，无法通过逐列相加精确复算总延迟。

验证包括八卡设备布局与 Host 布局对拍、200 组随机偏移检查、子组、默认对齐、非连续输入和权重、容量回退及对齐 128 的倾斜路由。前置同步的变更另在八卡上交替使用两个 stream，轮流延迟一个 rank，连续 16 轮核对普通 Dispatch、换输入及权重后的 Cached Dispatch 和 Combine。4096 token/rank 也试了 48 KiB MTE 暂存槽，普通 Dispatch 均值为 5.650 ms，因此主表采用默认 32 KiB。[布局与子组断言](../tests/ep/test_ep_a3.py)

### 复用 SGL 的 BF16 Combine 加权归约

SGL Normal Combine 在 token 所属 rank 上，按原始 top-k 槽顺序跳过无效专家，将 BF16 专家输出转换到 FP32，乘 FP32 路由权重并累加，最后写回 BF16。A3 版直接复用 `ReadBufferAndWeightedSum` 的 `Cast → Muls → Add → Cast` 顺序。新的 `routing_weights` 参数接收原始 `[本 rank token 数, top_k]` 的 FP32 gate。输入 `x` 应是未应用 gate 的专家输出。`topk_weights` 仍可单独传递专家侧要回传的 FP32 数据。已有调用继续使用原来的 rank 分组归约和舍入规则。[SGL 加权、发布与等待](https://github.com/sgl-project/sgl-kernel-npu/blob/fb399e86f378e6fce52ad4f548f6ac925c705c0a/csrc/deepep/ops/op_kernel/cam_moe_combine_normal.h#L236-L463) · [A3 加权归约内核](../deep_ep/include/deep_ep/impls/a3/weighted_reduce.hpp)

```python
combined, returned_weights, event = buffer.combine(
    expert_output, handle, routing_weights=original_gate_weights,
)
```

SGL 在写完每条路由后发布就绪状态，然后等当前 token 的有效槽到齐。A3 SHMEM 由发送 kernel 完成 MTE 后统一发布，接收端在 post-barrier 后读取。加权核沿用 SGL 的 UB 同步顺序，等待搬运、向量运算和结果写回。`defer_epilogue=True` 时保留独立接收快照，以便在另一条 stream 上等待，或在回调运行前发起下一次 Combine。HCCL 回退、带 bias 和要求 FP32 输出的形状也采用同样的加权顺序。[SHMEM Combine](../deep_ep/buffers/ep_a3_fused.py) · [HCCL 回退](../deep_ep/buffers/ep_a3.py)

#### 256 token/rank 的分段 profile

在空闲八卡 910C 上，`torch_npu.profiler` Level 1 每条路径预热 8 次、采集 12 次。每个样本选端到端最慢的 rank，再对各段取中位数。下表单位为 µs，CPU 列是调用区间，设备列是 NPU 执行区间，两者有重叠。SGL 的融合核计时同时包含搬运、等待和归约。

| 路径 | 调用侧乘权重（CPU） | 归约前分组排序（CPU） | 前 / 后 barrier（NPU） | 搬运（NPU） | 归约（NPU） | 端到端 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGL Normal | 核内 | — | 核内 | 融合核合计 605.8 | 核内 | 854.2 |
| A3 SHMEM，调用侧乘权重 | 187.3 | 365.6 | 7.2 / 6.0 | 156.0 | 50.4 | 1666.3 |
| A3 SHMEM，核内乘权重 | 核内 | — | 58.8 / 61.0 | 160.7 | 18.7 | 954.8 |

基线的调用侧乘权重约 187 µs，归约前的分组排序约 366 µs。按原始槽做 FP32 乘加后，这两段从主路径消失，搬运核仍约 160 µs。独立同步的耗时随各 rank 到达时刻波动。保留 post-barrier 作为 SHMEM 接收可见性的完成点，延迟归约继续从独立快照读取。

#### 256 和 4096 token/rank 八卡复测

在同一台空闲 910C 的 `hyper-parallel-cann9.1-env` 容器上串行执行，每组预热 10 次、采样 30 次。每个样本取八个 rank 中的最大端到端延迟。输入为未加权的 BF16 专家输出，hidden 7168、top-6、256 专家、对齐 1。延迟单位为 ms，越低越好。逻辑带宽是每 rank 的有效 BF16 字节数除以平均延迟，单位为 GB/s，越高越好。

| Token/rank | 加权 Combine 路径 | 均值 | 中位数 | P95 | GB/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | SGL Normal | 0.529 | 0.532 | 0.579 | 41.59 |
| 256 | A3 SHMEM 基线，调用侧 BF16 乘权重 | 0.970 | 0.812 | 1.139 | 22.69 |
| 256 | A3 SHMEM 核内加权，延迟归约 | 0.619 | 0.486 | 0.543 | 35.57 |
| 256 | A3 SHMEM 核内加权，直接归约 | **0.429** | **0.429** | **0.463** | **51.33** |
| 256 | A3 HCCL，FP32 加权后归约 | 1.258 | 1.260 | 1.290 | 17.50 |
| 4096 | SGL Normal | 4.307 | 4.266 | 4.439 | 81.79 |
| 4096 | A3 SHMEM 基线，调用侧 BF16 乘权重 | 4.825 | 4.823 | 4.855 | 73.01 |
| 4096 | A3 SHMEM 核内加权，延迟归约 | 3.806 | 3.809 | 3.828 | 92.57 |
| 4096 | A3 SHMEM 核内加权，直接归约 | **3.253** | **3.241** | **3.299** | **108.31** |
| 4096 | A3 HCCL，FP32 加权后归约 | 20.983 | 20.972 | 21.022 | 16.79 |

核内加权、直接归约的均值比 SGL 低 **19.0%** 和 **24.5%**。延迟归约在 4096 token/rank 低 **11.6%**。256 token/rank 的延迟归约补测均值分别为 **0.475 ms** 和 **0.619 ms**。第二轮的中位数和 P95 均低于 SGL，单次 **4.478 ms** 抬高了均值，该样本仍计入统计。两种归约时机使用相同的 FP32 乘加规则。旧基线先在 BF16 中乘权重，再按 rank 分组归约，因此其舍入规则与 SGL 和新接口不同。

同轮重测也保留了普通 Dispatch 和 Cached Dispatch。最终 SHMEM 在 256 / 4096 token/rank 的普通 Dispatch 均值为 **1.904 / 5.330 ms**，Cached Dispatch 为 **0.949 / 4.280 ms**。SGL 普通 Dispatch 均值为 **1.738 / 4.094 ms**，默认 Normal 不支持该 Cached Dispatch 用法。

使用含负值和 BF16 无法精确表示的 FP32 gate，以及按槽变化的专家输出，对照独立 FP32 顺序累加参考。SGL、A3 SHMEM、A3 HCCL 的八个 rank 均输出逐位相同的 BF16。另验证 int32/int64 路由、非连续权重、掩码位置的 NaN、权重单独回传、FP32 输出和延迟归约跨 stream。[A3 回归断言](../tests/ep/test_ep_a3.py)

#### 复现

先检查 `npu-smi info`，确认八个逻辑设备均健康且空闲。按前文分别构建 SGL wheel 和本仓库 CANN 9.1 版，在各自 Python 环境中运行同一个脚本。同一时间运行一个用例。运行期间采样记录 NPU 进程，结束后再次确认节点空闲。[同口径 benchmark 脚本](../scripts/a3_port/bench_sgl_comparison.py) · [本仓库的构建与 SHMEM 依赖](deepep_ascend_910c_port_report.md)

```bash
export OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0 EP_AVOID_RECORD_STREAM=1
export HCCL_BUFFSIZE=3500

# 在 SGL wheel 的独立 Python 环境使用 sgl，在本仓库环境使用 hccl 或 shmem。
backend=sgl
for tokens in 256 4096; do
  torchrun --standalone --nproc-per-node=8 scripts/a3_port/bench_sgl_comparison.py \
    --backend "$backend" --tokens "$tokens" --warmups 10 --samples 30
done
```

使用 SHMEM 时，按本仓库指南加载同一版本的 SHMEM 设备头文件和 Host 库，并在运行前导出以下变量。

```bash
export DEEP_EP_A3_SHMEM_BYTES=4294967296
export DEEP_EP_A3_LOCAL_EXPERTS=32 DEEP_EP_A3_EXPERT_ALIGNMENT=1
export DEEP_EP_A3_STREAM_BARRIER=1 DEEP_EP_A3_STREAM_PRE_BARRIER=1
```

脚本在计时前对拍逐专家计数、路由位置、BF16 数据和 Combine 输出，Cached Dispatch 还用修改后的输入、权重验证 handle 复用。SHMEM 每次 Dispatch 都检查实际后端，有 HCCL 回退的运行会报错。`combine` 在 A3 从预先加权的输入开始，`weighted_combine` 和 `weighted_combine_eager` 从未加权的输入开始，分别测延迟和直接归约。SGL Normal 在 `combine` 中完成加权，两个字段沿用同一组样本。每个 `RESULT` 保留 30 个八卡最大延迟样本，便于复算统计值。
