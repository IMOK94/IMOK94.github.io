+++
title = 'mHC 与 iHC 详解'
date = '2026-12-07T10:32:00+08:00'
description = '从传统残差连接、HC 超连接出发，对比 mHC 与 iHC 的残差映射设计，并结合 HY4、HY4-Flash 的模型结构、Tensor Shape 与推理算子开发视角进行说明。'
draft = false
math = true
mermaid = true

[params]
  topic = '模型结构'
  readingOrder = 2
+++

## 一、什么是 mHC 和 iHC？

在大模型推理开发中，mHC 和 iHC 都属于 **Hyper-Connections（超连接）机制**，主要用于改进 Transformer 中传统的残差连接（Residual Connection）。

它们并不是一种新的 Attention 机制，也不是 MoE 专家路由机制，而是负责管理模型不同子层之间隐藏状态（Hidden States）的传递、融合与更新。

要理解这两种机制，需要先理解传统残差连接、HC，再理解 mHC 和 iHC。

### 1. 传统残差连接（Residual Connection）

传统 Transformer 中，Attention 和 FFN/MoE 子层通常都具有残差连接。

其基本计算公式为：

$$x_{l+1}=x_l+F(x_l)$$

其中：

- $x_l$：当前子层的输入。
- $F(x_l)$：Attention 或 MoE 子层的计算结果。
- $x_{l+1}$：当前子层的输出。

```mermaid
flowchart TD
 A[输入 xₗ] --> B[Norm] --> C[Attention / MoE] --> D((+)) --> E[输出 xₗ₊₁]
 A -->|残差连接| D
```

传统 Transformer 单子层残差连接示意图

传统残差连接可以理解为只有一条主干信息通道，每个子层计算完成后，将计算结果与原始输入相加。

### 2. HC（Hyper-Connections，超连接）

HC 将传统的单条残差通道扩展为多条残差通道，并通过可学习的映射控制不同通道之间的信息交互。

```mermaid
flowchart TB
 subgraph 传统残差连接
 direction TB
 A[子层] --> B[子层] --> C[子层]
 end
 subgraph HC 超连接
 direction TB
 D[四条残差通道] --> E[融合与计算] --> F[四条残差通道] --> G[融合与计算] --> H[四条残差通道]
 end
```

单残差通道与多残差通道的概念对比

假设原始 Hidden States 的 shape 为 `[T, H]`，引入 HC 后，可以在逻辑上扩展为 `[T, n, H]`。

| 参数 | 含义 | 示例 |
|---|---|---:|
| T | Token 数量 | 32 |
| H | Hidden Size | 4096 |
| n | 残差通道扩展倍数 | 4 |

那么 Hidden States 就由 `[32, 4096]` 扩展为 `[32, 4, 4096]`。

这里的 4 条通道不是 4 个 Attention Head，也不是 4 个 MoE 专家，而是 4 条残差信息流。

mHC 和 iHC 都是在超连接思想基础上发展出来的机制，但对残差通道之间的交互采用了不同的设计。

## 二、mHC 和 iHC 的核心区别

### 1. mHC（Manifold-Constrained Hyper-Connections）

中文名称：流形约束超连接，由 DeepSeek 提出。

mHC 将残差通道之间的映射分为三个部分：

| 映射 | 作用 |
|---|---|
| $H^{pre}$ | 将多条残差通道融合成子层输入 |
| $H^{res}$ | 控制残差通道之间的信息混合 |
| $H^{post}$ | 将子层计算结果分配到多条残差通道 |

其核心计算公式为：

$$x_{l+1}=H_l^{res}x_l+H_l^{post}F(H_l^{pre}x_l)$$

其中，mHC 的核心创新是对 $H^{res}$ 施加双随机矩阵约束，以改善深层网络中的信号传播稳定性。

假设有 4 条残差通道，那么一个满足约束的矩阵示例如下：

$$H^{res}=\begin{bmatrix}0.7&0.1&0.1&0.1\\0.1&0.7&0.1&0.1\\0.1&0.1&0.7&0.1\\0.1&0.1&0.1&0.7\end{bmatrix}$$

这个矩阵具有以下特点：

- 所有元素均为非负数。
- 每一行的元素之和为 1。
- 每一列的元素之和为 1。

mHC 原始方案使用 Sinkhorn-Knopp 迭代实现这一约束。

这样既允许残差通道之间进行信息交互，又能够限制信号在多层传递过程中出现过度放大。

### 2. iHC（Identity Hyper-Connections）

中文名称：恒等超连接。

iHC 同样将残差通道扩展为多条，但采用更加简单的残差传递方式：将残差映射固定为恒等映射。

即：

$$H^{res}=I$$

假设有 4 条残差通道：

$$H^{res}=\begin{bmatrix}1&0&0&0\\0&1&0&0\\0&0&1&0\\0&0&0&1\end{bmatrix}$$

那么其基本计算公式可以简化为：

$$x_{l+1}=x_l+H_l^{post}F(H_l^{pre}x_l)$$

这意味着残差主路径不再进行跨通道矩阵混合，而是直接保留各自的原始信息。

需要注意，iHC 并不是完全取消通道之间的信息交互。通过 Pre 阶段的融合以及 Post 阶段的结果分配，不同残差通道仍然可以间接交换信息。

### 3. mHC 与 iHC 结构对比图

```mermaid
flowchart TB
 subgraph mHC
 direction TB
 A[4 条残差通道输入] --> B[Pre 通道融合] --> C[Attention 或 MoE] --> D[Post 结果分配] --> E((+)) --> F[4 条残差通道输出]
 A --> G[残差主路径：双随机矩阵混合] --> E
 end
 F ~~~ H
 subgraph iHC
 direction TB
 H[4 条残差通道输入] --> I[Pre 通道融合] --> J[Attention 或 MoE] --> K[Post 结果分配] --> L((+)) --> M[4 条残差通道输出]
 H --> N[残差主路径：恒等映射] --> L
 end
```

核心区别在于右侧残差主路径，而不是 Attention 或 MoE 本身

### 4. 两者区别汇总

| 对比维度 | mHC | iHC |
|---|---|---|
| 英文全称 | Manifold-Constrained Hyper-Connections | Identity Hyper-Connections |
| 中文名称 | 流形约束超连接 | 恒等超连接 |
| 残差通道数量 | 多条 | 多条 |
| Pre 融合 | 支持 | 支持 |
| Post 分配 | 支持 | 支持 |
| 残差映射 | 双随机矩阵 | 单位矩阵 |
| 残差主路径跨通道混合 | 支持 | 不进行 |
| Sinkhorn 迭代 | 原始方案需要 | 不需要 |
| 计算复杂度 | 相对较高 | 相对较低 |
| 算子融合难度 | 相对较高 | 相对较低 |
| 设计目标 | 兼顾通道交互与稳定性 | 简化残差映射并保持稳定性 |
| 代表模型 | DeepSeek-V4 | HY4、HY4-Flash |

从推理开发角度来看，iHC 的残差主路径更简单，因此有机会减少计算、访存以及算子下发开销。但整网实际性能仍取决于具体算子实现和硬件。

## 三、HY4 和 HY4-Flash 分别使用哪个？

根据腾讯混元官方公开的模型文档，**HY4 和 HY4-Flash 均使用 iHC，而不是 mHC，并且均采用 4 条残差通道。**

### 1. 模型结构对比

| 模型参数 | HY4 | HY4-Flash |
|---|---|---|
| 残差连接机制 | **iHC** | **iHC** |
| 残差通道数 | 4 | 4 |
| Transformer 层数 | 78 | 42 |
| Hidden Size | 6144 | 3072 |
| Dense FFN 层数 | 1 | 1 |
| MoE 层数 | 77 | 41 |
| Attention 机制 | Gated DSA | IndexPool + SWA |
| 路由专家数 | 256 | 512 |
| 激活路由专家数 | 8 | 16 |
| 共享专家数 | 1 | 1 |
| LatentMoE | 否 | 是 |
| Engram | 否 | 是 |

HY4-Flash 虽然对 Attention、MoE 和记忆机制进行了较大的修改，但保留了 iHC 残差连接机制。

### 2. iHC 在 HY4 模型结构中的位置

```mermaid
flowchart TD
 A[输入 T,4,H] --> B[iHC Pre 4→1] --> C[RMSNorm] --> D[Attention MLA / DSA] --> E[iHC Post 1→4] --> F[iHC Pre 4→1] --> G[RMSNorm] --> H[MoE / Dense FFN] --> I[iHC Post 1→4] --> J[输出 T,4,H]
 A -->|恒等残差路径| E
 E -->|恒等残差路径| I
```

可以看到，一个 Transformer Block 中，Attention 和 MoE/FFN 子层前后均存在超连接相关计算。

因此，iHC 算子优化并不是仅针对 Attention 层，也不是仅针对 MoE 层，而是针对贯穿模型主干的残差连接机制。

## 四、从 Tensor Shape 角度理解 iHC

假设当前推理步骤处理 32 个 Token，即 `T=32`。

### 1. HY4 的 iHC 数据流

```mermaid
flowchart TD
 A[原始多通道 Hidden States：32,4,6144] --> B[iHC Pre：4 条残差通道加权融合] --> C[32,6144] --> D[Attention / MoE：正常的子层计算 32,6144] --> E[iHC Post：分配计算结果并更新原始残差] --> F[输出多通道 Hidden States：32,4,6144]
```

### 2. HY4 与 HY4-Flash 的 Shape 对比

| 计算阶段 | HY4 | HY4-Flash |
|---|---|---|
| iHC 输入 | `[32,4,6144]` | `[32,4,3072]` |
| iHC Pre 输出 | `[32,6144]` | `[32,3072]` |
| Attention 输入 | `[32,6144]` | `[32,3072]` |
| Attention 输出 | `[32,6144]` | `[32,3072]` |
| iHC Post 输出 | `[32,4,6144]` | `[32,4,3072]` |

以上为逻辑 Shape，实际算子可能使用展平后的布局。

例如 HY4 的 `[32,4,6144]` 也可能表示为 `[32,24576]`。

### 3. 残差张量的显存开销

假设残差张量采用 BF16，每个元素占用 2 Bytes。

**残差张量显存计算器（静态默认值）**

| 模型 | Token 数量 T | 传统残差连接 | iHC 残差连接 |
|---|---:|---:|---:|
| HY4 | 32 | 0.375 MiB | 1.500 MiB |
| HY4-Flash | 32 | 0.188 MiB | 0.750 MiB |

计算公式：传统残差为 $T\times H\times 2/1048576$ MiB，iHC 为 $T\times 4\times H\times 2/1048576$ MiB。

相同 Token 数量和 Hidden Size 下，单份残差张量大小增加至 4 倍。不代表整网显存增加至 4 倍。

这也是为什么 HC、mHC 和 iHC 的算子优化通常比较关注访存开销。

## 五、从推理算子开发角度理解 mHC 和 iHC

### 1. 为什么 iHC 的 alpha Shape 为 [2]，mHC 的 alpha Shape 为 [3]？

在推理算子适配过程中，你可能会遇到以下参数：

```python
# iHC
alpha.shape = [2]

# mHC
alpha.shape = [3]
```

其原因通常与需要计算的映射分支数量有关。

| 参数 | iHC | mHC |
|---|---|---|
| alpha_pre | 有 | 有 |
| alpha_post | 有 | 有 |
| alpha_res | 无需动态残差混合系数 | 有 |
| alpha 元素数量 | 2 | 3 |

这里的 alpha 一般是用于调节动态映射系数的可学习缩放参数，而不是残差通道数量。

以 4 条残差通道为例：

- iHC：Pre 产生 4 个系数，Post 产生 4 个系数，共 8 个。
- mHC：Pre 产生 4 个系数，Post 产生 4 个系数，Res 产生 16 个系数，共 24 个。

```mermaid
flowchart LR
 subgraph ihc["iHC 8 个映射系数"]
 direction LR
 A[Pre 4] --- B[Post 4]
 end
 subgraph mhc["mHC 24 个映射系数"]
 direction LR
 C[Pre 4] --- D[Post 4] --- E[Res 16]
 end
```

以 hc_mult = 4 为例

这也是两种机制在算子输入参数、权重 Shape 和计算流图上可能存在差异的原因。

### 2. HY4 能不能使用 mhcpre 算子？

**可以考虑复用，但不能直接认为两者完全兼容。**

例如，你在 vLLM-Ascend 中看到以下算子名称：

```python
_mhcpre
_mhcpost
```

即使算子名称中包含 `mhc`，也不意味着该算子只能用于 mHC 模型。

如果该算子支持 iHC 分支，或者能够跳过 Res 映射计算，就有可能被 HY4 使用。

| 算子能力 | 是否适合 HY4 |
|---|---|
| 支持 iHC 专用计算路径 | 是 |
| 支持 alpha 长度为 2 | 需进一步验证 |
| 支持恒等残差映射 | 可以考虑复用 |
| 强制执行 Sinkhorn 迭代 | 不适合直接使用 |
| 强制要求 alpha 长度为 3 | 不适合直接使用 |

在实际进行算子替换时，应当重点检查输入输出 Shape、alpha 参数、残差映射计算逻辑以及精度对齐结果，而不是仅根据算子名称判断。

### 3. 在 Profiling 中主要关注哪些计算？

| 计算操作 | iHC | mHC | 优化方向 |
|---|---|---|---|
| RMSNorm | 有 | 有 | 算子融合 |
| MatMul | 有 | 有 | 小矩阵计算优化 |
| Sigmoid 等门控计算 | 有 | 有 | Vector 融合 |
| Sinkhorn | 无需 | 原始方案需要 | 减少迭代及访存开销 |
| ReduceSum | 有 | 有 | 归约优化 |
| Mul / Add | 有 | 有 | Elementwise 融合 |
| 残差矩阵混合 | 恒等传递 | 有 | 减少中间张量 |
| Cast | 视实现而定 | 视实现而定 | 消除冗余类型转换 |

对于 HY4 和 HY4-Flash 的推理性能优化，可以重点关注 iHC Pre/Post 的融合、RMSNorm 融合、中间张量访存以及 Kernel 下发次数。

## 六、如何通过代码确认模型使用的是 iHC 还是 mHC？

在 Linux 服务器上，可以先查看模型权重目录下的 `config.json`。

```bash
grep -inE 'ihc|mhc|hc_mult|hc_eps|hc_magnitude|sinkhorn' \
    /path/to/model/config.json
```

HY4 相关配置通常包含类似字段：

```json
{
    "enable_ihc": true,
    "hc_mult": 4,
    "hc_magnitude": 2.0,
    "hc_eps": 1e-6
}
```

| 参数 | 含义 |
|---|---|
| enable_ihc | 是否启用 iHC |
| hc_mult | 残差通道扩展倍数 |
| hc_magnitude | 超连接相关幅度参数 |
| hc_eps | 数值稳定性参数 |
| hc_sinkhorn_iters | mHC 的 Sinkhorn 迭代次数（若采用该实现） |

也可以在 vLLM 和 vLLM-Ascend 代码仓中搜索相关实现：

```bash
# vLLM 模型实现
grep -RinE 'ihc|mhc|hc_mult' \
    vllm/model_executor/models/

# vLLM-Ascend 算子实现
grep -RinE 'ihc|mhc|sinkhorn' \
    vllm_ascend/ops/

# vLLM-Ascend 适配补丁
grep -RinE 'ihc|mhc' \
    vllm_ascend/patch/
```

重点查看 `__init__()` 中的参数定义和 `forward()` 中的实际计算流程。

## 七、总结

```mermaid
flowchart TD
 A[传统残差连接] --> B[HC 超连接]
 B --> C[mHC：双随机矩阵约束] --> E[DeepSeek-V4]
 B --> D[iHC：恒等残差映射] --> F[HY4 / HY4-Flash]
```

记住以下几个核心结论即可：

- **HC：** 将单条残差通道扩展为多条残差通道。
- **mHC：** 使用受约束的矩阵进行残差通道混合。
- **iHC：** 简化残差主路径，保留 Pre 和 Post 映射。
- **HY4 和 HY4-Flash：** 均使用 4 通道 iHC。
- **算子优化：** iHC 与 mHC 存在部分计算复用的可能，但需要验证算子兼容性。

## 八、官方参考资料

| 资料 | 链接 |
|---|---|
| DeepSeek mHC 原始论文 | [arXiv:2512.24880](https://arxiv.org/abs/2512.24880) |
| HY4 官方模型文档 | [Hugging Face](https://huggingface.co/tencent/Hy4) |
| HY4-Flash 官方模型文档 | [Hugging Face](https://huggingface.co/tencent/Hy4-flash) |
| HY4-Flash 官方代码仓 | [GitHub](https://github.com/Tencent-Hunyuan/Hy4-flash) |
| HY4 Transformers 实现说明 | [Transformers 文档](https://huggingface.co/docs/transformers/main/model_doc/hy_v4) |

**说明：** 两个 HY4 模型均使用 4 通道 iHC 已通过官方模型文档确认。上述恒等映射公式、计算流图采用简化的机制说明；alpha 布局、算子融合方式以及 `_mhcpre` 的兼容性尚未针对你当前使用的 vLLM-Ascend 分支进行源码验证，不能直接作为生产算子替换的依据。
