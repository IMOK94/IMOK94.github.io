+++
title = 'HY4-Flash 与 HY4.1-Flash 模型结构对比'
date = '2026-12-28T00:00:00+08:00'
description = '对比 HY4-Flash 和 HY4.1-Flash 的主干结构、DFly 草稿模型，以及对 Prefill、Decode 和池化开发的影响。'
draft = false
math = true
[params]
  topic = '模型结构'
  readingOrder = 21
+++

截至 **2026 年 12 月 28 日**，根据腾讯混元官方开源模型说明以及 vLLM-Ascend 最新的模型适配文档，HY4-Flash 和 HY4.1-Flash 的模型主干结构基本一致，最明显的结构变化集中在**投机解码（Speculative Decoding）的草稿模型 DFly** 上。

HY4.1-Flash 并不是对 HY4-Flash 的 Attention、MoE、Engram 等核心模块进行重新设计，而是在原有架构基础上，升级草稿模型，并进一步扩大后训练规模。[^a][^b][^c][^d][^e]

## 一、整体模型结构对比

{{< hy41 "1" >}}

### 1.1 模型参数对比

| 模型结构 | HY4-Flash | HY4.1-Flash |
|---|---:|---:|
| 总参数量 | 约 220B | 约 220B |
| 主干参数量 | 155.5B | 155.5B |
| 激活参数量（文本） | 11.3B | 11.3B |
| Transformer 层数 | 42 | 42 |
| Dense 层数 | 1 | 1 |
| MoE 层数 | 41 | 41 |
| Hidden Size | 3072 | 3072 |
| 最大上下文长度 | 1M | 1M |
| Attention 机制 | MLA | MLA |
| 稀疏注意力 | IndexPool | IndexPool |
| SWA 层数 | 30 | 30 |
| Sparse Attention 层数 | 12 | 12 |
| 路由专家数 | 512 | 512 |
| 每 token 激活路由专家数 | 16 | 16 |
| 共享专家数 | 1 | 1 |
| MoE Latent 维度 | 1536 | 1536 |
| 残差连接 | iHC | iHC |
| Engram 参数量 | 63.5B | 63.5B |
| ViT 参数量 | 0.43B | 0.43B |
| Draft 模型 | DFly2 | **DFly2.1** |
| Draft 层数 | 5 | 5 |
| Draft 参数量 | 0.85B | 0.85B |

数据来源：[HY4-Flash 官方模型说明](https://huggingface.co/tencent/Hy4-flash)、[HY4.1-Flash 官方模型说明](https://huggingface.co/tencent/Hy4.1-flash)。[^a][^b]

可以看到，两个模型在主干的公开结构参数上没有明显差异。

## 二、没有发生明显变化的模型结构

### 2.1 Attention：IndexPool + SWA

两个模型均采用 Hybrid Attention（混合注意力），将 IndexPool 稀疏注意力与 SWA 滑动窗口注意力结合起来。

{{< hy41 "2" >}}

具体的 Attention 参数也保持一致：

| 参数 | IndexPool 层 | SWA 层 |
|---|---:|---:|
| 层数 | 12 | 30 |
| Attention Heads | 32 | 64 |
| Q LoRA Rank | 1024 | 1024 |
| KV LoRA Rank | 512 | 512 |
| QK Head Dim | 192 + 64 | 192 + 64 |
| V Head Dim | 256 | 256 |
| 注意力范围 | 最多选取 2048 token | 512 token 窗口 |
| RoPE Base | 10000000 | 10000 |

{{< hy41 "3" >}}

**对推理开发的影响：** 原先针对 HY4-Flash 开发的 IndexPool、SparseFlashAttention、SWA、MLA、RoPE 等算子优化方案，在 HY4.1-Flash 中原则上仍有复用价值，但需要重新验证接口、精度和性能。

### 2.2 MoE：仍然采用 LatentMoE

两个模型均使用 LatentMoE（低维隐空间混合专家机制）。

普通 MoE 通常直接将 Hidden State 输入专家网络，而 LatentMoE 会先将 Hidden State 投影到更低维度的空间，再进行路由专家计算。

{{< hy41 "4" >}}

两个版本均具有以下特征：

- 每层 512 个路由专家、1 个共享专家。
- 每个 token 激活 16 个路由专家。
- 路由专家在 1536 维的隐空间进行计算。
- 共有 41 个 MoE 层。

因此，从理论计算量来看，相同 token 数量、精度和并行策略下，两个模型的 MoE 主体计算量基本一致。

但是，由于后训练更新了模型权重，专家路由结果可能发生变化，EP 专家负载均衡情况也不一定完全相同。

### 2.3 Engram：仍然采用条件记忆机制

两个版本的 Engram 都部署在第 2、12、22、32 层（从 1 开始计数），参数量约为 63.5B。

{{< hy41 "5" >}}

Engram 的公开结构规格没有明显变化，但 vLLM-Ascend 的 HY4.1-Flash 部署方案中明确采用了不同的 P/D 侧 Engram 精度：

| 部署场景 | Engram 精度 |
|---|---|
| Prefill | BF16 |
| Decode | INT8，Group Size = 16 |

需要注意，**Engram 量化精度变化属于权重及推理部署方案变化，并不等同于模型结构变化。** [^d]

## 三、核心变化：DFly2 升级为 DFly2.1

这是两个模型目前公开资料中最值得推理开发人员关注的结构差异。

DFly 是一种用于投机解码的草稿模型，与 MTP、Eagle3、dFlash 等技术的目标类似，都是希望通过一次主模型验证，尽可能多地生成有效 token。

### 3.1 DFly2 与 DFly2.1 对比

| 特性 | HY4-Flash | HY4.1-Flash |
|---|---|---|
| 草稿模型 | DFly2 | DFly2.1 |
| 草稿层数 | 5 | 5 |
| 参数量 | 0.85B | 0.85B |
| KV Share | 支持 | 支持 |
| Index Share | 支持 | 支持 |
| Fuse012 | 未明确披露 | 明确支持 |
| Anchor-based Sampling | 未明确披露 | 明确支持 |
| Logit Correction | 未明确披露 | 明确支持 |
| Confidence Head | 未明确披露 | 文档明确描述 |

[^c][^d][^f][^b]

### 3.2 投机解码流程对比

{{< hy41 "6" >}}

根据 [SGLang 的 HY4.1-Flash 适配文档](https://lmsysorg.mintlify.app/cookbook/autoregressive/Tencent/Hy4.1-flash)，DFly2.1 包含以下关键机制。[^f]

#### ① Fuse012

Fuse012 是草稿模型中的三槽位 MTP 特征融合机制。

可以简单理解为：草稿模型利用多路特征信息进行预测，而不是仅依赖单一特征表示。

其目标是为草稿模型提供更有效的预测信息，提高预测质量。具体融合张量及计算顺序需要结合模型源码确认。

#### ② Anchor-based Sampling（基于锚点的采样）

以锚点作为草稿生成过程的参考，组织后续候选 token 的预测。

其目的是改善多 token 预测过程中的一致性，减少无效的草稿预测。

#### ③ Logit Correction（Logit 校正）

Logits 是模型对词表中各个 token 输出的原始预测分数。

DFly2.1 使用低秩 SwiGLU 校正模块，Rank 为 128，对草稿预测分数进行调整。

{{< hy41 "7" >}}

#### ④ Confidence Head（置信度预测头）

用于评估草稿预测的可信程度，为投机解码提供额外的置信度信息。

具体如何利用置信度，还取决于推理框架的实现策略。

## 四、对 Prefill 和 Decode 性能有什么影响？

对于昇腾 NPU 上的模型推理性能优化，需要将主干结构变化和投机解码变化分开考虑。

{{< hy41 "8" >}}

### 4.1 Prefill 阶段

由于模型主干规格基本一致，相同输入长度、Batch Size、计算精度和并行策略下，两个模型的理论主体计算量接近。

重点关注的性能指标仍然是：

| 指标 | 关注程度 | 原因 |
|---|---|---|
| TTFT | 高 | 首 token 生成耗时 |
| Prefill TPS | 高 | 输入 token 处理能力 |
| MFU | 高 | 计算资源利用率 |
| MBU | 中高 | 权重、Engram 等数据访问 |
| EP 通信耗时 | 高 | MoE 专家通信 |
| KV Cache 写入耗时 | 高 | 长序列及池化场景 |

不能仅凭 HY4.1-Flash 版本号更高，就认为其纯 Prefill 性能一定更好。

### 4.2 Decode 阶段

DFly2.1 的升级更直接地影响 Decode 阶段。

投机解码的平均单 token 耗时可以简化为：

\[
TPOT \approx
\frac{T_{\text{draft}}+T_{\text{verify}}+T_{\text{other}}}
{N_{\text{output}}}
\]

其中：

- \(T_{\text{draft}}\)：草稿模型预测耗时。
- \(T_{\text{verify}}\)：主模型验证耗时。
- \(T_{\text{other}}\)：调度、通信等其他耗时。
- \(N_{\text{output}}\)：每轮实际输出的有效 token 数量。

如果 DFly2.1 增加的计算开销较小，同时能够提高每轮输出的有效 token 数量，就可能降低 TPOT。

### 4.3 投机解码收益交互演示

下面可以调整草稿模型耗时和每轮有效输出 token 数，观察 TPOT 的变化。

{{< hy41 "9" >}}

需要注意，TPOT 降低不代表每次 ITL 都会降低。投机解码可能一次性输出多个 token，也可能产生较长的轮次间隔，因此仍需要结合 ITL P90/P99 进行分析。

## 五、对池化开发有什么影响？

结合昇腾 950DT 上的 vLLM-Ascend 池化和 PD 分离开发场景，可以重点关注以下模块。

| 池化相关模块 | HY4.1-Flash 适配关注点 |
|---|---|
| KV Cache 池化 | 主干 MLA 规格一致，检查缓存布局兼容性 |
| Index Cache 池化 | 检查 IndexPool 索引及 Draft 共享机制 |
| SWA Cache | 检查滑动窗口缓存生命周期 |
| Engram | 检查 BF16/INT8 权重管理及数据搬运 |
| Prefix Cache | 重新验证前缀命中和缓存复用 |
| PD 分离 | 检查 P/D 两侧缓存格式及传输协议 |
| Draft Cache | 重点验证 DFly2.1 对主模型缓存的复用 |
| Model Runner | 检查 MRv2 中新增的投机解码执行路径 |

{{< hy41 "10" >}}

尤其需要注意：**即使两个模型的 KV Cache Shape 一致，也不能直接跨模型复用 KV Cache。** 因为两个版本的模型权重不同，相同输入 token 计算出的 K、V 也可能不同。

池化管理机制可以复用，但缓存内容必须保证模型版本隔离。

## 六、vLLM-Ascend 部署方案对比

根据目前最新的 vLLM-Ascend 官方适配文档：

| 配置项 | HY4-Flash | HY4.1-Flash |
|---|---|---|
| 已验证硬件 | 950DT | 950DT |
| Prefill 量化方案 | 支持 W4A4 | W4A4 |
| Decode 量化方案 | 支持 W4A8 | W4A8 |
| Prefill Engram | 视 checkpoint 而定 | BF16 |
| Decode Engram | 视 checkpoint 而定 | INT8 Group16 |
| 投机解码 | DFly 5 | Fuse012 DFly 5 |
| PD 分离 | 支持 | 支持 |
| KV 传输 | MooncakeConnectorV2 | MooncakeConnectorV2 |
| Model Runner V2 | 取决于版本及配置 | 官方方案明确采用 |

这些是当前文档中的部署方案，不代表模型只能使用上述精度和部署方式。[^c][^d]

官方适配文档：

- [HY4-Flash vLLM-Ascend 部署指南](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/HY4-Flash.html)
- [HY4.1-Flash vLLM-Ascend 中文部署指南](https://docs.vllm.ai/projects/ascend/zh-cn/main/tutorials/models/HY4.1-Flash.html)
- [腾讯混元 HY4.1-Flash 官方开源仓库](https://github.com/Tencent-Hunyuan/Hy4.1-flash/blob/main/README_CN.md)

## 七、总结

**HY4-Flash → HY4.1-Flash 变化一览**

| 模块 | 说明 | 变化 |
|---|---|---|
| Hybrid Attention | IndexPool + SWA | 基本不变 |
| LatentMoE | 512 专家，Top-16 | 基本不变 |
| iHC | 4 路残差流 | 基本不变 |
| Engram | 63.5B 条件记忆 | 基本不变 |
| ViT | 视觉编码器 | 基本不变 |
| DFly | DFly2 → DFly2.1 | 结构升级 |
| Post Training | 扩大后训练规模 | 训练升级 |
| 推理部署 | MRv2、Engram 量化等 | 方案更新 |

从推理开发角度来看，可以将 HY4.1-Flash 理解为：

\[
\boxed{
\begin{aligned}
\text{HY4.1-Flash}\approx {}&
\text{HY4-Flash 主干架构}\\
&+\text{DFly2.1 升级}\\
&+\text{后训练升级}
\end{aligned}
}
\]

因此，原有 HY4-Flash 的主干算子优化、池化适配、KV Cache 管理等工作具有较大的复用价值，而新增适配工作的重点应该放在 **DFly2.1、投机解码执行路径、缓存共享机制及精度性能回归验证** 上。

**分析边界：** 本次对比依据腾讯混元公开模型规格及推理框架适配文档，尚未逐项对比两个 checkpoint 的 `config.json`、权重张量 Shape 和模型实现源码。因此，能够确认公开的主干结构规格一致，但不能断言所有底层计算逻辑和算子调用路径完全相同。

[^a]: [HY4-Flash 官方模型说明](https://huggingface.co/tencent/Hy4-flash)
[^b]: [HY4.1-Flash 官方模型说明](https://huggingface.co/tencent/Hy4.1-flash)
[^c]: [HY4-Flash vLLM-Ascend 部署指南](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/HY4-Flash.html)
[^d]: [HY4.1-Flash vLLM-Ascend 中文部署指南](https://docs.vllm.ai/projects/ascend/zh-cn/main/tutorials/models/HY4.1-Flash.html)
[^e]: [腾讯混元 HY4.1-Flash 官方开源仓库](https://github.com/Tencent-Hunyuan/Hy4.1-flash/blob/main/README_CN.md)
[^f]: [SGLang 的 HY4.1-Flash 适配文档](https://lmsysorg.mintlify.app/cookbook/autoregressive/Tencent/Hy4.1-flash)
