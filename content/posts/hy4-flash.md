+++
title = 'HY4-Flash 模型结构及与 HY4 的对比'
date = '2026-12-03T08:13:00+08:00'
description = '从 Transformer 主干、混合注意力、LatentMoE 和 Engram 四个角度，对比 HY4-Flash 与 HY4 的模型结构差异，并估算参数量、通信量和权重大小。'
draft = false
math = true

[params]
  topic = 'AI Infra 推理基础'
  readingOrder = 2
+++


HY4-Flash 并不是简单地将 HY4 进行剪枝或者 FP4 量化，而是通过调整 Transformer 层数、隐藏层维度、注意力机制、MoE 专家结构，并引入 Engram 条件记忆机制，重新设计模型架构，以降低激活参数量和推理计算开销。

从模型结构角度，可以重点关注五项变化：

- Transformer 主干：减少层数和 Hidden Size。
- Attention：引入混合注意力机制。
- MoE：引入 LatentMoE 潜空间专家机制。
- Engram：新增条件记忆模块。
- iHC：保留多路残差连接机制。

根据腾讯混元官方模型说明，HY4-Flash 最核心的三项架构创新是 **Hybrid Attention、LatentMoE、Engram**。[^flash]

## 一、HY4 与 HY4-Flash 整体模型结构对比图

![HY4 与 HY4-Flash 整体模型结构对比图](images/01-overall.png)

*根据官方模型规格绘制的模块组成图。Dense FFN 与 MoE 分布在不同层，iHC 位于残差通路，DFly2 位于主干之外，并非严格的 forward 串行执行顺序。*

## 二、HY4 与 HY4-Flash 详细参数对比

| 模型参数 | HY4 | HY4-Flash | 变化 |
|---|---:|---:|---|
| 总参数量（近似） | 770B | 220B | ↓ 71.4% |
| 文本激活参数量 | 49B | 11.3B | ↓ 76.9% |
| Transformer 层数 | 78 | 42 | ↓ 46.2% |
| Dense FFN 层数 | 1 | 1 | 不变 |
| MoE 层数 | 77 | 41 | ↓ 46.8% |
| Hidden Size | 6144 | 3072 | ↓ 50% |
| Vocabulary Size | 120832 | 120832 | 不变 |
| 最大上下文长度 | 1M | 1M | 不变 |
| iHC 残差流数量 | 4 | 4 | 不变 |
| Attention 类型 | Gated DSA | IndexPool + SWA | 重构 |
| MLA | 支持 | 支持 | 保留 |
| Q LoRA Rank | 2048 | 1024 | ↓ 50% |
| KV LoRA Rank | 512 | 512 | 不变 |
| Attention Heads | 64 | 32 / 64 | 分层配置 |
| 路由专家数量 | 256 | 512 | ↑ 100% |
| 激活路由专家数量 | 8 | 16 | ↑ 100% |
| 共享专家数量 | 1 | 1 | 不变 |
| 专家中间层维度 | 2048 | 1536 | ↓ 25% |
| MoE 潜空间维度 | 无 | 1536 | 新增 |
| Dense FFN 中间维度 | 18432 | 13824 | ↓ 25% |
| Engram | 无 | 63.5B | 新增 |
| ViT 层数 | 40 | 27 | ↓ 32.5% |
| DFly2 层数 | 5 | 5 | 不变 |
| DFly2 参数量 | 3.3B | 0.85B | ↓ 74.2% |

数据来源：腾讯混元官方模型规格。HY4 的 770B 为语言主干参数量，HY4-Flash 的约 220B 包含 Engram 等模块，因此总参数量降幅为近似比较。[^hy4][^flash]

![模型规模变化](images/02-scale.png)

## 三、修改一：Attention 注意力机制重构

这是 HY4-Flash 最重要的结构变化之一。

### 3.1 HY4：Gated DSA + IndexCache

HY4 的注意力机制主要由 MLA、Indexer、稀疏注意力和跨层索引复用组成。

![HY4 注意力逻辑示意](images/03-dsa.png)

*HY4 注意力逻辑示意，省略具体门控、归一化和 RoPE 等细节。*

Indexer 负责选择相关的历史 Token，Sparse Attention 负责对选中的 Token 进行注意力计算，IndexCache 则用于减少跨层重复索引计算。

### 3.2 HY4-Flash：Hybrid Attention

HY4-Flash 不再统一采用 HY4 的 Gated DSA 布局，而是将两种注意力交替部署：

- **IndexPool**：稀疏注意力，负责长距离上下文关联。
- **SWA（Sliding Window Attention）**：滑动窗口注意力，负责局部上下文关联。

两者仍然基于 MLA 注意力形式。[^flash]

![IndexPool 与 SWA 的注意力范围对比](images/04-attention-range.png)

### 3.3 两种 Attention 参数对比

| 参数 | IndexPool | SWA |
|---|---:|---:|
| Transformer 层数 | 12 | 30 |
| Attention Heads | 32 | 64 |
| Q LoRA Rank | 1024 | 1024 |
| KV LoRA Rank | 512 | 512 |
| QK Head Dim | 256 | 256 |
| RoPE Dim | 64 | 64 |
| NoPE Dim | 192 | 192 |
| Value Head Dim | 256 | 256 |
| 注意力范围 | 最多 2048 Token | 最近 512 Token |
| RoPE Base | 10000000 | 10000 |
| 主要作用 | 长距离关联 | 局部关联 |

### 3.4 HY4-Flash 的 42 层具体分布

官方定义的层排列方式为：

$$
2\times Sparse+10\times(3\times SWA+Sparse)
$$

即前两层使用稀疏注意力，后续按照三个 SWA 层加一个稀疏注意力层的方式循环。

![HY4-Flash 42 层 Transformer 结构分布](images/05-layer-grid.png)

**第 2 层（Layer 1）**

| | |
|---|---|
| Attention | IndexPool 稀疏注意力 |
| Attention Heads | 32 |
| 注意力范围 | 最多 2048 Token |
| FFN | LatentMoE |
| Engram | 包含 |
| iHC | 4 路残差流 |

*原交互图说明：点击任意 Transformer 层，可以查看该层的模型结构配置。层索引从 0 开始。本文档保留当前选中 Layer 1 的静态状态。*

### 3.5 对推理性能有什么影响？

以 32K 输入长度为例，假设当前 Token 已有足够长的历史上下文。

![单个 Query 的注意力范围上限](images/06-query-range.png)

*仅对比注意力访问范围，不代表实际算子耗时或完整模型 FLOPs。*

按照各层最大注意力范围进行简单估算：

HY4：

$$
78\times2048=159744
$$

HY4-Flash：

$$
12\times2048+30\times512=39936
$$

两者相比，HY4-Flash 的累计注意力 Token 访问范围上限约为 HY4 的 25%。

但由于 Attention Heads、Indexer 开销、矩阵维度和算子实现不同，**不能直接认为 Attention 性能提升了 4 倍**。

---

## 四、修改二：MoE 升级为 LatentMoE

这是 HY4-Flash 降低专家计算开销的核心设计。

### 4.1 HY4 的传统 MoE

HY4 的 Hidden Size 为 6144，每个 Token 从 256 个路由专家中选择 8 个，同时经过一个共享专家。

对于单个路由专家，采用 SwiGLU 结构时，可以简化理解为：

```text
输入：6144 维
    ↓
Gate / Up 投影：6144 → 2048
    ↓
SwiGLU 激活
    ↓
Down 投影：2048 → 6144
    ↓
输出：6144 维
```

### 4.2 HY4-Flash 的 LatentMoE

HY4-Flash 首先将 3072 维的 Hidden States 投影到 1536 维潜空间，再由路由专家进行计算，最后将路由专家结果投影回原始隐藏层维度。

![HY4 MoE 与 HY4-Flash LatentMoE 对比](images/07-latent-moe.png)

*绿色模块为 LatentMoE 新增的潜空间投影。图中省略共享专家内部计算和 Router 的具体数据依赖。*

### 4.3 为什么专家数量增加了，计算量反而降低？

因为 HY4-Flash 的每个路由专家都变小了。

假设每个专家采用标准 SwiGLU 三矩阵结构，不计 Bias，则单个专家的参数量为：

$$
P=3\times d_{\text{input}}\times d_{\text{intermediate}}
$$

HY4 单个路由专家：

$$
3\times6144\times2048
=37.75M
$$

HY4-Flash 单个路由专家：

$$
3\times1536\times1536
=7.08M
$$

![路由专家参数规模对比](images/08-expert-scale.png)

*理论估算，仅包含路由专家内部权重，不包含共享专家、Router、潜空间投影和量化参数。*

可以看到，虽然 Top-K 从 8 增加到了 16，但单 Token 激活的路由专家内部参数量仍减少了 62.5%。

### 4.4 对 EP 专家并行通信的影响

如果 EP 的 Dispatch 和 Combine 操作发生在 1536 维潜空间中，那么传输的数据量也有机会减少。

以 BF16 为例，假设不考虑量化、通信元数据和本地专家命中：

| 参数 | HY4 | HY4-Flash |
|---|---:|---:|
| Dispatch 特征维度 | 6144 | 1536 |
| Top-K | 8 | 16 |
| 每元素字节数 | 2 | 2 |
| 每 Token 理论 Dispatch 数据量 | 96 KiB | 48 KiB |
| 理论数据量降幅 | — | 50% |

![EP Dispatch 理论数据量估算](images/09-ep.png)

*假设每个 Token 向每个选中的路由专家分别发送一份特征。实际 HCCL All-to-All 数据量还取决于 EP 拓扑、路由分布、通信实现及投影位置。*

对于昇腾 NPU 推理开发，LatentMoE 需要重点关注潜空间投影算子、GMM 算子、Dispatch/Combine 通信以及专家负载均衡。

---

## 五、修改三：新增 Engram 条件记忆机制

HY4 不包含 Engram，而 HY4-Flash 新增了约 63.5B 的 Engram 参数。

### 5.1 Engram 模块结构

![Engram 模块结构](images/10-engram.png)

*根据 HY4-Flash 官方 N-gram 参数绘制的简化数据流。*

### 5.2 Engram 参数配置

| 配置 | HY4-Flash |
|---|---:|
| 部署层索引 | 1、11、21、31 |
| 部署层数 | 4 |
| N-gram 类型 | Bigram、Trigram |
| 每种 N-gram 的 Hash Heads | 8 |
| 每个 Hash Head 的词表容量 | 10.3M |
| 每个 Hash Head 的向量维度 | 96 |
| 每种 N-gram 的向量维度 | 768 |
| 拼接后的记忆向量维度 | 1536 |
| 记忆表参数量 | 约 63.4B |
| Engram 模块总参数量 | 约 63.5B |

根据上述配置，可以估算 Engram 记忆表的参数量：

$$
4\times2\times8\times10.3M\times96
$$

$$
\approx63.28B
$$

与官方公布的约 63.4B 记忆表参数量基本一致，差异来自词表容量取整等因素。

### 5.3 HY4-Flash 参数组成

![HY4-Flash 参数组成](images/11-parameter-donut.png)

*Engram 约占模型总参数量的 28.8%，但每次推理只需读取少量相关记忆向量。*

这也是 HY4-Flash 的一个重要设计思路：用较大的稀疏记忆容量弥补模型主干缩小后可能损失的部分表达能力。

Engram 参数量很大，但不需要对整个记忆表执行 Matmul 运算，因此其主要性能瓶颈更可能是访存而非矩阵计算。

---

## 六、修改四：缩小 Transformer 主干

除了三个核心架构创新之外，HY4-Flash 还大幅缩小了模型主干。

![Transformer 主干规模对比](images/12-backbone.png)

*每条横线代表三个 Transformer 层，宽度按 Hidden Size 比例绘制。*

假设当前处理的 Token 数量为 128，那么模型主干 Hidden States 的形状变化如下：

```python
# HY4
hidden_states.shape = [128, 6144]

# HY4-Flash
hidden_states.shape = [128, 3072]

# HY4-Flash 路由专家潜空间
latent_states.shape = [128, 1536]
```

对于 BF16 数据：

| 张量 | 元素数量 | 数据大小 |
|---|---:|---:|
| HY4 Hidden States | 786432 | 1.5 MiB |
| HY4-Flash Hidden States | 393216 | 0.75 MiB |
| HY4-Flash Latent States | 196608 | 0.375 MiB |

这里只计算单个二维张量，不包含 iHC 多路残差流及其他中间张量。

主干缩小后，通常能够减少矩阵计算、激活访存、部分集合通信数据量以及 Transformer 层间的串行执行开销。

---

## 七、修改五：视觉编码器和投机解码模块缩小

### 7.1 ViT 视觉编码器

| 参数 | HY4 | HY4-Flash |
|---|---:|---:|
| ViT 参数量 | 1.23B | 0.43B |
| ViT 层数 | 40 | 27 |
| Hidden Size | 1536 | 1152 |
| Intermediate Size | 6144 | 4304 |
| Attention Heads | 16 | 16 |
| Patch Size | 16 × 16 | 16 × 16 |
| Visual Feature Merging | 2 × 2 | 2 × 2 |

HY4-Flash 仍然是原生支持文本和图像输入的多模态模型，并没有删除视觉编码器。

### 7.2 DFly2 投机解码

![DFly2 投机解码](images/13-dfly.png)

*候选 Token 数量仅为示意，不代表实际固定投机长度。*

两者都采用五层 DFly2 草稿模型，但 HY4-Flash 的草稿模型参数量更小。它仍然利用主模型的 KV Cache 和稀疏索引进行投机解码。[^hy4][^flash]

---

## 八、HY4-Flash 单层 Transformer 完整结构示意

将前面介绍的模块组合起来，可以得到以下单层结构。

![HY4-Flash 单层 Transformer 完整结构示意](images/14-transformer.png)

*典型 MoE 层逻辑结构。IndexPool 与 SWA 根据层配置二选一；Engram 仅在指定层存在；首层使用 Dense FFN 替代 LatentMoE。具体 iHC、Norm、Engram 融合位置需以模型 forward 代码为准。*

## 九、从 vLLM-Ascend 推理开发角度看，需要关注哪些变化？

结合昇腾 NPU 推理性能优化场景，HY4-Flash 相较于 HY4，可能涉及以下适配和优化方向。

| 模型模块 | HY4-Flash 新变化 | 重点优化方向 |
|---|---|---|
| Attention | IndexPool | 分组索引、稀疏索引生成 |
| Attention | SWA | 滑窗 Attention 算子、KV Cache 管理 |
| MLA | Q Rank 减半 | Q 投影、Matmul Shape 适配 |
| RoPE | 不同 Attention 层采用不同配置 | RoPE、MRoPE 算子适配 |
| LatentMoE | 新增降维和升维投影 | Matmul、投影融合 |
| MoE Router | 512 选 16 | Top-K、路由负载均衡 |
| MoE Experts | 专家维度缩小 | GMM、SwiGLU、量化算子 |
| EP | 潜空间特征通信 | Dispatch、Combine、HCCL |
| Engram | 新增大型记忆表 | Hash、Gather、Embedding Lookup |
| Engram | 记忆特征融合 | Gate、Matmul、融合算子 |
| Engram | 大容量权重存储 | 显存管理、Offload、Prefetch |
| iHC | 保留 4 路残差流 | iHC 算子适配与融合 |
| DFly2 | 草稿模型缩小 | 投机解码、采信率、TPOT |

### Prefill 和 Decode 的优化侧重点

| 阶段 | 重点关注 |
|---|---|
| Prefill | IndexPool 索引生成、SWA 批量计算、Engram 批量查表、LatentMoE 计算吞吐 |
| Decode | 小 Batch GMM、EP 通信延迟、Engram 随机访存、SWA KV 读取、DFly2 投机解码 |

对于你之前关注的 32K 长序列、Prefill 瓶颈场景，HY4-Flash 的混合注意力和更少的 Transformer 层数尤其值得关注。不过，是否真正提升 TTFT 和端到端吞吐，仍需要通过 AISBench 和 msprof 实测确认。

## 十、理论权重大小对比

![HY4 与 HY4-Flash 权重大小估算器](images/15-weights.png)

*采用十进制 GB，不包含量化 Scale、混合精度、KV Cache、激活张量及通信 Buffer。实际 FP4 模型不一定对 Engram 等全部模块进行 FP4 量化。*

## 十一、总结

![HY4 到 HY4-Flash 架构演进](images/16-summary.png)

可以将 HY4-Flash 的架构设计概括为：

**更小的 Transformer 主干 + 更高效的注意力 + 更小的路由专家 + 更大的稀疏记忆容量。**

它不是单纯减少参数，而是重新分配模型的计算资源和记忆资源，在保留 1M 长上下文能力的同时，降低每 Token 的激活参数量。

## 十二、官方参考资料

**HY4 官方代码仓**

770B 模型规格、Gated DSA、MoE、iHC

[查看官方资料](https://github.com/Tencent-Hunyuan/Hy4)

**HY4-Flash 官方中文文档**

Hybrid Attention、LatentMoE、Engram 详细规格

[查看官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)

**HY4-Flash 官方代码仓**

模型介绍、部署方式及评测结果

[查看官方代码仓](https://github.com/Tencent-Hunyuan/Hy4-flash)

**Engram 原始论文**

Conditional Memory via Scalable Lookup

[查看 arXiv 论文](https://arxiv.org/abs/2601.07372)

**说明：**以上模型规格依据腾讯混元公开资料，结构对比图为根据官方参数重新绘制的教学示意图。专家参数量、EP 通信量、权重大小均为理论估算，未直接检查内部 HY4-Flash 权重、vLLM-Ascend 适配代码或真机 Profiling 数据，因此不能作为实际性能测试结论。

[^hy4]: [HY4 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4)
[^flash]: [HY4-Flash 官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)、[HY4-Flash 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4-flash)

---

> 导出说明：原回答正文、表格、公式及图示信息保留；聊天界面中的交互式图表转换为静态 PNG（Layer 1、64 Token、BF16 通信、FP4 权重估算），原引用组件替换为普通 Markdown 链接。图示为按原图逻辑重绘，非聊天界面的逐像素截图；未重新核验或修订原回答的技术结论。图片采用相对路径，需与 `images` 文件夹一同保存。
