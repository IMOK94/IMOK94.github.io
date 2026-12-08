+++
title = 'PD 分离场景下七种并行策略详解'
date = '2026-12-03T09:14:00+08:00'
description = '在 PD 分离场景下，逐个分析 TP、PP、DP、EP、SP、PCP、DCP 七种并行策略在 Prefill 和 Decode 阶段的适用性，并给出两种典型部署方案与卡数计算方法。'
draft = false
math = true

[params]
  topic = 'AI Infra 推理基础'
  readingOrder = 2
+++

在大模型推理的 **PD 分离（Prefill-Decode Disaggregation）** 场景下，P 和 D 阶段由于计算特点、显存需求、通信开销以及性能优化目标不同，适合采用不同的并行策略。

总体而言：

- **P 阶段（Prefill）：** 优先考虑计算效率，适合 TP、PCP，以及 MoE 模型中的 EP。
- **D 阶段（Decode）：** 优先考虑访存效率、KV Cache 容量、并发能力和通信延迟，适合 DP、EP、DCP，以及合理规模的 TP。
- **PP：** 主要解决大规模模型权重无法在现有设备中容纳的问题，P、D 阶段均可使用。
- **SP：** 主要用于序列维度上的计算和中间激活切分，在 P 阶段通常更有价值。

但这些策略并不是互斥的，也不是某种并行策略只能用于 P 或 D 阶段。实际部署通常采用多种并行策略组合。

## 一、P 阶段和 D 阶段的计算特点

![P 阶段和 D 阶段流程](images/01_pd_flow.png)

| P 阶段 | D 阶段 |
|---|---|
| **Compute Bound** | **Memory Bound** |
| 通常以计算瓶颈为主 | 通常以访存瓶颈为主 |
| 重点优化 TTFT、输入吞吐 | 重点优化 TPOT、输出吞吐 |

| 对比维度 | P 阶段 | D 阶段 |
|---|---|---|
| 主要任务 | 处理输入 Prompt | 生成输出 Token |
| 单请求单次计算 Token 数 | 大量 Token | 普通解码通常为 1 |
| 矩阵计算特点 | 大矩阵乘法 | 小批量矩阵乘法 |
| 计算密度 | 通常较高 | 通常较低 |
| 权重读取 | 大量 Token 复用权重 | 每轮计算需要访问权重 |
| KV Cache | 构建缓存 | 持续读取和追加缓存 |
| 主要瓶颈 | 算力、长序列 Attention | 显存带宽、通信延迟 |
| 核心性能指标 | TTFT、Input TPS | TPOT、ITL、Output TPS |
| 优化思路 | 提高并行计算能力 | 提高访存效率和并发能力 |

需要注意，计算密集型和访存密集型是典型特征，并非绝对结论。例如，大 Batch 的 Decode 也可能出现计算瓶颈，而 MoE Prefill 也可能受限于卡间通信。

## 二、七种并行策略的适用性总表

以下以 vLLM/vLLM-Ascend 大模型推理场景为背景。

**并行策略适用程度**

图例：优先考虑 / 按需使用 / 通常不优先。

| 策略 | P 阶段 | D 阶段 |
|---|---|---|
| TP（张量并行） | 优先考虑 | 合理规模 |
| PP（流水线并行） | 按需使用 | 按需使用 |
| DP（数据并行） | 扩展吞吐 | 优先考虑 |
| EP（专家并行） | MoE 推荐 | MoE 推荐 |
| SP（序列并行） | 优先评估 | 视 Batch 而定 |
| PCP（预填充上下文并行） | 长输入推荐 | 通常不开启 |
| DCP（解码上下文并行） | 非主要优化项 | 长上下文推荐 |

| 并行策略 | 英文全称 | 主要切分对象 |
|---|---|---|
| TP | Tensor Parallelism | 层内权重矩阵、计算 |
| PP | Pipeline Parallelism | Transformer 层 |
| DP | Data Parallelism | 不同请求 |
| EP | Expert Parallelism | MoE 专家 |
| SP | Sequence Parallelism | 序列维度的中间激活及部分计算 |
| PCP | Prefill Context Parallelism | Prefill 输入 Token 序列 |
| DCP | Decode Context Parallelism | 历史上下文 KV Cache |

上述适用程度是性能调优建议，而不是框架的强制限制。vLLM-Ascend 支持 P、D 实例分别配置并行策略。参见[官方参考文档](#九官方参考文档)。

## 三、逐个分析七种并行策略

### 1. TP（张量并行）

TP 将同一层的权重矩阵及计算任务分配到多张卡上。

![TP 张量并行](images/02_tp.png)

**P 阶段：适合使用 TP。**

P 阶段有大量 Token 需要计算，将矩阵计算拆分到多个 NPU 上，可以降低单卡计算压力，加快 Prefill，进而降低 TTFT。

由于计算量较大，通信开销相对更容易被摊薄。

**D 阶段：同样适用，但需要控制 TP 规模。**

TP 可以分摊权重读取压力、利用多卡显存带宽、降低单卡权重占用。但是 Decode 每一步的计算量通常比较小，TP 引入的集合通信可能成为性能瓶颈。

| 配置 | P 阶段 | D 阶段 |
|---|---|---|
| TP=1 | 单卡计算压力较大 | 无 TP 组内通信 |
| TP=2/4 | 多卡分担计算 | 兼顾访存和通信 |
| TP=8 | 进一步分摊计算 | 可能出现较高通信开销 |
| 更大 TP | 适合部分超大模型 | 需要重点评估通信收益 |

**结论：P 阶段可以积极评估较大 TP；D 阶段则需要寻找访存收益与通信开销之间的平衡点。**

---

### 2. PP（流水线并行）

PP 将不同的 Transformer 层分配到不同的卡上。

![PP 流水线并行](images/03_pp.png)

**P 阶段：按需使用。**

当模型权重非常大，单节点无法容纳整个模型时，可以通过 PP 将模型分布到多个节点。

如果拥有足够的微批次，还可以让不同流水线阶段同时处理不同微批次。

**D 阶段：按需使用，一般不作为降低 TPOT 的首选。**

单个请求的每一步 Decode 都必须经过全部流水线阶段，存在阶段间传输和等待开销。并发不足时还容易出现流水线气泡。

不过，PP 可以减少单卡权重占用，在跨节点部署时也可以避免过大的 TP 通信组。

**结论：PP 的核心价值是模型容量扩展，而非天然加速 P 或 D。**

---

### 3. DP（数据并行）

DP 将不同请求分配到不同的模型副本或 Attention DP Rank 上。

![DP 数据并行](images/04_dp.png)

*普通 DP 示意图，不包含跨 DP Rank 的 EP 专家共享。*

**P 阶段：适合增加整体吞吐。**

假设有 4 个长文本请求：

- TP4：4 张卡共同计算。
- DP4：4 个副本分别处理不同请求。

当单副本性能和显存容量足够时，DP 可以提高 Prefill 的整体请求处理能力，但通常不能直接加速单个长请求。

**D 阶段：非常适合高并发场景。**

不同 DP Rank 可以负责不同请求，独立调度 Decode，并利用各自的 KV Cache 空间。

相对于单纯扩大 TP，普通 DP 无须引入每层 TP 集合通信，适合扩展整体输出吞吐。

但开启跨 DP Rank 的 EP 后，MoE 层仍需要进行卡间专家通信。

**结论：DP 主要提升系统整体吞吐，而不是单请求计算速度。**

---

### 4. EP（专家并行）

EP 是专门针对 MoE 模型的并行策略，将不同路由专家分布到不同设备。

假设一个类似 HY4 的 MoE 层拥有 256 个路由专家，每个 Token 激活其中 8 个专家。

![EP 专家并行](images/05_ep.png)

*EP=4，每卡存放64个路由专家。为简化图示，省略共享专家。*

**P 阶段：非常适合 EP。**

因为 Prefill 阶段一次处理大量 Token，路由到各专家的 Token 数量相对充足，有利于提高专家矩阵计算效率。

**D 阶段：同样非常适合 EP，但通信要求更高。**

EP 可以让每张卡只存储一部分专家权重，降低单卡显存压力，并扩大可部署的 MoE 模型规模。

但 Decode 阶段容易出现专家负载不均衡。

假设整个 EP 组采用 256 个路由专家，每个 Token 激活 8 个专家：

**每个专家平均分配的 Token 数**

假设路由完全均衡，不考虑共享专家。

| P 单步 Token 数 | D 单步 Token 数 |
|---|---|
| 4096 | 64 |

![每个专家平均分配的 Token 数](images/06_expert_tokens.png)

$$
\text{平均每专家 Token 数}=\frac{T\times K}{E}
$$

T：Token 数；K：Top-K；E：路由专家总数。

默认示例中，P 阶段每个专家平均处理 128 个 Token，而 D 阶段只有 2 个。

这意味着 D 阶段更容易遇到：

- 专家负载不均衡。
- 热点专家拖慢整个 Decode Step。
- 小矩阵计算效率不足。
- Dispatch/Combine 通信耗时占比过高。
- 部分专家没有 Token 可以计算。

因此，P 阶段的 EP 优化更侧重**高吞吐通信和专家计算效率**，D 阶段的 EP 优化更侧重**低延迟通信和专家负载均衡（EPLB）**。参见 [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)。

---

### 5. SP（序列并行）

SP 主要沿 Token 序列维度切分中间激活和部分计算，通常与 TP 配合使用。

![SP 序列并行](images/07_sp.png)

**P 阶段：适合使用。**

Prefill 阶段 Token 数量较大，因此将部分 RMSNorm、残差计算、中间激活等按序列维度进行切分，可以降低重复计算和显存压力。

某些 MoE SP 实现还能够减少重复专家计算。

**D 阶段：需要根据 Batch 大小判断。**

假设 TP=8：

| 场景 | 单步 Token 数 | SP 切分后平均每卡 Token 数 |
|---|---|---|
| Prefill | 8192 | 1024 |
| 大 Batch Decode | 512 | 64 |
| 小 Batch Decode | 32 | 4 |
| 单请求 Decode | 1 | 需要 Padding 等额外处理 |

如果 Token 数量很少，SP 引入的通信、对齐及 Padding 开销可能大于实际收益。

在 vLLM-Ascend 中，部分 SP 实现通过 FlashComm1 开启，例如：

```bash
--tensor-parallel-size 4 \
--enable-expert-parallel \
--additional-config '{"enable_flashcomm1": true}'
```

具体支持范围取决于模型和版本。参见 [vLLM-Ascend Sequence Parallelism](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/sequence_parallelism.html)。

---

### 6. PCP（Prefill Context Parallelism）

PCP 是针对长上下文 Prefill 的并行策略。

假设输入序列长度为 32768，PCP=4。

![PCP 预填充上下文并行](images/08_pcp.png)

**P 阶段：长输入场景下非常推荐评估。**

PCP 让多张卡共同处理同一个长序列，分摊 Attention 相关计算压力。

特别适合：

- 32K、64K、128K 等长输入。
- 超长上下文推理。
- TTFT 较高的场景。
- Prefill 算力不足的场景。

启动参数：

```bash
--prefill-context-parallel-size 4
```

**D 阶段：通常不开启 PCP。**

Decode 每个请求每步只有少量新 Token，不具备 Prefill 阶段大量 Query Token 的特点。

在当前 vLLM-Ascend 官方文档的 PD 分离部署中，PCP 应配置在 P 实例，D 实例需要设置 PCP=1。参见 [vLLM-Ascend Context Parallel](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/context_parallel.html)。

---

### 7. DCP（Decode Context Parallelism）

DCP 主要沿历史上下文的序列维度切分 KV Cache。

假设某个请求已经拥有 32768 Token 的 KV Cache，且采用存在 KV Cache 重复存储的 MLA 模型。

![不开启 DCP 与开启 DCP 的 KV Cache 分布对比](images/09_dcp.png)

| 原单卡 KV Cache | DCP 后单卡 KV Cache |
|---|---|
| 32K | 8K |

*理想化 MLA 示例：KV Cache 存储量降低 75%，不代表模型总显存降低 75%。实际 KV Cache 可采用交错分片。*

**P 阶段：不是主要优化策略。**

P 阶段的主要目标是加快新输入 Token 的计算，这通常由 PCP、TP 等策略解决。但 DCP 仍可能涉及 Prefill 执行和 KV Cache 布局。

**D 阶段：非常适合长上下文场景。**

DCP 的主要价值包括减少重复 KV Cache、降低单卡缓存压力、扩大最大并发能力，以及分摊历史 Attention 的计算和访存压力。

代价是引入额外的 Attention 结果通信。

启动参数示例：

```bash
--tensor-parallel-size 4 \
--decode-context-parallel-size 4
```

特别注意：DCP 通常复用已有并行组中的设备，而不是额外增加设备数量。在 PCP=1 的情况下，DCP 复用 TP Rank。参见 [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) 和 [vLLM-Ascend Context Parallel](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/context_parallel.html)。

## 四、SP、PCP、DCP 的区别

这三种策略都涉及序列维度，但优化的对象不同。

![SP、PCP、DCP 切分对象对比](images/10_sp_pcp_dcp.png)

**SP：切分中间激活**

优化部分层的计算、通信及中间激活。

**PCP：切分 Prefill 输入序列**

多卡共同处理一个长输入请求，重点优化 TTFT。

**DCP：切分历史 KV Cache**

降低重复 KV Cache 占用，重点优化长上下文 Decode。

| 对比维度 | SP | PCP | DCP |
|---|---|---|---|
| 切分对象 | 中间激活 | 输入序列 | KV Cache |
| 主要优化阶段 | P 为主 | P | D |
| 优化 TTFT | 有帮助 | 主要目标 | 非主要目标 |
| 优化 KV Cache 容量 | 非主要目标 | 视实现而定 | 主要目标 |
| 优化并发能力 | 间接 | 间接 | 直接扩大缓存容量 |
| 是否额外增加卡数 | 通常不增加 | 通常增加 | 通常不增加 |

## 五、PD 分离场景的典型部署方案

以下以一个类似 HY4 的 MoE 模型为例，假设 P、D 各有 8 张 NPU 卡，并且权重容量、算子和框架版本均满足相应部署条件。

### 方案一：P 采用 TP8，D 采用 DP8 + EP8

![方案一：P TP8，D DP8+EP8](images/11_scheme1.png)

P 侧核心配置：

```bash
--tensor-parallel-size 8 \
--data-parallel-size 1 \
--pipeline-parallel-size 1 \
--enable-expert-parallel
```

D 侧核心配置：

```bash
--tensor-parallel-size 1 \
--data-parallel-size 8 \
--pipeline-parallel-size 1 \
--enable-expert-parallel
```

D 侧 Attention 权重在不同 DP Rank 上复制，MoE 专家则分布于 8 张卡。

这种配置能够减少 D 侧的 TP 通信，同时利用 EP 分摊专家权重，并通过 DP 提高请求并发能力。

在不额外引入 PCP 的标准 vLLM EP 配置中：

$$
EP=TP\times DP
$$

因此这里的 DP8+EP8 并不是需要 64 张卡，而是同样的 8 张卡承担不同类型的并行任务。参见 [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)。

需要注意，8 个完全独立、仅通过外部负载均衡连接的 TP1 实例，不会自动组成 EP8，必须建立跨 Rank 的专家通信组。

### 方案二：P 采用 TP2 + PCP4，D 采用 TP4 + DP2 + DCP4

适合长输入、长上下文，并且 KV Cache 容量比较紧张的场景。

![方案二：P TP2+PCP4，D TP4+DP2+DCP4](images/12_scheme2.png)

*DCP4 复用各自 DP 组中的 4 张 TP 卡，不额外占用设备。*

P 侧核心配置：

```bash
--tensor-parallel-size 2 \
--data-parallel-size 1 \
--prefill-context-parallel-size 4 \
--enable-expert-parallel
```

D 侧核心配置：

```bash
--tensor-parallel-size 4 \
--data-parallel-size 2 \
--prefill-context-parallel-size 1 \
--decode-context-parallel-size 4 \
--enable-expert-parallel
```

该方案的主要思想是：

P 侧通过 PCP 分摊长输入序列计算，D 侧通过 DCP 减少 KV Cache 重复存储，并利用 DP 扩展并发。

这里仅展示并行拓扑，不是已经完成验证的 HY4 启动脚本。具体是否支持，需要检查 Attention 后端、KV Connector、模型结构以及框架版本。

## 六、各种并行策略如何计算实际卡数

在常规 vLLM-Ascend 部署中，可按以下关系理解：

$$
N_{\text{NPU}}=TP\times PP\times DP\times PCP
$$

EP、SP、DCP 通常复用已有并行拓扑，并非独立乘数。

**并行策略卡数计算器**

| 参数 | 原交互控件可选值 | 当前默认值 |
|---|---|---|
| TP Size | 1 / 2 / 4 / 8 | 2 |
| PP Size | 1 / 2 / 4 / 8 | 1 |
| DP Size | 1 / 2 / 4 / 8 | 1 |
| PCP Size | 1 / 2 / 4 / 8 | 4 |
| DCP Size | 1 / 2 / 4 / 8 | 1 |
| 专家并行 | 开启 / 关闭 | 开启 EP |

| 所需 NPU 数量 | EP Size（常见 PCP=1 配置） |
|---|---|
| **8 卡** | **视实现而定** |
| 2 × 1 × 1 × 4 | EP 不单独增加卡数 |

原计算器的条件提示：

- 配置警告：PCP=1 时，DCP Size 通常必须整除 TP Size。
- PCP 与 DCP 叠加，需要检查具体 Attention 后端和版本支持情况。

*本计算器用于理解并行拓扑，不代表所有组合均能正常启动或获得性能收益。*

## 七、实际性能优化中，应该如何选择？

| 当前性能问题 | 优先评估的策略 | 优化目的 |
|---|---|---|
| P 阶段 TTFT 过高 | PCP、TP | 分摊单请求计算 |
| P 阶段整体吞吐不足 | DP、EP、SP | 提高整体计算效率 |
| P 阶段长序列 Attention 耗时高 | PCP | 分摊长上下文计算 |
| P 阶段专家计算耗时高 | EP、SP | 提高专家计算效率 |
| D 阶段 TPOT 过高 | 调整 TP、EP 规模 | 平衡访存与通信 |
| D 阶段输出吞吐不足 | DP、EP | 提高并发处理能力 |
| D 阶段 KV Cache 不足 | DCP、TP | 降低单卡缓存压力 |
| D 阶段专家负载不均衡 | EP + EPLB | 降低热点专家等待 |
| 模型权重无法装入显存 | TP、EP、PP | 分摊权重存储 |
| 跨节点 TP 通信耗时过高 | PP、重新划分 TP 组 | 降低高频跨节点通信 |

### 结合你之前的 32K/1K 性能优化实验

你之前的实验基线为 TP1、DP8，负载为 32K 输入、1K 输出、28 并发。

![TTFT P90 与 TPOT P90](images/13_baseline.png)

如果将类似负载迁移到 PD 分离场景，可以优先评估：

| 优化优先级 | 实验方向 | 原因 |
|---|---|---|
| 1 | P 侧引入 PCP | 输入序列长，重点降低 TTFT |
| 2 | P 侧调整 TP、DP 比例 | 平衡单请求延迟与整体输入吞吐 |
| 3 | P 侧评估 EP、SP | 优化 MoE 专家及中间计算 |
| 4 | 调整 P:D 资源配比 | 根据两阶段实际处理能力分配卡数 |
| 5 | D 侧维持较小 TP，使用 DP+EP | 利用现有 TPOT 余量 |
| 6 | D 侧按需引入 DCP | 在 KV Cache 或长上下文访存成为瓶颈时使用 |

这里属于基于历史性能数据的优化方向推断，并不是已经通过实测验证的结论。PD 分离之后还需要单独分析 P/D 吞吐、KV Cache 传输耗时和 E2E 吞吐，避免 P 阶段的优化收益被传输开销抵消。

## 八、最终总结

### P 阶段：以计算效率为中心

**TP · PCP · EP · SP**

优先提高多卡计算效率，分摊长序列 Attention 和 MoE 计算，降低 TTFT。

DP 用于扩展整体吞吐，PP 用于扩展模型容量。

### D 阶段：以访存和并发效率为中心

**DP · EP · DCP · 适量 TP**

优先提高显存带宽利用率、KV Cache 容量和请求并发能力，降低 TPOT。

避免不必要的高频通信，重点关注专家负载均衡。

可以通过以下七句话记忆：

| 策略 | 核心作用 |
|---|---|
| TP | 多张卡一起计算同一层 |
| PP | 不同卡负责不同模型层 |
| DP | 不同副本负责不同请求 |
| EP | 不同卡负责不同专家 |
| SP | 不同卡处理不同中间激活分片 |
| PCP | 多张卡共同处理一个长输入 |
| DCP | 多张卡共同保存和访问历史 KV Cache |

## 九、官方参考文档

| 文档 | 主要内容 |
|---|---|
| [vLLM Context Parallel Deployment](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) | PCP、DCP 原理 |
| [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) | DP、TP、EP 组合部署 |
| [vLLM-Ascend Context Parallel](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/context_parallel.html) | 昇腾 PCP、DCP 支持范围 |
| [vLLM-Ascend Sequence Parallelism](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/sequence_parallelism.html) | SP、FlashComm |
| [vLLM-Ascend Pipeline Parallelism](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/pipeline_parallel.html) | PP 及组合特性 |
| [vLLM-Ascend Disaggregated Prefill](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/disaggregated_prefill.html) | PD 分离部署原理 |

**版本注意事项：** 上游 vLLM 和 vLLM-Ascend 的特性支持并不完全一致。例如当前 vLLM-Ascend main 文档明确说明，950PR/950DT 上 MLA、SFA 支持 DCP，而 GQA 的 DCP 支持已移除。因此，实际部署时不能仅根据理论并行策略判断特性是否能够开启，还需要结合所使用版本的兼容性矩阵。参见 [vLLM-Ascend Context Parallel](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/context_parallel.html)。
