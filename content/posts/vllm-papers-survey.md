+++
title = 'vLLM 与 vLLM-Ascend 代表性论文选读：机制、证据边界与工程含义'
date = '2026-12-04T09:30:00+08:00'
description = '把 30 篇常被引用的 vLLM / vLLM-Ascend 论文按证据类型重新分层，说明每篇能证明什么、不能证明什么，以及在 Ascend 910C 上部署时能拿走哪些具体动作。'
draft = false
math = true

[params]
  topic = 'AI Infra 推理基础'
  readingOrder = 4
+++

调研时间 2026-12-04。范围是 arXiv 与已发表会议论文，检索走 arXiv export API 加论文 HTML 正文，没有用网页搜索接口。文中数字都标了出处论文和实验条件；摘要与正文没写清的地方直接标“未核实”或“仅示意”。

## 先认清：这一类“vLLM 论文”不是同一种东西

vLLM 本体只有一篇正式论文，即 SOSP 2023 的 PagedAttention；vLLM-Ascend 至今没有自己的论文。其余所有打着 vLLM 旗号的工作，按证据能支撑什么可以分成四类。混在一起读，最容易得出的错误结论是“某篇论文的 92% 就是当前 vLLM 的能力”。

| 类型 | 代表工作 | 能证明什么 | 不能证明什么 |
|---|---|---|---|
| A 奠基机制 | PagedAttention (2309.06180)、Orca (OSDI'22) | 一个抽象（分页 KV、迭代级调度）为什么有效，以及当时最优实现拿到多少收益 | 今天 vLLM 的实际性能，后续版本的行为 |
| B 引擎层测量与替代 | vAttention (2405.04437)、Cold Start (2606.07362)、Jenga (2503.18292) | vLLM 某一版本、某一配置下可复现的开销结构，以及同层替代设计的收益 | 上游后续版本是否已经修掉，换硬件是否仍成立 |
| C 把 vLLM 当基线的系统研究 | Sarathi-Serve、DistServe、Mooncake、HAWK、LMetric | 在明确基线、测试床下，某一层（调度、分离、传输、路由）的增益 | vLLM 上游能力，对 Ascend 的可迁移性 |
| D 昇腾生态 | vLLM-Ascend 现场研究 (2607.08215)、CloudMatrix384 (2506.12708)、OmniInfer (2511.22481)、EPD-Serve (2601.11590) | 昇腾上整栈组合的可用性边界与调优结果 | 上游 vLLM 的能力，其他厂商栈的可迁移性 |

下面的顺序是：底座 → 引擎内部 → 集群 → 昇腾。vLLM-Ascend 相关的可用论文几乎全部落在第四类，质量与口径差异也最大。

![论文分层与依赖关系](images/01_survey_map.png)

把结论挂到正确的层，是这类文献阅读里最容易出错的一步：

![推理栈分层与结论归属](images/09_layers.png)

## 底座：PagedAttention 实际解决的是“预留锁住显存”

论文是 Kwon 等人的 *Efficient Memory Management for Large Language Model Serving with PagedAttention*（SOSP 2023，[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)）。它有三层内容，只记住“分页很聪明”会漏掉后两层。

### 瓶颈在预留，不在容量

当时的系统（Orca、FasterTransformer）按 `max_seq_len` 给每个请求一次性预分配一段连续 KV 内存。论文实测这类系统的有效内存利用率最低只有 20.4%（§3.1），浪费来自三处：为未来 token 预留的 slot、按最大长度超额分配造成的内部碎片、buddy allocator 造成的外部碎片。

所以吞吐受限的直接原因不是 HBM 容量，而是能同时塞进显存的请求数被浪费额度压低了。论文给的量化例子是 OPT-13B：每 token 的 KV cache 要 800 KB，单请求 2048 token 就要 1.6 GB，几十个请求吃光 40–80 GB。

### 机制：逻辑块与物理块解耦

PagedAttention 把 KV cache 切成固定大小的 block（默认 16 token），每个请求维护一张 block table 记录逻辑块到物理块的映射，attention kernel 按块 gather K/V，再做分块 softmax。它带来三个收益，其中只有第三个是分页本身贡献的：

1. 物理显存按需分配，浪费被压缩到一个块以内；
2. 同尺寸块可直接复用，prefix 共享、parallel sampling、beam search 都变成引用计数加 copy-on-write，不用拷 KV；
3. block size 变成可调参数。论文实验结论是 16 在多数负载下正好（§7.2）：ShareGPT trace 下 16–128 都不错，Alpaca 这种短序列负载下更大的块明显退化。

![chunk 预分配与分页的对照](images/02_paging_vs_chunk.png)

### 代价：论文自己承认的 kernel 变慢

分页不是免费的。论文 §7.1 写明，相比高度优化的 FasterTransformer，PagedAttention 的 attention kernel 延迟高 20–26%，原因是多了 block table 访问和分支。端到端仍然快 2–4×，是因为换来的批量提升远大于这部分损失。

这个 20–26% 后来成了 vAttention 的靶子（见下文），也解释了后来引擎为什么要在 block table 构建和图捕获上做这么多工程。

引用时要注意，2–4× 是相对 2023 年的 Orca 与 FasterTransformer。今天任何“vLLM 比某系统快 N 倍”的说法，若基线不是同版本同条件，不能拿这篇背书。

## 引擎内部：调度器、KV 抽象、冷启动、前端

这一层是 vLLM 工程改进最密集的地方，也是把论文结论误当成“当前 vLLM 行为”的高发区。

### 调度器：迭代级调度与 V1 的证据缺口

真正的奠基论文是 Orca（*Orca: A Distributed Serving System for Transformer-Based Generative Models*，OSDI 2022，arXiv:2201.10015），提出 iteration-level scheduling：每轮迭代后把完成的请求移出、新请求加入，不必等整批结束。PagedAttention 论文明确说二者互补，Orca 提升调度粒度，vLLM 提升显存容纳量（§9）。

Orca 的 arXiv 编号存在，但 arXiv 页面没提供可抓取的正文。本次只核到编号和引用关系，没有逐字核对原文，引用时建议直接引 OSDI'22 正式版。

vLLM V1 是这次调研最大的证据缺口：没有找到任何专门描述 V1 架构的 arXiv 论文。用 `all:"vLLM V1"`、`ti:"vLLM"` 等组合检索后，只有 2603.15202 和 2602.01518 提到 V1，都不是架构论文。能引用的公开材料只有两类：

- vLLM 官方博客 [vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)，工程文档，非同行评审；
- 2606.07362 与 2611.15126 在正文里把 V1 组件当既定前提引用，例如 `vllm/v1/kv_offload/lru_manager.py`、`vllm/v1` 下的 offloading manager。

因此文中对 V1 的描述一律标为“依据官方博客与二手引用”，不当作论文级证据。下图把 V1 的公开说法与冷启动论文的六阶段实测放在一起，便于看出哪一段 CPU 时间被 torch.compile 吃掉。

![V1 结构说法与冷启动六阶段](images/03_v1_coldstart.png)

### KV 抽象之争：PagedAttention 是不是必须的

论文是 Prabhu 等人（Microsoft Research India）的 *vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention*（ASPLOS 2025，[arXiv:2405.04437](https://arxiv.org/abs/2405.04437)）。它的论证结构值得学：不否认分页，而是指出分页改变了虚拟内存布局，把代价转嫁到 kernel 和 CPU 关键路径上。

| 证据 | 数值 | 出处 |
|---|---|---|
| PagedAttention kernel 变慢 | prefill kernel 比 FlashAttention-2 慢 37%、比 FlashInfer 慢 42%；指令数多 7–13% | §3.3.1 |
| vLLM 自带 kernel 落后 | 比 FlashAttention-2 慢至多 2.8×，block size 变化可让 kernel 时间变化 1.9× | §1、Fig.3 |
| CPU 侧 block table 构建 | 曾占 decode 迭代 30% 延迟，修复后仍可达 10% | §3.3.2 |
| 编程成本 | 把 FlashInfer decode kernel 接入 vLLM 改了 15 个以上文件、600 多行 | §8.3 |

替代方案是“虚拟地址连续、物理按需提交”：用 CUDA VMM API 预留大块虚拟地址空间，运行时再映射物理页；同时修改开源 NVIDIA 驱动以支持 64 KB 页，并用后台线程把映射开销移出关键路径（延迟回收加预映射）。效果是改用非分页 kernel 后，长上下文端到端吞吐最多提升 1.18–1.23×，decode 吞吐最多 1.99×，并让当时尚不支持 paging 的 FlashAttention-3 直接可用，提升 1.26–1.5×。

对昇腾的直接含义：vAttention 的前提是驱动层支持虚拟内存与物理内存解耦。ACL/CANN 是否暴露等价能力，本文未核实。如果模型侧仍走 CANN 的分配接口，PagedAttention 的 kernel 开销这一项在昇腾上未必同样存在，也未必同样严重，迁移结论需要实测，不能引用 CUDA 上的数据。

### 异构模型让固定 block 失效

论文是 *Jenga: Effective Memory Management for Serving LLM with Heterogeneity*（[arXiv:2503.18292](https://arxiv.org/abs/2503.18292)）。PagedAttention 隐含假设所有层、所有 token 的 KV 大小一致、依赖关系一致。混合层（滑动窗口加全注意力）、VLM 的跨注意力、投机解码的 draft/target 双模型都打破这个假设。

Jenga 在 vLLM v0.6.3 之上做了两级分配器（大页用 LCM 尺寸加请求感知分配），不改 CUDA kernel，声称显存利用率最多提升 79.6%、吞吐 4.92×（平均 1.80×），并指出 vLLM 在 Ministral 上平均浪费 38.2% 的 KV 显存，因为滑窗外的 KV 没有回收。

工程价值在于它示范了引擎层可插拔改造的路径：只改分配器，不改 kernel，覆盖 vLLM v0.6.4 支持的全部 90 个模型。这一点对 Ascend 同样成立，如果插件侧能替换 KV manager 而不动算子，是最低风险的改造点。

### 冷启动：被低估但有系统证据的维度

论文是 Kabakibo 等人的 *Breaking the Ice: Analyzing Cold Start Latency in vLLM*（MLSys 2026，[arXiv:2606.07362](https://arxiv.org/abs/2606.07362)），测量环境是 vLLM v0.10.1.1、H100 与 L40S、22 个模型。

启动被拆成六步：Framework Bootstrap、Tokenizer 初始化、模型加载、torch.compile、KV cache profiling、CUDA graph 捕获。以 Llama3.2-3B 为例总耗时 20.32 s，前四步 CPU-bound，只有后两步 GPU-bound。几条可以直接复用的结论：

- GPU 几乎不影响启动。H100 相对 L40S 多数步骤没有加速，只有 graph 捕获约 1.2×；换 CPU 的影响明显更大。用 100 µs 采样看，启动期间始终至少有一个核 100% 占用，很少有两个以上核同时跑满，过程基本串行。
- 编译缓存是冷启动与热启动的分水岭。设 `VLLM_DISABLE_COMPILE_CACHE=1` 之后，图存储时间从 3–5 s 涨到 11–21 s。
- graph 捕获随 batch 档数线性增长。Llama2-7B 从 3 档的 0.33 s 到 60 档的 1.8 s。
- 论文给了分步线性回归预测器，MSE 2.42 s，在 v0.11 上仍为 2.62 s。

这条线的意义在于，冷启动是 CPU 与编译属性，不是算力属性。昇腾上因为缺少 Inductor 式 JIT、图捕获走 ACL Graph，这部分成本结构会不同。2607.08215 报的“冷启动数分钟”与本节的 20 s 量级差异，正是算子编译加权重、KV 量化叠加的结果，两者不能直接对比。

补充一点：论文 Figure 1 显示 vLLM 启动行为在 1.5 年内跨九个主要版本波动超过 4×，所以“vLLM 启动要 X 秒”这种说法必须带版本。

### 前端：集群内路由其实属于引擎外延

论文是 *Simple is Better: Multiplication May Be All You Need for LLM Request Scheduling*（LMetric，OSDI 2026，[arXiv:2603.15202](https://arxiv.org/abs/2603.15202)）。它研究的不是引擎内部调度，而是一个集群里把请求发给哪个实例。

两个目标天然冲突：KV 命中越集中越好，负载均衡越分散越好。已有做法分三派，线性加权需要按负载调参，过滤式需要调阈值，模拟器式需要按模型、硬件重建 simulator。论文的结论是，把两个指标直接相乘再取最小值即可：

```
score(instance) = P-token(instance) × BS(instance)

P-token: 若把请求路由到该实例，还需要新算的 prefill token 数（已考虑 KV 命中）
BS:      该实例当前 batch size
```

不需要调参的原因：线性组合 `λ·A + (1−λ)·B` 在实例之间比较时 λ 被约掉，真正起作用的只是两个指标的比例关系，而乘法表达比例更直接。作者进一步推导了乘法失效的条件，即 KV 热点导致请求压向极少数实例，并给出“检测到就回退到纯负载均衡”的两阶段方案。

![LMetric 的乘法打分](images/04_lmetric_score.png)

结果必须带条件引用：

| 结论 | 条件 |
|---|---|
| 相比 vLLM-v1，平均 TTFT 降 92%、平均 TPOT 降 24% | 16×H20 测试床、16 实例、Qwen3-30B、ChatBot(Qwen) trace，负载为测试床能力的 50% |
| 相比在产调度器，TTFT 降 39%、TPOT 降 51% | 线上灰度，1/3 流量走 LMetric 集群，数百张 GPU，阿里云百炼 |
| 指标选择有讲究 | 用 P-token 比用 `1 − KV 命中率` 更好，P50 TTFT 低 14.4%、P95 低 42.8%；用 BS 比用总 token 数更好 |
| 反例 | ToolAgent(Kimi) trace 上 TTFT 比 llm-d 高约 10%，但 TPOT 低 30% |

这张表说明了全文的一条基本规则：脱离 trace、实例数、模型、负载比例的“降 92%”，没有意义。

## 集群层：P/D 分离、chunked prefill 与 KV 中心化

### 两个奠基性的分离与切块工作

DistServe（OSDI 2024，[arXiv:2401.09670](https://arxiv.org/abs/2401.09670)）把 prefill 与 decode 放到不同 GPU，消除两阶段相互干扰，并按 TTFT/TPOT 约束分别配置并行策略与放置。论文报告在 90% 以上请求满足延迟约束的前提下，可多服务 7.4× 请求或支持 12.6× 更紧的 SLO。

Sarathi-Serve（[arXiv:2403.02310](https://arxiv.org/abs/2403.02310)）提出 chunked prefill，把长 prefill 切成近似等长的块，形成不打断 decode 的 stall-free 调度。相对 vLLM，Mistral-7B 单 A100 容量 2.6×，Yi-34B 双 A100 3.7×，配合流水并行做 Falcon-180B 可达 5.6×。

这两篇确立了今天所有引擎“切块加混批”的骨架，也是 vLLM 后来吸收 chunked prefill 的来源。注意 Sarathi-Serve 的对比基线是当时的 vLLM，它的 2.6–5.6× 不能用来评价今天的 vLLM。

### KV 中心化的主流方向

Mooncake（[arXiv:2407.00079](https://arxiv.org/abs/2407.00079)，Kimi 的生产平台）把 prefill 集群与 decode 集群分开，并把 GPU 集群里闲置的 CPU、DRAM、SSD 组织成分布式 KVCache。核心是 KVCache 中心调度器，过载时还要处理拒绝，为此设计了预测式提前拒绝策略。论文报告模拟场景下吞吐最多提升 525%，真实负载下 Kimi 能多承接 75% 请求。

2026 年出现了一篇明确的综述性定位文章，*From Inference Engine to Inference Control Plane*（[arXiv:2609.23130](https://arxiv.org/abs/2609.23130)）。它自己写明“No new experimental measurements are claimed”，把 vLLM 看作引擎、llm-d 看作控制面，提出 Inference Execution Planner 的设想。价值在分类框架：拓扑聚合或分离、KV 来源与搬运、硬件异构、路由与准入、扩缩容。它不产出性能数字，不宜引用其数据。

### 多模态与多引擎的横向扩展

vLLM-Omni（[arXiv:2610.09307](https://arxiv.org/abs/2610.09307)）把多阶段流水线统一进一个 orchestrator，各阶段用专用引擎与副本，跨阶段用 connector 传大载荷，面向 TTS、扩散、world model、机器人等非纯文本 decode 场景。理解昇腾上为什么也有人提 EPD 分离时，可以用它作对照。

vLLM Semantic Router（[arXiv:2603.04444](https://arxiv.org/abs/2603.04444)）按信号（语义、安全、模态）做模型选择，属于 vLLM 生态的外延项目，和引擎内核性能关系不大。

## 昇腾生态：论文说了什么，没说什么

这一节论文的共同特征是，它们几乎都不是 vLLM 论文，而是“在昇腾上把 vLLM 跑起来、跑好”的系统论文。读的时候先问三个问题：基线是什么，引擎版本是多少，硬件是否同代对比。

### 先厘清昇腾与 vLLM 的分工

`vllm-ascend` 在架构上是 vLLM 的平台插件，在上游 `vllm` 之上注册 `ascend` 平台后端，提供 NPU 侧的模型实现、attention kernel、量化路径与图捕获集成，底下是 CANN、torch_npu、HCCL 与 aicore、vector core。2607.08215 §3.2 对此有明确表述，原文说它是“a separate, fast-moving codebase that reimplements or overrides substantial portions of upstream vLLM”，与 CUDA 路径的功能对齐是部分的，且随版本变化。

由此得到一条贯穿全节的判断：昇腾上的问题多数出现在上游 vLLM 之下或之外，而不是上游调度器本身。所以本节说“vLLM”时，通常指“上游 vLLM + vllm-ascend 插件 + CANN 算子库”这个组合，而不是 GitHub 上的 `vllm-project/vllm`。

### 唯一一篇正面研究 vLLM-Ascend 的论文

论文是 *On the Limitations of Non-GPU AI Accelerators for Large-Model Inference: A Field Study of MoE and Multimodal Serving on Huawei Ascend*（[arXiv:2607.08215](https://arxiv.org/abs/2607.08215)）。

方法值得先看清：单节点 16 张 Ascend 910，CANN 加 vLLM-Ascend 0.13.x 容器，两个真实工作负载。一个是 MoE 量化判分服务，DeepSeek-V4-Flash-w8a8-mtp，TP8×DP2，全 decode ACL graph，开启 MTP 投机解码 1 token，`max-num-seqs=28`。另一个是多模态 VLM，约 540 GB bf16，TP8×PP2，`enforce-eager`，`max-num-seqs=4`。证据是观测性的：启动补丁、引擎日志、粗粒度运行指标、端到端评测。

它的价值是把“昇腾支持 vLLM”这句话拆成了可检验的失败模式：

| 类别 | 具体证据 | 工程含义 |
|---|---|---|
| 栈成熟度与覆盖缺口 | 启动时打了 12 个源码补丁才能初始化，集中在 `model_runner_v1.py`（7 个）和 `deepseek_v4.py`（3 个） | 参考文本部署是单 pipeline 阶段，PP>1 的代码路径从未被覆盖 |
| 多轴并行脆弱 | TP 被 head-grouping 因子 8 硬顶；SP（FlashComm1）与 fused MC2 必须关掉；PP 边界上的 MHC 维度被压平导致静默错误 | 每多一个并行轴，未测试路径就相乘 |
| kernel 级数值与稳定性故障 | `507015`（aicore）、`507035`（vector core）、MTE 访问 DDR 越界，只有错误码与寄存器转储 | 从 serving 层无法定位，只能当预期故障来检测和恢复 |
| 图编译不成熟 | 多模态只能 `enforce-eager`；量化 LLM 用 `FULL_DECODE_ONLY` 并收到“捕获过多 batch 档会 OOM 或挂死”的官方告警；日志报 `use_inductor not supported` | 稳与快之间二选一 |
| 高级特性缺口 | MTP 投机解码被标为 deprecated、跨版本改名、量化设置被平台静默覆盖，最终关闭 | 组合特性最不稳定 |
| 性能天花板 | 并发 4 左右是甜点，到 6 队列爆掉、解析与超时失败上升、吞吐下降；单流吞吐在并发 6 时降约 5 倍；冷启动数分钟 | 不能按 CUDA 容量直觉放大并发 |
| 可观测性 | 需要外部 watchdog 每 30 s 探活并自动重启；`shm_broadcast` 反复报 60 s 找不到广播块 | 可靠性要外部兜底 |
| 生态碎片化 | `VLLM_ASCEND_ENABLE_*`、`ACL_OP_INIT_MODE`、`HCCL_BUFFSIZE` 等环境变量矩阵，加上版本锁定的补丁集 | 每次版本升级都要重新 patch、调参、验证 |

论文里最值得记住的判断是“启动成功但推理是坏的”：memory profiling 与 warmup 走的代码路径和真实请求不同，多个缺陷只在第一次真实 prefill 或持续负载下才暴露。验收必须用真实流量，不能以服务起来了为准。

![昇腾栈上的故障形态](images/06_ascend_failure.png)

论文对并发甜点只给了定性趋势与相对量级（峰值约在并发 4，并发 6 时单流吞吐下降约 5 倍），没有逐点数字。下面这张图是按这些描述画的示意趋势，纵轴没有数值刻度：

![并发与吞吐的示意趋势](images/10_ascend_concurrency.svg)

这是手绘的示意图，来源是论文 2607.08215 的定性描述，不是实测曲线，也没有“峰值处吞吐等于多少 req/h”这类读数。

### 昇腾整机方案：CloudMatrix384 与 CloudMatrix-Infer

论文是 *Serving Large Language Models on Huawei CloudMatrix384*（[arXiv:2506.12708](https://arxiv.org/abs/2506.12708)，59 页，24 图）。它是目前昇腾侧最强的一篇工程论文，但描述的是围绕自研硬件的整机设计，不是 vLLM 的能力。

- 硬件：384 张 Ascend 910 NPU 加 192 个 Kunpeng CPU，通过 UB（Unified Bus）全互连，支持直接 all-to-all 与资源池化；
- 服务架构：P2P 化，prefill、decode、KV cache 三段独立伸缩；
- 并行：EP320，靠 UB 上的高效 token dispatch 支撑超大规模专家并行；
- 优化：定制算子、microbatch 流水、INT8 量化；
- 结果（DeepSeek-R1）：prefill 6,688 tokens/s/NPU，decode 1,943 tokens/s/NPU（TPOT 小于 50 ms），15 ms 约束下仍有 538 tokens/s/NPU。

![CloudMatrix384 的硬件、服务与并行三层](images/08_cloudmatrix.png)

引用纪律：这些数字属于“CloudMatrix384 + CloudMatrix-Infer + INT8 + EP320”的联合结果。把它当成“昇腾跑 vLLM 的性能上限”或“vLLM 调度器的功劳”都是错的，论文中的服务栈是自研的，不是 vLLM 上游。

### Ascend 上的 vLLM 二次开发：三个方向

OmniInfer（[arXiv:2511.22481](https://arxiv.org/abs/2511.22481)）在 Ascend 910C 十节点上做 DeepSeek-R1，三个可插拔组件：OmniPlacement 做负载感知的 MoE 调度，OmniAttn 做稀疏注意力加速，OmniProxy 做分离感知的请求调度。消融结果：全关 404 QPM，全开 616 QPM（加 52%）；只关 OmniPlacement 降到 463，只关 OmniAttn 降到 554。这里的基线是“全关加 Nginx 轮询负载均衡”，不是上游 vLLM。

EPD-Serve（[arXiv:2601.11590](https://arxiv.org/abs/2601.11590)）把多模态推理拆成 Encode、Prefill、Decode 三段，并允许物理共卡，形成 E-P-D、EP-D、ED-P、E-PD 四种拓扑。两项传输优化是 E→P 的异步特征预取（只传哈希，P 侧去 MM Store 取特征）和 P→D 的分层分组 KV 传输。消融显示二者分别让 TTFT 降 16.6–21.7% 与 11.9–16%，同时开启降 26.1–31.6%。基线是 vLLM v0.11.0 单体加 openPangu-7B-VL 加 ShareGPT-4o；在 TTFT 不超过 2000 ms、TPOT 不超过 50 ms 的约束下，(E-P)-D 相对 EP-D 吞吐提升 57.37–69.48%。

![EPD 四种拓扑与收益](images/07_epd_topology.png)

FlexNPU（[arXiv:2606.04415](https://arxiv.org/abs/2606.04415)）在 AscendCL 之上做用户态透明虚拟化，用 per-device daemon、对象虚拟化和算子分发拦截，不改模型、框架和驱动，从而实现动态 P/D 同卡部署。在 384 卡 910C 上跑 DeepSeek-R1，相对静态 P/D 分离吞吐提升 5.15% 与 26.33%；Qwen2.5-7B 上相对静态同卡部署 TTFT 降 92% 以上，TPOT 基本不变。它是“观测驱动设计”的一个直接例子：既然静态分离经常失配，就让调度在运行时决定同卡还是分离。

### 其他昇腾硬件论文

这几篇与 vLLM 关系较弱，需要昇腾整体背景时再引：

- EAGLE-Pangu（[arXiv:2603.08088](https://arxiv.org/abs/2603.08088)）做昇腾上的加速器安全树形投机解码，对应上文“投机解码在图模式下最脆弱”的问题；
- HiFA4（[arXiv:2607.04302](https://arxiv.org/abs/2607.04302)）在 HIF4 NPU 上做免训练 4-bit FlashAttention；
- HiFloat 系列（2409.16626、2602.12635）讲昇腾低精度格式与评估，属于算子与精度层；
- AscendInfraBench（[arXiv:2612.03065](https://arxiv.org/abs/2612.03065)）用编码 agent 评测昇腾全生命周期基础设施工程；
- Pangu Ultra 与 Pangu Ultra MoE（2504.07866、2505.04519）是训练侧工作，与 vLLM 推理无关，只在需要昇腾整体能力基线时引用。

## 证据分级：哪些数字能引，哪些不能

| 论文 | 年份与会议 | 证据强度 | 可直接引用的数字 | 引用前必须加的条件 |
|---|---|---|---|---|
| PagedAttention (2309.06180) | SOSP 2023 | 强，对照实验充分 | 有效内存 20.4%；PagedAttention kernel 慢 20–26%；端到端 2–4× | 基线是 Orca 与 FasterTransformer，2023 年 |
| Orca (2201.10015) | OSDI 2022 | 强，但本次未核正文 | iteration-level scheduling 概念 | 引 OSDI 正式版 |
| vAttention (2405.04437) | ASPLOS 2025 | 强，含 artifact | prefill kernel 慢 37% 与 42%；吞吐 1.18–1.23×；接入成本 15 个文件、600 行 | 仅 CUDA VMM，vLLM v0.2.7 时代 |
| Jenga (2503.18292) | 2025 preprint | 中，对比 vLLM v0.6.3 | 显存利用率最多加 79.6%；吞吐 4.92×，平均 1.80× | 异构层模型，即滑窗、VLM、draft-target |
| Cold Start (2606.07362) | MLSys 2026 | 强，22 模型、2 GPU、2 CPU | 20.32 s 六阶段；编译缓存关闭后 11–21 s；graph 捕获随 batch 线性 | vLLM v0.10.1.1，H100 与 L40S |
| DistServe (2401.09670) | OSDI 2024 | 强 | 7.4× 请求量，或 12.6× SLO 收紧 | 需 P/D 分离部署 |
| Sarathi-Serve (2403.02310) | 2024 | 强 | 相对 vLLM 2.6×、3.7×、5.6× | vLLM 是 2024 年初版本 |
| Mooncake (2407.00079) | 2024 | 中强，生产平台，部分模拟 | 模拟吞吐加 525%；真实负载多承接 75% 请求 | 部分为模拟场景 |
| LMetric (2603.15202) | OSDI 2026 | 强，含线上灰度 | 对 vLLM-v1 TTFT 降 92%、TPOT 降 24%；线上 39% 与 51% | 16×H20、Qwen3-30B、特定 trace |
| vLLM-Ascend 现场研究 (2607.08215) | 2026 preprint | 中，观测性，单节点 16 卡 | 12 个启动补丁；错误码 507015 与 507035；并发甜点约 4 | 单个引擎版本 0.13.x、单个栈 |
| CloudMatrix384 (2506.12708) | 2025 preprint | 强，整机工程 | 6,688 / 1,943 / 538 tokens/s/NPU | 自研服务栈加 INT8 加 EP320，非 vLLM |
| OmniInfer (2511.22481) | 2025 preprint | 中 | 404 到 616 QPM，加 52% | 基线是全关加 Nginx，非上游 vLLM |
| EPD-Serve (2601.11590) | 2026 preprint | 中 | TTFT 降 26.1% 到 31.6%；吞吐加 57.37% 到 69.48% | openPangu-7B-VL、ShareGPT-4o、特定 SLO |
| FlexNPU (2606.04415) | 2026 preprint | 中 | 384 卡 R1 加 5.15% 与 26.33%；TTFT 降 92% | 需在 C 侧拦截 AscendCL |
| HAWK (2610.29873) | 2026 preprint | 中，真实系统原型 | 2560 MB 比 host-staged 快 25.40×；比 GPU 到 GPU RDMA 慢 0.39% | NPU 侧是 Tenstorrent，不是昇腾 |

## 跨厂商对照：HAWK 为什么值得昇腾读者看

论文是 *HAWK: Heterogeneity-Aware KV Cache Transfer for Efficient GPU-NPU Phase-Disaggregated LLM Inference*（[arXiv:2610.29873](https://arxiv.org/abs/2610.29873)）。它假设 GPU 做 prefill、NPU 做 decode，并指出真正的瓶颈在 KV 传输的两个异构问题：通信机制不同（GPU 侧有 NIXL/RDMA，各家 NPU 是私有机制），以及 KV tensor 布局不同（NPU 常见 tiled、blocked 布局）。

做法是用 Linux RDMA 栈打通两侧 device memory，NPU 侧实现 peer memory client 注册页表；GPU 侧做 transfer-aware 变换，把发往同一目标 DRAM channel 的数据拼成大段；NPU 侧按 channel 分配布局对齐的 RDMA buffer，使数据落地即符合目标布局，省掉传输后的重排。

![HAWK 的异构 KV 传输路径](images/05_hawk_transfer.png)

关键数字：2560 MB 转移规模下比 host-staged 快 25.40×，端到端只比 GPU 到 GPU RDMA 慢 0.39%；20 MB 规模（约 64 个输入 token）时若按 256 B 小块发，会产生约 8 万次 RDMA 请求，这解释了为什么不逐元素对齐。

限定条件也要说清：论文的 NPU 侧实现基于 Tenstorrent TT-Metal，作者提到华为 CloudMatrix 也使用 tiled、blocked 布局，但没有在昇腾上实测。把 HAWK 当作“昇腾异构 KV 传输可行”的证据不成立。可引用的是那个量级：布局不匹配被忽略时，代价可以从 0.39% 膨胀到 25 倍。

## 怎么判断一篇“vLLM 相关论文”值不值得读

按重要性排，前三条能挡掉绝大多数误引。

1. 先看基线是不是同代 vLLM。2023 到 2024 年的论文用 vLLM 当基线是合理的，但倍率不能外推到今天。判断标准是论文里有没有给出 vLLM 版本号。
2. 再看证据类型。综述与愿景（2609.23130、2603.21354）没有测量；观测性现场研究（2607.08215）只能证明这个栈在这个版本上出现过这些故障，不能证明昇腾普遍如此；只有带 artifact 的对照实验（2309.06180、2405.04437、2606.07362）才支持机制级断言。
3. 最后看条件三件套：模型、硬件、负载 trace。缺任何一个，倍率都不可比。LMetric 的 92% 在 ToolAgent trace 上就变成比 llm-d 高 10%，同一篇论文内部都如此。
4. 区分引擎能力与整栈能力。CloudMatrix384、OmniInfer、EPD-Serve 的数字都是硬件、自研服务栈、特定模型的联合结果。
5. 昇腾上还要加一条：是否在真实负载下验证过。2607.08215 的教训是启动成功不等于推理正确，profiling 与 warmup 路径和真实请求不同。

## 工程上能拿走的具体动作

按投入从低到高排，每条都对应前面的证据。

并发上限要当测出来的参数，不是配置项。2607.08215 的发现是并发呈非单调：过甜点后队列积压、超时与解析失败上升、吞吐回落。对昇腾部署来说，`max-num-seqs` 应按真实 trace 扫描出甜点，而不是照搬 CUDA 上的经验值。论文里量化 LLM 的甜点约在 4，多模态只配 4 路 seq，不同 workload 可以差一个数量级。

验收标准从“服务起来了”改成“真实流量下正确”。论文强调的一类缺陷是 memory profiling、warmup 与真实请求走的代码路径不同，启动看起来健康，第一次真实 prefill 或持续负载下才崩。典型例子是稀疏注意力 KV state 因 `model_type` 门控从未分配，PP 中间 buffer 按 decode 形状定尺寸。最小验收集可以是一次真实长 prompt prefill，加 30 分钟混合负载，再加并发阶梯扫描。

可靠性外包给平台层。`507015`、`507035`、MTE 越界这类故障在 serving 层不可定位，论文的实践是外部 watchdog（30 s 探活加自动重启）配日志签名告警。重试要建立在进程已重启之后，否则会打到同一个坏状态。

升级版本时，把补丁集和环境变量矩阵当作一等交付物。论文记录的是 12 个启动补丁（`model_runner_v1.py` 7 个、`deepseek_v4.py` 3 个、`dsa_v1.py` 1 个、`models/__init__.py` 1 个）加一组 `VLLM_ASCEND_ENABLE_*`、`ACL_OP_INIT_MODE`、`HCCL_BUFFSIZE` 开关。版本号、补丁集、环境变量三者共同定义一个可复现的部署，缺一不可复现。

冷启动优化优先动 CPU 与编译侧。2606.07362 的证据指向明确：换 GPU 几乎没用，只有 graph 捕获约 1.2×；换 CPU 影响明显；编译缓存关闭会让图存储从 3–5 s 涨到 11–21 s；权重加载只占总启动的 7–10%，论文实测 Tensorizer 把模型加载压到 Safetensors 的 53–90%。昇腾上 `shm_broadcast` 卡住 60 s 与数分钟冷启动直接对应算子编译与权重、KV 量化，优化点在编译产物复用和量化预计算，不在换设备。

集群路由先做对指标组合，再考虑 simulator。LMetric 的结论对任何多实例服务都直接可用：先检查路由是不是纯负载均衡（vLLM 默认即如此），再检查 KV 感知是否被写成了需要调参的加权和。要上线的话，最小改动是 `P-token × BS` 取最小，并对 KV 热点做回退检测；这两条都验证过之后再考虑模拟器方案，因为模拟器要按模型、硬件、部署各自重建。

## 还没被回答的问题

vLLM V1 没有论文。目前只有官方博客与二手引用。要写 V1 的技术材料，唯一严谨的做法是读源码加自己测量，或者直接引博客并声明证据级别。

vLLM-Ascend 没有论文。2607.08215 是唯一的正面现场研究，且单版本、单节点。要回答“vllm-ascend 在某个场景下是否可用”，只能自己测。

昇腾上的 KV 抽象之争没有答案。vAttention 收益的前提是虚拟内存管理与小页，这在 CANN 上是否可得，本次调研没找到证据，也没找到昇腾侧 PagedAttention kernel 开销的公开测量。

昇腾上的 MTP 与投机解码目前只有 EAGLE-Pangu（单模型、单场景）和 2607.08215 的负面观测，还构不成“可默认开启”的证据链。

## 附录 A：论文清单

底座与调度：

| # | 论文 | arXiv 与会议 |
|---|---|---|
| 1 | Efficient Memory Management with PagedAttention (vLLM) | 2309.06180，SOSP 2023 |
| 2 | Orca: A Distributed Serving System for Transformer-Based Generative Models | 2201.10015，OSDI 2022 |
| 3 | Taming Throughput-Latency Tradeoff with Sarathi-Serve | 2403.02310 |
| 4 | DistServe | 2401.09670，OSDI 2024 |
| 5 | Mooncake | 2407.00079 |

引擎内部：

| # | 论文 | arXiv 与会议 |
|---|---|---|
| 6 | vAttention | 2405.04437，ASPLOS 2025 |
| 7 | Jenga | 2503.18292 |
| 8 | Breaking the Ice: vLLM Cold Start | 2606.07362，MLSys 2026 |
| 9 | Simple is Better (LMetric) | 2603.15202，OSDI 2026 |
| 10 | vLLM Hook v1 | 2603.06588 |
| 11 | py-kvcache，NVMe 外部 KV 缓存 | 2609.11744 |

集群与多模态：

| # | 论文 | arXiv |
|---|---|---|
| 12 | vLLM-Omni Technical Report | 2610.09307 |
| 13 | vLLM-Omni: Fully Disaggregated Serving | 2602.02204 |
| 14 | vLLM Semantic Router | 2603.04444 |
| 15 | Workload-Router-Pool | 2603.21354 |
| 16 | From Inference Engine to Inference Control Plane | 2609.23130 |

Ascend 与异构：

| # | 论文 | arXiv |
|---|---|---|
| 17 | vLLM-Ascend 现场研究 | 2607.08215 |
| 18 | Serving LLMs on Huawei CloudMatrix384 | 2506.12708 |
| 19 | Huawei Cloud Model-as-a-Service on CloudMatrix384 | 2508.02520 |
| 20 | OmniInfer | 2511.22481 |
| 21 | EPD-Serve | 2601.11590 |
| 22 | FlexNPU | 2606.04415 |
| 23 | Relay Buffer Independent Communication over Pooled HBM（MoE，Ascend） | 2605.06055 |
| 24 | EAGLE-Pangu（昇腾投机解码） | 2603.08088 |
| 25 | HiFA4（昇腾 HIF4 FlashAttention） | 2607.04302 |
| 26 | Ascend HiFloat8 | 2409.16626 |
| 27 | AscendInfraBench | 2612.03065 |
| 28 | HAWK（GPU-NPU 异构 KV 传输，Tenstorrent） | 2610.29873 |
| 29 | Recompute or Restore?（静态图 NPU 上的 host KV，Rebellions） | 2611.15126 |
| 30 | Debunking the CUDA Myth（Gaudi NPU 上的 vLLM 改写） | 2501.00210，ISCA 2025 |
