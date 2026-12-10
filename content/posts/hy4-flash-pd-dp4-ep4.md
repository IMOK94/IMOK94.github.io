+++
title = 'HY4-Flash 8 卡 PD 分离：DP4 + EP4 下，权重怎么放、请求怎么走'
date = '2026-12-10T10:30:00+08:00'
description = '以 HY4-Flash 的 8 卡 PD 分离为例，拆开 dp=4、tp=1、ep=4 的实际含义：哪些权重复制、哪些按卡切分、请求如何选 P rank、KV 如何交给 D rank，以及这套配置的通信代价和适用边界。'
draft = false
math = true

[params]
  topic = 'AI Infra 推理基础'
  readingOrder = 4
+++

8 张卡，P 占 4 张，D 占 4 张，配置写的是 `dp=4、tp=1、ep=4`。

这组数字第一次看很容易误会：dp=4 像一组 4 卡，ep=4 又像一组 4 卡，加起来不是要 8 张吗？其实在同一个 P 实例里，dp=4 和 ep=4 描述的是同一组 4 张卡的两个身份。一张卡既是某个 DP 副本的 owner，也是某个 EP 分片的 owner。

结论先说：

- **TP=1**：一层内的矩阵不切，Attention 权重在 4 张卡上各放一份。
- **DP=4**：请求分成 4 路，每个 rank 有自己的 scheduler 和 KV Cache。
- **EP=4**：512 个路由专家按 4 个 rank 切开，每卡 128 个；EP 组的大小就是 `TP × DP = 4`。
- **P 和 D 是两个独立实例**：各自有 4 卡 EP 组，跨实例只传 KV，不共享专家通信组。


## 一、DP、TP、EP 不是三套卡，是三种切法

先把三个词放回同一张图里。

| 策略 | 切什么 | 本配置下的结果 |
|---|---|---|
| TP（Tensor Parallel） | 一层内的权重矩阵和计算 | TP=1，不切 |
| DP（Data Parallel） | 请求 | 4 个副本，每个 rank 处理不同请求 |
| EP（Expert Parallel） | MoE 路由专家 | 512 个专家切成 4 份，每卡 128 个 |

TP 的直觉是“把一个大矩阵横着或竖着切开，4 张卡一起算完一层”。TP=1 就是完全不切，每个 rank 都能独立算完整个 Attention。

DP 的直觉是“复制几份模型，各自接客”。但 MoE 模型里，复制并不彻底：Attention、Embedding、Dense FFN 这些非专家部分复制，路由专家却要切开，否则每张卡都要放下全部专家，显存吃不消。

EP 就是负责切专家的那一层。它本身不是一套独立的卡，而是复用 TP 和 DP 已经划好的 rank。vLLM 里常见的约束是[^1]：

$$
EP = TP \times DP
$$

代入本配置，`EP = 1 × 4 = 4`。所以 4 张卡不是“DP 用 4 张、EP 再用 4 张”，而是同一组 4 张卡：从请求视角看是 4 个 DP 副本，从专家视角看是 4 个 EP 分片。

![8 卡 PD 分离拓扑](images/01_pd_topology.png)

*图 1：P、D 各 4 卡，各自组成一个 `TP×DP=4` 的 EP 组。跨实例的箭头只有 KV，没有专家 all-to-all；图中 P3→D0 只是一条示意路径，不代表固定配对。*

这张图里有一个容易忽略的点：P 侧的 4 张卡和 D 侧的 4 张卡是两个独立的通信组。P 侧做 prefill 时，MoE 的 dispatch/combine 只在 P0–P3 之间发生；D 侧 decode 时，只在 D0–D3 之间发生。P 和 D 之间没有“8 卡大 EP 组”。

## 二、权重怎么放：主干复制，专家切开

把单卡要放的权重拆成六类，部署方式就清楚了。

| 模块 | 放法 | 单卡量（FP8 估算） |
|---|---|---:|
| Attention（42 层 MLA，12 层带 Indexer） | 复制 4 份 | 约 5B |
| Embedding / LM Head | 复制 4 份 | 约 0.7B |
| Dense FFN + Shared Expert + Router + Latent 投影 | 复制 4 份 | 约 1B |
| MTP / ViT / DFly2 | 复制 4 份 | 约 1.5B |
| 路由专家（41 层 × 512 个） | EP=4 切开，每卡 128 个/层 | 约 37.1B |
| Engram（4 层，63.3B） | 按 DP/EP 组切分（推断） | 约 15.8B |
| **合计** | | **约 61B** |

先看路由专家，这是最大的一块。HY4-Flash 的单个路由专家是 1536 维输入、1536 维中间层，按 SwiGLU 三矩阵估算：

$$
3 \times 1536 \times 1536 = 7{,}077{,}888 \approx 7.08\text{M}
$$

41 个 MoE 层、每层 512 个专家，总路由专家参数约 148.6B[^2]。EP=4 之后，每卡负责四分之一：

$$
\frac{148.6\text{B}}{4} \approx 37.1\text{B}
$$

按 FP8 每参数 1 字节算，单卡专家权重约 37.1 GB。这个数字很关键：它决定了 EP 不能关，也决定了权重量化不能省。

Attention 则是另一种账。TP=1 意味着 42 层的 MLA（其中 12 层带 Indexer）、Q/KV 投影、输出投影在每张卡上都有一份完整副本。这样做的好处是 decode 时没有 TP 的 All-Reduce，坏处是 4 张卡重复存了 4 份 Attention 权重。对 HY4-Flash 来说，Attention 约 5B，重复 4 份还可以接受；如果换成一个 Attention 占比很高的模型，这个代价就会变得明显。

Engram 是这套账里最不确定的一项。官方公开的是 4 层、每层 2 种 N-gram、8 个 hash head、每个 head 10.3M 词表、96 维向量，合计约 63.3B 参数[^3]。但 Engram 表怎么在卡间切分，公开材料没有讲到实现层。图中按“随 DP 组切成 4 份、每卡约 15.8B”来画，这是一个合理推断，不是官方结论。

如果 Engram 不切、每卡复制一份，单卡就是 63.3B 参数。FP8 下约 63 GB，再叠加 37 GB 专家和 8 GB 主干，已经超过 100 GB；BF16 下直接翻倍到 200 GB 以上。除非把它放到 CPU 内存或独立存储，否则复制方案在 4 卡上很难成立。所以“Engram 也要切”更像是必要条件下的推断，具体怎么切、查询时要不要跨卡 gather，需要看所用版本的实现。

![单卡权重布局](images/02_weight_layout.png)

*图 2：蓝色模块在 4 张卡上复制；橙色专家按 EP=4 切开；紫色 Engram 按推断切分。*

把这几类加起来，单卡约 61B 参数：

- FP8：约 61 GB；
- BF16：约 122 GB。

这就是为什么 HY4-Flash 这类模型的实际部署会走 FP8/FP4，而不是全程 BF16。BF16 下 122 GB 的单卡权重，已经接近或超过很多加速卡的显存容量，留给 KV Cache 和激活的空间非常少。FP8 下 61 GB，才有机会在 128 GB 级别的卡上留出几十 GB 给 KV。

## 三、请求怎么分发：先选 P rank，再交接 KV

请求分发有两级，不要混在一起看。

### 3.1 第一级：P 实例内部选一个 DP rank

vLLM 的 DP 部署可以只暴露一个 API 入口，例如启动时写 `--data-parallel-size 4`。前端收到请求后，把它分给 4 个 DP engine 中的一个。每个 engine 是一个独立的 core 进程，有自己的 scheduler、等待队列和 KV Cache。

常见的分发策略有轮询、最短队列、随机、power-of-two-choices 等，具体用哪个取决于版本和配置。对 MoE 模型，vLLM 还会考虑各 rank 当前已调度和排队中的请求数，以及 KV Cache 状态。

这里有一个和前缀缓存相关的细节：每个 DP rank 的 KV Cache 是独立的。相同前缀的请求如果被分到不同 rank，前缀缓存就命中不了，等于每个 rank 各算一遍。所以“按负载分发”不总是最优，长系统提示、多轮对话这类场景，把相同前缀的请求尽量送到同一个 rank，可能比单纯均摊队列更划算。

请求到了某个 P rank 之后，这个 rank 独自完成整个 prompt 的 prefill。TP=1，没有跨卡切分，也没有 TP 的 All-Reduce；它只需要在 MoE 层和另外 3 个 rank 做专家通信。

### 3.2 第二级：P 把 KV 交给 D

Prefill 完成后，P rank 手里有这段 prompt 的 KV Cache。D 侧要接着 decode，就必须拿到这份 KV。

常见流程是：

1. 请求先到 P 侧，P 完成 prefill；
2. P 返回 KV block 的元信息（哪些 block、在哪个 rank、多大）；
3. D 侧按元信息去拉取 KV，拉取期间 scheduler 把请求标成等待远程 KV，跳过调度；
4. KV 到齐后，D rank 开始逐 token decode，并把结果流式返回。

不同 KV connector 的实现细节不一样：有的由 D 主动拉，有的由 P 推送；有的要求 P rank i 对应 D rank i，有的只按 block 元信息定位，允许跨 rank 拉取。图 3 画的是“按元信息定位”的通用形式，不绑定某个具体 connector。

这套配置在 KV 交接上比较省事，因为 P 和 D 都是 TP=1、DP=4：KV 没有按 head 做 TP 切分，P 侧存成什么样，D 侧就能按同样的布局接过去，不需要重新分片。如果 P 用 TP=4、D 用 TP=1，KV 就要按 head 重新组织，connector 的映射会复杂不少。

![请求分发与 KV 交接](images/03_request_flow.png)

*图 3：请求先选 P rank，prefill 后把 KV 元信息交给 D，D 拉取 KV 后开始 decode。*

### 3.3 DP 不是 4 个完全独立的小服务

这是 DP+EP 最容易踩的坑。

从 scheduler 角度看，4 个 DP rank 各自排队、各自选请求，像是 4 个独立服务。但从执行角度看，每个 MoE 层都要做一次跨 4 卡的 all-to-all。只要有一个 rank 还在算，其他 rank 就不能跳过这一层，否则集合通信对不上。

vLLM 的处理方式是：没有请求的 rank 也要跑 dummy forward，由 DP Coordinator 统一协调。这样 4 个 rank 才能一起完成每一层的 dispatch/combine。

所以更准确的说法是：**DP 让 4 个 rank 各自调度，EP 让它们在每个 MoE 层重新同步。** 一个 rank 收到超长 prompt，另外三个 rank 即使队列为空，也要陪它把这一层的专家通信走完。请求分得不均，最后会反映到 TPOT 的尾部延迟上。

![MoE all-to-all](images/04_moe_alltoall.png)

*图 4：每个 token 选 16 个专家，dispatch 把 token 发到专家所在的卡，combine 再把结果送回原 rank。4 个 rank 每层都要参与。*

## 四、一个 32K 请求走一遍

假设 4 个请求同时到达，每个 P rank 分到一个，prompt 长度 32K，输出 1K。忽略 chunked prefill、前缀缓存和网络协议开销，只看主账。

### 4.1 P 阶段：4 个 rank 各算各的 prompt

每个 P rank 独自 prefill 32K token。Attention 是本地计算，TP=1 没有 All-Reduce；MoE 层每层做一次 dispatch/combine。

单个 token 选 16 个专家，32K token 就是 52.4 万次专家选择。4 个 rank 合计约 210 万次，平均到 4 个 rank 各约 52 万次。Prefill 阶段 token 多，专家计算能被摊薄，通信也更容易被计算掩盖，这是 P 阶段适合 EP 的原因。

### 4.2 KV 传输：47.25 KB/token 是怎么来的

HY4-Flash 的 MLA 每个 token 每层只缓存 576 维：512 维 latent 加 64 维 RoPE。42 层、BF16：

$$
42 \times 576 \times 2 = 48{,}384\text{ B} \approx 47.25\text{ KB/token}
$$

32K prompt 的 KV 大小：

$$
32{,}768 \times 48{,}384 \approx 1.585\text{ GB} \approx 1.48\text{ GiB}
$$

FP8 KV 减半，约 0.74 GiB。4 个请求合计约 5.9 GiB（BF16）或 3.0 GiB（FP8）。

按 50 GB/s 的有效传输带宽估算，单个 32K 请求约 32 ms，4 个约 127 ms；按 200 GB/s 估算，单个约 8 ms，4 个约 32 ms。这是理论上限，没有算协议头、重试和并发争抢。实际还会受 SWA 影响：30 个 SWA 层只保留最近 512 个 token，真正要传的 KV 可能比“42 层全量”少[^4]。

### 4.3 D 阶段：每 token 41 轮 dispatch/combine

Decode 每生成一个 token，都要过 41 个 MoE 层。每层每个 token 选 16 个专家，BF16 下 dispatch 的数据量是：

$$
16 \times 1536 \times 2 = 49{,}152\text{ B} = 48\text{ KiB}
$$

41 层 dispatch 合计约 1.92 MiB/token，combine 同量级。如果每个 D rank 每步只解 1 个 token，通信量不算大；但 41 轮 dispatch/combine 的**延迟**会累加。在 batch 不大、互联一般时，TPOT 更容易被这 41 轮串行集合通信的延迟卡住，而不是被总带宽卡住。

TP=1 在这里的好处是：Attention 没有 All-Reduce，decode 的每步只承担 EP 的 dispatch/combine，不额外背一层 TP 通信。代价是每张卡都要完整算一遍自己请求的 Attention，不能靠 4 张卡分摊单请求的 Attention 计算。

## 五、这套配置的收益、代价和边界

| 收益 | 代价 |
|---|---|
| Attention 没有 TP All-Reduce，decode 少一层通信 | Attention 权重在 4 张卡上复制，显存换通信 |
| 每个请求的 KV 只存在一个 rank，不做 TP 复制 | 4 个 rank 的 KV 容量各自独立，不能互相借 |
| 4 个 scheduler 独立排队，请求吞吐容易扩 | 每个 MoE 层都要同步，慢 rank 会拖住其他 rank |
| EP=4 把 148.6B 路由专家切成 37.1B/卡 | 专家负载不均时，热点卡成为瓶颈 |
| 单卡权重 FP8 约 61 GB，128 GB 卡有余量做 KV | BF16 约 122 GB，80 GB 卡直接放不下，128 GB 卡也只剩很少空间 |

这套配置适合什么场景？

- **Decode 占主导、请求并发较高**：4 个 scheduler 能同时吃请求，TP=1 又没有 decode 的 TP 通信。
- **单卡显存放得下复制后的 Attention，但放不下全部专家**：EP=4 把专家切开，正好解决容量问题。
- **集群互联一般**：EP 的 dispatch/combine 是稀疏的，只发被路由命中的 token，比 TP 的全量 All-Reduce 更容易跑在普通 RDMA 上。

不适合什么场景？

- **单请求延迟优先，且模型能用 TP 放下**：P 阶段用 TP=2/4 分摊单请求计算，TTFT 可能更好；TP=1 的 P 阶段是 4 个 rank 各算各的，不会加速单个长请求。
- **Attention 权重占比很高**：复制 4 份会浪费大量显存，这时应该考虑 TP 或 PP。
- **互联很慢、专家分布很散**：41 层 × 每层 dispatch + combine，延迟会被放大，decode 的 TPOT 可能反而变差。
- **P 和 D 的负载比例不是 1:1**：这套是 4:4 的固定配比。如果业务是长 prompt、短输出，P 侧压力更大；反过来短 prompt、长输出，D 侧压力更大。实际部署应按 P/D 的吞吐比调整卡数，而不是默认对半。

如果要在真机上验证这套配置，至少看这几个量：

1. 每个 P rank 的排队长度和 TTFT，确认 DP 分发没有把长 prompt 堆到同一个 rank；
2. 每个 D rank 的 TPOT 尾延迟，确认没有被某个慢 rank 拖住；
3. 每层 dispatch/combine 的耗时，确认 41 层累加后是否成为 decode 主瓶颈；
4. KV 传输的带宽和等待时间，确认 P→D 没有把 prefill 省下的时间又吃掉；
5. 专家负载的方差，必要时开 EPLB 或冗余专家。

## 六、总结

把这篇压缩成三句话：

- **DP 切请求，EP 切专家，TP 切矩阵。** 本配置 TP=1，所以矩阵不切，Attention 复制 4 份，专家切 4 份，请求分 4 路。
- **dp=4 和 ep=4 是同一组 4 张卡的两个视角。** EP 组大小是 `TP×DP=4`，不是 4+4 张卡。
- **P 和 D 各自是一个 4 卡 EP 组。** 跨实例只传 KV，不共享专家通信；每个 MoE 层仍然要在各自组内做 all-to-all。

| 问题 | 一句话回答 |
|---|---|
| 权重怎么放？ | 主干复制，路由专家按 EP=4 切，Engram 推断也切 |
| 请求怎么分？ | P 侧 DP 负载均衡选 rank，P→D 按 KV block 元信息交接 |
| 为什么用 FP8？ | 单卡权重 BF16 约 122 GB，FP8 约 61 GB，才留得下 KV |
| 最大的坑？ | DP 调度独立，但 EP 执行每层同步，慢 rank 会拖住全组 |

最后交代证据边界：本文的并行语义按 vLLM/vLLM-Ascend 的通用 DP+EP 模型展开，参数估算依据 HY4-Flash 官方公开规格；`dp=4、tp=1、ep=4` 是一个用于讲清机制的配置，不是已经跑通的 HY4-Flash 启动脚本。Engram 的切分方式、KV connector 的 rank 配对、SWA 层实际保留多少 KV，都需要以所用版本的模型代码和 connector 实现为准。

## 参考资料

- [vLLM Data Parallel Deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment.html)：DP engine、DP Coordinator、dummy forward、请求负载均衡。
- [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)：EP 与 TP/DP 的组合关系、EPLB。
- [vLLM Disaggregated Prefill/Decode 示例](https://docs.vllm.ai/en/latest/examples/online_serving/disaggregated_serving/)：P→D 的 KV 交接流程。
- [HY4-Flash 官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)：模型规格、层数、专家数、Engram 配置。
- [HY4-Flash 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4-flash)：模型实现与部署入口。

[^1]: vLLM 的 DP 部署文档说明，TP=1 时 Attention 权重在 DP rank 间复制；专家层在 `--enable-expert-parallel` 下按 `TP×DP` 组成 EP 组。
[^2]: 单专家参数量按 `3×1536×1536` 估算，只包含路由专家内部三矩阵，不含 Router、共享专家、潜空间投影和量化参数。
[^3]: Engram 的 63.3B 由 `4×2×8×10.3M×96` 估算，与官方约 63.4B 记忆表参数基本一致；切分方式为本文推断。
[^4]: KV 大小按 MLA 每 token 每层 576 维（512 latent + 64 RoPE）计算；SWA 层实际保留的 token 数可能少于全量。
