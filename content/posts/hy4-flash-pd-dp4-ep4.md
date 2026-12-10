+++
title = 'HY4-Flash 8 卡 PD 分离：DP4 + EP4 下，权重怎么放、请求怎么走'
date = '2026-12-10T10:30:00+08:00'
description = '以 HY4-Flash 8 卡 PD 分离的实际启动脚本和 profiler 为准，拆开 dp=4、tp=1、ep=4：P 4 卡、D 4 卡，Engram 放 CPU，权重 W4A4/W4A8，KV 走 MooncakeConnectorV2，并给出 P 侧 4 卡、D 侧 8 卡的实测通信占比。'
draft = false
math = true

[params]
  topic = 'AI Infra 推理基础'
  readingOrder = 4
+++

8 张卡，P 占 4 张，D 占 4 张，配置写的是 `dp=4、tp=1、ep=4`。

这篇最早是按“Engram 也切进 HBM、权重按 FP8”推断写的。拿到实际启动脚本和 profiler 后，有两处推断被推翻：

- Engram 实际是 **CPU offload + DP 共享内存**，不占 HBM；
- 权重实际是 **W4A4 / W4A8**，FP8 只用在 KV Cache 和 Indexer KV 上。

所以下面以实际脚本为准，把“应该怎样”换成“这次实际怎样”。先给结论：

- **TP=1**：一层内的矩阵不切，Attention 权重在 4 张卡上各放一份。
- **DP=4**：P 侧是一个 4 卡实例、内部负载均衡；D 侧是 4 个独立进程、外部负载均衡。
- **EP=4**：512 个路由专家按 4 个 rank 切开，每卡 128 个；EP 组大小是 `TP × DP = 4`。
- **Engram**：63.3B 参数放 CPU 内存，4 个 DP rank 共享；D 侧还开了 decode 阶段的 Engram UVA。
- **KV**：P 是 producer、D 是 consumer，走 `MooncakeConnectorV2`，配置里明确写了 prefill 和 decode 都是 `tp_size=1、dp_size=4`。

## 一、DP、TP、EP 不是三套卡，是三种切法

先把三个词放回同一张图里。

| 策略 | 切什么 | 本配置下的结果 |
|---|---|---|
| TP（Tensor Parallel） | 一层内的权重矩阵和计算 | TP=1，不切 |
| DP（Data Parallel） | 请求 | 4 个 rank，每个 rank 处理不同请求 |
| EP（Expert Parallel） | MoE 路由专家 | 512 个专家切成 4 份，每卡 128 个 |

TP 的直觉是“把一个大矩阵横着或竖着切开，4 张卡一起算完一层”。TP=1 就是完全不切，每个 rank 都能独立算完整个 Attention。

DP 的直觉是“复制几份模型，各自接客”。但 MoE 模型里，复制并不彻底：Attention、Embedding、Dense FFN 这些非专家部分复制，路由专家却要切开，否则每张卡都要放下全部专家，显存吃不消。

EP 就是负责切专家的那一层。它本身不是一套独立的卡，而是复用 TP 和 DP 已经划好的 rank。vLLM 里常见的约束是[^1]：

$$
EP = TP \times DP
$$

代入本配置，`EP = 1 × 4 = 4`。所以 4 张卡不是“DP 用 4 张、EP 再用 4 张”，而是同一组 4 张卡：从请求视角看是 4 个 DP 副本，从专家视角看是 4 个 EP 分片。

这次 profiler 的 `parallel_group_info` 也直接印证了这一点：`dp` 组和 `ep` 组都是 `[0,1,2,3]`，没有单独的 `tp` 组。也就是说，TP=1、DP=4、EP=4 不是推测，是这次运行的真实拓扑。

![8 卡 PD 分离拓扑](images/01_pd_topology.png)

*图 1：P、D 各 4 卡，各自组成一个 `TP×DP=4` 的 EP 组。跨实例的 KV 走 MooncakeConnectorV2；图中 P3→D0 只是一条示意路径，不代表固定配对。*

P 侧的 4 张卡和 D 侧的 4 张卡是两个独立的通信组。P 侧做 prefill 时，专家通信只在 P0–P3 之间发生；D 侧 decode 时，只在 D0–D3 之间发生。P 和 D 之间没有“8 卡大 EP 组”。

## 二、权重怎么放：主干复制，专家切开，Engram 放 CPU

先把实际脚本里的量化配置说清楚：

| 项目 | P 侧 | D 侧 |
|---|---|---|
| 权重精度 | W4A4 | W4A8 |
| KV Cache | FP8 | FP8 |
| Indexer KV | FP8 | FP8 |
| Engram | CPU offload + DP 共享 | CPU offload + DP 共享 + decode UVA |
| 单实例卡数 | 4（0–3） | 4（4–7） |

“W4A4”表示权重 4 bit、激活 4 bit；“W4A8”表示权重 4 bit、激活 8 bit。P 阶段计算密集，用更激进的 W4A4；D 阶段访存密集、对精度更敏感，用 W4A8。KV Cache 和 Indexer KV 单独用 FP8。

权重放置可以拆成六类：

| 模块 | 实际放法 | 单卡 HBM（W4 估算） |
|---|---|---:|
| Attention（42 层 MLA，12 层带 Indexer） | 复制 4 份 | 约 2–3B |
| Embedding / LM Head | 复制 4 份 | 约 0.4B |
| Dense FFN + Shared Expert + Router + Latent 投影 | 复制 4 份 | 约 0.5B |
| MTP / DFly2 | 复制 4 份 | 约 0.8B |
| 路由专家（41 层 × 512 个） | EP=4 切开，每卡 128 个/层 | 约 18.6B |
| Engram（4 层，63.3B） | CPU 内存，DP 共享 | 0（不占 HBM） |
| **HBM 合计** | | **约 23–25B** |

先看路由专家，这是 HBM 里最大的一块。HY4-Flash 的单个路由专家是 1536 维输入、1536 维中间层，按 SwiGLU 三矩阵估算：

$$
3 \times 1536 \times 1536 = 7{,}077{,}888 \approx 7.08\text{M}
$$

41 个 MoE 层、每层 512 个专家，总路由专家参数约 148.6B[^2]。EP=4 之后，每卡负责四分之一：

$$
\frac{148.6\text{B}}{4} \approx 37.1\text{B}
$$

W4 权重每参数 0.5 字节，单卡专家权重约：

$$
37.1\text{B} \times 0.5 \approx 18.6\text{ GB}
$$

这和之前按 FP8 估的 37.1 GB 差了整整一倍。实际脚本用的是 4-bit 权重，FP8 只用在 KV Cache 上，所以“单卡 61 GB”的旧估算不成立。

Attention 则是另一种账。TP=1 意味着 42 层的 MLA（其中 12 层带 Indexer）、Q/KV 投影、输出投影在每张卡上都有一份完整副本。这样做的好处是 decode 时没有 TP 的 All-Reduce，坏处是 4 张卡重复存了 4 份 Attention 权重。对 HY4-Flash 来说，Attention 约 5B，W4 下每卡约 2.5 GB，重复 4 份还可以接受；如果换成一个 Attention 占比很高的模型，这个代价就会变得明显。

Engram 是这次修正最大的一项。实际启动参数是：

```text
--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
```

D 侧还额外开了：

```text
"enable_decode_engram_uva": true
```

这两组配置说明，63.3B 的 Engram 表放在 CPU 内存里，由 4 个 DP rank 共享，不占 HBM；D 侧 decode 时通过 UVA 访问。之前按“每卡切 1/4、占 15.8B HBM”来推断，方向和实际实现不一致，应该以脚本为准。

CPU 内存这边，按 8-bit 估算约 63 GB，按 4-bit 估算约 32 GB；具体取决于权重包里 Engram 的精度。P 侧权重名里带 `rtg16`，D 侧带 `int8g16`，两者可能不是同一套 Engram 量化，实际占用要看权重包和运行时日志。

![单卡权重布局](images/02_weight_layout.png)

*图 2：HBM 里只放复制的主干和 1/4 路由专家；Engram 放 CPU 内存，由 4 个 DP rank 共享。*

把 HBM 里的几类加起来，单卡约 23–25B 参数，W4 下约 23–25 GB。即使主干按 8-bit 算，也只有 27 GB 左右。相比 128 GB 级别的卡，留给 KV Cache 和激活的空间很大；这也解释了为什么这套配置能把 `max-model-len` 开到 262144、`max-num-seqs` 开到 128。

## 三、请求怎么分发：P 内部均衡，D 外部均衡

实际脚本里，P 和 D 的分发方式并不对称。

### 3.1 三个入口：proxy、P、D

- **Proxy**：监听 8000，负责把请求分给 P 和 D。
- **P**：一个 `vllm serve` 实例，监听 8100，4 张卡 0–3，`--data-parallel-size 4`，内部负载均衡。
- **D**：`launch_online_dp.py` 拉起 4 个独立进程，监听 8200–8203，4 张卡 4–7，每个进程 `--data-parallel-size-local 1 --data-parallel-external-lb --data-parallel-rank i`，由 proxy 做外部负载均衡。

也就是说，P 侧是“一个入口、内部选 4 个 rank”；D 侧是“4 个入口、外部选一个进程”。两者都是 DP=4，但负载均衡的位置不同。

### 3.2 一个请求的完整路径

1. 客户端把请求发到 proxy 的 8000 端口。
2. proxy 把请求发给 P 的 8100 端口；P 内部的 DP 负载均衡选一个 rank 做 prefill。
3. P 完成 prefill，返回 KV block 的元信息。
4. proxy 把请求转发到 D 的 8200–8203 中的一个端口。
5. D 进程按元信息，通过 MooncakeConnectorV2 从 P 拉取 KV；拉取期间 scheduler 把请求标成等待远程 KV，跳过调度。
6. KV 到齐后，D rank 开始逐 token decode，并把结果流式返回。

![请求分发与 KV 交接](images/03_request_flow.png)

*图 3：proxy 先选 P 8100，再选 D 8200–8203；KV 由 D 通过 MooncakeConnectorV2 从 P 拉取。*

### 3.3 MooncakeConnectorV2 的配置说明了什么

P 侧的 `--kv-transfer-config` 里写着：

```text
kv_connector: MooncakeConnectorV2
kv_role: kv_producer
kv_port: 30000
prefill: {tp_size: 1, dp_size: 4, pp_size: 1}
decode:  {tp_size: 1, dp_size: 4}
```

D 侧对应的是 `kv_role: kv_consumer`、`kv_port: 30100`，prefill/decode 的 `tp_size`、`dp_size` 完全一样。

这组配置有三个直接含义：

- P 和 D 都是 TP=1、DP=4，KV 没有按 head 做 TP 切分，P 侧存成什么样，D 侧就能按同样的布局接过去，不需要重新分片。
- P 是 producer、D 是 consumer，KV 的方向是 P→D，不是双向同步。
- 配置里显式写了 prefill 和 decode 的 `dp_size=4`，说明 connector 知道两边各有 4 个 DP rank；具体某个请求落到哪个 D rank，由 proxy 和 connector 的元信息共同决定，不要求 P rank i 一定对应 D rank i。

### 3.4 P 和 D 的执行配置并不对称

实际脚本里，P 和 D 的目标不同，配置也不同：

| 项目 | P | D |
|---|---|---|
| 调度 | `--enforce-eager`，不开图 | `FULL_DECODE_ONLY`，decode 开图 |
| 投机解码 | 无 | DFly，`num_speculative_tokens=5` |
| `max-num-batched-tokens` | 8192 | 4096 |
| 共享专家 | `enable_shared_expert_dp` | `multistream_overlap_shared_expert` |
| Engram | CPU offload + DP 共享 | CPU offload + DP 共享 + decode UVA |

P 阶段是计算密集的大 batch prefill，`--enforce-eager` 省掉图捕获的复杂度；D 阶段是访存密集的逐 token decode，`FULL_DECODE_ONLY` 把 decode 图固定下来，再用 DFly 一次猜 5 个 token。这个不对称是有意为之，不是配置漏写。

## 四、实测：P 侧通信占 8% 左右，D 侧 EP 占 12% 左右

这一节的数据来自两份 profiler：

- **P 侧**：12-04 的 PureP，4 个 rank，`dp/ep` 组都是 `[0,1,2,3]`，和本文的 P 配置完全一致。
- **D 侧**：12-10 的 PureD，8 个 device、8 并发；它不是本文的 4 卡 D，绝对值不能直接套到 4 卡上，但可以看出 EP 通信的结构和量级。

### 4.1 P 侧：4 卡、DP4、EP4 的实测

P 侧 profiler 覆盖 6 次迭代，每次 41 个 MoE 层，所以 `MoeInitRoutingV3` 和 `MoeFinalizeRoutingV2` 各出现 246 次（`6 × 41`）。

单次 profiling 窗口的总时间约 4.47 s，四个 rank 的数据很接近：

| Rank | 计算 | 通信（未重叠） | 重叠 | 通信合计 | 空闲 | 占比 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 4.123 s | 308 ms | 72 ms | 380 ms | 34 ms | 8.5% |
| 1 | 4.145 s | 285 ms | 68 ms | 353 ms | 28 ms | 7.9% |
| 2 | 4.105 s | 326 ms | 68 ms | 395 ms | 24 ms | 8.9% |
| 3 | 4.104 s | 327 ms | 69 ms | 396 ms | 38 ms | 8.9% |

也就是说，P 侧通信占整个窗口的 **7.9%–8.9%**，其中约 68–72 ms 与计算重叠。这个比例不算高，但也不是可以忽略的量。

更有意思的是通信的构成。P 侧这次不是 all-to-all，而是：

- `allGather` 738 次，正好是 `3 × 246`；
- `reduceScatter` 246 次，正好是 `1 × 246`。

也就是说，每个 MoE 层做 **3 次 allGather + 1 次 reduceScatter**。rank 0 的聚合数据是：

| 集合通信 | 次数 | 总耗时 | 实际传输 | 等待 | 带宽 |
|---|---:|---:|---:|---:|---:|
| allGather | 738 | 154.6 ms | 109.2 ms | 45.5 ms | 37.1 GB/s |
| reduceScatter | 246 | 225.6 ms | 2.2 ms | 223.4 ms | — |

`reduceScatter` 的 225.6 ms 里，223.4 ms 是等待，真正传输只有 2.2 ms。这说明 P 侧的瓶颈不是 reduceScatter 的带宽，而是**等待**：常见原因是 rank 之间的进度不一致，但具体是专家计算慢、前序通信慢，还是调度节奏不同，需要结合 trace 再看。

这就是“DP 调度独立、EP 执行同步”的实测证据。请求分得不均，或者某个 rank 命中了更热的专家，最后都会变成 reduceScatter 的等待时间。

### 4.2 D 侧：8 卡、8 并发的实测

D 侧这次是 8 卡、8 并发，不是本文的 4 卡 D，所以只能看结构和量级。

- `alltoall` 167 次，平均 44.4 us，最大 127.1 us；
- `allGather` 167 次，平均 14.0 us，最大 30.0 us；
- `MoeDistributeDispatchV3` 1175 次，平均 70.5 us，合计 82.9 ms；
- `MoeDistributeCombineV3` 1175 次，平均 37.8 us，合计 44.4 ms。

Dispatch + Combine 合计约 127 ms，占该 device 全部 op 时间（约 1.057 s）的 **12.0%**。按 41 层粗算，每 token 的 dispatch + combine 约 4.4 ms；其中纯 all-to-all 约 1.8 ms，剩下的时间花在路由、重排和 combine 上。这个粗算没有扣掉 MTP 层，1175 次里可能包含 DFly 草稿层的 MoE 通信，实际每 token 的层数要以模型结构为准。

这个数字不能直接搬到 4 卡 D：8 卡的 all-to-all 组更大，单次通信通常更贵；4 卡组更小，单次可能更低，但每卡要处理的专家比例不变。真正要下结论，还是得在 4 卡 D 上再采一次 profiler。

![P 侧与 D 侧的通信结构对比](images/04_measured_comm.png)

*图 4：P 侧 4 卡实测是 3×allGather + 1×reduceScatter；D 侧 8 卡实测是 all-to-all + dispatch/combine。*

### 4.3 KV 传输：实际是 FP8，32K 约 0.74 GiB

实际脚本的 KV Cache 是 FP8：

```text
--kv-cache-dtype fp8
--attention_config.indexer_kv_dtype fp8
```

HY4-Flash 的 MLA 每个 token 每层缓存 576 维：512 维 latent 加 64 维 RoPE。42 层、FP8：

$$
42 \times 576 \times 1 = 24{,}192\text{ B} \approx 23.6\text{ KB/token}
$$

32K prompt 的 KV 大小：

$$
32{,}768 \times 24{,}192 \approx 0.793\text{ GB} \approx 0.74\text{ GiB}
$$

4 个请求合计约 3.0 GiB。如果按 BF16 算，才是之前写的 1.48 GiB/请求、5.9 GiB/4 请求。实际部署用 FP8，所以传输量按 0.74 GiB/请求更贴近。

按 50 GB/s 的有效带宽估算，单个 32K 请求约 16 ms，4 个约 64 ms；按 200 GB/s 估算，单个约 4 ms，4 个约 16 ms。这是理论上限，没有算 Mooncake 的协议开销、并发争抢和 SWA 层的截断。30 个 SWA 层只保留最近 512 个 token，真正要传的 KV 可能比“42 层全量”少。

另外，wiki 上给的纯 P 基准是 130K 输入、1 token 输出、96% prefix、32 并发。本文的 32K 例子是为了把公式讲清楚，不是这次基准的复现；两者不要混着引用。

## 五、这套配置的收益、代价和边界

| 收益 | 代价 |
|---|---|
| Attention 没有 TP All-Reduce，decode 少一层通信 | Attention 权重在 4 张卡上复制，显存换通信 |
| 每个请求的 KV 只存在一个 rank，不做 TP 复制 | 4 个 rank 的 KV 容量各自独立，不能互相借 |
| 4 个 scheduler 独立排队，请求吞吐容易扩 | 每个 MoE 层都要同步，慢 rank 会拖住其他 rank |
| W4 权重把专家压到 18.6 GB/卡 | 4-bit 量化的精度和算子支持要单独验证 |
| Engram 放 CPU，HBM 留给 KV | CPU 内存和 UVA 访问成为新的瓶颈点 |
| P 用 eager、D 用 decode 图 + DFly MTP5 | 两侧配置不对称，调优和排障要分开看 |

这套配置适合什么场景？

- **Decode 占主导、请求并发较高**：4 个 scheduler 能同时吃请求，TP=1 又没有 decode 的 TP 通信。
- **单卡 HBM 放得下复制后的 Attention，但放不下全部专家**：EP=4 把专家切开，W4 再把每卡专家压到 18.6 GB。
- **主机内存足够放 Engram**：63.3B 的 Engram 表按 8-bit 约 63 GB，按 4-bit 约 32 GB；如果主机内存不够，CPU offload 就不成立。
- **集群互联一般**：EP 的 token 交换是稀疏的，只发被路由命中的 token，比 TP 的全量 All-Reduce 更容易跑在普通 RDMA 上。

不适合什么场景？

- **单请求延迟优先，且模型能用 TP 放下**：P 阶段用 TP=2/4 分摊单请求计算，TTFT 可能更好；TP=1 的 P 阶段是 4 个 rank 各算各的，不会加速单个长请求。
- **Attention 权重占比很高**：复制 4 份会浪费大量显存，这时应该考虑 TP 或 PP。
- **主机内存或 UVA 带宽不足**：Engram 放 CPU 后，查表要走主机内存；D 侧 decode 每步都查，UVA 带宽可能成为新瓶颈。
- **P 和 D 的负载比例不是 1:1**：这套是 4:4 的固定配比。如果业务是长 prompt、短输出，P 侧压力更大；反过来短 prompt、长输出，D 侧压力更大。实际部署应按 P/D 的吞吐比调整卡数，而不是默认对半。

如果要在真机上继续验证，至少看这几个量：

1. 每个 P rank 的排队长度和 TTFT，确认 DP 分发没有把长 prompt 堆到同一个 rank；
2. 每个 D rank 的 TPOT 尾延迟，确认没有被某个慢 rank 拖住；
3. P 侧 allGather / reduceScatter 的等待时间，重点看 reduceScatter 是不是又在等；
4. D 侧 dispatch / combine 的耗时，确认 41 层累加后是否成为 decode 主瓶颈；
5. Engram 的 CPU 内存占用和 UVA 带宽，确认 offload 没有把 HBM 省下来的时间又吃回去。

## 六、总结

把这篇压缩成四句话：

- **DP 切请求，EP 切专家，TP 切矩阵。** 本配置 TP=1，所以矩阵不切，Attention 复制 4 份，专家切 4 份，请求分 4 路。
- **dp=4 和 ep=4 是同一组 4 张卡的两个视角。** EP 组大小是 `TP×DP=4`，不是 4+4 张卡。
- **P 和 D 各自是一个 4 卡 EP 组。** P 是一个 8100 实例、内部 DP 均衡；D 是 8200–8203 四个进程、外部 DP 均衡；KV 走 MooncakeConnectorV2。
- **Engram 不在 HBM，权重不是 FP8。** Engram 放 CPU、DP 共享；P 用 W4A4、D 用 W4A8，FP8 只用于 KV Cache 和 Indexer KV。

| 问题 | 一句话回答 |
|---|---|
| 权重怎么放？ | 主干复制，路由专家按 EP=4 切，Engram 放 CPU |
| 请求怎么分？ | proxy 先选 P 8100，再选 D 8200–8203 |
| 为什么用 W4？ | 专家 148.6B，W4 下每卡 18.6 GB，FP8 要 37.1 GB |
| 最大的坑？ | DP 调度独立，但 EP 执行每层同步，reduceScatter 大量时间在等 |

最后交代证据边界：本文的启动参数来自内部 wiki 的 HY4-Flash 0day 服务拉起脚本，P 侧 profiler 来自 12-04 的 4 卡 PureP（与本文 P 配置一致），D 侧 profiler 来自 12-10 的 8 卡 PureD（不是本文的 4 卡 D）。`dp=4、tp=1、ep=4` 的拓扑、Engram 的 CPU offload、MooncakeConnectorV2 的 producer/consumer 配置都是实际脚本里的；P 侧通信占比是 4 卡实测；D 侧 12% 是 8 卡实测，4 卡 D 的绝对值还需要再采一次。32K 的 KV 传输是公式估算，不是这次基准的实测值。

## 参考资料

- [vLLM Data Parallel Deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment.html)：DP engine、DP Coordinator、dummy forward、请求负载均衡。
- [vLLM Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)：EP 与 TP/DP 的组合关系、EPLB。
- [vLLM Disaggregated Prefill/Decode 示例](https://docs.vllm.ai/en/latest/examples/online_serving/disaggregated_serving/)：P→D 的 KV 交接流程。
- [HY4-Flash 官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)：模型规格、层数、专家数、Engram 配置。
- [HY4-Flash 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4-flash)：模型实现与部署入口。

[^1]: vLLM 的 DP 部署文档说明，TP=1 时 Attention 权重在 DP rank 间复制；专家层在 `--enable-expert-parallel` 下按 `TP×DP` 组成 EP 组。
[^2]: 单专家参数量按 `3×1536×1536` 估算，只包含路由专家内部三矩阵，不含 Router、共享专家、潜空间投影和量化参数。
[^3]: Engram 的 63.3B 由 `4×2×8×10.3M×96` 估算；实际部署用 CPU offload + DP 共享内存，不占 HBM。
[^4]: KV 大小按 MLA 每 token 每层 576 维（512 latent + 64 RoPE）计算；实际 KV Cache 是 FP8，SWA 层保留的 token 数可能少于全量。
