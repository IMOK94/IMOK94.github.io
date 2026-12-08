+++
title = '拆开 HY4-Flash 的混合注意力：从 MLA、Gated DSA 到 IndexPool + SWA'
date = '2026-12-08T17:20:00+08:00'
description = '按张量形状和数据流拆解 HY4-Flash 的注意力改造：MLA 为什么只缓存 576 维，Gated DSA 的三条分支各自做什么，42 层怎样交替 IndexPool 与 SWA，以及 25% 累计访问范围是怎么算出来的。'
draft = false
math = true

[params]
  topic = '模型结构'
  readingOrder = 3
+++

HY4-Flash 的注意力改动，一句话概括是：把 HY4 每层都做的 Gated DSA，拆成两种视野交替——12 层负责在全历史里找相关片段，30 层只看最近 512 个 Token。累计注意力访问范围因此降到 HY4 的约 25%。

但这不是一次简单的层数裁剪。MLA 的 KV 压缩、Indexer 的筛选、Top-K 索引的跨层复用、输出门控，这些机制都还在，只是被重新分配到了两种层上。这篇按数据流把整条链路走一遍，重点说清楚三件事：576 维的 KV Cache 是怎么来的，Gated DSA 的三条分支各自在算什么，以及 25% 这个数字的边界在哪。

## 一、MLA：先把 KV 压到 576 维

MLA 常被记成“压缩 KV”，但压缩发生在哪一步、压掉的是什么，只有把形状走一遍才清楚。HY4 的配置是 hidden = 6144、64 个注意力头、qk_head_dim = 256、RoPE 维 = 64，下面的形状都按这套参数展开。

![MLA 的张量流](images/01-mla-flow.png)

*图 1：MLA 的 Q 路径与 KV 路径。橙色节点是带位置信息的部分，绿色是真正写进 KV Cache 的内容。*

输入 `hidden_states [B, 6144]` 先经过一次合并的 GEMM：`fused_qkv_a_proj` 同时产出两样东西，Query 的低秩表示 `q_c [B, 2048]` 和 KV 的压缩表示 `kv_lora [B, 576]`。代码里把 `q_a_proj` 和 `kv_a_proj_with_mqa` 合成一个矩阵，是为了少一次 kernel 下发和一次中间结果落盘。

Query 这一侧，`q_c` 先做 LayerNorm，再由 `q_b_proj` 还原成 `q [B, 64, 256]`。这 256 维不是全部带位置信息：前 192 维是 `q_nope`，后 64 维是 `q_pe`，只有 `q_pe` 过 RoPE。

KV 这一侧，`kv_lora` 被拆成 `kv_c [B, 512]` 和 `k_pe [B, 64]`。`kv_c` 归一化后得到 `kv_c_normed`，这是真正写进 Cache 的部分；`k_pe` 过 RoPE 后也写进 Cache。需要展开成 K/V 时，再用 `kv_b_proj` 把 512 维映射到 `64 × 448`，拆成每头的 `k_nope` 192 维和 `v` 256 维。

三个数字值得记住：

- **576 = 512 + 64**：每个 Token、每层只缓存一份 512 维 latent 和一份 64 维 RoPE 分量。
- **448 = 192 + 256**：每个头的 K 去掉位置部分剩 192 维，V 是 256 维。
- **256 = 192 + 64**：Q/K 的 256 维里，只有 64 维参与 RoPE。

如果按普通 MHA 存，64 个头每头 448 维，一个 Token 一层就是 `64 × 448 = 28672` 维；MLA 只存 576 维，相差约 50 倍。BF16 下每 Token 每层是 `576 × 2 = 1152` 字节，42 层约 47.25 KB/token，128K 上下文约 5.9 GiB。这是 HY4-Flash 能在 1M 上下文下控制显存占用的前提。

代价也很明确：每次计算 attention 前，都要用 `kv_b_proj` 把 512 维现场展开成 64 个头的 K/V。这是一次 `512 × 28672` 的 GEMM，decode 阶段每步都要做。MLA 省的是显存和带宽，不是把计算也一起省掉。

## 二、HY4 的 Gated DSA：三条分支

MLA 决定“每个 Token 存多少”，DSA 决定“每个 Query 看多少”。HY4 把这两件事叠在一起，再在输出上加一道门控，形成三条并行的分支。

![Gated DSA 的三条分支](images/02-gated-dsa.png)

*图 2：Indexer 分支负责选 Token，索引写入 IndexCache 供后续层复用；QKV 分支从 KV Cache 取 K/V 算注意力；Gate 分支控制输出通过量。*

### 2.1 Indexer：轻量打分器

Indexer 不是注意力，它只回答“这个历史 Token 和当前 Query 有多相关”。简化后的打分公式是：

$$
I_{t,s}=\sum_{j=1}^{H_I} w_{t,j}\cdot \mathrm{ReLU}\left(q_{t,j}\cdot k_s\right)
$$

其中 $t$ 是当前 Query，$s$ 是历史 Token，$H_I$ 是 Indexer 头数（HY4 为 32），$w_{t,j}$ 是第 $j$ 个头的权重。ReLU 把负相关压到 0，所以这个分数只表达“有多相关”，不表达“有多不相关”。

实现上有两个细节。第一，Indexer 的 Query 由 `q_c` 经 `wq_b` 投影得到，并先量化到 FP8；`q_scale`、`softmax_scale` 和 $1/\sqrt{H_I}$ 一起预先乘进 `weights`，kernel 里不再重复缩放。第二，Indexer 的 K 有自己独立的缓存，和 MLA 的 576 维 KV Cache 分开存。这意味着 DSA 省的是正式 attention 的读取量，但 Indexer 自己也占一份显存。

### 2.2 Top-K 与 IndexCache

打分之后选 Top-K = 2048，输出的是位置索引，不是特征。HY4 在这里做了一个很重要的优化：不是每层都重新跑 Indexer。

按目前能看到的 HY4 代码配置，约 21 层运行完整 Indexer（按 `1+4k` 的间隔），其余约 57 层直接复用之前层写好的索引，所有层共享一个 int32 的 `topk_indices_buffer`。哪些层算、哪些层复用，由 `layer_types` 和 `indexer_types` 决定；MTP 层是例外，它永远保留完整 Indexer，因为草稿的第 0 步要自己算索引。

这个设计成立的前提是：相邻层对“哪些历史 Token 相关”的判断足够相似。差异越大，复用索引损失的精度越多。HY4 选择复用，说明它认为这个前提在自己的训练分布下成立；换一个模型，未必能直接照搬。

### 2.3 Sparse MLA

拿到索引后，从 KV Cache 里 gather 出对应的 576 维，展开成 K/V，只对这批位置做 attention：

$$
\mathrm{Attn}(Q,K_{\mathrm{sel}},V_{\mathrm{sel}})=\mathrm{Softmax}\left(\frac{QK_{\mathrm{sel}}^T}{\sqrt{d}}\right)V_{\mathrm{sel}}
$$

复杂度从 $O(L^2)$ 降到 $O(L\times K)$，$K=2048$。在 1M 上下文下，这个差距是数量级的。

### 2.4 Sink 与 Output Gate

HY4 的注意力输出路径上还有两个容易被忽略的机制。

**Attention Sink** 相当于在 softmax 里额外加一个“永远可见、value 为 0”的虚拟 Token：

$$
\mathrm{denom}=\sum_{s\in \mathrm{selected}} e^{score_s-m}+e^{sink-m}
$$

其中 $m=\max(\max_s score_s, sink)$。如果所有历史 Token 都不重要，模型可以把注意力分给 sink，让输出趋近 0，而不是强行分配给某个不相关的 Token。HY4 的 sink 是每个头一个可学习标量；昇腾上的实现不是直接改 softmax，而是拿到 logsumexp 后乘一个 `sigmoid(lse - sink)`，数学上等价。

**Output Gate** 是另一条并行分支：用 `hidden_states` 过一个线性层再取 Sigmoid，得到门控系数，与 attention 输出逐元素相乘。粒度可以是 elementwise（每个特征通道一个门，形状 `[T, 64×256]`），也可以是 headwise（每个头一个门，形状 `[T, 64]`）。注意 gate 的输入是 `hidden_states`，不是 attention 输出，所以它和 attention 是并行计算的，最后才汇合。

## 三、HY4-Flash 改了什么：两种视野交替

HY4 是 78 层全部走 Gated DSA。HY4-Flash 把这 78 层压到 42 层，并且不再让每层都做同一件事。

### 3.1 42 层的排布

官方给出的排列公式是：

$$
2\times \mathrm{Sparse}+10\times(3\times \mathrm{SWA}+\mathrm{Sparse})
$$

即前两层是 IndexPool，之后每 4 层一个循环：3 层 SWA 加 1 层 IndexPool。总数是 $2+10\times4=42$，其中 IndexPool 12 层，SWA 30 层。

![HY4-Flash 的 42 层排布](images/03-layer-pattern.png)

*图 3：S 为 IndexPool（稀疏），W 为 SWA（滑动窗口）。前两层之后，每 4 层里 3 层 SWA、1 层 IndexPool。*

SWA 便宜，适合处理局部连续性；IndexPool 贵，但能跨段落找远距离依赖。3:1 的配比把大部分层留给局部细节，只在关键位置保留全局视野。

### 3.2 两种视野看到的东西不一样

![同一个 Query 的两种视野](images/04-query-view.png)

*图 4：IndexPool 在全历史里挑最相关的 2048 个位置，位置可以很分散；SWA 只保留最近 512 个 Token 的连续窗口。*

这张图想说明的不是“谁选得更多”，而是“选的方式不同”。

IndexPool 的 2048 是**离散选择**：它可以从开头挑一个定义、从中间挑一个实体、从末尾挑一个指代，位置之间没有连续性要求。代价是 gather 出来的 KV 在显存里不连续，访存效率取决于实现。

SWA 的 512 是**连续窗口**：它只能看最近的一段，窗口随当前位置向右滑动。好处是窗口内的 KV 在 Cache 里是连续的，读取局部性好；坏处是窗口之外的信息完全丢失。

所以这两种层不是互相替代，而是分工：IndexPool 负责“找到”，SWA 负责“连续看”。

### 3.3 参数表里几个值得解释的差异

| 参数 | IndexPool | SWA | 为什么不同 |
|---|---:|---:|---|
| 层数 | 12 | 30 | 局部层更多，全局层更贵 |
| Attention Heads | 32 | 64 | IndexPool 减半，Q 投影和输出都小一半 |
| Q LoRA Rank | 1024 | 1024 | 相对 HY4 的 2048 都减半 |
| KV LoRA Rank | 512 | 512 | 与 HY4 一致，576 维 Cache 不变 |
| RoPE Dim | 64 | 64 | 解耦 RoPE，只占 QK 256 维中的 64 |
| NoPE Dim | 192 | 192 | 其余维度不带位置信息 |
| 注意力范围 | 最多 2048 | 最近 512 | 全局稀疏 vs 局部窗口 |
| RoPE Base | 10,000,000 | 10,000 | 长距离需要更长的波长 |

**Head 数不同，意味着这是两套参数，不是一个 attention 换 mask。** IndexPool 的 `o_proj` 输入宽度是 `32 × 256 = 8192`，SWA 是 `64 × 256 = 16384`。两者的 Q 投影、输出投影、门控形状都不一样，部署时不能共用同一份权重布局。

**RoPE Base 的差异对应两种距离尺度。** RoPE 的频率是 $\theta_i=\mathrm{base}^{-2i/d}$，base 越大，低频维度的波长越长，长距离上越不容易“绕圈”混叠。IndexPool 要在全历史里区分位置，所以把 base 放大到 $10^7$；SWA 只看 512 个 Token，原始的 $10^4$ 足够，而且高频分辨率更好。

**RoPE 只占 64 维，剩下 192 维是 NoPE。** 这是 MLA 的解耦设计：位置信息集中在少数维度上，其余维度专心表达内容。对长上下文来说，NoPE 维度不会因为位置外推而失真，这也是 MLA 能做长度外推的原因之一。

### 3.4 IndexPool 的边界：官方没说的部分

官方文档给了 IndexPool 的名字、层数、范围和 RoPE base，但没有展开它的算子细节。有几个问题目前没有公开答案：

- “Pool”指的是索引池，还是对 Token 做池化？从 HY4 已有的 IndexCache 机制看，索引池的解释更自然，但没有实现可以确认。
- 选择粒度是单个 Token，还是 block/region？这直接影响 gather 的离散程度和实际带宽。
- HY4 的 Attention Sink 和 Output Gate 是否原样保留？官方规格没有单独列出这两项，不能默认它们还在。

选择粒度决定了 gather 是“2048 次随机读”还是“256 个连续块”，两者的实际耗时可能差很多。所以在看到真实实现之前，只能把 IndexPool 理解成“在全历史里做稀疏选择”，不能进一步假设它的访存模式。

## 四、25% 的账怎么算

在[《HY4-Flash 模型结构及与 HY4 的对比》](/posts/hy4-flash/)的 3.5 节里，有一个估算：以 32K 输入为例，假设每个 Query 都有足够长的历史，把各层的最大访问范围加起来。

![累计访问范围的 25% 拆解](images/05-range-25.png)

*图 5：HY4 是 78 层全部按 2048 算；HY4-Flash 是 12 层按 2048、30 层按 512 算。*

$$
\text{HY4}: 78\times2048=159{,}744
$$

$$
\text{HY4-Flash}: 12\times2048+30\times512=39{,}936
$$

$$
\frac{39{,}936}{159{,}744}=25.0\%
$$

这个 25% 可以拆成两个因子：

- **层数因子**：$42/78=53.8\%$，层数少了 46.2%。
- **单层平均范围因子**：$39{,}936/42\approx951$，$951/2048=46.4\%$，因为 30 层只有 512。

两个因子相乘，$53.8\%\times46.4\%\approx25\%$。换句话说，层数砍掉近一半，每层平均只看不到一半的 Token，两个“一半”叠起来就是四分之一。

这个数字的边界需要说清楚：

1. **它是上限之和，不是实际访问量。** IndexPool 的 2048 是 Top-K 的上限，实际选中的可能更少；SWA 的 512 是硬窗口。
2. **它只数 K/V 访问，不含 Indexer。** HY4 里约 57 层复用索引，Indexer 的计算不是 78 份；HY4-Flash 的索引复用比例也没有公开。
3. **它不含 Head 数差异。** IndexPool 是 32 头，SWA 是 64 头，同样的 Token 数对应的计算量并不相同。
4. **它不是 FLOPs，也不是时延。** 真正的耗时还取决于 gather 效率、`kv_b_proj` 的 GEMM 效率、算子融合和调度。

所以 25% 是一个有用的预算指标，但不能直接读成“Attention 快了 4 倍”。那篇文章的原话也是这个意思。

## 五、对推理意味着什么

把上面的机制放到 Prefill 和 Decode 两个阶段，能看到不同的瓶颈。

**Prefill 阶段**，每个 Query 都要和选中的 K/V 做注意力。IndexPool 层是 $L\times2048$，SWA 层是 $L\times512$。32K 输入下，2048/32768 = 1/16，相比 full attention 的 $L^2$ 确实小了一个数量级。

但 Prefill 还有一个不能忽略的成本：Indexer 打分本身是 $L\times L$ 的——每个 Query 都要对每个历史 Token 算一次低维点积。它用 FP8、低维表示，单位成本低，但规模仍然随序列长度平方增长。序列越长，Indexer 越可能从“便宜的前置步骤”变成新的瓶颈。Top-K 的选择和 gather 也是额外开销，只是它们更多受限于排序和离散访存，而不是矩阵计算。

**Decode 阶段**，单个 Query 只读 2048 或 512 个位置的 KV，读取量随选中数量线性增长。SWA 层的窗口连续，Cache 命中好；IndexPool 层的索引离散，gather 的带宽利用率取决于实现。另外，MLA 的 `kv_b_proj` 展开在 decode 时每步都要做，这是和 attention 本身并列的另一笔账。

这也是为什么“25%”不能直接映射成端到端加速：它只描述了 attention 的 K/V 访问预算，而真实耗时还包含 Indexer、Top-K、gather、`kv_b_proj` 和算子调度。哪一项成为瓶颈，取决于序列长度、batch 大小和具体硬件。

## 六、把整条链路串起来

| 模块 | 解决什么问题 | 付出的代价 |
|---|---|---|
| MLA | 每个 Token 存多少 KV | 每次计算前展开 `kv_b_proj` |
| Indexer | 每个 Query 看哪些 Token | $L^2$ 规模的轻量打分 |
| Top-K + IndexCache | 少算索引 | 跨层复用可能损失精度 |
| Sparse MLA | 少算正式注意力 | 离散 gather，访存不连续 |
| Attention Sink | 允许模型“弃权” | 多一个可学习标量 |
| Output Gate | 控制输出通过量 | 一次额外投影 |
| Hybrid Attention | 长距离与局部分工 | 两套参数、两种调度 |

如果只记一句话：**MLA 管“存得少”，DSA 管“看得少”，Hybrid 管“怎么看”。** 三者叠在一起，才是 HY4-Flash 注意力改造的完整含义。

## 七、还没答案的问题

这篇拆解的依据是官方规格和 HY4 的公开实现。HY4-Flash 的 IndexPool 还有几个关键细节没有公开：

- 选择粒度是 Token 还是 block，决定了 gather 的实际访存模式。
- 索引复用在 42 层里的比例，决定了 Indexer 开销能不能被摊薄。
- Sink 和输出门控是否保留，决定了输出路径的算子数量。
- 25% 的预算在真实 kernel 上能兑现多少，需要 Profiling 才能回答。

这些问题不影响理解结构，但会影响性能判断。等实现公开后，值得拿真实的 trace 对照这篇的估算，看看差距出在 Indexer、gather 还是 `kv_b_proj`。

[^hy4]: [HY4 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4)
[^flash]: [HY4-Flash 官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)、[HY4-Flash 官方代码仓](https://github.com/Tencent-Hunyuan/Hy4-flash)
