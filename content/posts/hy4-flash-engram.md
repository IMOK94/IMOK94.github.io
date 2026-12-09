+++
title = '拆开 HY4-Flash 的 Engram：从 n-gram 哈希到 63.5B 记忆表'
date = '2026-12-09T10:40:00+08:00'
description = '按数据流拆解 HY4-Flash 的 Engram：bigram/trigram 怎样哈希成 16 个槽位，63.5B 记忆表怎样按 head 切分，1536 维记忆向量又怎样通过 4 路门控写回残差流。'
draft = false
math = true

[params]
  topic = '模型结构'
  readingOrder = 4
+++

HY4-Flash 把 Transformer 主干从 78 层 6144 维压到 42 层 3072 维，总参数量却只从 770B 降到 220B。少掉的主干容量，有一部分被 Engram 补了回来：它是一张约 63.3B 参数的稀疏记忆表，加上投影后整个模块约 63.5B，每次推理只读其中十几行。

上一篇文章在[《HY4-Flash 模型结构及与 HY4 的对比》](/posts/hy4-flash/)里只画到"拼接 1536 维记忆特征 → 记忆投影 → 融合"这一步。这一篇把中间拆开，回答四个问题：Engram 挂在哪、n-gram 怎么变成槽位、63.5B 的表长什么样、记忆怎么融回主干。

## 一、先看全局：一次 Engram 前向只做四件事

![Engram 的一次前向](images/01-engram-flow.png)

*图 1：从 Token 序列到写回残差流的四步。橙色是哈希与门控，绿色是特征流，蓝色是查表与输出。*

整个模块可以按四步读：

1. **取窗口**：对当前 Token $t$，取它和前面的 1 个、2 个 Token，组成 bigram 和 trigram。
2. **算哈希**：把窗口里的 Token 映射成整数，滚动异或，再对每个 head 取模，得到 16 个槽位 ID。
3. **查表**：用这 16 个 ID 在对应 head 的记忆表里各取一行 96 维向量，拼成 1536 维。
4. **融合**：把 1536 维投影成 key 和 value，用 key 与 hidden 算门控，再把 value 按门控写回 4 路残差流。

这里最容易被误读的是第 3 步。表里的 63.3B 参数确实存在，但它们不参与矩阵乘。每个 Token 每层只做 16 次行 gather，每次读 96 个元素。真正做 Matmul 的只有最后的 $1536 \to 15360$ 投影，参数量约 94.4M，占整个 Engram 的 0.15%。

所以 Engram 的性能问题，首先不是算力，而是访存：表有多大、每次读多少行、这些行在显存里散不散。

## 二、挂在哪：只在 4 层做层前注入

![Engram 的注入位置](images/06-layer-injection.png)

*图 2：42 层主干里只有 Layer 1、11、21、31 挂 Engram；注入发生在 decoder layer 之前，不是 attention 之后。*

官方规格给出的部署层是 1、11、21、31，共 4 层。适配代码里的执行顺序是：先对 `hidden_states` 做 Engram 门控，把结果原地写回，再进入这一层的 decoder layer。也就是说，Engram 改写的是**进入该层的残差流**，后面的 attention 和 LatentMoE 都能读到这份记忆。

这个位置和"在 FFN 后面加一个模块"不一样。放在层前，记忆会先进入 attention 的输入，再进入 MoE 的输入，影响面更大；代价是它也会改变 attention 的 Query 和 Key，训练时需要注意稳定性。

为什么只挂 4 层，官方没有给出逐层消融。可以确定的是成本：每多挂一层，就多一份 15.8B 的表、多一次 16 行 gather、多一次 $1536 \to 15360$ 投影。从成本看，4 层更像一个容量和开销之间的折中，不是"越多越好"。

## 三、n-gram 哈希：把连续 Token 压成 16 个槽位

![n-gram 哈希](images/02-ngram-hash.png)

*图 3：bigram 和 trigram 共用前缀，8 个 head 各自用自己的 prime / offset 取模。*

### 3.1 为什么是 bigram 和 trigram

Engram 记的不是"整段上下文"，而是连续的短片段：

- **bigram**：$(t-1, t)$，两个连续 Token。
- **trigram**：$(t-2, t-1, t)$，三个连续 Token。

这个粒度对应的是局部搭配：固定短语、实体名、模板化表达、代码里的常见片段。它们的共同点是"看到前两个词，就能猜出第三个词大概是什么"，不需要全句语义。再长的片段，组合数会爆炸，哈希表也很难覆盖。

用词表大小 120832 估算一下组合空间：

$$
120832^2 \approx 1.46 \times 10^{10}
$$

$$
120832^3 \approx 1.76 \times 10^{15}
$$

而每个 head 的表只有 10.3M 行。即使把 8 个 head 加起来，每层一个 n-gram 类型也只有 82.4M 个槽位，仍然远小于 bigram 的全部组合，更不用说 trigram。**Engram 不是精确词典，而是一张哈希草图**：它只保证常见片段大概率落在稳定槽位，不保证每个可能的 n-gram 都有独立位置。

### 3.2 滚动哈希怎么算

实现里先用一张 `token_map` 把 token id 映射成整数，记为 $s_t$。然后对窗口做滚动异或：

$$
r_1 = (s_t \cdot m_0) \oplus (s_{t-1} \cdot m_1)
$$

$$
r_2 = r_1 \oplus (s_{t-2} \cdot m_2)
$$

其中 $m_0, m_1, m_2$ 是每一层自己的乘数。trigram 直接复用 bigram 的 $r_1$，只多异或一次，所以两种 n-gram 可以一起算，不需要扫两遍窗口。

拿到 $r_1$、$r_2$ 之后，每个 head 再做一次取模和偏移：

$$
id_{k,h} = r_k \bmod p_{k,h} + o_{k,h}
$$

$k \in \{\text{bigram}, \text{trigram}\}$，$h \in \{0,\dots,7\}$。$p_{k,h}$ 是每个 head 自己的 prime，$o_{k,h}$ 是偏移。这样两种 n-gram、8 个 head 一共产生 $2 \times 8 = 16$ 个 ID，落在各自 head 的 10.3M 词表范围内。

### 3.3 8 个 head 解决什么问题

如果只用一个哈希函数，两个不同的 bigram 一旦撞到同一个槽位，就会永久共享同一行记忆，模型无法区分它们。8 个 head 的作用是把"一次碰撞"变成"八次里撞几次"：

- 每个 head 用不同的 prime 和 offset，碰撞位置彼此独立。
- 一个片段在 head 0 撞了，在 head 1 到 head 7 大概率还能落到不同槽位。
- 拼接后的 768 维里，即使少数几维被污染，整体特征仍然可用。

这也是为什么每个 head 的维度只有 96，而不是把 768 维全放在一个 head 里。**宽度换鲁棒性**：多个窄 head 比一个宽 head 更耐碰撞。

### 3.4 三个边界条件

哈希不是对任意 Token 序列都成立，实现里有三处明确截断：

- **不跨请求**：n-gram 只在当前请求内取，不跨请求。chunk 开头的 Token 会从前一个 lookback 窗口或 SWA slot cache 里补前文；补不到就填 `-1`，不拿别的请求的 Token 顶替。
- **图像 Token 不参与**：`image` 和 `image_pad` 位置会把对应的 source 标成 dead，n-gram 在这里断开。视觉 Token 的 id 是图像占位符，不代表文本语义，混进来只会污染文本记忆。
- **位置为负就停**：窗口越过序列起点时，`lookback < 0` 直接置为 blocked，用 pad id 填充，不会回绕到序列末尾。

这三条决定了 Engram 的记忆是"请求内、文本内、向前看"的，不会把不同请求或图像区域的模式混在一起。

## 四、63.5B 记忆表长什么样

![记忆表的形状](images/03-table-layout.png)

*图 4：每层一张独立的表，每张表按 n-gram 类型和 head 切成 16 个桶。*

### 4.1 表的形状

把维度按从外到内展开：

```text
4 层
└── 2 种 n-gram（bigram / trigram）
    └── 8 个 head
        └── 10.3M 行
            └── 96 维
```

单层参数量：

$$
2 \times 8 \times 10.3\text{M} \times 96 = 15.82\text{B}
$$

4 层合计：

$$
4 \times 15.82\text{B} = 63.28\text{B}
$$

再加上投影和门控参数：

| 部分 | 参数量 |
|---|---:|
| 记忆表 | 63.28B |
| `wkv` 投影（1536 → 15360，4 层） | 94.4M |
| 门控通道权重（4 层） | 0.1M |
| 合计 | 约 63.5B |

和官方公布的 63.5B 对得上。也就是说，Engram 几乎全部参数都在表里，投影只占千分之一点五。

### 4.2 96 维和 1536 维是怎么来的

每个 head 输出 96 维，8 个 head 拼成一种 n-gram 的 768 维；两种 n-gram 再拼成 1536 维：

$$
8 \times 96 = 768
$$

$$
2 \times 768 = 1536
$$

1536 正好是 HY4-Flash hidden size 3072 的一半，方便和主干维度对齐；但官方没有解释为什么选 96 而不是 128 或 64。能确定的是：96 决定了单行的大小，也决定了每次 gather 的粒度。96 个 BF16 是 192 字节，刚好是 3 个 64 字节 cache line；如果维度再大，随机访存的放大效应会更明显。

### 4.3 同一张表，三种存储精度

63.28B 个参数，按不同精度存放，占用差别很大：

| 存储 | 权重 | scale | 合计 |
|---|---:|---:|---:|
| BF16 | 126.6 GB | — | 126.6 GB |
| INT8 | 63.3 GB | 7.9 GB（FP32，group 32） | 71.2 GB |
| MXFP8 | 63.3 GB | 2.0 GB（E8M0，group 32） | 65.3 GB |

INT8 的 scale 是每 32 个元素一个 FP32，所以额外占 $63.28\text{B} / 32 \times 4 \approx 7.9$ GB；MXFP8 的 scale 是每 32 个元素一个字节，额外占 $63.28\text{B} / 32 \approx 2.0$ GB。表越大，scale 的固定开销越不能忽略。

### 4.4 每 Token 只读 16 行

这是 Engram 最反直觉的地方。表有 63.28B 个参数，但一个 Token 在一层里只读：

$$
16 \times 96 = 1536 \text{ 个元素}
$$

4 层合计 6144 个元素。BF16 下是 12 KiB，INT8 下是 6 KiB 加几百字节 scale。相对 126.6 GB 的表，单 Token 的读取比例大约是 $10^{-7}$ 量级。

所以"63.5B 参数"描述的是**容量**，不是**计算量**。它更像一个放在显存或 host 内存里的大字典，而不是一个每步都要扫一遍的矩阵。

## 五、门控融合：1536 维记忆怎么写回 4 路残差

![门控融合](images/04-gate-fusion.png)

*图 5：4 路残差流各有一个门，value 只有一份，差异全部来自 key 与 hidden 算出的 gate。*

### 5.1 先投影，再拆成 key 和 value

拼接后的记忆向量是 $[T, 1536]$。它先过一个线性层：

$$
[T, 1536] \xrightarrow{\text{wkv}} [T, 15360]
$$

15360 是 $(4+1) \times 3072$：前 4 份是 4 路残差流各自的 key，最后 1 份是共享的 value。拆开就是：

```text
key   : [T, 4, 3072]
value : [T, 3072]
```

这里没有把 value 也复制 4 份，是为了省参数和带宽。4 路看到的是同一份记忆内容，区别只在"放多少"。

### 5.2 门控的五个步骤

对第 $b$ 路残差流，记 hidden 为 $h_b$，key 为 $k_b$，value 为 $v$。适配实现里的计算顺序是：

**第一步，两边各做一次 RMS 归一化**：

$$
\mathrm{rstd} = \frac{1}{\sqrt{\mathrm{mean}(h_b^2)+\epsilon}} \cdot \frac{1}{\sqrt{\mathrm{mean}(k_b^2)+\epsilon}}
$$

**第二步，逐通道加权后点积**：

$$
\mathrm{dot} = \sum_i h_{b,i} \cdot (a_{b,i} \cdot c_{b,i}) \cdot k_{b,i} \cdot \mathrm{rstd} \cdot d^{-1/2}
$$

$a_b$ 和 $c_b$ 是每个分支自己的可学习通道权重，形状都是 3072。它们的作用是让不同通道对门控的贡献不同，而不是所有通道一视同仁。

**第三步，开方压缩动态范围**：

$$
\mathrm{gate} = \sigma\left(\mathrm{sign}(\mathrm{dot}) \cdot \sqrt{|\mathrm{dot}|}\right)
$$

**第四步，残差相加**：

$$
\mathrm{out}_b = h_b + \mathrm{gate} \cdot v
$$

**第五步，图像 Token 屏蔽**：`image` / `image_pad` 位置的 gate 直接置 0，这一路就退化成恒等映射。

### 5.3 为什么要开方

如果不加处理，$\mathrm{dot}$ 的分布可能很宽：少数 Token 的点积很大，sigmoid 直接饱和到 0 或 1，门就变成了硬开关。开方把大值压小、小值相对放大，让 gate 更多落在中间区域，梯度也更平缓。

保号也很关键。$\sqrt{|\mathrm{dot}|}$ 只压缩幅度，$\mathrm{sign}(\mathrm{dot})$ 保留方向，所以 gate 仍然可以小于 0.5。如果只取绝对值开方，就会丢掉 $\mathrm{dot}$ 的方向，gate 永远大于 0.5，门控就只剩"放多少"、没有"反向抑制"。

### 5.4 为什么是 4 路

HY4-Flash 的 iHC 保留 4 路残差流，Engram 的 key 也按 4 路展开。每一路有自己的 gate，但共享同一个 value。这相当于让模型自己决定：这份记忆应该更多写进哪一路、少写进哪一路。

从形状上看，`hidden_states` 是 $[T, 4, 3072]$，Engram 的输出也是 $[T, 4, 3072]$，可以直接原地覆盖。这也是它能放在 decoder layer 之前、不改变后续接口的原因。

## 六、推理视角：访存型模块，不是计算型模块

![部署与切分](images/05-deployment.png)

*图 6：表可以放显存，也可以注册成 host 内存让 NPU 直接 gather；head 按 TP × EDP 切分，同节点 replica 可以共享一份 host 表。*

### 6.1 每 Token 的访存量

把前面的数字集中一下：

| 项目 | 每 Token 每层 | 每 Token 4 层 |
|---|---:|---:|
| gather 元素数 | 1536 | 6144 |
| BF16 字节数 | 3 KiB | 12 KiB |
| INT8 字节数 | 1.5 KiB | 6 KiB |
| 额外 scale（INT8） | 192 B | 768 B |

Prefill 1K Token 时，BF16 下大约读 12 MiB，INT8 下大约读 6.75 MiB。这个量级不算大，但它是**随机读**：16 行里每一行 96 个元素是连续的，行与行之间没有保证。随机访存的效率取决于表怎么切、行怎么对齐、gather 内核怎么合并。

### 6.2 Prefill 和 Decode 的瓶颈不一样

- **Prefill**：Token 多，gather 可以批量下发，瓶颈在带宽和行命中率。表越大，TLB 和 cache 的局部性越差。
- **Decode**：每步 Token 少，gather 的绝对量小，瓶颈在延迟。一次随机读要等完整个访存链路，host 内存比 HBM 更明显。

这也是为什么 host offload 不是"免费扩容"。它省的是显存，换的是带宽和延迟；Prefill 可能还能接受，Decode 的小 batch 场景会更敏感。

### 6.3 切分、共享与 host offload

适配实现提供了几种放法：

- **按 head 切**：16 个 head 分给 TP × EDP 个 shard，每个 rank 只负责自己那几个 head 的 gather。按本文的 16 head 规格，16 个逻辑设备正好一卡一个 head；实际 checkpoint 的 head 数由配置决定，不能整除时就需要换切分方式。
- **DP 共享 host 表**：同节点的多个 replica 映射同一段物理内存，避免每个 replica 各存一份 63.5B。代价是这些 replica 必须共享 host IPC 命名空间。
- **host UVA**：用 `aclrtHostRegisterV2` 注册 host 内存，再用 `aclrtHostGetDevicePointer` 拿到设备地址，NPU 直接对 host 内存做 gather，不需要 H2D 拷贝。表按 4M 行分块，每块一个基址，避免整个表用 32 位偏移寻址时溢出。

这几条不是互斥的。小表可以直接放显存，大表放 host；head 能整除就按 TP × EDP 切，不能整除时可以打开 `dp_shared_memory`，让同节点 replica 共享一份 host 表，只按 TP 切。

### 6.4 一个容易高估的地方

63.5B 参数很容易让人以为"Engram 很重"。但按每 Token 算，它真正做的稠密计算只有：

$$
2 \times 1536 \times 15360 \times 4 \approx 188.7 \text{ MFLOP/token}
$$

这是 4 层 `wkv` 投影的总和。相比之下，表查询是 gather，不是 Matmul；门控是逐元素运算，量级更小。所以 Engram 的开销结构是"**大容量、低算力、随机访存**"，和 MoE 的"大参数、稀疏激活、GMM 计算"不是一类问题。

## 七、Engram 与 Attention、MoE 的分工

把四个模块放在一起看，职责其实不重叠：

| 模块 | 看什么 | 怎么取 | 主要成本 |
|---|---|---|---|
| IndexPool | 全历史里最相关的 2048 个位置 | 稀疏索引 + gather | 索引计算、离散访存 |
| SWA | 最近 512 个 Token | 连续窗口 | KV Cache 读取 |
| Engram | 连续 2–3 个 Token 的局部片段 | 哈希 + 行 gather | 随机访存、表容量 |
| LatentMoE | 当前 Token 的语义 | 路由 + 专家 GMM | 专家计算、EP 通信 |

IndexPool 解决"远处哪个 Token 相关"，SWA 解决"最近一段的连续性"，Engram 解决"这个局部片段以前见过什么"，MoE 解决"当前语义该走哪条参数路径"。

Engram 不能替代 attention。它没有 Query，不会根据当前语义去历史里找；它只是对固定的 n-gram 做查表。它也不能替代 MoE。表里存的是片段级的记忆向量，不是完整的 FFN 变换。它补的是主干缩小后损失的一部分"局部模式记忆"，不是推理能力。

## 八、边界：哪些是事实，哪些还没验证

这篇文章里，官方规格和适配代码是两类不同的证据，需要分开看：

- **官方规格**：4 层、bigram/trigram、8 heads、10.3M 行、96 维、63.5B，这些来自 HY4-Flash 的公开说明。
- **适配代码**：滚动哈希、取模偏移、16 行 gather、$1536 \to 15360$ 投影、4 路门控、图像 Token 屏蔽、host UVA，这些来自 vLLM-Ascend 的 Engram 实现。
- **本文估算**：参数量、显存占用、每 Token 访存量、`wkv` FLOPs，都是按上面的规格和形状算出来的，没有跑真机。
- **未验证**：哈希碰撞率、表覆盖率、4 层为什么选 1/11/21/31、host offload 对 TTFT 和 TPOT 的实际影响，都没有实测数据。

还有一个口径问题：本文按"2 种 n-gram × 8 heads = 16 个 head"展开。适配代码里的 head 数、层号来自 checkpoint 配置，换一版权重可能不同；实际部署时要以 `engram_layer_ids`、`engram_max_ngram_size`、`engram_n_heads` 这些字段为准。

## 九、总结

Engram 的设计可以压成一句话：**主干负责算，Engram 负责查**。

- 它把"连续几个 Token 的局部搭配"哈希成 16 个槽位，用 8 个 head 分摊碰撞风险。
- 它用 63.5B 参数的稀疏表存记忆，但每个 Token 每层只读 16 行 96 维，不做全表 Matmul。
- 它把 1536 维记忆投影成 key 和 value，用 hidden 与 key 算门控，再写回 4 路残差流。
- 它挂在 4 层的 decoder layer 之前，让 attention 和 MoE 都能读到这份记忆。

代价也很清楚：表很大，访存很散，host offload 会牺牲带宽和延迟。它适合补局部模式，不适合替代长距离检索或语义计算。把它放回"更小的主干 + 更高效的注意力 + 更小的专家 + 更大的稀疏记忆"这个整体设计里，它的位置才说得通。

## 十、参考资料

**HY4-Flash 官方中文文档**

Hybrid Attention、LatentMoE、Engram 详细规格

[查看官方中文文档](https://github.com/Tencent-Hunyuan/Hy4-flash/blob/main/README_CN.md)

**Engram 原始论文**

Conditional Memory via Scalable Lookup

[查看 arXiv 论文](https://arxiv.org/abs/2601.07372)

**vLLM-Ascend Engram 适配实现**

哈希、查表、门控与 host offload 的代码路径

`vllm_ascend/models/.../engram/`、`vllm_ascend/ops/triton/engram_*.py`

**说明：** 本文的结构图为按官方规格和适配代码重绘的教学示意图，不是官方原图。参数量、显存、访存量和 FLOPs 均为理论估算，未在真机上做 Profiling，不能作为实际性能结论。
