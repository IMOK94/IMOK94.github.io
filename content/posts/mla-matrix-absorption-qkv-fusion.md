+++
title = 'MLA 矩阵吸收与 QKV 融合：三种操作的区别与计算流'
date = '2026-12-10T11:30:00+08:00'
description = '区分 QKV 融合、KV 联合压缩与矩阵吸收三种操作，按张量形状推导 Key/Value 升维矩阵的转移过程，并给出 Decode 场景的计算量对比与完整 MLA 计算流图。'
draft = false
math = true
mermaid = true

[params]
  topic = '模型结构'
  readingOrder = 5
+++

你这里说的“杂糅”，应该是指 **QKV 融合（QKV Fusion）或者 KV 联合压缩**。

实际上，MLA 中的**矩阵吸收（Matrix Absorption）和 QKV 融合是两种不同的优化方式**。矩阵吸收并不是将 Q 和 K 两个 Tensor 融合在一起，而是将 Key 的升维投影权重矩阵转移到 Query 侧进行计算。

## 一、先区分三种操作

| 操作 | 操作对象 | 主要目的 |
|---|---|---|
| QKV 融合 | Q、K、V 的投影计算 | 减少 Kernel 下发和重复访存 |
| KV 联合压缩 | K、V 的潜在表示 | 减少 KV Cache 显存占用 |
| 矩阵吸收 | Q、K、V 相关的投影权重矩阵 | 避免显式展开历史 K、V |

这三种操作并不互斥，可以同时存在于一个 Attention 模块中。

## 二、QKV 融合发生在哪一步？

在普通 Transformer Attention 中，Q、K、V 都由输入隐藏状态 X 经过线性投影得到。

$$Q=XW_Q$$

$$K=XW_K$$

$$V=XW_V$$

```mermaid
flowchart TB
 subgraph A[融合前]
 X[输入 X] --> QW[WQ MatMul] --> Q[Q]
 X --> KW[WK MatMul] --> K[K]
 X --> VW[WV MatMul] --> V[V]
 end
 subgraph B[融合后]
 X2[输入 X] --> F[WQ WK WV: Fused MatMul]
 F --> Q2[Q]
 F --> K2[K]
 F --> V2[V]
 end
```

融合后的计算公式为：

$$[Q,K,V]=X[W_Q,W_K,W_V]$$

这里是将三个权重矩阵拼接起来，一次性完成矩阵乘法，然后将结果拆分为 Q、K、V。

**这种操作属于投影算子融合，并没有改变 Attention 的数学计算逻辑。**

## 三、MLA 中的 KV 联合压缩发生在哪一步？

MLA 与普通 Attention 不同，它不是直接缓存完整的 K 和 V，而是先生成一个低秩的 KV Latent。

$$C^{KV}=XW^{DKV}$$

再通过两个不同的升维矩阵生成 K 和 V：

$$K=C^{KV}W^{UK}$$

$$V=C^{KV}W^{UV}$$

```mermaid
flowchart TD
 X[输入 Hidden States] --> D[KV Down Projection] --> C[KV Latent: 512 维]
 C --> Cache[KV Cache: 缓存压缩表示]
 C --> K[K Up Projection] --> K2[完整 K]
 C --> V[V Up Projection] --> V2[完整 V]
```

*MLA 的 KV 联合压缩机制，省略独立的 RoPE Key 分支。*

这就是你提到的 KV 杂糅，更准确地说叫作 **KV Joint Compression（KV 联合压缩）**。

K 和 V 共享同一个压缩后的 Latent 表示，但是通过不同的升维权重矩阵恢复各自的表示。

## 四、矩阵吸收到底发生在哪一步？

矩阵吸收发生在 **KV 联合压缩之后、Attention 核心计算之前或输出侧**。

它主要分为两个部分：

- Key 升维矩阵吸收到 Query 侧。
- Value 升维矩阵转移到 Attention 输出侧，并可进一步吸收到输出投影中。

### 4.1 QK 侧的矩阵吸收

假设采用典型 MLA 维度配置：

| 参数 | Shape |
|---|---|
| 单个 Head 的 Q（NoPE 部分） | [1, 128] |
| KV Latent | [L, 512] |
| Key 升维权重 | [512, 128] |
| 升维后的 K | [L, 128] |

其中 L 表示当前可见的 KV 序列长度。

**矩阵吸收前：**

先将所有历史 KV Latent 升维得到 K：

$$K_{[L,128]}=C^{KV}_{[L,512]}W_K^{[512,128]}$$

然后计算：

$$S=Q_{[1,128]}K^T_{[128,L]}$$

**矩阵吸收后：**

不再显式生成 K，而是先对 Q 进行变换：

$$Q'=Q_{[1,128]}W_K^T{}_{[128,512]}$$

得到：

$$Q'\ Shape=[1,512]$$

然后直接与 KV Latent 进行计算：

$$S=Q'_{[1,512]}(C^{KV})^T_{[512,L]}$$

```mermaid
flowchart TB
 subgraph A[矩阵吸收前]
 C["KV Latent [L,512]"] --> W["乘以 W_K [512,128]"] --> K["K [L,128]"] --> S["Q × Kᵀ"] --> O["Attention Score [1,L]"]
 end
 subgraph B[矩阵吸收后]
 Q["Q [1,128]"] --> W2["乘以 W_Kᵀ [128,512]"] --> Q2["Q' [1,512]"] --> S2["Q' × KV Latentᵀ"] --> O2["Attention Score [1,L]"]
 end
 style W fill:#ffe4b5,color:#222
 style W2 fill:#ffe4b5,color:#222
```

*两种计算方式在数学上等价。橙色部分表示被转移的 Key 升维投影权重。*

**这里并没有将 Q 和 K 杂糅在一起，而是将原本作用于 K 的权重矩阵 W_K 转移到了 Q 侧。**

注意，被吸收的是 Key 的**权重矩阵**，而不是 Key Tensor 本身。

### 4.2 PV 侧的矩阵吸收

Value 侧也存在类似的操作。

原本需要先生成 V：

$$V=C^{KV}W_V$$

然后计算：

$$O=PV=P(C^{KV}W_V)$$

利用矩阵乘法结合律：

$$O=(PC^{KV})W_V$$

```mermaid
flowchart TB
 subgraph A[吸收前]
 C[KV Latent] --> W[Value 升维 W_V] --> V[完整 V] --> P[P × V] --> O[输出投影 W_O]
 end
 subgraph B[吸收后]
 C2[KV Latent] --> P2[P × KV Latent] --> L[Latent Output] --> W2[Value 升维 W_V] --> O2[输出投影 W_O]
 end
```

*Value 升维操作从 Attention 计算之前转移到了 Attention 计算之后，部分实现还可以进一步合并 W_V 和 W_O。*

这样就不需要在 Attention 计算之前显式展开完整的 V。

## 五、为什么矩阵吸收能够提升 Decode 性能？

假设当前处于 Decode 阶段：

- 当前 Query Token 数量：1。
- 历史 KV Token 数量：32768。
- KV Latent 维度：512。
- NoPE Head Dim：128。

对于单个 Attention Head，比较 Key 升维相关的计算量。

| 对比项 | 计算量 |
|---|---:|
| 矩阵吸收前：对 32768 个历史 KV Token 升维 | 4.295 GFLOPs |
| 矩阵吸收后：只对当前 1 个 Query Token 变换 | 0.131 MFLOPs |
| 该部分投影计算量之比 | 32768 : 1 |

$$2\times32768\times512\times128$$

$$2\times1\times128\times512$$

*仅比较 Key 升维相关的计算量，假设未吸收路径需要重新展开全部历史 Key，不代表整个 Attention 的加速比。*

不过，矩阵吸收也会增加核心 Attention 的计算维度，例如 QK 的 NoPE 维度从 128 增加到 512。

因此，矩阵吸收本质上是一种**计算量、数据复用与访存开销之间的权衡**，在长序列、小 Query 数量的 Decode 场景中尤其有价值。

## 六、完整的 MLA 矩阵吸收计算流图

结合前面提到的 QK 576 / PV 512，可以得到以下计算流程。

```mermaid
flowchart TD
 X[Hidden States] --> Q[Q Projection] --> QR[Q NoPE + Q RoPE: 128 + 64] --> A[Key 矩阵吸收: Q NoPE 128 → 512] --> Q2["Q': 512 + 64 = 576"]
 X --> KV[KV 联合压缩] --> C[KV Latent + K RoPE: 512 + 64] --> K2["K': 512 + 64 = 576"]
 subgraph SFA[SFA 计算范围]
 S[QKᵀ: 576 维] --> P[Softmax → P] --> V[PV: 512 维]
 end
 Q2 --> S
 K2 --> S
 C -->|KV Latent| V
 V --> O[Value 升维 / 输出投影] --> Y[Attention Output]
 style A fill:#ffe4b5,color:#222
 style O fill:#ffe4b5,color:#222
```

*典型 MLA 矩阵吸收计算流图，省略 Indexer、Norm、量化等操作。*

现在就可以理解之前那句话了：

**SFA 按矩阵吸收 QK 576 / PV 512。**

- QK 的 576 维：矩阵吸收后的 512 维 NoPE + 64 维 RoPE。
- PV 的 512 维：直接对 KV Latent 进行加权求和。
- 矩阵吸收本身：Key 升维矩阵转移到 Q 侧，Value 升维矩阵转移到输出侧。

## 七、三种操作的区别总结

| 对比项 | QKV 融合 | KV 联合压缩 | 矩阵吸收 |
|---|---|---|---|
| 英文 | QKV Fusion | KV Joint Compression | Matrix Absorption |
| 所属层面 | 算子优化 | 模型结构 | 等价计算变换 |
| 是否拼接权重 | 通常是 | 不一定 | 不一定 |
| 是否改变计算顺序 | 基本不改变 | 改变模型表示方式 | 是 |
| 是否减少 KV Cache | 不直接减少 | 是 | 避免显式展开 |
| 是否减少 Kernel 数量 | 通常是 | 不一定 | 不一定 |
| 发生位置 | QKV Projection | KV Projection | Attention 前后 |
| 主要目的 | 减少算子执行开销 | 降低显存占用 | 降低展开和访存开销 |

**最关键的区别是：QKV 融合是将多个计算合并执行，KV 联合压缩是让 K 和 V 共享低秩表示，而矩阵吸收是改变权重矩阵参与计算的位置。**

上述维度采用典型 MLA 配置进行解释，具体模型是否采用融合投影、预吸收权重或者运行时矩阵吸收，需要结合实际模型代码和 SFA 算子实现确认。
