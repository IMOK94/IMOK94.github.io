+++
title = 'HY4-Flash 适配 KV 池化实录：命中率同为 96%，首字为什么慢了近一秒？'
date = '2026-12-24T15:36:00+08:00'
description = '从 vLLM-Ascend PR #28083 的两处 Attention 调用入手，复盘一次长前缀压测。沿着缓存注册、跨卡恢复和请求排队，找出逐层传输中最容易漏看的几笔时间。'
draft = false
tags = ['推理实践', '踩坑实录']

[params]
  topic = 'AI Infra 推理'
  readingOrder = 21
+++

[上次讲 PD 分离与 KV Cache 池化](/posts/pd-vs-kv-cache-pool/)时，我举过一个读小说的例子。读者上传同一本小说，连续问了八个问题。第一次处理小说的那张卡已经算好了前缀，换一张卡回答，能不能接着用？

能。可我在一次四卡 Prefill 测试中碰到了一个更麻烦的问题。每条请求输入 133,120 个 token，两组都命中 127,808 个，命中率都是 96.01%。关池时平均等 2,863 ms 收到首个 token，开池后等了 3,802 ms。**同样只剩 5,312 个 token 要算，多出来的 939 ms 花在哪儿了？**

后来我发现，命中计数里少了两个关键信息。命中的页现在放在哪儿？第一条请求把页搬回来以后，同卡的第二条请求还要不要再搬一遍？

2026 年 12 月 24 日，vLLM-Ascend 合入了 [PR #28083](https://github.com/vllm-project/vllm-ascend/pull/28083)，为 HY4-Flash 接上了 AscendStoreConnector 的逐层前缀复用。先看社区怎样接入，再回头查这 939 ms。文中的源码固定在[合入提交 b3a2f493](https://github.com/vllm-project/vllm-ascend/commit/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085)。开头的数字来自我在 HY4.1 Flash 分支上的独立实验，两边用的代码和压测方法不同。

## 一、模型只需要告诉缓存池两个时刻

一次请求里，Prefill 算出 KV，Decode 从 Prefill 拉取 KV，继续生成。这是同一次请求的交接。下一次请求换到另一张卡，想复用之前算过的小说前缀，才用到这里讨论的外部缓存池。两条路径可以同时存在，分别由 MooncakeConnectorV2 和 AscendStoreConnector 负责。

旧版 HY4-Flash 在两个模型入口都限制了 KV 传输方式，只允许 MooncakeConnectorV2 的整请求 Pull。PR 第一版给这个限制加了例外，还要遍历 MultiConnector 的子配置。[第三次提交](https://github.com/vllm-project/vllm-ascend/commit/9b78e4af6eaabc0e7c8167634c9eb3c4fadcc606)把这段判断整个删掉了。连接器怎么组合，留给传输框架判断。模型仍然负责自己支持的图模式和推测解码方式。

真正影响前向执行的是 [Attention 的 _forward_paged 方法](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/models/hy_v4_flash/attention.py#L1341-L1373)。省略参数和元数据检查后，调用顺序如下。

```python
wait_for_kv_layer_from_connector(
    self.layer_name
)
output = FlashAttentionImpl.forward_paged(...)
maybe_save_kv_layer_to_connector(
    self.layer_name, [self.kv_cache]
)
return output
```

第一处调用放在分页 Attention 读取历史页之前。只有本层需要的页就绪，才能让新问题的 Query 去读小说前缀。第二处放在本层更新完缓存之后，此时连接器才可以把更新后的页交给保存流程。缺少当前层元数据时，原函数会提前返回。

![当前层先等历史页就绪，再做分页 Attention，最后通知连接器保存更新后的缓存](/images/hy4-flash-kv-pooling/layer-order.svg)

*图 1　以一个 Attention 层为例。保存通知只表示本层已完成更新，后台传输可能还在进行。*

这里容易忽略的是方括号里的 `self.kv_cache`。HY4 把 Attention 的 KV、IndexPool 和位置状态装在同一个张量里。下一次接着读小说，除了恢复历史内容，还要恢复选取历史位置所需的状态。模型把这个张量作为一个整体交给接口，沿用已有布局。把张量放进 Python 列表本身不会复制整份缓存。

[单元测试](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/tests/ut/models/test_hy_v4_flash_layer_metadata.py#L38-L60)用了一个很小的例子验证顺序。加载时把第一个数写成 3，计算时读它、加 1，写入第二个位置。最后要求保存端看到 `[3, 4]`，输出为 `[4]`。先算后加载，第二个数就不对。先保存后更新，保存端就看不到 4。这条测试验证了调用顺序，真实缓存页能否跨卡完整恢复还要上机检查。

## 二、开了逐层传输，究竟谁在搬数据？

在[通用 Attention 接口](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/attention/utils.py#L726-L762)里，如果没有可用的 KV 传输组或当前批次没有连接器元数据，函数会提前返回。因此，看到代码里每层调用 Wait，不能据此推算每层都发生了阻塞。Review 里有人建议[缓存开关以减少 CPU 调用](https://github.com/vllm-project/vllm-ascend/pull/28083#discussion_r5040698125)。合入版保留了通用调用，PR 没有单独测这部分开销。

有任务时，[原生逐层 Worker](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1930-L2017)会提交已经具备条件的加载任务，并按需等待当前层的完成事件。后面几层的数据如果能提前搬，就有机会和当前层计算重叠。预取窗口开得再大，首个需要读取的层依然可能要等，后面的层也可能因为任务尚未提交而等。

我最早的判断偏差，就出在没先核对到底创建了哪个 Worker。看一下[创建 Scheduler 和 Worker 的代码](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L74-L97)，两个分支的判断有先后顺序。

| Store 的额外配置 | 实际创建的 Worker |
|---|---|
| 省略 `store_tp_size`，开启逐层传输 | `LayerwiseKVPoolWorker` |
| 设置 `store_tp_size=1` | `KVPoolWorker`，进入共享对象路径 |

数字 1 很容易被看成“单卡，保持默认”。但这里检查的是**配置里有没有这个键**。共享对象路径也能逐层搬运，只是由另一套传输逻辑负责，调度器仍按块管理对象。想知道逐层预取有没有执行，得先找到真正负责搬运的对象。

我后来把接入缩到只保留模型层的 Wait、Save 和入口限制调整。在当时的实验分支上，保留 `store_tp_size=1`，四个 Prefill 实例注册缓存时都卡在 MLA 视图校验，代码要求互不重叠的 `(page, token, 1, content)` 视图。去掉这个键后，四个实例都启动了。后续压测中断，所以我只能确认绕过了这处注册错误，还没有原生路径完整的性能和精度结果。

## 三、单测通过了，为什么服务还是起不来？

合入前的两条人工 Review 都值得在部署时再看一遍。

### 图模式会在启动时改变

[HY4 部署教程](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/docs/source/tutorials/models/HY4-Flash.md#L158-L180)的单机和 Decode 示例用的是 `mode=0` 和 `FULL_DECODE_ONLY`。我把逐层 Store 加到 Decode 上，启动日志里先出现图模式被改写的警告，随后才报编译模式不匹配。只盯着最后一行，很容易以为改一下编译参数就够了。

[AscendStoreConnector](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/ascend_store_connector.py#L182-L188) 在开启逐层传输时要求分段图。[配套 vLLM 的配置处理](https://github.com/vllm-project/vllm/blob/1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2/vllm/config/vllm.py#L2301-L2335)会把含完整图的模式改成 `PIECEWISE`。常规编译路径下，[Ascend 平台](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/platform.py#L1719-L1730)要求分段图使用对应的编译模式。即便越过这一关，[HY4 模型自身](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/vllm_ascend/models/hy_v4_flash/native_model.py#L114-L118)仍只接受 `NONE` 或 `FULL_DECODE_ONLY`。

因此我会先在启用逐层 Store 的实例上用下面的参数验证读写。这是[评审建议](https://github.com/vllm-project/vllm-ascend/pull/28083#discussion_r5040805871)中的兼容起点。

```bash
--enforce-eager \
--compilation-config '{
  "mode": 0,
  "cudagraph_mode": "NONE"
}'
```

如果只在 Prefill 侧复用外部前缀，可以先让 Decode 保留原来的图配置。若 Decode 也要逐层写回，就要单独验证图回放时保存动作是否真正发生。

### 父连接器的角色不会自动传给子连接器

[另一条 Review](https://github.com/vllm-project/vllm-ascend/pull/28083#discussion_r5040805875)指出，测试只给 MultiConnector 写了 `kv_role`。[合入后的用例](https://github.com/vllm-project/vllm-ascend/blob/b3a2f4938c6d2d7ba797b75f5dcd0fca7c66a085/tests/ut/models/test_hy_v4_flash_quantization.py#L110-L122)调用模型校验就结束了。真正初始化时，[构造子配置的方法](https://github.com/vllm-project/vllm/blob/1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L306-L321)默认从父级带入的是 `engine_id`，而[配置校验](https://github.com/vllm-project/vllm/blob/1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2/vllm/config/kv_transfer.py#L143-L153)要求指定了连接器就要有角色。

例如，Prefill 向 Decode 提供 KV，同时需要读写外部池，可以给 Mooncake 子项显式写 `kv_producer`，给 Store 子项写 `kv_both`。实际角色取决于各自的读写职责。检查这类组合时，我会把两个子配置都构造出来，再发一次跨实例请求，核对是谁读了哪批页。

## 四、追查多出来的 939 ms

回到开头的实验。单机 8 张 Ascend 950DT，4 张做 Prefill，4 张做 Decode，每侧 TP1、DP4。为了单独看 Prefill，我向每张 P 卡同时发 8 条请求，共 32 条，每条只生成一个 token。关池组在目标卡预热，开池组在相邻卡预热，刻意把跨卡恢复的代价算进去。

| 单次正式波次的均值 | 关池 | 开池 | 增量 |
|---|---:|---:|---:|
| 客户端首字延迟 | 2,863 ms | 3,802 ms | 939 ms |
| 服务端排队 | 1,241 ms | 1,831 ms | 590 ms |
| 服务端 Prefill | 1,257 ms | 1,553 ms | 296 ms |

排队一项就多了 590 ms，约占首字增量的 63%。客户端和服务端的计时边界不同，剩余差值不能直接记到网络或某个算子上。

为什么一条请求等缓存，其他请求也跟着变慢？每条请求还有 5,312 个 token 需要计算，每步调度预算只有 4,096。客户端同时发了 8 条，服务端各卡实际运行中的请求峰值只有 2 条。排在前面的请求晚进入计算，后面几条也要等。单独优化一段内存复制，很难从复制耗时直接推算整波首字能快多少。

### 第一个坑，预取开了，却没有预取

早期一次实验里，四张卡都因缓冲区重叠自动关闭预取。当时我还同时改了读取合并、并行查找和增量回写。首字变慢以后，单看总时间，说不清哪个开关有用。

后来我在共享对象路径上分段计时。每卡两次跨卡恢复，在后续诊断中，扩大预取窗口并调整键构造等逻辑后，每卡累计等层加载的时间从 212～291 ms 降到约 52～63 ms，准备加载仍花了 171～187 ms。后台复制与前台等待有重叠，两段时间不能直接相加。接下来更值得查的是，为什么每卡要准备两次？

### 第二个坑，同一份前缀搬了两遍

一次恢复涉及 4,034 个对象。四张卡各恢复两次，日志里能对上 8 次请求级 GET。检查滑窗缓存时发现，首次从外部恢复的前缀边界没有按预期保留下来。后续请求想在本地复用，框架还要确认各个缓存组在同一边界都有可用页。

我第一次加保留提示时，用了 `scheduler.use_layerwise` 作条件。前面提到，共享对象路径的调度器按块工作。这个条件一直不成立，连续三轮还是每轮 8 次 GET。

改为识别共享对象路径，并核对滑窗、完整页及保留条件后，首次恢复的边界可以交给框架继续校验。下一轮，四张卡各从共享池恢复一次，其余请求在本地命中。

![两轮各 32 条请求，外部恢复从 8 条减至 4 条，本地复用从 24 条增至 28 条](/images/hy4-flash-kv-pooling/cache-source.svg)

*图 2　每格代表一条正式请求，按命中来源分组。两轮每条都命中 127,808 个 token，变化的是从哪里取回它们。*

### 第三个坑，少搬一半，延迟仍然超线

减少重复恢复后，三轮平均首字仍比关池高 19.52%。再看各卡时间戳，某轮三张卡在约 161～164 ms 发起查找，另一张到 438 ms 才发起。较慢的卡到 746 ms 才开始加载，其他卡约在 246 ms 就开始了。只看四卡平均带宽，会漏掉这半秒的错位。

实验分支随后把长前缀的租约和元数据请求分批并行，并在生产端空闲时提前发起首次查询。两项一起改，双端 Eager 对照的三轮平均首字从关池的 2,763 ms 到开池的 3,007 ms，增幅 8.82%。其中第二轮仍高出 13.68%。这组数据只能说明组合改动后的表现。

## 五、怎样读社区的 0.29% 和我的 6.20%

[社区 PR 的 AISBench 记录](https://github.com/vllm-project/vllm-ascend/pull/28083)采用单机 4P4D，以 3 QPS 发送，峰值并发 32。输入 133,120 个 token，输出 600 个，两组各完成 320 条，前缀命中率均为 96.01%。

| 稳态指标 | HBM，1 个共享前缀 | MemCache，320 个不同前缀 |
|---|---:|---:|
| 稳态样本数 | 282 | 263 |
| 平均 TTFT | 2,086.5 ms | 2,092.5 ms |
| 平均 TPOT | 8.2 ms | 7.2 ms |
| 输出吞吐（token/s） | 1,702.74 | 1,699.81 |

在这组负载下，外部池容纳了更多不同的前缀，首字只增加 6 ms，吞吐下降约 0.17%。这个结果有两个边界。SSD 在预热期填充 DRAM，计时期间从 DRAM 读。两组测试使用同一个构建，时间早于删除连接器限制的提交。前缀分布也变了，因此无法单独算出逐层预取的收益。

我的另一组对照把 Decode 切回完整解码图，开启五步 DFly。Prefill 仍用 Eager。P、D 分开压测，P 统计三波共 96 条，D 统计一波 32 条，每条输出 1,024 个 token。

| 客户端均值（ms） | 关池 | 开池 | 变化 |
|---|---:|---:|---:|
| P 首字延迟 | 2,835.81 | 3,011.57 | +6.20% |
| D 每个输出 token 耗时 | 8.069 | 7.889 | −2.22% |
| D 流式事件间隔 | 35.478 | 35.038 | −1.24% |

D 端 32 条请求都从 P 拉取 KV。实验分支等图回放结束后，再按 42 个物理层分组写回，合计 480 次增量 PUT。这个做法允许后台复制与后续步骤重叠，和在同一次图回放中逐层发出保存通知有区别。DFly 一次还可能返回多个 token，所以表里单独列了流式事件间隔。

三项均值都在当时约定的 10% 以内，但 P 第三波增幅为 10.0073%，略微超线。完整精度对照也没有跑完。这些结果来自实验分支，**图后写回、前缀边界保留和并行租约查询都不属于 #28083 的合入内容**。把 6.20% 和社区的 0.29% 相减，也算不出两个实现的性能差距。

## 六、如果再做一次，我会先跑哪几条请求？

我会把同一本小说放到卡 A，先记下冷算的输出，再让卡 B 连续回答两个问题。

1. **第一次到 B，查外部恢复。** 先确认 B 上没有这份本地前缀，再按请求 ID 核对外部读取和恢复长度。挑一个已知逻辑页，比对保存前与恢复后的 KV、索引和位置数据。
2. **第二次到 B，查本地复用。** 换掉问题，保留相同前缀。若总命中率没变，外部 GET 却又发生一次，先查完整页边界和滑窗状态。
3. **最后把并发拉到每卡 8 路。** 同时记录各卡首次查找、首层就绪、进入计算和首 token 返回的时间。哪张卡晚了一步，哪批请求跟着排队，就能顺着时间戳往回找。

这次我把原生逐层路径的对照留得太晚。先跑完上面几条请求，就能早点分清哪些改动是 HY4 接入池化必需的，哪些只为特定共享布局服务。现在再看到 96% 的命中率，我会先翻第二条请求的日志，看看那本小说到底搬了几遍。
