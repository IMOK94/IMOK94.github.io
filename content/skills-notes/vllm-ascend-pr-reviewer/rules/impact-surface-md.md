+++
title = 'Impact Surface：影响面怎么量化'
description = '用七个维度把“会出问题”拆成触发条件、症状、影响型号与拓扑、爆炸半径和可恢复性，并先标定出问题的是哪个进程。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

Root Cause 回答“为什么错”，Impact Surface 回答“这个错误在什么条件下以什么方式伤害系统”。不要只写一句“会 OOM / 会变慢 / 会报错”。

## 七个问题

| 维度 | 要回答的问题 |
| --- | --- |
| Trigger | 什么输入、配置、拓扑、时序或资源状态会触发？ |
| Symptom | 用户、日志、CI、Profiler、看门狗看到什么？ |
| Affected Version | 哪些 vllm-ascend 分支或版本、哪些 vLLM 版本受影响？ |
| Affected Hardware | A2 / A3 / A5 / 310P 哪些型号、单机还是多机？ |
| Affected Config | 哪些并行模式（TP / DP / PP / EP / PCP / DCP）、PD 角色、量化、spec decode 组合？ |
| Blast Radius | 单 tensor、单请求、单 worker、整个 DP 组、整集群（P / D 互拖）？ |
| Recovery / Persistence | 自恢复、重试可恢复、必须重启，还是会长期累积？ |

## 写作规则

- Impact 必须与已知证据一致；没有生产事故数据时不要编造严重性。
- “可能影响”与“已复现影响”分开写。
- 资源类问题区分 peak、retained、leaked、pinned、fragmented。
- 正确性类问题区分 silent wrong result、显式 error、仅 observability 错。
- 性能类问题区分局部 op、step、request、serving 四层。
- 拓扑类问题必须写清是“所有 rank 同时死”还是“只有一个 rank 卡住”，这决定它是 hang 还是慢。

## 先问“哪个进程”

V1 引擎有 Main、EngineCore、Worker 三类进程。同一个 Bug 在不同进程里的可观测症状完全不同：

| 进程 | 典型症状 |
| --- | --- |
| Main | 启动报错、参数校验失败、HTTP 路由行为异常 |
| EngineCore | 调度行为异常、状态机卡住、指标上报不一致 |
| Worker | kernel 报错、HCCL hang、显存增长、精度偏差 |

写 Impact 时先标定进程，再写症状，读者才知道该往哪看。

## 示例：EPLB collective 参与

Trigger：decode DP32 TP1 加 `--enable-eplb`，流量被清空后进入稀疏窗口。

Symptom：前若干轮 rearrangement 正常，随后 rank 0 打印“skips rearrangement”，约 570 秒后全部 32 个 decode rank 被 HCCL watchdog 杀掉，prefill 节点被 DP gloo 同步拖死。

Blast Radius 不是“性能下降”，而是整个 decode 组同时失去服务能力，并扩散到 prefill 侧。用词应是 symmetric deadlock，而不是 slow rearrange。

## 示例：单 op 性能

Trigger：A5 上同时开启 SuperKernel 与多流 overlap。

Symptom：ITL 少 1.5 ms。

Blast Radius 是一个 decode step 的调度区域，不是吞吐翻倍。必须标为“单机型、单特性组合、ITL 指标”，不能外推成端到端收益。

