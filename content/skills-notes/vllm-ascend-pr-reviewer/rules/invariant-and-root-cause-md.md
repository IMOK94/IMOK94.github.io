+++
title = 'Invariant 与 Root Cause'
description = '把根因拆成症状、直接原因、根因与不变量四层，并列出 vllm-ascend 特有的十二个不变量家族。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

不要把“出错的那一行”自动当成 Root Cause。PR 精读至少区分四层：

1. **Symptom**：用户、CI、Profiler 或看门狗看到了什么；
2. **Proximal cause**：直接导致异常的判断、状态或数据；
3. **Root cause**：为什么系统允许这条错误路径出现；
4. **Invariant**：系统本应始终保持、但被破坏的规则。

在 vllm-ascend 里，第四层经常不在本仓库：它可能是 vLLM 上游的一个契约，插件作为下游适配方违反了它。

## vllm-ascend 常见 invariant 家族

| 家族 | 典型问题 |
| --- | --- |
| Upstream Contract | 被 monkey-patch 的上游符号语义、签名、返回类型是否仍与本插件假设一致 |
| Version Consistency | 同一份代码在 `VLLM_VERSION` 不同取值下是否自洽；是否同时支持 main 与 releases |
| Patch Lifecycle | patch 是否只在正确进程生效、导入顺序是否确定、是否带 `Related PR` 与 `Future Plan` |
| Collective Participation | 每个 rank 是否用同样的条件判断是否进入 HCCL collective |
| Graph Contract | capture 期与 replay 期的指针、shape、padding、bucket 是否共享同一契约 |
| Capacity / Layout | block size、page 对齐、stride、`layer_stride`、kernel block 与 manager block 是否同粒度 |
| Dtype / Precision | int32 vs int64、fp8 / mxfp8 scale 布局、bf16 累加顺序是否跨环节一致 |
| Ownership / Lifetime | 谁拥有 host buffer、pinned 内存、复用 slot、tensor view |
| Process Model | Main / EngineCore / Worker 三进程各自的 patch 点是否覆盖 |
| Terminal State | zero-work、空 batch、空 slot、超时是否也能推进或安全返回 |
| Platform Division | A2 / A3 / A5 / 310P、`_310p/` 分支与主路径的条件是否互斥且完备 |
| Observability | metric、日志、`set_metrics_level` 等观测路径是否与真实执行一致 |

## 找 invariant 的提问

- 这个 patch 假设上游符号保持什么语义？上游哪个 PR 改了它？
- 如果只修这个 if，其他调用点（包括 `__globals__` 里按名字捕获的引用）会不会再次出错？
- 各 rank 用来判断“是否参与 collective”的条件，是否来自同一个被 reduction 过的值？
- capture 时绑的指针，在 replay 时 lifecycle 还对吗？
- 哪个 buffer 或 tensor 的容量、生命周期、owner 被默认错了？
- 这个特性只在 A3 成立，还是 A2 / A5 / 310P 也走了同一条路径？
- 这个值是“配置里的值”还是“运行时派生值”？两者是否已经漂移？

好的 invariant 比具体数字更稳定。例如“DP32 TP1 死锁”只是实例；而“所有 rank 必须用同一个 group 内一致的条件决定是否进入 collective”才是可迁移的 invariant。

