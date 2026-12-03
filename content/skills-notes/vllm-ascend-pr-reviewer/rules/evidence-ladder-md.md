+++
title = 'Evidence Ladder：证据分级与性能四层'
description = '把源码、PR 自述、测量与推断分开，再把 CPU 静态检查、mock 单测、真 NPU 端到端拆成不同档，最后给性能证据分四层。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

## 先冻结证据

每个 PR 至少记录：repository、PR number、base 分支、merged_at、merge commit、changed files、关键 diff、相关 tests / benchmark、PR body 末尾的 `vLLM main` 提交。

实现解释默认锚定 merge commit，不用后续 main 悄悄替换。

## 四类主证据

| 类型 | 含义 | 文章怎么写 |
| --- | --- | --- |
| Source-confirmed | 目标 commit 的源码或测试直接证明 | 可作为实现事实，保留条件 |
| PR-confirmed | PR body、review、作者说明、release note fragment | 归因给 PR，不冒充代码直接证明 |
| Measured | CI、benchmark、Profiler、精度对比 | 必须标明来源、硬件、版本与覆盖面 |
| Inference / Transfer | 由前述证据推导的方法论 | 明确是工程推断，不写成源码事实 |

## 还要标“谁测的”

- **Author-reported**：作者在本地或实验环境跑出的结果。注意作者常在 PR body 里主动写明“未跑 NPU / 委托给 CI”，这类声明本身是高价值证据。
- **CI-observed**：可定位到 workflow 与 job 的运行结果；仍需检查测试是否真的执行。
- **Independent reproduction**：Reviewer 在固定版本与记录环境下独立复现。

不要把 Author-reported 写成 “we reproduced”。独立复现也不能自动泛化到其他 NPU 型号或 vLLM 版本。

## CPU mock 是独立的一档

vllm-ascend 的 `tests/ut` 全部可以在 CPU 上跑，设备相关函数需要 mock。这带来一个常见混淆：

| 层次 | 能证明什么 | 不能证明什么 |
| --- | --- | --- |
| 静态检查（ruff / py_compile / git diff --check） | 可读、可导入 | 任何运行时行为 |
| CPU + 全 mock UT | 控制流、参数拼装、异常路径 | 设备语义、真实 kernel、HCCL |
| CPU + 部分真实依赖（真 NumPy、真 Pydantic） | 配置解析、数据编排 | 设备语义 |
| 真实 NPU 端到端 | 设备行为、精度、性能 | 其他型号、其他版本 |

在 Validation Surface 里必须把这几层分开记，不能一句“测试通过”覆盖。

## 性能证据还要标“测到哪一层”

| Level | 证据 | 能证明什么 |
| --- | --- | --- |
| A | Mechanism | 少一次 launch / copy / sync、缩小临时 tensor、改变图分段；不等于已加速 |
| B | Microbenchmark | 单个 kernel 或 op 的 isolated timing |
| C | Workload | model step / prefill / decode / request 在指定负载下的收益 |
| D | Serving | TTFT / TPOT / ITL / throughput / latency / concurrency |

不得用 Level C 的“ITL −1.5 ms”写成 serving 收益翻倍。如果只有 Mechanism，就写“源码上减少了某次同步或某段被融合的区域”，不要发明 timing。

## 冲突处理

对于实现行为：目标 merge commit 的可达源码 > 对应 tests > PR body 或 review > docs / issues > 第三方解释。

PR 动机和设计意图不能只凭代码猜；作者说明与代码冲突时分别写清。

## Benchmark 规则

- 不只抄提升百分比；记录 baseline 与 candidate、NPU 型号、CANN / HDK、torch_npu、vLLM 版本、模型、并行配置、输入输出长度、并发和指标。
- 单机型、单特性的阈值不泛化成全平台规则。
- 历史 revision 或另一分支的 benchmark 标成 historical evidence；final revision 未重跑就不能写成 final measured result。
- 没有 benchmark 时明确“未测”，不要用理论收益补成实测。

## 跨平台与跨版本规则

A2 / A3 / A5 / 310P 分支必须分别核验；`_310p/` 与主路径的条件分支要单独看。

CUDA / ROCm 的上游 benchmark 也不能直接证明 Ascend 收益。`main` 与 `releases/vX.Y.Z` 对应不同 vLLM 版本，结论要标明在哪条线上成立。

