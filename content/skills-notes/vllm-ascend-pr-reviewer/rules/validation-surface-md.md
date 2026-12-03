+++
title = 'Validation Surface：测试到底覆盖了哪一块'
description = '用八维矩阵和五个状态词描述验证覆盖面，并拆解选择性 CI 带来的三个典型误判：CI 绿、有新测试、NPU 跑过。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

“有测试”不等于“这个结论被完整验证”。Validation Surface 用矩阵描述：测试覆盖了哪些路径、平台和负载，又留下哪些空白。

## 基本矩阵

| 维度 | 可能取值 |
| --- | --- |
| Test level | static / CPU mock UT / UT with real deps / NPU component / E2E / nightly |
| Semantics | accuracy / correctness / lifecycle / failure path |
| Hardware | A2 / A3 / A5 / 310P / multi-node |
| Version | vLLM main（已验证提交）/ releases/vX.Y.Z / `VLLM_VERSION` 覆盖 |
| Workload | prefill / decode / spec / PD / MoE / multimodal / embedding |
| Shape | small / boundary / long-context / large-batch / zero-size / empty batch |
| Parallel | TP / DP / PP / EP / PCP / DCP / multi-rank |
| Performance | mechanism / microbench / workload / serving |

## 五个状态词

| 状态 | 含义 |
| --- | --- |
| covered | 有对应测试且证据表明实际执行 |
| reported-pass | PR 或 CI 报告通过，但你没有独立复现 |
| blocked | 计划测试存在，但环境或依赖阻断 |
| not-run | 明确没有运行 |
| unknown | 材料无法判断，不能当成 covered |

## 门控陷阱：PR CI 不是全量回归

PR CI 是一条选择性测试管线：

1. 基于历史覆盖率与 AST 建立“测试 ↔ 源码行”映射，按 PR 改动行推荐测试（line → function → file 粒度回退）；
2. 按目录约定把推荐测试路由到不同 runner（`tests/ut/<module>/` → CPU，`tests/ut/<module>/a2/` → A2，`tests/e2e/pull_request/{one,two,four,eight}_card/` → A3，`_310p` → 310P）；
3. 依据 `ready-precise`（推荐子集）或 `main2main`（在已验证 main 与匹配 release tag 上跑全量）标签决定跑多少。

由此产生三个常见误判：

- **“CI 绿了所以影响面都被覆盖”**：推荐子集可能完全没选中目标测试。
- **“有新测试所以已验证”**：新测试若只跑在 CPU mock 层，不证明 NPU 行为。
- **“NPU 跑过所以版本无关”**：只在一个 pin 上跑过，另一条分支可能行为不同。

另外，`schedule_*.yaml` 前缀不代表有 cron 触发，部分工作流由外部自动化 `workflow_dispatch` 派发。NPU 夜间任务没出现在 PR 上，不等于不存在，也不等于已经跑过。

## Failure-path 优先

修复异步、capacity、fallback、zero-work、OOM、timeout、collective 参与的 PR，不能只看正常请求测试。

优先检查导致原 Bug 的触发条件是否被回归测试直接覆盖。对 hang 类问题，要专门问“有没有一个让流量降到 0 或进入稀疏窗口的用例”。

## 性能验证的四层

1. **Mechanism**：源码证明少一次 launch / copy / sync、缩小临时 tensor、减少图分段；这是机制事实，不是 timing。
2. **Microbenchmark**：单 kernel 或 op 的 isolated timing。
3. **Workload**：model step、prefill / decode iteration、具体模型请求。
4. **Serving**：TTFT、TPOT、ITL、throughput、并发。

不得从 Level 1 或 2 直接写成 Level 4 收益。不同层的 benchmark 可以同时成立而倍数完全不同。

## 复现信息最低要求

硬件型号、CANN / HDK、torch / torch_npu、vLLM 版本或提交、模型、并行参数、镜像 tag、命令、指标定义。

缺任何一项，把该项标为 unknown，而不是默认合理。

