+++
title = 'PR 选题：什么值得精读'
description = '用七维评分和一张快速判读表，从 vllm-ascend 的 PR 里挑出能提炼 invariant、又拿得出证据的那几条。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

PR 精读不是 changelog。优先选择能暴露真实系统机制、并能把 patch 提炼成可迁移知识的改动。

## 选题评分

| 维度 | 权重 | 核心问题 |
| --- | ---: | --- |
| 问题清晰度 | 15 | Expected vs Actual 能否被明确描述？ |
| Invariant 价值 | 20 | 能否指出一条被破坏的系统不变量？ |
| 可迁移知识 | 20 | 能否形成其他模块也能用的 Bug Pattern / Review Rule？ |
| Diff 可读性 | 10 | 关键修改能否在有限文件和上下文内还原？ |
| 证据质量 | 15 | 是否有 tests、benchmark、Profiler、review 或明确源码证据？ |
| 系统代表性 | 15 | 是否触及 Platform、Patch、Attention、MoE/EPLB、KV、Graph、Distributed 等核心机制？ |
| 与已有内容互补 | 5 | 是否能补充已有专题，而不是重复整套教程？ |

建议：70 分以上适合正式精读；55～69 分做短笔记或候选池；低于 55 分跳过。分数只用于筛选，不代表 PR 工程质量。

## vllm-ascend 优先 PR

- 修复上游符号契约漂移的 patch——上游改了签名或语义，插件侧跟进；
- 修复 HCCL collective 参与不对等——hang、watchdog、DP 同步拖死；
- ACL graph capture / replay 契约修复——指针、shape、padding、bucket；
- KV cache 的 block size / layout / page 对齐，尤其 310P 与 Mamba / Hybrid attention；
- MoE / EPLB 的冗余专家、负载统计、权重加载一致性；
- 量化路径的 dtype、scale 布局、NaN 与精度边界；
- revert / re-land 成对出现的 PR——双向都能学到东西；
- 带 Future Plan 的 patch 被删除的那一次——说明上游终于提供了扩展点。

## 通常不优先

纯 rename、formatting、机械依赖升级、镜像 tag 更新、无行为差异的模型名单更新。CI PR 只有在 predicate、选择性测试、false positive / negative 具有迁移价值时才值得精读。

## 难度标签

- ★☆☆☆☆：1～2 个概念、失败路径短，如一个 scope_begin / end 漏配对。
- ★★☆☆☆：需要理解一个子系统，如 UVA buffer、block table dtype、ascend_config 校验。
- ★★★☆☆：涉及状态机、HCCL group 参与、KV 生命周期或 patch 生效顺序。
- ★★★★☆：跨主进程 / EngineCore / Worker、ACL graph、Mamba hybrid、EPLB + PD。
- ★★★★★：需要同时核对多个 vLLM 版本、多个 NPU 型号和 Profiler 才能下结论。

## 快速判读表

| 信号 | 含义 | 是否值得精读 |
| --- | --- | --- |
| PR 标题带 `[Revert]` | 某次改动破坏了不变量 | 是，且应成对读原 PR |
| 只改 `vllm_ascend/patch/` 且带 Future Plan | 上游契约缺口 | 是，重点看为何上游不给扩展点 |
| 只改 `.github/workflows/` | CI 行为 | 仅在 gate 或选中逻辑有迁移价值时 |
| 只改 `release_notes/fragments/` | 发布说明 | 否 |
| 同时改 `_310p/` 与主路径 | 硬件能力分叉 | 是，重点看分叉边界 |
| PR body 只有一行英文描述 | 证据薄弱 | 先降级为候选池 |

