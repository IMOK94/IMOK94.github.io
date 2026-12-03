+++
title = '正式 PR 精读文章结构'
description = '六章骨架、按类型选图的对照表，以及四种最常见的结构错误。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

默认 6 个大章节；短 PR 可合并，复杂 PR 原则上不超过 7 个大章。

## 开头

轻量元信息卡：PR、base 分支、merge commit、PR 模板里的 `vLLM main` 提交、改动规模、难度、类型、核心知识、为什么值得读、适用边界。

紧接“30 秒结论”，回答三件事：改了行为还是观察？问题根因是什么？最关键的可迁移知识是什么？

## 六章

1. **问题**：Expected vs Actual；影响是什么（先标定进程与硬件）；为什么值得关心。
2. **最小背景**：只讲读懂 diff 所需的上游契约与插件机制；完整概念链接专题，不复述整套 vllm-ascend 教程。
3. **根因**：画修改前失败路径；提炼 invariant；必要时补 History Chain（引入 PR、上游 PR、revert）。
4. **修复**：按设计动作拆 diff；重点解释 Why this fix、Why plugin-side，以及 `Future Plan` 指向哪里。
5. **验证与边界**：Evidence Ladder；CPU mock 与真 NPU 分层；Applies to / Does not imply。
6. **迁移**：直接知识 → 通用 Bug Pattern → Review Questions → Code Review Rule → 后续阅读。

## 按类型选图

| 类型 | 推荐图 |
| --- | --- |
| Correctness | Before / After 数据流 |
| Performance | Timeline，并标出属于 A / B / C / D 哪层 |
| Memory / Capacity | 生命周期或内存账本 |
| Distributed / HCCL | 各 rank 决策树加 group 拓扑 |
| Patch lifecycle | Main / EngineCore / Worker 三进程图 |
| Graph | Capture vs Replay |
| Kernel / Op | shape 阈值表或 fallback 决策 |

至少有一张真正解释 Bug 所在位置的工程图，但不机械追求图数。

## 阅读体验

- 不按 diff 行号逐段翻译；先讲设计意图。
- 不把已有专题重新复制一遍；最小背景够用就停。
- 关键源码链接固定到 merge commit，而不是 main 分支。
- 上游 PR 链接到上游仓库，不混入本仓库编号。
- 文章能脱离聊天独立阅读，不出现私人工作环境或“我们之前聊过”。
- 不用章节数量、代码块数量或字数代替质量。

## 四种最常见的结构错误

- 把“为什么 patch”写成一句“因为上游不支持”，没给上游 PR 或扩展点缺口的具体位置。
- 把 release 分支 revert 的结论直接写成主线设计意图。
- 验证章节只写“CI 通过”，没有区分 mock 层与 NPU 层。
- 性能章节只有一个百分比，没有硬件、版本、指标定义。

