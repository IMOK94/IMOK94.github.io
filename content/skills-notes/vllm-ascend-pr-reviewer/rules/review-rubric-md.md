+++
title = '审稿 Rubric：100 分怎么打'
description = '十个维度与九条 block rule，用来判断一篇 PR 精读是否已经具备公开发布的证据强度。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

总分 100，只用于编辑与研究判断。vllm-ascend 版把“上游契约 / 版本”与“Patch 生命周期”作为独立维度，而不是并入泛化的“技术准确性”。

| 维度 | 分值 | 核心验收 |
| --- | ---: | --- |
| 技术准确性（含 NPU 路径） | 18 | 核心实现、条件、公式、设备路径无关键错误 |
| 上游契约与版本冻结 | 15 | 正确引用被 patch 或依赖的上游符号；固定 merge commit、分支、vLLM pin；未串版本 |
| Patch 生命周期 | 10 | 生效进程、导入顺序、`Related PR` 与 `Future Plan` 被说清 |
| Root Cause / Invariant | 15 | 不停在 symptom；Failure Path 能支撑稳定 invariant |
| Fix / Why This Fix | 10 | 按设计意图解释，并比较合理替代方案，含“为何不在上游修” |
| Scope / Impact / Boundary | 10 | Trigger、Affected Version / Hardware、Blast Radius 与 Does not imply 清楚 |
| 教学与认知负担 | 8 | 最小背景、例子和术语引入适合目标读者 |
| 阅读体验 | 8 | 5～7 大章，连续叙事，无明显重复或碎片化 |
| 图解 | 4 | 图回答真实工程问题，图文语义一致 |
| Validation / Transfer | 2 | 分层暴露未测 surface，并给出可复用 Review Questions 或 Rule |

## Blocking rules

- 存在关键源码错误、主调用路径不成立、设备路径写反（把 CUDA 当 NPU 或反过来）：公开发布就绪分不得进入 90+。
- 混用版本、用 current main 冒充 merge commit、或让 follow-up 能力倒灌到旧 PR：不得进入 90+。
- 把 `main` 的结论写成 `releases/vX.Y.Z` 的结论（或反过来），且未标明：不得进入 90+。
- 把 Inference / Transfer 写成 Source-confirmed：不得进入 95+。
- 把 mechanism 或 microbenchmark 收益写成 serving 收益：不得进入 95+。
- 把 CPU mock UT 通过写成“NPU 已验证”：视为证据错误，不得进入 90+。
- 把 CI green 但目标测试实际未被选中（选择性测试）写成“已验证”：视为证据错误。
- 忽略 revert 链，把回退行为当成新设计：不得进入 90+。
- 标题承诺的核心问题没有被回答或没有证据：不得进入 90+。

## 95+ 与标杆稿

95+ 应同时满足：核心事实可追溯、invariant 清楚、Why plugin-side 有深度、Impact 具体到型号与拓扑、Validation Surface 暴露空白、版本边界准确、阅读顺畅，并至少给出一组能用于陌生 vllm-ascend patch 的 Review Questions。

高分不靠多加章节实现，而是要求几乎没有实质性技术或证据缺口，且表达足够精炼。自评分不是用户测试，也不是客观质量证明。

