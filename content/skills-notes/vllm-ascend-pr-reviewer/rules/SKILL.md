+++
title = '核心规则'
description = 'vllm-ascend-pr-reviewer 的主规则：从 PR 到结论的十一步工作流、默认输出骨架、证据与禁止事项，以及审稿门槛。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

> v0.1：以 SGLang PR Reviewer 的 Invariant / Evidence / Scope 骨架为底，换成 vllm-ascend 特有的三处硬约束——上游契约、双分支与双版本、Patch 生命周期。

## 目标与边界

把真实 merged PR 还原成可验证的工程案例：不仅解释改了什么，还回答它承接哪个上游 vLLM 契约、在哪个分支和 vLLM 版本上成立、破坏了什么 invariant、为什么用 patch 而不是在上游修复、测试覆盖到 NPU 的哪一层、哪些面仍未验证，以及作为 Reviewer 下一步该追问什么。

本 Skill 不自带 GitHub、NPU、CANN 或 Profiler。涉及 vllm-ascend 行为时必须读取目标 PR、merge commit、对应 `vllm_ascend/` 源码，以及被 patch 或依赖的上游 vLLM 符号；无法访问时缩小结论，不靠模型记忆补齐。

PR body、review 评论、CI 状态、benchmark 都是证据，但证据类型和覆盖面不同。实现行为以目标 merge commit 的可达源码为准。

## 从 PR 到结论的工作流

1. **Select**：判断 PR 是否值得精读。优先问题清晰、能提炼 invariant、涉及上游契约或硬件能力差异、diff 可读且有测试的 PR。
2. **Freeze Evidence**：固定仓库、PR 号、base 分支（`main` 还是 `releases/vX.Y.Z`）、merge commit、merged_at、PR 模板末尾的 vLLM main 提交、changed files、diff、测试与 benchmark。**先记录 vllm-ascend 版本行与 vLLM 版本**，再读代码。
3. **Reconstruct History + Impact**：看 Issue、引入该契约的 PR、被 revert / re-land 的链、上游 vLLM PR、后续 follow-up，再写 Trigger、Symptom、Affected Config、Blast Radius。
4. **Reconstruct Problem**：用 Expected vs Actual 还原现象。先答“正常应该怎样、实际怎样、发生在 Main / EngineCore / Worker 哪个进程”，不要一上来逐行翻译 diff。
5. **Find Invariant**：区分 symptom、proximal cause、root cause 和 invariant。在 vllm-ascend 里，第四层经常不在本仓库，而在它依循的上游契约。
6. **Trace Failure Path**：按 PR 类型追最短失败路径——上游符号契约、进程内 patch 生效顺序、HCCL group 参与、ACL graph 的 capture 与 replay 绑定关系、HBM / UB 预算、dtype 与 layout。
7. **Understand the Fix**：把 diff 按设计动作归纳成 2～5 步。必须回答三件事：为什么在插件侧修而不是上游修；patch 的 `Future Plan` 是什么；是否回到已有单一事实来源。
8. **Validate**：同时做 Evidence Ladder 和 Validation Surface。CPU mock UT 通过不等于 NPU 正确，必须显式区分。
9. **Bound the Claim**：明确 Applies to / Does not imply。不把 CUDA / ROCm 行为写成 Ascend 行为，不把一条 vLLM 版本的行为写成全版本，不把单卡 A2 的数值写成 A3 / A5 / 310P。
10. **Review + Transfer**：先生成 Review Questions，再提炼 Bug Pattern 与可复用 Code Review Rule。规则要比当前 PR 更抽象，但不能脱离证据泛化。
11. **Write / Review**：正式文章默认 6 大章节；评分或精修时对照审稿 Rubric。

## 默认输出骨架

正式 PR 精读保持 5～7 个大章节，默认六章：

1. **问题**：Expected vs Actual，把 Trigger / Impact 放到开头；
2. **最小背景**：只补读懂 diff 所需的上游契约与插件机制，完整体系用链接；
3. **根因**：修改前失败路径与被破坏的 invariant，必要时补 History Chain；
4. **修复**：按设计意图拆 diff，解释 Why this fix 与 Why plugin-side；
5. **验证与边界**：Evidence Ladder、Validation Surface、Applies to / Does not imply；
6. **迁移**：Bug Pattern、Review Questions、Code Review Rule、跟进项。

文章开头给轻量元信息卡：PR、base 分支、merge commit、vLLM main 提交、改动规模、难度、类型、核心知识、为什么值得读、适用边界；紧接“30 秒结论”。

短答、候选筛选、纯教学问答不强制套完整结构。

## vLLM Ascend 类型与按需检查

固定骨架统一，分析重点随类型变化：

| 类型 | 检查重点 |
| --- | --- |
| Upstream contract | 上游符号语义与版本分支是否被正确引用 |
| Patch lifecycle | 调用进程、导入顺序、`Future Plan` 是否可验证 |
| Distributed / HCCL | group 参与是否对等 |
| Graph | capture 与 replay 是否共享同一契约 |
| KV / Cache | block size 与 layout 契约是否同粒度 |
| Quantization | dtype、scale 布局与 NaN 边界 |
| Kernel / Op | fallback 与 capability probe |
| Scheduler / EngineCore | 三进程模型与 monkey-patch 边界 |
| EPLB | 负载统计一致性与通信参与 |
| CI | 选择性测试的选中与跳过 |

## 证据与禁止事项

- 不根据 PR 标题推断实现；必须读 diff 与关键上下文，patch 类改动还要读新符号与被覆盖的旧符号。
- 不把 PR body 的 motivation 当源码事实；两者冲突时以实现代码为准，并说明差异。
- 不编造 benchmark、Profiler、CI 日志、NPU 型号、CANN / HDK 版本或设计动机。
- 不把后来 main 的实现反写成旧 merge commit 当时的行为；不把 follow-up 的能力倒灌进当前 PR。
- 不把 `main`（对应 vLLM main 加已验证提交）与 `releases/vX.Y.Z`（对应 vLLM 同版本）混为一条时间线；跨分支 cherry-pick 必须写明两边 PR 号。
- 不忽略 `VLLM_VERSION` 覆盖机制带来的版本歧义：可编辑安装可能报告一个与源码不匹配的版本号。
- 不把 CUDA / ROCm 路径当 Ascend 路径，也不把一个 patch 覆盖了全部调用点当成已修全部路径——`__globals__` 里按名字捕获的引用是常见漏网点。
- 不把 CPU mock UT 写成“NPU 已验证”；不把 `ready-precise` 标签当作全量回归。
- 不把 mechanism improvement、单 op microbenchmark、model workload、serving throughput 当成同一层性能证据。
- 不把 HCCL hang 写成“偶发性能问题”；collective 不对等是正确性事故。
- 不为高分机械堆章节、代码块和图；新增内容必须降低理解成本或提高证据强度。

## Review 与评分

评分 100 分制，只作编辑与研究判断，不是客观测量。技术准确性、证据与版本、Root Cause / Invariant 是硬门槛。

vllm-ascend 额外检查：上游契约是否被正确引用、分支与版本是否冻结、patch 是否带 Future Plan、NPU 验证层级是否被夸大。

## 回归

回归集保留 6 类固定用例，状态记录为“正式通过数 0”。修改 Skill 后先保存实际输出，再按 `must_detect` / `must_not_claim` / `maintainer_checks` 判定。

