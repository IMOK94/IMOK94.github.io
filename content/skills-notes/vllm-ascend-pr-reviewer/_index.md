+++
title = 'vLLM Ascend PR Reviewer：把硬件插件的 PR 读成可验证的工程案例'
date = '2026-12-03T11:20:00+08:00'
description = '一个面向 vllm-ascend 的 Agent Skill：先冻结上游 vLLM 契约与分支版本，再追根因、定影响面、分清 CPU mock 与真 NPU 的验证层级。附完整安装与使用说明。'
draft = false
type = 'skill-overview'
layout = 'single'

[params]
  topic = 'Agent Skill'
  readingOrder = 1
+++

vllm-ascend 的 PR 比普通框架 PR 多一层麻烦：它本身是 vLLM 的硬件插件，一段代码正确与否，取决于它落在哪条分支、配套哪个 vLLM 版本、有没有 monkey-patch 上游符号、以及测试究竟跑在 CPU 还是真 NPU 上。

`vllm-ascend-pr-reviewer` 是为此写的 Skill。它把 PR 从“更新日志”还原成可验证的工程案例，并且强制区分“源码证明的事实”和“作者自述的结论”。

**当前版本：v0.1 · 上游契约 + Patch 生命周期**

[核心规则](rules/vllm-ascend-pr-reviewer/SKILL.md) · 规则分页见下方「完整规则目录」，示例见「Worked Examples」。

## 它比通用 PR 精读多做什么

通用的 PR 精读套路是 Problem → Invariant → Failure Path → Why This Fix → Evidence → Scope → Transfer。这套流程在 vllm-ascend 上依然成立，却会漏掉三类只在硬件插件里出现的事实：

```text
这个行为属于哪个 vLLM 版本？    → 上游契约 + VLLM_VERSION 歧义
这个改的是哪条分支？            → main / releases/vX.Y.Z / cherry-pick
为什么要在插件里 monkey-patch？  → Patch 原则 + Future Plan + 调用进程
```

漏掉任何一条，都会把“某个版本组合下才成立的现象”写成“vllm-ascend 一直如此”。v0.1 在该骨架上补齐这三点，并沿维护者视角再补四个问题：

```text
它真正影响谁、影响多大？        → Impact Surface（A2/A3/A5/310P、单卡/DP/PD）
测试究竟覆盖了哪些面？          → Validation Surface（CPU mock vs 真 NPU vs 选择性 CI）
它还从哪些 PR 演化而来？        → PR History Chain（引入/revert/re-land/上游 PR）
作为 Reviewer 还该追问什么？    → Review Questions
```

## 什么时候用

- “查下 vllm-ascend 最近 merged PR，挑值得学的。”
- “PR #xxxx 是解决什么问题的？详细教我。”
- “把这个 PR 写成正式技术文章。”
- “Review 这篇解读，有没有把 CUDA 语义或 NPU 收益讲过头？”
- “这个 PR 的原始 PR / cherry-pick / 后续 re-land 是什么？”
- “这些测试到底覆盖了哪些平台、版本和 failure path？”
- “这个 monkey-patch 的 Future Plan 写清楚了没有？”

## 默认研究产物

一篇正式 PR 精读通常包含：元信息卡（PR、base 分支、merge commit、PR 模板里的 vLLM main 提交）、30 秒结论、History / Impact、Expected vs Actual、最小背景、Root Cause + Invariant、工程图、Why this fix / Why plugin-side、Evidence Ladder、Validation Surface、Scope、Review Questions、Bug Pattern 和 Code Review Rule。

不是每个元素都必须独立成标题。长文默认控制在 5～7 个大章节。

## Worked Examples

| 示例 | 提炼的 invariant |
| --- | --- |
| [PR #24329 EPLB collective 参与](examples/pr-24329-eplb-collective-revert.md) | 本地状态不得决定是否跳过一次 group-wide all-reduce |
| [PR #23353 SuperKernel 与多流 overlap](examples/pr-23353-superkernel-multistream.md) | 被 switch 控制的多流区域必须整体落在图分段之外 |

两个示例都来自真实 merged PR，元信息核对过 merge commit 与 diff；其中性能数字被明确限制在作者自报的单机型 workload 层，没有外推成吞吐收益。

## 当前验证状态

回归集保留 6 类固定用例：collective 参与、图与性能、EPLB 权重加载、checkpoint 契约 fail-fast、host-UVA 寄存器标志、CI label 并发。规则与验收字段已落地，但尚未在隔离条件下完整重跑，**正式通过数为 0**。

参与过规则设计的两篇示例只能作为 smoke reference，不能当作盲测证据。这一点是刻意写明的：Skill 的可信度取决于它的证据纪律，而不是它自称多准。

## 使用说明

### 安装

Skill 是一个带 YAML frontmatter 的目录。DSH 会扫描用户级技能根目录 `~/.agents/skills`，把放在那里的每个子目录当做一个技能。

```text
~/.agents/skills/vllm-ascend-pr-reviewer/
├── SKILL.md          # 必需：frontmatter 提供 name 与 description
├── README.md
├── rules/            # 规则与参考材料
├── examples/         # worked examples
└── evals/            # 回归用例与结果
```

把整个目录放进技能根目录即可，无需重启会话：

```sh
mkdir -p ~/.agents/skills
cp -r vllm-ascend-pr-reviewer ~/.agents/skills/
```

Windows 下用 PowerShell：

```powershell
New-Item -ItemType Directory -Force "$HOME\.agents\skills" | Out-Null
Copy-Item -Recurse vllm-ascend-pr-reviewer "$HOME\.agents\skills\vllm-ascend-pr-reviewer"
```

安装后可以用一条命令确认 frontmatter 合法：

```sh
head -n 4 ~/.agents/skills/vllm-ascend-pr-reviewer/SKILL.md
```

### 触发方式

Skill 靠 `description` 里的触发语自动匹配，也可以直接点名：

```text
用 vllm-ascend-pr-reviewer 读一下 vllm-project/vllm-ascend#24329
```

### 一次完整使用的输入

想得到可靠结论，给足三类输入能显著减少来回：

```text
1. PR 锚点：仓库、PR 号、base 分支
2. 证据范围：能否访问 merge commit 与上游 vLLM 源码
3. 目标产物：短答 / 候选筛选 / 正式文章 / 只做审稿
```

如果无法访问源码，Skill 会主动缩小结论范围，而不是用记忆补齐。

### 产物形态

同样的输入可以要三种粒度：

- **短答**：只回 Expected vs Actual、invariant、影响面与一个 Review Question。
- **候选筛选**：批量给出评分与难度标签，挑出值得精读的几条。
- **正式精读**：按六章结构成文，附元信息卡与证据分层。

### 改规则之后怎么验证

不要靠“感觉变好了”。改完 Skill 后：

```text
1. 为每个用例固定 fixture（merge commit、diff、PR body 原文、相关源码）
2. 执行者只看 Skill + fixture + 任务
3. 保存实际输出
4. 按 must_detect / must_not_claim / maintainer_checks 判定
```






