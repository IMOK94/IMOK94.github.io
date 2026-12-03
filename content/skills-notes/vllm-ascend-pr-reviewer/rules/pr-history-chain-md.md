+++
title = 'PR History Chain：一条 diff 背后的四条链'
description = 'vllm-ascend 的改动常横跨分支链、上游链、Patch 生命周期链和 Revert 链；漏掉任何一条都会把止损当设计。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

单个 diff 经常只是一个更长设计演进中的一环。vllm-ascend 的演进链条比单仓库项目更复杂，因为一条链常常横跨本仓库的多个分支和上游 vLLM。

## 最低检查顺序

```text
Issue / 用户报告（NPU 上崩了 / 错了 / 慢）
        ↓
引入该行为或契约的 PR（可能在上游 vLLM）
        ↓
上游 PR / 依赖 PR（签名、返回值、hook 是否就绪）
        ↓
当前 PR
        ↓
revert / re-land / follow-up / cherry-pick
```

并非每个 PR 都有完整链路。找不到时写 unknown，不为了叙事编造 introducing PR。

## 分支链

- `main` 对应 vLLM main 分支加一个已验证的 vLLM 提交（`.github/vllm-main-verified.commit`）。
- `releases/vX.Y.Z` 对应同一版本的 vLLM 发布 tag。
- 同一个修复常先合 `main`，再 cherry-pick 到 release 分支。**必须记录两边 PR 号**，否则读者会以为只有一个 PR。
- 反向也常见：release 分支先紧急 revert，main 上再准备 re-land。此时 release 侧的 commit 不是主线设计意图。

## 上游链

vllm-ascend 的很多“根因”在上游：上游改了 scheduler、KV coordinator、quant config 或 spec decode 的接口，插件侧跟进。

记录：上游 PR 链接、是否已进入当前 pin、若未进入则 patch 是临时桥接还是永久分叉。

## Patch 生命周期链

`vllm_ascend/patch/__init__.py` 是 patch 的登记处，每条都要求写清 `Why / How / Related PR / Future Plan`。

读某个 patch 时，同时看它的相邻条目和注释里的 main2main 说明——很多设计意图只在注释里。

## Revert 链

revert 本身就是最有价值的证据之一：它证明某条 invariant 在真实负载下被打穿。

读 revert PR 时必须同时读被 revert 的原 PR，否则会把“回退到旧行为”误读成“新设计”。

一条典型链条：

```text
#23178（main，引入跳过分支）
    ├─ cherry-pick → eb730e74f（releases/v0.34.0）
    ├─ #24329（revert 该 cherry-pick）
    └─ #24257（main 上的对照 revert）
延续计划：带修复的 re-land 会把 booking 折叠进 reduction 后再 cherry-pick
```

## 为什么它影响 Root Cause

只读当前 diff 时，一个 capacity Bug 看起来像“某函数忘了 if”。补上引入 PR 后，invariant 会升级成“所有消费者必须共享同一 capacity contract”。

只看 release 分支的 revert，又会误以为作者放弃了某个特性，实际上 main 上正在准备带修复的 re-land。

## 版本纪律

- 历史 PR 只用于解释因果，不用后来的代码替代当前 merge commit。
- follow-up 不能倒推出当前 PR 当时已经具备后来能力。
- cherry-pick 必须说明基线，否则 GitHub diff 可能包含父分支改动，导致误判 changed files。
- PR body 里引用的 benchmark 若来自更早 revision 或另一分支，标成 historical evidence。
- 可编辑安装的 vLLM 版本号与实际源码可能不一致，必要时查 `VLLM_VERSION` 覆盖；不要用 `pip show` 的版本号当作源码事实。

