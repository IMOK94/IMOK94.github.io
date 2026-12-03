+++
title = 'Worked Example：PR #24329 EPLB collective 参与'
description = '一次 release 分支上的紧急 revert，暴露了“本地状态决定是否跳过 group-wide all-reduce”这条被破坏的不变量。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

PR：`vllm-project/vllm-ascend#24329`，base 为 `releases/v0.34.0`，merge commit 为 `a76538ad7c9ab55edb3576ae7f70ab45b510ef34`，merged_at 为 2026-12-02。PR body 记录的 vLLM main 提交为 `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`。

它是对 #23178 的 revert（cherry-pick 到 `releases/v0.34.0` 记为 `eb730e74f93dbba77af1bbd8a6280ad89310a3b9`），main 上的参考 revert 为 #24257。改动规模约 19 个文件、+409 / −1343。

## Select

这是一个 `[Revert]` PR：作者不是来加功能，而是承认某次改动打穿了一条 collective 不变量。

revert 类 PR 的价值在于它给出真实负载下的失败证据，难点在于必须成对阅读原 PR——否则会把“回退到旧行为”误读成“放弃特性”。

## Problem

Expected：EPLB 每次 rearrangement 时，同一 DP 组内的 rank 要么一起进入 group-wide HCCL all-reduce，要么一起跳过。

Actual：跳过与否由本地的 `_slot_booked` 决定。该标志不属于 slot-flag reduction 的一部分，随着 mapping commit 落在不同 step，各 rank 的值会漂移。

流量变稀疏后，rank 0 判定“无新 slot、跳过 rearrangement”，提前 return，不再进入 `collect_global_load_stats`；其余 rank 仍在 32 路 all-reduce 里等待。

## Impact Surface

| 维度 | 内容 |
| --- | --- |
| Trigger | decode DP32 TP1 加 `--enable-eplb`，window 4000 / interval 4200，decode 流量被清空 |
| Symptom | 前 6 轮正常；第 7 轮 rank 0 打印 `EPLB skips rearrangement: no new slots were booked since the last one`；约 570 秒后全部 32 个 decode rank 因 `HCCL watchdog thread terminated` / `ERR02005` 退出 |
| Blast Radius | 整个 decode 组同时失去服务能力，并通过 DP gloo 同步把 prefill 节点一起拖垮 |
| Recovery | 不可自恢复，必须重启，且会周期性重现 |

正确用词是 symmetric deadlock，而不是“偶发变慢”。

## Invariant

Collective 参与条件必须来自 group 内一致的值。任何本地状态都不得直接决定某个 rank 是否跳过一次 group-wide collective。

这条 invariant 比“DP32 死锁”更稳定，可迁移到 EPLB、PP、PD 同步，以及任何自定义 all-reduce。

## History Chain

```text
#23178（main，加 group-wide load 记录，引入本地 skip 分支）
    ├─ cherry-pick → eb730e74f（releases/v0.34.0）
    ├─ #24329（本 PR，revert 该 cherry-pick）
    └─ #24257（main 上的对照 revert）
延续计划：带修复的 re-land 会把 booking 折叠进 reduction 后再 cherry-pick
```

读这条链有两个陷阱：一是把 #24329 当成设计决策（它只是止损）；二是把 main 的行为当成 release 的行为（两者 cherry-pick 时序不同）。

## Why this fix

为什么不直接修：把 `_slot_booked` 折进 reduction 是一次设计改动，需要重新定义“谁负责发起 reduction”和“空窗口如何退出”。在 release 分支上做这个改动的风险高于先回退。

所以选择“恢复改动前行为”，让 collective 参与恒为一致，空窗口在 reduction 之后返回。这是典型的分阶段修法：先恢复不变量，再重新引入能力。

## Evidence

| 类型 | 内容 |
| --- | --- |
| Source-confirmed | revert 后在 release tip 上 EPLB 相关文件与 pre-#23178 状态 byte-identical；三个被后续提交改过的文件保留了后续改动 |
| PR-confirmed | 作者给出了完整失败链路、运行号、日志行、watchdog 错误码 |
| Measured | SIT 环境（Qwen3-235B、PD、3 节点、decode DP32 TP1）复现；文中未提性能数据，不需要伪造 |

验证边界：PR 自述为 “CI testing only”，没有新的 NPU 回归用例，也没有把 `git revert` 能干净 apply 写成“已修复根因”。

## Validation Surface

| 项 | 状态 | 说明 |
| --- | --- | --- |
| `git revert --no-commit` 干净应用 | covered | 只证明合并无冲突 |
| 文件与 pre-#23178 一致 | covered | 证明回退彻底 |
| 稀疏窗口加 DP32 死锁回归测试 | not-run | 最大空白 |
| 修复后的 re-land | unknown | 当时仍在准备 |

## Scope

**Applies to**：`releases/v0.34.0` 上启用 EPLB 的 DP 路径，尤其 MC2 / FusedMC2 / All2All 非 AllGather 路径与空闲 rank。

**Does not imply**：main 也有同样的 skip 逻辑；或 EPLB 本身不可用；或“revert 就是不打算支持该特性”。

## Review Questions

- 每个 rank 决定是否进入 collective 的条件，是否来自 group 内一致的值？
- 当窗口为空时，所有 rank 是否以同样条件跳过，或以同样顺序参与？
- re-land 会不会把 booking 折进 reduction，从而同时解决“记录不全”和“参与不一致”？
- 稀疏流量场景有没有进入夜间回归？否则下一次 re-land 会再踩一次。

## Code Review Rule

看到“本地状态决定是否跳过 group-wide collective”的分支，一律按正确性缺陷处理，而不是性能优化。修复方式应是让该状态进入同一 reduction，或让所有 rank 无条件参与后再决定语义。

