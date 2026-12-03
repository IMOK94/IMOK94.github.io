+++
title = 'Worked Example：PR #23353 SuperKernel 与多流 overlap'
description = '七行 diff 把图分段与动态多流这两条互相冲突的优化摆到一起，也演示了“性能证据属于哪一层”。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

PR：`vllm-project/vllm-ascend#23353`，merge commit 为 `1d46721c2005145c5d0eaa1f36ef4db52bb94003`，修复 issue #24146。

改动 2 个文件：`vllm_ascend/models/deepseek_v4/indexer.py`（+2）与 `vllm_ascend/ops/fused_moe/fused_moe.py`（+5）。

## Select

这是一个很小的 Correctness / Performance 混合 PR：diff 只有 7 行，但把“SuperKernel 图分段”与“多流 overlap”这两条互相冲突的优化摆到了一起。

适合做 ★☆☆☆☆ 入门，也适合练习判断“性能证据属于哪一层”。

## Problem

Expected：SuperKernel 与多流 overlap 同时开启时，indexer 和 shared expert 的多流区域仍然能重叠。

Actual：SuperKernel 在 capture 期把相邻算子融合进同一分段，switch 控制的多流区域被一并卷入，overlap 消失。

修复方式：在 capture 期把“由 switch 控制的多流区域”排除在 SuperKernel 之外。

## Impact Surface

| 维度 | 内容 |
| --- | --- |
| Trigger | A5 上同时开启 SuperKernel 与多流 overlap |
| Symptom | 本应重叠的 indexer / shared expert 区域被串行化，表现为 ITL 变长 |
| Affected Config | 仅 DeepSeek-V4 的 indexer 路径，以及带 `multistream_overlap` 的 shared experts 路径 |
| Blast Radius | 单个 decode step 内的调度区域，不影响正确性 |
| Recovery | 配置性，关掉任一特性即回到旧表现 |

## Invariant

被显式标注为“由 switch 控制的多流区域”的代码段，必须整体落在 SuperKernel 分段之外；否则分段语义会吞掉多流语义。

这条 invariant 与设备无关，可迁移到任何“图融合”与“动态子流”共存的场景。

## Why this fix

最小改法是在两个多流调用块的外层用 `torch.npu.super_kernel_scope_begin(None)` 与 `super_kernel_scope_end(None)` 夹住，让 capture 知道这段不参与融合。

它没有关闭 SuperKernel，也没有关掉多流，而是在作用域上做排除，保留了双方在其他区域的价值。

值得注意的细节：scope 的 begin / end 必须在所有返回路径上配对。任何后续在该块内部加 `return` 或抛异常的改动，都会破坏这条配对不变量。

## Evidence

| 类型 | 内容 |
| --- | --- |
| Source-confirmed | merge commit 中两处 scope_begin / scope_end 调用与所处条件分支 |
| PR-confirmed | 作者给出的修复目标与 issue 编号 |
| Measured（Author-reported） | A5、两特性同时开启时 ITL 下降 1.5 ms |
| Inference | 1.5 ms 是 decode 侧的观测，但没有给出模型、并发与 baseline 绝对值，因此只能表述为“作者在 A5 上报的 ITL 改善” |

不要把这 1.5 ms 写成通用收益比例。

## Validation Surface

| 项 | 状态 | 说明 |
| --- | --- | --- |
| A5 加双特性 ITL 对比 | reported-pass | 只有单一作者报告 |
| 多流正确性（结果一致） | unknown | 修复声称不改用户可见 API，但未见精度对比 |
| 其他型号（A2 / A3 / 310P） | not-run | 特性本身可能只在部分型号可用 |
| scope 配对异常路径 | not-run | 无对应单测 |

## Scope

**Applies to**：启用 SuperKernel 且启用多流 overlap 的 DeepSeek-V4 indexer 与 shared expert 路径。

**Does not imply**：SuperKernel 与多流在所有场景都能共存；也不 imply 该改动带来端到端吞吐提升。

## Review Questions

- 这段 scope 在异常或提前 return 时能否保证 end 被调用？
- 其他同样由 switch 控制的多流区域是否也遗漏了排除？
- 除了 A5，哪些型号真的会同时开启这两个特性？

## Code Review Rule

看到“图捕获 / 融合”与“动态子流 / 多流”出现在同一函数，检查是否有显式作用域排除；看到 scope begin / end，检查所有退出路径的配对。

