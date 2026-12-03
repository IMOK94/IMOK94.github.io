+++
title = 'Review Questions：能迁移到陌生代码的追问'
description = '把规则翻译成八组可以在陌生 vllm-ascend patch 上直接提问的探针，覆盖上游契约、patch 生命周期、collective、graph、精度与验证。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

Code Review Rule 是结论；Review Questions 是用来发现新问题的探针。优先把规则翻译成能在陌生代码上提问的问题。

## Upstream Contract / Version

- 这个 patch 覆盖的上游符号，在当前 pin 的 vLLM 里签名和语义是什么？
- 上游是否已经有扩展点或 PR 正在提供？`Future Plan` 写的是可验证的移除条件还是“以后再看”？
- 这份代码在 `main` 与 `releases/vX.Y.Z` 上分别走哪条路径？是否有版本分支覆盖不完整？
- 可编辑安装的 vLLM 版本号是否可能撒谎？是否需要 `VLLM_VERSION`？

## Patch Lifecycle / Process

- 这个 patch 注册在 platform 还是 worker？Main、EngineCore、Worker 哪个进程真的需要它？
- 是否存在第二个 patch 也 wrap 了同一个入口，形成隐式 wrapper 链，正确性依赖导入顺序？
- 覆盖后，`__globals__` 里按名字捕获的旧函数引用是否也被换掉？
- 这个 patch 是否会被重复 apply，例如 fork 或 spawn 子进程重新 import？

## Collective / Distributed

- 每个 rank 决定“是否进入 collective”的条件，是否来自 group 内一致的值？
- 这个 skip 分支会不会让某些 rank 提前 return，而其他 rank 还在 all-reduce 里等？
- 当流量降为 0 或窗口为空时，所有 rank 是否仍然以同样顺序参与，或以同样条件跳过？
- 拓扑参数（DP / PCP / DCP / EP）变化时，group 构成是否重新推导？

## Graph / Op / Kernel

- capture 期绑定的指针、shape、bucket，在 replay 期是否仍然有效？
- scope_begin 与 scope_end（例如 SuperKernel）是否在所有返回路径上配对？
- 不支持的 shape 或 dtype 是否有明确 fallback，而不是静默算错？
- 空 batch、零 token、单元素输入是否被 guard？

## Quantization / Precision

- fp8 / mxfp8 / w8a8 的 scale 布局与 per-token / per-channel 假设，是否每个环节一致？
- 需要跨进程或跨 rank 的 scale 是否被正确同步或广播？
- 精度通过的范围是哪些模型、哪些 shape？

## Capacity / Layout

- block size、page 大小、`layer_stride`、kernel block 与 manager block 是否来自同一维度语义？
- 有没有路径能绕开 bound，或在 resize / 重分配后继续用旧容量？
- 冗余专家槽、slot、buffer 的物理编号与逻辑编号是否被混淆？

## Validation

- happy path 测了，failure path、zero-size、empty batch、fallback 测了吗？
- 这批测试是 CPU mock、真 NPU 组件，还是端到端？
- CI 的选择性测试有没有选中目标测试？是不是只跑了 `ready-precise` 子集？
- 这批测试在哪个 vLLM pin 上跑过？

## History / Compatibility

- 这个 contract 是哪个 PR（可能在上游）引入的？当前 fix 是补漏还是改变设计？
- 有没有 revert 或 re-land？release 分支与 main 的结论是否一致？
- 是否 stacked on 其他 PR？若缺 parent，当前 diff 会不会被误读？
- follow-up 是否说明当前 PR 仍留有已知缺口？

## 输出方式

正式文章不需要把所有问题机械列出来。至少保留 2～5 个最能迁移到下一次 Code Review 的问题；候选 PR 学习笔记可以直接输出 Review Questions 清单。

