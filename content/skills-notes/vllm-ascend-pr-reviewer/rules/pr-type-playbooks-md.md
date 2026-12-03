+++
title = 'PR 类型 Playbook'
description = '十一类 vllm-ascend PR 的必查对象、推荐图、Review 重点与常见过度解读，外加一张从症状反查类型的速查表。'
draft = false
type = 'skill'

[params]
  topic = 'Agent Skill'
  skill = 'vllm-ascend-pr-reviewer'
+++

固定六章只提供叙事骨架；不同 PR 的分析重点不同。每种类型都先做 Impact Surface，再选最能暴露 Root Cause 的图和 Validation Surface。

| 类型 | 必查对象 | 最有用的图 / 表 | Review 重点 | 常见过度解读 |
| --- | --- | --- | --- | --- |
| Upstream contract | 上游符号、签名、返回类型、hook 是否就绪 | 上游调用点 vs 插件覆盖点 | 版本条件是否自洽 | 把上游 CUDA 语义当 Ascend 语义 |
| Patch lifecycle | 生效进程、导入顺序、`Related PR`、`Future Plan` | Main / EngineCore / Worker 三进程图 | 是否只在正确进程生效、是否会被重复 wrap | 把 patch 覆盖当永久修复 |
| Attention / KV | block size、page 对齐、`layer_stride`、metadata builder | KV 生命周期 / page ownership | manager block 与 kernel block 是否同粒度 | 混淆 logical len 与物理 block 数 |
| MoE / EPLB | 冗余专家槽、权重加载、group-wide load、slot booking | rank / group 拓扑 | 负载统计是否 group 内一致 | 把 idle rank 不记录当浪费，而非 hang 条件 |
| Distributed / HCCL | collective 参与条件、group 构成、watchdog | 各 rank 决策树 | 是否存在局部条件决定是否入 collective | 把 hang 写成“偶发变慢” |
| Graph (ACL) | capture 期绑定、replay 复用、bucket、padding | Capture vs Replay | 指针与 shape 是否在 replay 仍有效 | 把 graph enable 当覆盖全部路径 |
| Quantization | dtype、scale 布局、NaN / Inf、回退 | dtype 流 / scale 布局图 | 量化契约是否端到端一致 | 把一次精度通过当所有模型可用 |
| Kernel / Op | shape、dtype、tiling、UB、fallback、capability probe | shape 表 / 阈值图 | 不支持的 shape 是否正确 fallback | “融合或量化永远更快” |
| Scheduler / EngineCore | 三进程模型、状态转移、patch 边界 | 状态机 | zero-work、error、cancel 是否终止 | 只看 happy path |
| Speculative | Draft / Verify / Accept / Commit、权重加载 | 状态或时序图 | 多阶段 state contract 与草稿量化继承 | 把 acceptance 下降当模型问题 |
| CI / Infra | predicate、选择性测试、并发组、label 触发 | 真值表 | green 是否真的执行目标测试 | 把 CI green 当功能正确证明 |

一篇文章可以有多个类型，但只选择真正影响 Root Cause 的主类型，避免把所有 playbook 塞进正文。

## 从症状反查类型

| 症状 | 主类型 | 建议先查 |
| --- | --- | --- |
| 启动即报 `KeyError` / `ValueError` | Upstream contract 或模型加载 | PR body 的失败栈、对应模型目录 |
| 跑着跑着所有 rank 一起 watchdog 退出 | Distributed / HCCL | collective 参与条件、DP / PCP 拓扑 |
| 只有一个 rank 卡住 | Patch lifecycle | 该 rank 是否走了不同分支 |
| 图模式下结果对、eager 也异常 | Attention / KV 或 Quantization | block 粒度、dtype |
| 只有 graph 路径错 | Graph (ACL) | capture 时绑定的 buffer |
| 某 NPU 型号上慢或错，别的型号正常 | Platform division | `_310p/`、`SOC_VERSION`、能力探测 |
| 空输入或零 token 请求异常 | Scheduler / Kernel | zero-work、empty batch guard |

