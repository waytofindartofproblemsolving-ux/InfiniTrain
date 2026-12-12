# 本地 PR 草稿 · Tensor 共享视图与步长感知的训练路径

目标分支为 `master`，基线 `9df8a0c`。本地分支为 `feat/tensor-view-stride-midterm`。正式提交前需要参赛者参与设计审核、确认验收风险和提交范围。

## 动机和行为变化

注意力中的 Slice 和 Transpose 反复复制整块中间数据。现在它们共享存储，连续消费者可以按需物化，支持步长的内核直接读取视图。变更对调用者可见，写入会影响别名，反向依赖的数据被修改时会报错。需要独立数据时应显式创建目标并使用 CopyFrom。连续输入的 Contiguous 保留原对象。

## 建议审查顺序

| 提交 | 阅读入口 | 希望确认的问题 |
| --- | --- | --- |
| `ebed419`、`aea47cc`、`269b9dc` | [设计契约](view_stride_design.md)、tensor_layout、tensor、strided_copy | 偏移单位、快照策略及主机拷贝等待是否适用于各后端？ |
| `0204c2b` | dispatcher、layout_feedback、test_privateuse1_backend | 旧注册、显式写入角色和回退写回是否满足外部后端约束？ |
| `92435e6`、`9f14e28`、`ea1d4d5`、`dd7aac1` | 空输入与类型保护、autograd、tensor_view、checkpoint | 叶子直接反向、可达依赖、缺失梯度、别名版本及重算是否符合预期？ |
| `6bf2443`、`22599d3`、`0d9eebf` | 数据与序列化边界、process_group、work、TP 和 DDP | 写回事件与存储生命周期是否完整？同桶分片的独立版本例外是否足够窄？ |
| `c823c96`、`d7b94ce`、`5c16de7` | CUDA 逐元素、GEMM、归一化 | 广播梯度、非零偏移对齐和不可表达布局的回退是否正确？ |
| `bd8b68d` | packed QKV、merge_split_grad、rotary、transform | 是否保留组合收益明显、单独收益有限的 QKV 路径？如何降低 GQA 重复头的读取成本？ |
| `c411e68`、`0b8c3ef` | 多进程 PP 退出、PyTorch 对照及[测量工具](../tools/view_benchmark/README.md) | 退出同步能否独立合入？当前数值偏差及未覆盖硬件是否影响合入？ |

先阅读[验证报告](view_stride_report.md)中的异常和复现范围。分布式提交依赖共享存储和布局能力，第 9 项启用视图时同步适配了需要原连续语义的消费者。PP 收尾可独立审查。CUDA 专项实现可通过通用组合、逐段回写或连续回退做对照。

## 验证摘要

- 两个构建各有 336 项主机测试通过、19 项跳过。10 个常规 CUDA 目标、12 个双卡和四卡目标通过，另有 4 项 TP2+CP2 用例通过。两种模式合计通过 228 项 PyTorch 对照。
- Llama BF16 的指定搬运从每步 417 次降至 32 次。38 项原微基准在复测后均未观察到超过 5% 的退化。新增两项带步长的 RepeatInterleave 消费仍比 A 的预先连续化输入慢。
- 原生训练 54 对均完整，Loss 51/54，TPS 52/54。GPT-2 BF16 有轮间波动，Mixtral 四卡两项降速超限在诊断中未复现。派生 15 对两项比较均通过。历史八卡普通与 Profile 验收都有超限项。本轮未执行八卡、统一 runner、MACA 实机或远程提交。
