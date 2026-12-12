# Tensor View 与 Stride 设计契约

## 目标与边界

保留原有模型数学语义和并行配置。公共层只依赖 Device、Dispatcher 和 Runtime。MACA 通过 PrivateUse1 接入，本次不修改外部后端。

## 数据模型与 API

TensorBuffer 继续管理共享存储和设备内存的异步生命周期。Tensor 独立持有尺寸、元素步长、偏移、类型和梯度图。布局层统一校验非负尺寸、可达范围、整数溢出和维度。对外 StorageOffset 和 Strides 按元素计数，旧分片构造器和 SetData 的偏移参数仍按字节计数。DataPtr 已应用偏移，SizeInBytes 只表示逻辑数据量。视图持有存储，源对象释放后仍有效。

| 入口 | 共享条件与反向 |
| --- | --- |
| Slice、Narrow | 正步长修改起点和步长，反向按原区间写入零初始化梯度 |
| Transpose、Permute | 置换元数据，反向用逆置换 |
| View、Reshape、Flatten | 按可合并的连续子空间重算步长。View 不兼容时报错，Reshape 和 Flatten 允许一次物化。反向恢复逻辑形状 |
| Squeeze、Unsqueeze | 仅增删单维 |
| Split、Chunk | 按区间共享存储，反向合并梯度，未使用区间补零 |
| Expand | 单维广播使用零步长，反向对扩展轴求和 |
| IsContiguous、Contiguous | 忽略单维的步长，空张量连续。已连续时复用，否则按逻辑顺序复制并传递梯度 |

支持负维度索引、单个 -1 形状推导和空张量。排除负步长及用户任意构造的重叠布局。Detach 与视图共享数据，写入对别名可见。内部重叠的 Expand 禁止一般写入，常量 Fill 去重。源目标重叠的 CopyFrom 使用快照。保存供反向使用的数据应检查别名写入版本，普通 SetData 与目标共享版本，只有 DDP 校验过的不重叠参数区间可独立计数。

## 算子与回退

在两条 Dispatcher 调用路径共享的入口判断按设备、算子及参数角色登记的布局能力。默认只接受连续数据。只读输入按需物化，写入参数必须写回到原存储。异步通信需保证缓冲区活到传输结束，写回完成才对外宣告完成。统一复制原语提供 CPU、CUDA 实现和未注册后端的 Runtime 兼容路径。

保留连续快速路径，Unary、Binary、Cast、Fill 按真实步长访问，反向区分物理读取与逻辑梯度索引。LayerNorm 适配按行访问，RMSNorm 复用组合算子。Linear 和 Matmul/BMM 前反向推导转置、leading dimension 和 batch stride。不可折叠的批次不强行合并。Feedback 区分 auto、force_contiguous 和 strict，记录设备、算子、参数、布局、原因及搬运字节数，默认关闭详细输出。
