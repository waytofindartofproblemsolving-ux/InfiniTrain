# Tensor View 与 Stride 中期验证报告

配套文件包括[设计契约](view_stride_design.md)、[本地 PR 草稿](view_stride_pr.md)和[微基准说明](../tools/view_benchmark/README.md)。本轮验证只使用实时空闲的 1、2 或 4 张卡。保留数值超限、早期失败和独立诊断。本文不构成完整赛事验收结论。

## 版本和证据边界

| 版本 | 来源 | 用途 |
| --- | --- | --- |
| A | `9df8a0ce764ca5976d24911c77b763a3a8004c87` | 原始框架，重新编译普通训练、单卡和微基准 |
| B | 整理前 67 个交付文件，`worktree.sha256` 的 SHA-256 为 `3be2a33949cf12d4e3e0a8d2b2aca0e922f2dd801d7a93b718a5f9c550c1a663` | 备份恢复演练，旧问题复现、单卡和微基准。历史八卡另列 |
| C | 运行时 `269b9dc`，含验证工具的 `0b8c3ef`，后者 tree 为 `7fb81677a46d7aa565447edd70713ca28193a509` | 训练矩阵和消融使用前者，后者补入测试、工具和 IWYU 头文件，运行时仅两处增补标准头。复核两者的 Llama 结果 |

本地证据根目录为 `build/stride-midterm-20261212-120552/`。原始 42 个已跟踪文件的二进制补丁、26 个未跟踪文件归档、权限和交付文件哈希已独立恢复核验。备份中单独标识的赛题文档不纳入提交。各次验证保留命令、源码快照、日志和退出状态。大体积产物单独存放，证据不进入 Git。

## 行为对照和支持矩阵

| 类别 | 与 PyTorch 对照的行为 | 约束与回退 |
| --- | --- | --- |
| View、Reshape、Flatten | 兼容步长时共享存储，Reshape 必要时复制 | View 不能跨不可合并的连续段，保留项目的错误处理 |
| Slice、Narrow、Transpose、Permute | 偏移、正步长、逆置换及梯度散写 | 禁止负步长和任意重叠布局 |
| Expand、Split、Chunk、Contiguous | 广播归约、部分输出补零、连续叶子反向 | 广播别名只允许去重的常量写入。Squeeze 仍要求指定维度为 1 |
| CUDA 逐元素、Cast、Fill | 偏移、广播、非连续上游和原位填充 | 保留连续和对齐路径。高秩及未注册能力按角色准备连续缓冲 |
| Linear、MM、BMM | 转置、带间隔的行和反向 | Matmul 要求批维匹配。不可表达的批步长退回连续输入 |
| LayerNorm、RMSNorm | 带步长参数、梯度和组合算子 | LayerNorm 处理三维输入的末轴。RMSNorm 部分归约仍需复制 |
| 注意力 | RoPE 两种配对及输入梯度，QKV 按头切分 | 频率可训练时走组合路径。CUDA 合并至多四段，其他情况逐段复制 |
| CPU、PrivateUse1 | 连续回退、读写角色、别名可见性 | CPU 不支持的类型拒绝执行。FakePrivateUse1 验证框架接口，MACA 待查 |

## L1 和 L2

环境为 A100-SXM4-80GB，驱动 580.105.08，CUDA 13.1，Nsight Systems 2025.5.2，CMake 3.31.6，Ninja，Release，`PROFILE_MODE=OFF`。训练设置 `OMP_NUM_THREADS=1`。CP 测试沿用项目的线程和 TF32 设置。

- CPU 构建全量和 CUDA 构建排除 cuda 标签后各注册 355 项，各通过 336 项、跳过 19 项。常规 CUDA 10/10 个目标通过。跳过明细在 `test-cpu.log`、`test-host.log`。
- clang-format 16.0.6、Black 25.12.0、clang-tidy 18 加仓库插件、IWYU 0.21 配合 Clang 17 均通过。按工作树全量检查，新增 C++ 和 CUDA 文件另查格式。主库 tidy 使用 217 条 CPU 编译命令，IWYU 使用 194 个翻译单元。独立微基准以关闭 OpenMP 的单独数据库补做两项检查。CPU 静态检查不覆盖 CUDA 翻译单元和仅由 CUDA 引入的头，另经格式、nvcc 和设备测试。
- PyTorch 独立构图，对比导出的 NPY。视图、分片、广播、转换和填充要求相等，其余 FP32 绝对和相对容差均为 1e-5，BF16 均为 2e-2。CPU FP32、CUDA FP32、CUDA BF16 各运行 auto 和 force_contiguous，原 192 项及新增 36 项全部通过。新增长轴和多轴 Expand 梯度、含零宽段的部分 Split、连续叶子及其梯度。
- 将定向回归链接 B 的归档，复现重绑和 mask 修改漏检、叶子不累加、重入重算改写输入、CPU 非末轴归约及低精度拒绝缺失、空输入异常、TP 输入被改写、缺失分片梯度崩溃、堆叠与简单统计错误。BF16 单元素扩展到 131072 后用全 1 上游，B 的 CUDA 梯度为 65536，C 为 131072。C 另查非连续主机、跨 GPU 临时缓冲、SGD 和 Adam 写回。失败输出在 `before-tests/`，其中早期 CUDA 过滤器匹配 0 项的日志不计入复现，单独补跑见 `BroadcastCUDA.log`。

## L3 单卡性能

同一份源码分别链接 A、B、C，每版每项预热 8 次，9 组各 24 次 CUDA Event 计时。按 ABC、BCA、CAB 交替三轮，先取组间中位数，再取轮间中位数。任一对照慢超过 5% 时，独立过滤后再次执行三轮。全部样本和二进制哈希见 `final-events-all/` 和 `isolated-*/`。

| 场景 | A（µs） | B（µs） | C（µs） | 口径 |
| --- | ---: | ---: | ---: | --- |
| Slice | 205.74 | 1.32 | 1.32 | 完整测试三轮中位数 |
| Transpose | 212.65 | 0.85 | 0.85 | 完整测试三轮中位数 |
| 连续 RepeatInterleave | 120.45 | 122.33 | 122.37 | 过滤复测 |
| 切片后 RepeatInterleave | 120.23 | 174.59 | 175.49 | 过滤复测 |
| 转置梯度的 RepeatInterleave 反向 | 39.59 | 138.79 | 138.92 | 过滤复测 |

42 项中 9 项触发复测。连续的 Neg、Mul、Cast、Fill、LayerNorm、RMSNorm 和 RepeatInterleave 首轮呈现分组波动，过滤复测均未重现超过 5% 的退化。设备频率有波动，无法仅凭首轮把差异归因于代码。原 38 项复核后均未超过门槛。

两项新增的带步长消费复测相对 A 分别慢 45.95% 和 250.86%，相对 B 分别慢 0.51% 和 0.09%。测试在计时前完成切片和转置，A 此时已复制成连续张量。B、C 在读取时计算真实偏移，反向每次重复读取均需索引，访存顺序也不同。该差异是已存在的局部成本，不能据此推断含前置复制的端到端速度。GQA 仍需优化。

### Llama-3.2-1B BF16

固定 `basic/2_bfloat16`，B80、T64、每步 5120 tokens。每版独立跑三轮，每轮 10 步。去掉每轮首步，以余下 27 步的中位数统计步时和吞吐。显存取全部 30 步的最大值，排除插桩轮。

| 版本 | 步时（ms） | 吞吐（tok/s） | Peak Used（MB） | Peak Reserved（MB） |
| --- | ---: | ---: | ---: | ---: |
| A | 443.77 | 11,538 | 35,793 | 37,120 |
| B | 327.30 | 15,643 | 34,513 | 36,416 |
| C | 327.36 | 15,640 | 34,513 | 36,160 |

C 相对 A 步时降低 26.23%，已用峰值降低 1280 MB。早期实现每次主机复制后同步整个流，步时曾达 717.39 ms，轨迹中 cudaMallocAsync 累计约 4533 ms。改为等待当次事件后，分配调用仍为 15688 次，累计约 128 ms。早期 `nativeC` 在完成 26 项后停止调度，最终全量从头运行到独立目录 `nativeFinal`。

以第 13 项加相同的主机等待修复作对照，通用路径 365.25 ms，仅 QKV 分段和合并 366.85 ms，仅融合 RoPE 332.75 ms。保留步长 RepeatInterleave 后，去掉 RoPE 为 365.67 ms，去掉 QKV 优化为 334.89 ms。融合 RoPE 贡献最明显。QKV 单独收益未得到证明，组合路径相对去掉 QKV 快约 2.25%，故保留独立回退能力。

在另一张空闲卡上用含最终工具的 `0b8c3ef` 再做独立三轮核验，A、B、C 分别为 446.11、323.71、324.81 ms，吞吐为 11477、15817、15763 tok/s。C 已用和预留峰值为 34513、35936 MB。两组数据分开保留，未混合取中位数。

### 轨迹完整性

按相邻 Embedding 界定第 2～9 步，每步均有 99 次 Adam。计入 Slice、Transpose 正反向及替代的 CopyStrided、MergeSplitGrad。A 为 3336 次，B 和 C 均为 256 次，每步 417 → 32，降幅 **92.33%**。C 中两类替代各 128 次。历史窗口取第 2 步至最后可见的 Adam，结果为 3753 → 288。第 10 步 Adam 在 A、B、C 仅可见 23、19、11 次，该窗口不能视为九个完整步。

闭合窗口内 H2D 为 12104 → 32 次，D2H 均为 16 次。Cast 为 5160 → 3112 次，C 另有 512 次旋转计算。两版重复头正反向各合计 512 次，A、B、C 累计设备时间分别为 35.74、54.93、110.51 ms。插桩轮也有其他内核耗时波动，按名称审计见 `trace-A-C.csv` 和 `trace-B-C.csv`。对 100 轮 Slice → Transpose → View 和 Split 单独采集，区间内仅见启动捕获和流同步，无设备分配、复制或内核启动。


独立核验的闭合窗口仍为 3336 → 256 次。第 10 步 Adam 在 A、B、C 分别可见 10、19、17 次。重复头正反向在 B、C 为 55.14 和 54.69 ms，先前看到的 C 设备耗时上升未持续出现。两组插桩结果支持对调用次数的判断，设备时间仅作诊断。

## L4 分布式及普通训练对照

从原版 `scripts/test_config.json` 按模型组、进程数和每进程线程数筛选。保持模型、输入、dtype、步数和有效总 batch。原生 54 项按单卡 32、双卡 2、四卡 20 分组。双卡覆盖 Mixtral EP2，四卡覆盖 GPT-2 和 Llama 的 PP、重算、LoRA、学习率调度，以及 Mixtral EP2+EDP2 的 ZeRO 0/1/2。原生单卡属于 L2，此处统一统计。

另有 15 项派生配置，10 项双卡、5 项四卡。GPT-2 覆盖 DP2、ZeRO 1/2、TP2、CP2 all-gather、PP2、TP2+DP2、TP2+PP2、CP2+DP2 和 TP2+PP2 保存与恢复。GPT-2 和 Llama 各重复两次双进程 PP2，每进程一个工作线程。四次均完成 10 步，在 90 秒内退出，启动器汇总的子进程退出码为 0。派生参数和来源见 `derived-spec.json`，哈希见对应 JSONL。

按配置核对命令、设备数量、步号、有限值和退出状态。调用未修改的 `compare_loss.py` 和 `compare_tps.py`。Loss 绝对差限值为 FP32 1e-5、BF16 1e-2。TPS 取排除第 1 步后的均值，下降超过 20% 判失败。

| 对照 | 日志完整 | Loss 配置通过 | 步数在限值内 | TPS 通过 | 配置 TPS 变化中位数 | 两项比较退出码 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原生 | 54/54 | 51/54 | 708/740 | 52/54 | +10.52% | 1、1 |
| 派生 | 15/15 | 15/15 | 200/200 | 15/15 | +8.61% | 0、0 |

- 原生 Loss 超限均为 GPT-2 BF16。`basic/1_bfloat16` 有 3 步，完整检查点训练有 21 步，恢复有 8 步，最大绝对差依次为 0.043048、0.043048、0.024650。独立交替重跑基本配置各三轮，A 自身最大差 0.043048，B 和 C 自身均为 0.020443。基线已有波动，无法据此排除全部版本差异。保留正式失败。
- 原生 TPS 超限为 Mixtral EP2+EDP2、ZeRO 0 的 FP32 和 BF16，分别下降 30.48% 和 32.02%。固定相同四卡分别按 A→C 和 C→A 补测两轮。FP32 为 −11.84% 和 +11.47%，BF16 为 +38.38% 和 +56.83%。未再次跨过 −20% 门槛，存在环境波动，无法确定首轮原因。诊断不替换首次记录。
- 69 对训练中日志报告的 Peak Used 均未增加。原生 Peak Reserved 增加的五项为 Llama 单卡 `1_bfloat16` 416 MB、GPT-2 BF16 恢复 640 MB、Mixtral 单卡 `1` 和 `1_bfloat16` 128 和 32 MB、GPT-2 四卡 `7_recompute_block2_bfloat16` 192 MB。派生 CP2+DP2、线程 PP2、第二次 Llama 进程 PP2 分别增加 32、64、128 MB。历史重点项 Llama 四卡 uniform2 本轮预留量下降 64 MB，GPT-2 四卡 block2 BF16 吞吐增加 12.89%。预留量受内存池保留与临时分配影响，尚无逐项归因证据。各值为日志所报峰值，不代表全机同时刻用量。

CUDA CTest 在 10 个常规目标外，双卡 StridedCommunication 和 zigzag.p2p_cp2 均通过。四卡 contiguous 与 zigzag 的 all-gather、p2p、a2a、a2a+p2p，以及 zigzag 的 hierarchy14 和 hierarchy41 共 10 个目标均通过。另跑 TP2+CP2 的 4 项注意力测试，均通过。涉及异步收发、空洞写回、提前释放、丢弃句柄、跨流等待、TP 别名和分片梯度。需要八卡的 hierarchy24、hierarchy42、tp2_p2p、tp2_hierarchy22 及 166 项原生训练均未执行。

### 断点续训

分别在 A、C 内比较同轮连续 50 步和从第 30 步恢复的第 31～50 步。按 metadata 的张量名、分片位置、字节范围和类型读取第 50 步保存的所有参数与可用优化器状态。训练状态和学习率调度文件逐字节一致，浮点数据均有限，存在数值差异。

| 配置 | A / C 最大 Loss 差 | C 超限步数 | C 参数最大绝对差 | C Adam 状态最大绝对差 |
| --- | --- | ---: | ---: | ---: |
| GPT-2 FP32 | 1e-6 / 1e-6 | 0 | 1.19e-7 | 无状态 SGD |
| GPT-2 BF16 | 0.015826 / 0.024492 | 6 | 9.38e-5 | 无状态 SGD |
| Llama FP32 | 2e-6 / 2e-6 | 0 | 3.80e-5 | 3.59e-6 |
| Llama BF16 | 0.007199 / 0.005528 | 0 | 2.07e-4 | 0.009362 |
| GPT-2 TP2+PP2 FP32 | 1e-6 / 1e-6 | 0 | 5.96e-8 | 无状态 SGD |

单卡 GPT-2 检查 161 个参数，分布式检查 4 个 rank 共 322 个分片。Llama 检查 99 个参数和 199 项 Adam 状态，双方步计数均为 50。GPT-2 BF16 在 A 的自身恢复也有 3 步超限。参数和状态只报告实测差异，未设新的合格阈值。

## 历史八卡档案

`build/stride-results-20261211/` 对应整理前工作区。`evidence.sha256` 自身的 SHA-256 为 `e26e22974f1ecc7bd7cf43762e24d4c10bade08d59a3677ab5371f08015166be`。逐项结果和补跑来源见 `audit/final/audit_cases.csv`、`audit_summary.json`。以下数字只描述历史 A 与 B 的完整配对。

| 历史轮次 | Loss 通过 | TPS 通过 | 遗留问题 |
| --- | ---: | ---: | --- |
| 普通 | 214/220 | 217/220 | 6 项 Loss、3 项 TPS 超限，Peak Used 无增加，Peak Reserved 增加 37 项，其中 33 项需要八卡 |
| Profile | 213/220 | 192/220 | 7 项 Loss、28 项 TPS 超限。插桩成本与普通训练分开看 |

历史归档清单 982 项逐一复核通过。历史基线发生一次 OOM，并补采 11 项多进程 Profile。候选主轮 Llama 和 Qwen3 的 PP8 曾停滞，在三个训练入口加入退出同步后，11 个多进程流水线配置完成复测。普通 Loss 还包含 Llama FP32 分布式检查点的浮点比较边界和两个 Qwen3 BF16 项。普通 TPS 涉及 GPT-2 的 CP、ZeRO 和四卡重算，历史定向复测未复现超限。

历史单卡 GPT-2 BF16 的偏置梯度诊断只固定 FP32 偏置归约顺序，就消除了该组重复和恢复的 Loss 差。这一证据限于当时输入。正式训练保留原归约内核和原比较规则。历史 Llama 第 10 步 Adam 仅见 34 和 16 次，闭合步和最后可见窗口的指定搬运降幅均为 92.33%。

## 最小复现与证据索引

在仓库根目录执行。使用已初始化的子模块，设置 `ONE`、`TWO`、`FOUR` 为当前空闲的对应数量 GPU 编号列表，`DATA` 指向包含模型和输入文件的 llmc 数据根目录。每组开始前重新核对设备负载、计算进程和显存。

```bash
set -e
out=$(mktemp -d)
export OMP_NUM_THREADS=1
for cuda in OFF ON; do
  cmake -S . -B "$out/$cuda" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DUSE_CUDA="$cuda" -DUSE_NCCL="$cuda" -DUSE_OMP="$cuda" \
    -DBUILD_TEST=ON -DPROFILE_MODE=OFF
  cmake --build "$out/$cuda" -j 12
done
ctest --test-dir "$out/OFF" -j 12 --output-on-failure
gpu="$out/ON"
ctest --test-dir "$gpu" -LE cuda -j 12 --output-on-failure
CUDA_VISIBLE_DEVICES="$ONE" ctest --test-dir "$gpu" -R '^test_.*_cuda$'
for mode in auto force_contiguous; do
  INFINITRAIN_LAYOUT_MODE="$mode" CUDA_VISIBLE_DEVICES="$ONE" \
    python3 scripts/compare_tensor_views.py "$gpu/tests/tensor/export_tensor_views"
done
CUDA_VISIBLE_DEVICES="$TWO" ctest --test-dir "$gpu" -R 'StridedCommunication|p2p_cp2'
CUDA_VISIBLE_DEVICES="$FOUR" ctest --test-dir "$gpu" \
  -R '^ContextParallelCUDA\.(contiguous|zigzag)\.(all_gather|p2p|a2a|a2a\+p2p|hierarchy14|hierarchy41)$'
CUDA_VISIBLE_DEVICES="$FOUR" NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=2 \
  "$gpu/tests/parallel/test_context_parallel" --context-parallel=2 --tensor-parallel=2 \
  --cp-comm-type=p2p --attention-cp-layout=zigzag '--gtest_filter=ContextParallelAttentionTest.*'

export CUDA_VISIBLE_DEVICES="$ONE"
train=("$gpu/llama3" --device cuda --dtype=bfloat16 --num_iteration=10 \
  --batch_size=80 --total_batch_size=5120 \
  --input_bin "$DATA/llama3/tinyshakespeare/tiny_shakespeare_train.bin" \
  --llmc_filepath "$DATA/llama3/llama3.2_1B_fp32.bin")
for i in 1 2 3; do "${train[@]}" >"$out/$i.log" 2>&1; done
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o "$out/train" "${train[@]}"
nsys export --type sqlite --output "$out/train.sqlite" "$out/train.nsys-rep"
```

A、B、C 使用各自的构建目录。对照日志按配置同名存放，基线和候选为独立目录。分别执行 `python3 scripts/compare_loss.py "$base_logs" "$cand_logs"` 和 `python3 scripts/compare_tps.py "$base_logs" "$cand_logs"`，保留各自退出码。完整的普通配置取自 [test_config.json](../scripts/test_config.json)，以进程数乘每进程线程数判定设备需求，检查点按版本与模型隔离。每份本地日志首行记录实际展开的命令。

| 本轮本地证据 | 内容 |
| --- | --- |
| `plan.zh-CN.md`、`restore.log`、`commits`、编号目录 | 已批准方案、还原核验、各提交 tree、隔离构建和测试结果 |
| `quality.LfcV/`、`quality.kyWh/`、`benchlint.cgMw/`、`coverage.txt` | 最终扫描、未跟踪文件检查、微基准独立检查和实际覆盖 |
| `test-*.log`、`reference-*.log`、`fixed-views.stats` | CPU、CUDA、CP、PyTorch、视图创建区间 |
| `llama-A/`、`llama-B/`、`stable-*/`、`plus-*/`、`exact-*/` | 单卡、消融及最终代码复核。`llama-C/` 对应修复前的慢版本 |
| `native.csv`、`derived.csv`、对应的 `*-loss.txt` 和 `*-tps.txt` | 每配置的配对哈希、数值、吞吐和显存。原始日志在 nativeA、nativeFinal、derivedA、derivedC |
| `recovery-*.jsonl`、`bf16.results`、`slow.log` | 续训与状态检查、GPT-2 轮间波动、Mixtral 固定卡复测 |
