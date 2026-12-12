# CUDA View 微基准

在同一台机器上使用同一份 `cuda_view_microbench.cc`，分别链接基线与候选框架。需准备两个已初始化子模块的源码目录、CMake 3.28+、Ninja、Python 3 和项目的 CUDA 编译依赖。此目录为独立 CMake 工程，无需修改基线仓库。

从本目录运行。将两个源码路径和单卡编号替换为本机配置，确认 GPU 空闲后再运行对比。

```bash
set -e
base=/path/to/InfiniTrain-9df8a0c
cand=/path/to/InfiniTrain-candidate
work=$(mktemp -d)
for version in base cand; do
  cmake -S . -B "$work/$version" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DINFINITRAIN_SOURCE_DIR="${!version}"
  cmake --build "$work/$version" --target cuda_view_microbench -j 8
done

export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
python3 compare.py "$work/base/cuda_view_microbench" \
  "$work/cand/cuda_view_microbench" "$work/results"
echo "$work/results"
```

- `summary.csv` 按算子给出两版中位数（微秒）、耗时变化百分比和三轮明细。正值为变慢。每轮分别保留原始 CSV 和 stderr 日志，`metadata.json` 保存设备选择、过滤条件和二进制 SHA-256。
- 三轮运行顺序是基线先、候选先、基线先。每个场景预热 8 次，每轮 9 组，每组用 CUDA Event 计时 24 次，取单次均值。先取组间中位数，再取三轮中位数。事件间隔包括框架提交工作时 GPU 的等待时间。
- 默认 BF16，RMSNorm 使用 FP32。主要形状为 `[80,64,2048]`，矩阵乘为 `[2048,2048]`，BMM 为 `[80,32,64,64]`。前向使用无梯度模式。反向复用一次前向保存的上下文，RMSNorm 为组合模块，每次在计时区外重建计算图、清空梯度。
- `dense_*` 使用连续输入。`slice_*` 与 `transpose_*` 组合场景将布局变换计入耗时，前向变换输入，反向变换传入梯度。独立的 `slice_bwd` 和 `transpose_bwd` 只计对应变换的反向。Cast 与 Fill 只测前向。
- 若中位耗时退化超过 5%，在相同条件下更换输出目录，并在命令末尾加 `--filter dense_linear` 等子串单独复测。该脚本用于诊断性能，正确性、峰值显存和训练耗时由项目测试和统一 runner 验证。

另有四项 RepeatInterleave 诊断。输入采用连续 KV 或预先切出的头区间，上游梯度采用连续或预先转置的张量。准备工作在计时区外。旧版会在准备阶段复制，比较时需结合训练轨迹解释单个消费者的差异。

## 轨迹和可见窗口

在同一空闲设备上分别运行以下采集。训练命令及参数见[验证报告](../../docs/view_stride_report.md)。使用独立输出目录，避免覆盖原始轨迹。

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$work/views" \
  "$work/cand/cuda_view_microbench" --views-only
nsys export --type sqlite --output "$work/views.sqlite" "$work/views.nsys-rep"
python3 trace.py "$work/base/train.sqlite" "$work/cand/train.sqlite" \
  --output "$work/kernels.csv"
```

- `--views-only` 在输入准备完毕后，单独捕获 100 轮 Slice、Transpose、View 和 Split。核对 CUDA API、kernel 和 memcpy 表，排除数据缓冲分配、设备复制及搬运内核。没有事件的活动表可能不存在。
- `trace.py` 校验 Embedding 次数和各稳态步的 Adam 数量。默认取第 2 次 Embedding 到第 10 次 Embedding 之前的 8 个闭合步，同时输出截至最后可见 Adam 的历史窗口。如果最后一步 Adam 数量不同，脚本发出警告。两种窗口均列出所有内核以及按 copyKind 分类的 memcpy 次数、字节和耗时。只有 `counted=True` 的行计入指定搬运。
