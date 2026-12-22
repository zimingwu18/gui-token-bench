# GUI Token Bench

[English](README.md)

[![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-275D9A)](CHANGELOG.md#010) [![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-047367)](LICENSE) [![CI](https://github.com/zimingwu18/gui-token-bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/gui-token-bench/actions/workflows/ci.yml)

GUI Token Bench 是一个多模态模型推理评测工具，用来衡量视觉 Token 裁剪对截图定位的影响。给 ShowUI-2B 一张截图和一条指令，模型会预测目标控件的坐标。工具在 ScreenSpot 上对每条样本分别跑全量基线和 FastV 式裁剪，比较预测点落入目标框的比例、首 Token 延迟和峰值显存，并保存逐样本结果和各层的实际序列长度。

评测范围是单张截图上的目标定位。工具只记录模型预测的坐标，不执行点击，也不评估多步任务完成率。

![真实 V100 运行示例。ScreenSpot 第 277 条样本的第 3 层输入从 820 行缩到 443 行，右侧是标注框和两组输出坐标。](docs/assets/v100-demo.png)

*图取自 ScreenSpot 第 277 条真实运行记录。左侧为解码器各层输入长度，右侧用坐标图展示目标框和两组预测点。*

## 快速开始

使用 Python 3.10–3.12。在克隆仓库或解压 Release 源码包后，从项目根目录运行以下命令，在 CPU 上回放上述记录。

```bash
python -m pip install ".[plots]"
gui-token-bench demo --output runs/demo
```

```text
Recorded V100 trace: ScreenSpot sample 277
Visual tokens: 754 -> 377
Layer 3 input rows: 820 -> 443
```

命令生成 `runs/demo/demo.png` 和 `runs/demo/trace.json`，无需模型权重或 GPU。回放展示一条成对记录。下面的全量结果来自 1,272 对推理。

## 核心机制

```mermaid
flowchart TD
    A["ScreenSpot 截图与操作指令"] --> B["相同的预处理、提示词和 ShowUI-2B 权重"]
    B --> C["全量基线：保留所有视觉 Token"]
    B --> D["FastV：第 2 层后裁掉 50% 的视觉 Token"]
    C --> E["按样本配对两组结果"]
    D --> E
    G["ScreenSpot 目标框"] --> E
    E --> F["比较点落框命中率、首 Token 延迟、峰值显存和逐层长度"]
```

1. **同一截图跑两遍。** 两组共用 ShowUI-2B 权重、图像预处理、提示词和解码参数，并交替运行顺序。
2. **第 2 层后裁剪。** 用提示词末位置对视觉 Token 的跨头平均注意力排序，保留得分最高的一半视觉位置和全部文本位置，维持原始顺序。
3. **实际缩短后续层。** 同步选取保留位置的隐藏状态和旋转位置嵌入。前两层保留全量 KV 缓存，后续层只构建缩短后的缓存。解码时继续使用原逻辑位置。零裁剪路径与原生贪心生成逐 Token 核对。

## V100 实测结果

单张 Tesla V100-SXM2-32GB，FP16，eager attention，**1,272 对 ScreenSpot 样本**。

| 指标 | 全量 | FastV |
| --- | ---: | ---: |
| 第 2 层后视觉 Token 中位数 | 720 | 360 |
| 解码器预填充 P50 | 65.1 ms | 41.7 ms |
| 首 Token 延迟 P95 | 864.8 ms | 856.4 ms |
| 完整响应延迟 P50 | 550.6 ms | 714.0 ms |
| 点落框命中率 | 11.87% | 13.21% |
| 最小四分位组命中率（318 条） | 5.03% | 7.86% |
| 无效输出率 | 77.99% | 65.33% |

![V100 分段延迟与解码器各层实际输入长度](results/v100/tradeoff.png)

解码器预填充 P50 降低 **35.9%**，首 Token P95 降低 **1.0%**，完整响应 P50 增加 **29.7%**。全量组有 829 条空输出，两组总体命中率差的配对 95% 置信区间为 **−0.5 至 +3.3 个百分点**。一条 CPU FP32 复查样本生成了有效坐标，但设备与精度同时变化，V100 上频繁提前结束的原因仍待确认。[完整报告及诊断](results/v100/report.md) · [指标 JSON](results/v100/summary.json)

## 复跑推理和测试

先安装适配显卡的 CUDA 版 PyTorch 和 torchvision。原实验使用 PyTorch 2.6.0+cu124、torchvision 0.21.0 和 Transformers 4.51.3。[PyTorch 安装文档](https://pytorch.org/get-started/locally/)

```bash
python -m pip install ".[gpu,plots,dev]"
gui-token-bench compare --dtype fp16 --limit 8 --warmup 2 --output runs/smoke
gui-token-bench compare --dtype fp16 --output runs/screenspot
gui-token-bench report --output runs/screenspot
python scripts/plot_report.py runs/screenspot runs/screenspot/tradeoff.png
python -m pytest -q
```

首次推理会拉取固定版本的模型和数据。用相同参数和输出目录可从最后一对完整记录续跑。改配置时使用新目录。也可通过 `GUI_BENCH_MODEL_DIR` 和 `GUI_BENCH_PARQUET_DIR` 指定原版本的本地缓存。产物包括 `manifest.json`、`pairs.jsonl`、`summary.json` 和 `report.md`。[实验协议与计时口径](docs/methodology.md)

## 许可与引用

项目代码使用 [Apache-2.0](LICENSE)。发布包包含汇总实测数据与选取的坐标、张量轨迹。模型权重和截图由上游分发，使用时遵守相应条款。[ShowUI](https://huggingface.co/showlab/ShowUI-2B) · [ScreenSpot / SeeClick](https://aclanthology.org/2024.acl-long.505/) · [FastV](https://arxiv.org/abs/2403.06764)

