# GUI Token Bench

[简体中文](README.zh-CN.md)

[![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-275D9A)](CHANGELOG.md#010) [![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-047367)](LICENSE) [![CI](https://github.com/zimingwu18/gui-token-bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zimingwu18/gui-token-bench/actions/workflows/ci.yml)

GUI Token Bench evaluates visual-token pruning for screenshot grounding in vision-language models. Given a screenshot and an instruction, ShowUI-2B predicts the target control’s coordinates. The benchmark runs each ScreenSpot example with all visual tokens and again with FastV-style pruning, then compares point-in-box hit rate, time to first token, and peak GPU memory. Per-example results and per-layer sequence lengths show how pruning affects inference and localization.

The benchmark covers one predicted point per screenshot. It records coordinates without executing clicks or measuring multi-step GUI task completion.

![Recorded V100 demo. Sample 277 goes from 820 to 443 input rows at decoder layer 3. The target box and both predictions are shown alongside.](docs/assets/v100-demo.png)

*Recorded on ScreenSpot sample 277. The image shows the measured decoder trace and saved click coordinates. It uses a coordinate plot, with no screenshot required.*

## Quick start

Replay the recorded trace on CPU with Python 3.10–3.12. Start at the repository root after cloning or extracting the release source archive.

```bash
python -m pip install ".[plots]"
gui-token-bench demo --output runs/demo
```

```text
Recorded V100 trace: ScreenSpot sample 277
Visual tokens: 754 -> 377
Layer 3 input rows: 820 -> 443
```

The command writes `runs/demo/demo.png` and `runs/demo/trace.json`. Replay needs neither model weights nor a GPU. Its two click points come from one recorded pair. The full-run results below cover all 1,272 pairs.

## How it works

```mermaid
flowchart TD
    A["ScreenSpot screenshots + instructions"] --> B["Same preprocessing, prompt, and ShowUI-2B weights"]
    B --> C["Baseline: keep all visual tokens"]
    B --> D["FastV: prune 50% of visual tokens after layer 2"]
    C --> E["Pair both runs by sample"]
    D --> E
    G["ScreenSpot target boxes"] --> E
    E --> F["Compare point-in-box hits, first-token latency, peak memory, and per-layer lengths"]
```

1. **Compare the same screenshot twice.** Both arms use the same ShowUI-2B weights, image preprocessing, prompt and decoding settings. Execution order alternates across samples.
2. **Prune after decoder layer 2.** Rank image positions by the last prompt query's attention averaged across heads. Keep the highest-scoring half and every text token in their original order.
3. **Shorten the remaining layers.** Gather the retained hidden states and rotary embeddings together. The first two layers keep their full KV caches. Later layers use shorter caches and retain the original logical positions during decoding. The zero-drop path is checked against native greedy generation.

## V100 results

One Tesla V100-SXM2-32GB, FP16, eager attention, and **1,272 paired ScreenSpot examples**.

| Measured metric | Unpruned | FastV |
| --- | ---: | ---: |
| Visual tokens after layer 2, P50 | 720 | 360 |
| Decoder prefill P50 | 65.1 ms | 41.7 ms |
| First-token latency P95 | 864.8 ms | 856.4 ms |
| Full-response latency P50 | 550.6 ms | 714.0 ms |
| Point-in-box hit rate | 11.87% | 13.21% |
| Smallest-quartile hit rate (318 examples) | 5.03% | 7.86% |
| Invalid output rate | 77.99% | 65.33% |

![V100 latency comparisons and measured sequence length by decoder layer](results/v100/tradeoff.png)

Decoder prefill P50 fell **35.9%**, first-token P95 fell **1.0%**, and full-response P50 rose **29.7%**. Early termination was frequent. The overall hit-rate difference had a paired 95% interval of **−0.5 to +3.3 percentage points**. The unpruned arm produced 829 empty outputs. A single-sample CPU FP32 check returned coordinates; device and precision changed together, so the cause of the V100 failures remains open. [Full report and diagnostic](results/v100/report.md) · [Metrics JSON](results/v100/summary.json)

## Re-run inference and tests

Install a matched CUDA PyTorch/torchvision pair for your GPU first. The recorded run used PyTorch 2.6.0+cu124, torchvision 0.21.0 and Transformers 4.51.3. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install ".[gpu,plots,dev]"
gui-token-bench compare --dtype fp16 --limit 8 --warmup 2 --output runs/smoke
gui-token-bench compare --dtype fp16 --output runs/screenspot
gui-token-bench report --output runs/screenspot
python scripts/plot_report.py runs/screenspot runs/screenspot/tradeoff.png
python -m pytest -q
```

The first inference run fetches pinned ShowUI and ScreenSpot assets. Use the same arguments and directory to resume complete pairs. Use a fresh directory for changed settings. Downloaded caches can be supplied through `GUI_BENCH_MODEL_DIR` and `GUI_BENCH_PARQUET_DIR`. The run writes `manifest.json`, `pairs.jsonl`, `summary.json` and `report.md`. [Measurement boundaries and full protocol](docs/methodology.md)

## License and credits

Code is licensed under [Apache-2.0](LICENSE). The release includes aggregate measurements and selected recorded coordinates and tensor shapes. Checkpoint weights and screenshots are obtained separately under their upstream terms. [ShowUI](https://huggingface.co/showlab/ShowUI-2B) · [ScreenSpot / SeeClick](https://aclanthology.org/2024.acl-long.505/) · [FastV](https://arxiv.org/abs/2403.06764)

