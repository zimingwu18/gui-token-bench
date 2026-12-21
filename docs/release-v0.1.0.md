# GUI Token Bench v0.1.0

First release of an offline benchmark for visual-token pruning in GUI grounding.

- Replay a recorded V100 trace with click coordinates and per-layer sequence lengths on a CPU.
- Run paired, resumable ScreenSpot evaluation of unpruned ShowUI-2B and a FastV-style 50% visual-token cut after layer 2.
- Inspect the 1,272-pair V100 results. Decoder prefill P50 fell 35.9% and first-token P95 fell 1.0%. Full-response P50 increased. Both arms had frequent invalid outputs, and the overall hit-rate interval spans zero.

## Install and run your first example

Extract the source archive, open its top-level directory and use Python 3.10–3.12.

```bash
python -m pip install ".[plots]"
gui-token-bench demo --output runs/demo
```

You should see `Visual tokens: 754 -> 377` and `Layer 3 input rows: 820 -> 443`. Open `runs/demo/demo.png` to inspect the replay.

For GPU inference, install a CUDA-ready PyTorch/torchvision pair, then run `python -m pip install ".[gpu,plots,dev]"` and `gui-token-bench compare --dtype fp16 --limit 8 --warmup 2 --output runs/smoke`. The first run downloads pinned upstream assets. Both language editions of the README document the full run.

Apache-2.0 applies to project code. The source package includes aggregate results and a single recorded trace. Weights, screenshots and private runtime state are outside the release.

