# Benchmark protocol

Use one GPU, batch size 1, the same image preprocessing, checkpoint weights, prompt, attention backend, and generation limit in both arms. In a full run the same 1,272 ScreenSpot test examples are used in both arms. The seeded subset is for smoke checks and throughput estimates. Do not tune on the evaluation split and present the adjusted run as confirmatory.

## Quality

A prediction is valid if it parses as a single pair of finite coordinates in [0, 1]. A valid point on or inside the normalized ground-truth rectangle is a hit. Invalid or truncated output is a miss. The smallest group is the first quartile of normalized ground-truth box area, computed once on the complete pinned split. Compare each example in both arms and report accuracy by target kind and platform. The paired accuracy difference interval uses a seeded bootstrap with screenshot file name as the cluster.

## Performance

TTFT measures wall time from starting model input preprocessing to obtaining the first token ID. It excludes dataset loading, image decode, model loading, and rendering. Total latency ends after parsing model token IDs into output text. CUDA-event stages include work and synchronization effects between event boundaries and are diagnostic rather than kernel-level profiles. Peak allocated memory is the maximum allocated by PyTorch in the process after resetting its peak counter, including loaded weights. GPU-level reserved or device-wide memory can differ. Compare runs only on equivalent hardware and software.

## Limits

This is a single-image, unpadded, eager-attention implementation. A short output may make differences in the prefill stage easier to see than differences in total latency. The vision encoder stays unchanged. Pruning requires scoring and gathering, so lower sequence length does not guarantee lower TTFT. The benchmark measures offline grounding, not multi-step task completion. Paper measurements use different backbones and test setups and should not be used as comparable baselines.

The adapter uses pinned Transformers internals. A framework version change requires replaying the native-generation equivalence check and per-layer cache tests.

